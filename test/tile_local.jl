import LinearAlgebra, Random

@kernel function _test_local_tiles!(out, input, rhs, shift)
    i = @index(Global, Linear)
    @inbounds begin
        a, b = input[i], rhs[i]
        lu, rows, info = tile_lu(a)
        ld, swaps, status = tile_ldlt(a+transpose(a); fill_mode=:upper)
        u = tile_cholesky(tile_diag_add(a*transpose(a), shift); fill_mode=:upper)
        x = tile_lu_solve(lu, rows, b)
        xt = tile_lu_solve(lu, rows, b; transposed=true)
        y = tile_ldlt_solve(ld, swaps, b; fill_mode=:upper)
        invs = tile_ldlt_solve(ld, swaps, one(a); fill_mode=:upper)
        z = tile_cholesky_solve(u, b; fill_mode=:upper)
        w = tile_upper_solve(u, tile_lower_solve(transpose(u), b))
        out[i] = (x, xt, y, z, w, invs, info, status, Tuple(swaps))
    end
end

function check_local_tiles(to, M, V)
    rng = Random.Xoshiro(3210)
    T, n = eltype(M), length(zero(V))
    shift = V(ntuple(i -> T(i), n))
    # A reversed identity needs only paired pivots until an odd final column.
    anti = M(reverse(Matrix(one(M)); dims=1))
    input = M[zero(M), anti, one(M)]
    for i in 1:55
        push!(input, (isodd(i) ? anti : one(M)) + M(randn(rng, T, n, n))/T(8n))
    end
    rhs = [V(randn(rng, T, n)) for _ in input]
    Result = Tuple{V,V,V,V,V,M,Int32,Int32,NTuple{n,Int32}}
    out = to(Vector{Result}(undef, length(input)))
    launch!(_test_local_tiles!, out, to(input), to(rhs), shift; sync=true)
    result = Array(out)
    @test result[2][9][1:2] == (-n, -n)
    tol = 128eps(T)
    for (a, b, (x, xt, y, z, w, invs, info, status, _)) in zip(input, rhs, result)
        @test (a*transpose(a)+diag(shift))*z ≈ b rtol=tol
        @test z ≈ w rtol=tol
        if iszero(a)
            @test info == status == 1
            @test all(isnan, x) && all(isnan, y) && all(isnan, invs)
        else
            s = a + transpose(a)
            @test info == status == 0
            @test a*x ≈ b rtol=tol
            @test transpose(a)*xt ≈ b rtol=tol
            @test s*y ≈ b rtol=tol
            @test s*invs ≈ one(M) rtol=tol
        end
    end
end

function test_local_tiles(to)
    @testset "Thread-local tile factors" begin
        check_local_tiles(to, Mat33f, Vec3f)
        check_local_tiles(to, SpatialMatrixd, SpatialVectord)
        test_tile_jets(to)
        a = Mat22d(1, 2, 2, 1)
        ld, swaps, info = @inferred tile_ldlt(a)
        @test info === Int32(0)
        @test Tuple(swaps) == (-2, -2)
        @test a*tile_ldlt_solve(ld, swaps, one(a)) ≈ one(a)
        @test isnan(tile_cholesky(a)[2, 2])
        @test_throws ArgumentError tile_cholesky(a; fill_mode=:both)
        @test_throws ArgumentError tile_ldlt_solve(ld, swaps, Vec2f(1, 2))
        @test_throws DimensionMismatch tile_diag_add(a, Vec3d(1))
        @test_throws DimensionMismatch tile_upper_solve(a, Vec3d(1))
    end
end

# For f = bᵀA⁻¹b and x = A⁻¹b, differentiation with respect to the
# diagonal gives -xᵢ² and the second derivative 2xᵢ(A⁻¹)ᵢⱼxⱼ.
@inline function local_tile_energy(space, v)
    d, e = jet_seed(space, v.x, v.y)
    J = jet_type(space)
    a = Mat22{J}(d, 1, 1, e)
    b = Vec2{J}(1, 2)
    lu, rows, _ = tile_lu(a)
    ld, swaps, _ = tile_ldlt(a)
    l = tile_cholesky(tile_diag_add(a, Vec2{J}(3)))
    x = tile_lu_solve(lu, rows, b)
    y = tile_ldlt_solve(ld, swaps, b)
    z = tile_cholesky_solve(l, b)
    return dot(b, x+y+z)
end

@kernel function _test_tile_jets!(out, input, space)
    i = @index(Global, Linear)
    @inbounds begin
        f = local_tile_energy(space, input[i])
        out[i] = (jet_value(f), Vec2d(jet_gradient(f)), jet_hessian(f))
    end
end

function test_tile_jets(to)
    @testset "Local tile Hessians" begin
        vals = [Vec2d(i/32, (3-i)/32) for i in -5:7]
        space = JetSpace2(2; dtype=Float64)
        out = to(Vector{Tuple{Float64,Vec2d,Mat22d}}(undef, length(vals)))
        launch!(_test_tile_jets!, out, to(vals), space; sync=true)
        b = Vec2d(1, 2)
        for (v, (value, g, h)) in zip(vals, Array(out))
            a = Mat22d(v.x, 1, 1, v.y)
            ia, ib = inv(a), inv(a + 3one(a))
            u, w = ia*b, ib*b
            @test value ≈ dot(b, 2u+w)
            @test g ≈ -(2u.*u+w.*w)
            @test h ≈ 4diag(u)*ia*diag(u) + 2diag(w)*ib*diag(w)
        end
        v = Vec2f(0.125, -0.25)
        f = @inferred local_tile_energy(JetSpace(2), v)
        a = Mat22f(v.x, 1, 1, v.y)
        u, w = inv(a)*Vec2f(1, 2), inv(a+3one(a))*Vec2f(1, 2)
        @test jet_gradient(f) ≈ -(2u.*u+w.*w)
    end
end
