import LinearAlgebra, Random

# Independent unpacking of the public storage convention. The swaps also
# act on rows of the already processed columns of the lower factor.
function unpack_tile(f, pivots, symmetric)
    n = size(f, 1)
    perm = collect(1:n)
    l = LinearAlgebra.tril(f, -1) + LinearAlgebra.I
    r = symmetric ? Matrix(LinearAlgebra.Diagonal(LinearAlgebra.diag(f))) : LinearAlgebra.triu(f)
    k = 1
    while k <= n
        p = pivots[k]
        if p < 0
            @test symmetric && k < n && p == pivots[k+1]
            r[k+1, k] = r[k, k+1] = l[k+1, k]
            l[k+1, k] = 0
            k += 1
            p = -p
        end
        @test k <= p <= n
        perm[p], perm[k] = perm[k], perm[p]
        k += 1
    end
    return l, r, perm
end

function check_tile_reconstruction(to, T)
    rng = Random.Xoshiro(1432)
    for n in (1, 7, 17, 64)
        a = randn(rng, T, n, n, 4)
        a[:, :, 1] .= 0
        a[:, :, 2] .= 0
        for i in 1:(n-1)
            a[i, i, 2] = 1
        end
        if n >= 4
            # Two distinct paired pivots can have identical markers.
            a[:, :, 3] .= 0
            a[1, 4, 3], a[2, 3, 3], a[3, 2, 3], a[4, 1, 3] = 4, 3, 2, 5
            for i in 5:n
                a[i, i, 3] = 1
            end
        end
        lu, p, status = map(Array, tile_lu(to(a)))
        @test status == [1, n, 0, 0]
        for b in 1:4
            l, u, perm = unpack_tile(lu[:, :, b], p[:, b], false)
            @test l*u ≈ a[perm, :, b] rtol=64eps(T)
        end

        s = a + permutedims(a, (2, 1, 3))
        spd = cat((m*transpose(m)+LinearAlgebra.I for m in eachslice(a; dims=3))...; dims=3)
        for mode in (:lower, :upper)
            input, positive = copy(s), copy(spd)
            for j in 1:n, i in 1:n
                if mode == :lower ? i < j : i > j
                    input[i, j, :] .= T(NaN)
                    positive[i, j, :] .= T(NaN)
                end
            end
            device = to(input)
            ld, swaps, info = map(Array, tile_ldlt(device; fill_mode=mode))
            @test isequal(Array(device), input)
            @test info == [1, n, 0, 0]
            n >= 4 && @test swaps[1:4, 3] == fill(-4, 4)
            chol = Array(tile_cholesky(to(positive); fill_mode=mode))
            for b in 1:4
                f = mode == :lower ? ld[:, :, b] : transpose(ld[:, :, b])
                @test LinearAlgebra.istril(f)
                l, d, perm = unpack_tile(f, swaps[:, b], true)
                @test l*d*transpose(l) ≈ s[perm, perm, b] rtol=128eps(T)
                c = mode == :lower ? chol[:, :, b] : transpose(chol[:, :, b])
                @test LinearAlgebra.istril(c)
                @test c*transpose(c) ≈ spd[:, :, b] rtol=64eps(T)
            end
        end
    end
end

function check_tile_scaling(to, T)
    # Neither a determinant nor a stored inverse is safe across this range.
    for scale in (sqrt(floatmin(T))/4096, floatmax(T)/64)
        a = scale*T[0 1 0.125; 1 0 -0.25; 0.125 -0.25 1]
        ld, p, info = map(Array, tile_ldlt(to(a)))
        @test only(info) == 0 && p == [-2, -2, 3]
        l, d, _ = unpack_tile(ld, p, true)
        @test l*(d/scale)*transpose(l) ≈ a/scale
    end
    # A huge ratio between the second diagonal and the off-diagonal.
    b, c = T === Float32 ? (1f-19, 4f19) : (1e-100, 2e208)
    a = T[0 b 0.875b; b c 1.625c; 0.875b 1.625c 3c]
    ld, p, info = map(Array, tile_ldlt(to(a)))
    @test only(info) == 0 && p == [-2, -2, 3]
    @test ld[3, 1]*b/c ≈ T(0.75)
    @test ld[3, 2] ≈ T(0.875)
    @test ld[3, 3]/c ≈ T(0.921875)

    scale = floatmax(T)/4
    a = T[0.5 1; 1 -0.5]
    rhs = T[3 3.75; -3 3.75]
    ld, p, _ = tile_ldlt(to(scale*a))
    @test Array(tile_ldlt_solve(ld, p, to(scale*rhs))) ≈ a\rhs
end

function tile_parameters(m, kind, mode)
    kind == :lu && return m
    kind == :lower && return LinearAlgebra.tril(m)
    kind == :upper && return LinearAlgebra.triu(m)
    return Matrix(LinearAlgebra.Symmetric(m, mode == :lower ? :L : :U))
end

function tile_adjoint_projection(m, kind, mode)
    kind == :lu && return m
    kind == :lower && return LinearAlgebra.tril(m)
    kind == :upper && return LinearAlgebra.triu(m)
    mode == :lower && return LinearAlgebra.tril(m) + LinearAlgebra.tril(transpose(m), -1)
    return LinearAlgebra.triu(m) + LinearAlgebra.triu(transpose(m), 1)
end

function finite_tile_factor(a, kind, mode, keep)
    kind == :lu && return tile_lu(a).lu
    kind == :ldlt && return tile_ldlt(a; fill_mode=mode).ld
    return tile_cholesky!(a; fill_mode=mode, zero_opposite=!keep)
end

function check_tile_tape(to, T, kind; transposed=false)
    rng = Random.Xoshiro(7814)
    # Well separated pivots keep the finite differences within one branch.
    a = cat(T[0 0 0 4; 0 0 3 0; 0 2 0 0; 5 0 0 0],
        T[0 1 3 0; 1 0 0 2; 5 1 0 2; 1 2 -1 0.25]; dims=3)
    if transposed
        # A cycle makes the order of the swaps observable in both solves.
        a[:, :, 1] = T[0 0 0 4; 5 0 0 0; 0 2 0 0; 0 0 3 0]
    elseif kind == :ldlt
        a += permutedims(a, (2, 1, 3))
    elseif kind != :lu
        a = cat((m*transpose(m)+2*LinearAlgebra.I for m in eachslice(a; dims=3))...; dims=3)
    end
    rhs, drhs = randn(rng, T, 4, 3, 2), randn(rng, T, 4, 3, 2)
    da = randn(rng, T, size(a))
    inplace = T == Float64
    mode = inplace ? :upper : :lower
    keep = inplace && kind == :cholesky
    input, b = to(copy(a)), to(copy(rhs))
    x = inplace ? b : similar(b)
    f = inplace ? input : similar(input)
    p = similar(input, Int32, 4, 2)
    info = similar(input, Int32, 2)
    tape = Tape(checkpoint_interval=3)
    if kind in (:lu, :ldlt, :cholesky)
        if kind == :lu
            tile_lu!(f, p, info, input; tape)
        elseif kind == :ldlt
            tile_ldlt!(f, p, info, input; fill_mode=mode, tape)
        else
            tile_cholesky!(f, input; fill_mode=mode, zero_opposite=!keep, info, tape)
        end
        @test all(iszero, Array(info))
        @test tape_bytes(tape) == sizeof(f) + (kind == :cholesky ? 0 : sizeof(p))
        seed = randn(rng, T, size(a))
        backward!(tape, f; seed=to(seed))
        @test_throws ArgumentError gradient(tape, info)
        tangent = Array(jvp(tape, f, input=>to(da)))
        @test dot(seed, tangent) ≈ dot(Array(gradient(tape, input)), da) atol=256eps(T)
        h = 1.0e-5
        plus = finite_tile_factor(Float64.(a)+h*da, kind, mode, keep)
        minus = finite_tile_factor(Float64.(a)-h*da, kind, mode, keep)
        @test tangent ≈ (plus-minus)/(2h) rtol=max(128eps(T), 1.0e-7)
    end

    if kind == :lu
        tile_lu_solve!(x, f, p, b; tape, transposed)
    elseif kind == :ldlt
        tile_ldlt_solve!(x, f, p, b; fill_mode=mode, tape)
    elseif kind == :cholesky
        tile_cholesky_solve!(x, f, b; fill_mode=mode, tape)
    elseif kind == :lower
        tile_lower_solve!(x, input, b; tape)
    else
        tile_upper_solve!(x, input, b; tape)
    end
    y = Array(x)
    seed = randn(rng, T, size(y))
    tangent = Array(jvp(tape, x, input=>to(da), b=>to(drhs)))
    for _ in 1:2
        backward!(tape, x; seed=to(seed))
        ga, gb = Array(gradient(tape, input)), Array(gradient(tape, b))
        for j in axes(y, 3)
            m = tile_parameters(Float64.(a[:, :, j]), kind, mode)
            dm = tile_parameters(Float64.(da[:, :, j]), kind, mode)
            if transposed
                m, dm = transpose(m), transpose(dm)
            end
            exact = m\rhs[:, :, j]
            lambda = transpose(m)\seed[:, :, j]
            partial = tile_adjoint_projection(-lambda*transpose(exact), kind, mode)
            transposed && (partial = transpose(partial))
            @test y[:, :, j] ≈ exact rtol=256eps(T)
            @test gb[:, :, j] ≈ lambda rtol=256eps(T)
            @test ga[:, :, j] ≈ partial rtol=256eps(T)
            @test tangent[:, :, j] ≈ m\(drhs[:, :, j]-dm*exact) rtol=256eps(T)
        end
        @test Array(x) == y
        !inplace && @test all(iszero, Array(gradient(tape, x)))
    end
end

function test_tile_factors(to)
    @testset "Packed tile factors ($T)" for T in (Float32, Float64)
        check_tile_reconstruction(to, T)
        check_tile_scaling(to, T)
        @testset "Solve and differentiate $kind" for kind in (:lu, :ldlt, :cholesky, :lower, :upper)
            check_tile_tape(to, T, kind)
        end
        @testset "Transposed LU solve" begin
            check_tile_tape(to, T, :lu; transposed=true)
        end
    end
    @testset "Tile solve shapes and exceptional inputs" begin
        a = to(Float32[0 1; 2 3])
        rhs = to(Float32[1, 7])
        lu, p, status = tile_lu(a)
        scratch = copy(a)
        @test tile_lu!(scratch, p, status).lu === scratch
        @test Array(scratch) == Array(lu)
        @test tile_ldlt!(scratch, similar(p), status).ld === scratch
        @test Array(tile_lu_solve(lu, p, rhs)) ≈ [2, 1]
        @test tile_lu_solve!(rhs, lu, p; sync=true) === rhs
        @test Array(rhs) ≈ [2, 1]
        @test all(isnan, Array(tile_lu_solve(lu, to(Int32[3, 2]), rhs)))
        @test all(isnan, Array(tile_ldlt_solve(lu, to(Int32[-2, 2]), rhs)))
        info = to(Int32[0])
        @test isnan(Array(tile_cholesky(to(Float32[1 2; 2 1]); info))[2, 2])
        @test only(Array(info)) == 2
        empty_batch = to(zeros(Float32, 2, 2, 0))
        f, piv, status = tile_lu(empty_batch)
        @test size(f) == (2, 2, 0) && size(piv) == (2, 0) && isempty(status)
        @test size(tile_lu_solve(f, piv, to(zeros(Float32, 2, 0)))) == (2, 0)
        @test size(tile_lu_solve(lu, p, to(zeros(Float32, 2, 0)))) == (2, 0)
        @test_throws ArgumentError tile_lu(to(zeros(Float32, 65, 65)))
        @test_throws ArgumentError tile_lu(to(zeros(Float32, 0, 0)))
        @test_throws ArgumentError tile_ldlt(to(ones(Int32, 2, 2)))
        @test_throws ArgumentError tile_ldlt(a; fill_mode=:both)
        @test_throws DimensionMismatch tile_lu(to(zeros(Float32, 2, 3)))
        @test_throws DimensionMismatch tile_ldlt!(lu, p, similar(p), a)
        @test_throws DimensionMismatch tile_lu_solve(lu, p, to(ones(Float32, 3)))
        @test_throws DimensionMismatch tile_lower_solve(empty_batch, rhs)
        @test_throws ArgumentError tile_lu_solve(lu, p, to(ones(Float64, 2)))
        @test_throws ArgumentError tile_lu_solve!(a, a, p, lu)
        @test_throws ArgumentError tile_cholesky!(lu, a; zero_opposite=false)
        @test_throws ArgumentError tile_upper_solve!(view(rhs, [1, 1]), a, rhs)
    end
end
