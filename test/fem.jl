function _fem_dense(a)
    out = zeros(eltype(a), size(a))
    offsets, cols, values = Array(a.offsets), Array(a.columns), Array(a.values)
    for i in 1:a.nrow, k in offsets[i]:(offsets[i+1]-1)
        out[i, cols[k]] = values[k]
    end
    return out
end

function test_fem(to)
    @testset "P1 elements ($T)" for T in (Float32, Float64)
        V = Vec3{T}
        u, v, w = V(1, 0, 0), V(0, 1, 0), V(0, 0, 1)
        p = [V(0), u, v, w]
        for (cells, n, measure) in
            (([(0, 1, 2)], 3, T(1)/2), ([(0, 1, 2, 3)], 4, T(1)/6), ([(0, 2, 1, 3)], 4, T(1)/6))
            space = P1Space(to(copy(p[1:n])), cells; index_base=0)
            @test length(space) == 1
            g = to(V[V(0)])
            field = to(T[dot(x, V(2, -3, 4))+5 for x in p[1:n]])
            fem_gradient!(g, space, field; sync=true)
            @test only(Array(g)) ≈ V(2, -3, n==3 ? 0 : 4)
            gradients = n == 3 ? [-u-v, u, v] : [-u-v-w, u, v, w]
            stiff = measure .* [dot(a, b) for a in gradients, b in gradients]
            mass = measure/(n*(n+1)) .* [1+(i==j) for i in 1:n, j in 1:n]
            a = fem_assemble(space)
            @test _fem_dense(a) ≈ stiff
            @test _fem_dense(fem_assemble(space; mass=1, diffusion=0)) ≈ mass
            @test fem_assemble!(a, space; mass=to(T[2]), diffusion=to(T[3])) === a
            @test _fem_dense(a) ≈ 3stiff+2mass
            @test sum(Array(a.values)) ≈ 2measure
            fem_assemble!(a, space; diffusion=0, mass=1, lumped=true)
            @test _fem_dense(a) ≈ [T(i==j)*measure/n for i in 1:n, j in 1:n]
            @test_throws DimensionMismatch fem_assemble!(a, space; mass=to(T[1, 2]))
            @test_throws ArgumentError fem_assemble!(bsr_diag(field), space)
            @test_throws DimensionMismatch fem_gradient!(g, space, to(T[0]))
        end

        # A nonhomogeneous affine solution of Laplace's equation is exactly
        # representable. Boundary elimination must keep the system symmetric.
        points = [V(0), u, u+v, v, (u+v)/2]
        cells = [(1, 2, 5), (2, 3, 5), (3, 4, 5), (4, 1, 5)]
        mesh = Mesh(to(copy(points)), cells)
        space = P1Space(mesh)
        @test space.points === mesh.points
        matrix = fem_assemble(space)
        exact = T[3+x.x+2x.y for x in points]
        rhs = to(zeros(T, 5))
        mask = to(Bool[1, 1, 1, 1, 0])
        fem_dirichlet!(matrix, rhs, space, mask, to(exact))
        d = _fem_dense(matrix)
        @test d ≈ transpose(d)
        @test d*exact ≈ Array(rhs)
        x = to(zeros(T, 5))
        @test cg!(x, matrix, rhs; M=jacobi_preconditioner(matrix)).converged
        @test Array(x) ≈ exact
        copyto!(mesh.points, 2 .* points)
        fem_assemble!(matrix, space; mass=1, diffusion=0)
        @test sum(Array(matrix.values)) ≈ T(4)
        @test_throws ArgumentError fem_dirichlet!(matrix, rhs, space, mask, rhs)
        collapsed = P1Space(to(copy(p)), [(1, 1, 2)])
        @test all(iszero, _fem_dense(fem_assemble(collapsed)))
        isolated = P1Space(to(copy(p)), NTuple{4,Int}[])
        a = fem_assemble(isolated)
        b = to(zeros(T, 4))
        fem_dirichlet!(a, b, isolated, to(fill(true, 4)), 2)
        @test Array(b) == fill(T(2), 4)
        @test Array(bsr_get_diag(a)) == ones(T, 4)
        @test_throws ArgumentError P1Space(p, [(1, 2, 5)])
        @test_throws ArgumentError P1Space(p, [(1,)])
    end
end
