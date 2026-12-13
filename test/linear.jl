@kernel function tridiagonal!(out, input)
    i = @index(Global, Linear)
    @inbounds begin
        v = 4input[i]
        if i > 1
            v -= input[i-1]
        end
        if i < length(input)
            v -= input[i+1]
        end
        out[i] = v
    end
end

function test_linear(to)
    @testset "Sparse products and reductions ($T)" for T in (Float32, Float64)
        V = Vec3{T}
        rows, cols = [3, 0, 1, 0, 3, 1], [1, 0, 2, 2, 1, 2]
        vals = T[3, 4, -2, 1, 5, 2]
        A = bsr_from_triplets(4, 3, rows, cols, to(vals); index_base=0)
        @test size(A) == (4, 3)
        @test bsr_nnz(A) == 4
        @test Array(A.offsets) == [1, 3, 4, 4, 5]
        @test Array(A.columns) == [1, 3, 3, 2]
        @test Array(A.values) == [4, 1, 0, 8]
        @test Array(bsr_get_diag(A)) == [4, 0, 0]
        x = to(T[1, 2, 3])
        y = to(fill(T(NaN), 4))
        @test bsr_mv!(y, A, x; sync=true) === y
        @test Array(y) == [7, 0, 0, 16]
        bsr_mv!(y, A, x; alpha=3, beta=-1)
        @test Array(y) == [14, 0, 0, 32]
        @test Array(bsr_transposed(A)*y) == [56, 256, 14]
        bsr_mv!(y, A, to(fill(T(NaN), 3)); alpha=0, beta=2)
        @test Array(y) == [28, 0, 0, 64]
        compact = bsr_from_triplets(4, 3, rows, cols, to(vals); index_base=0, drop_zeros=true)
        @test bsr_nnz(compact) == 3 && Array(compact*x) == [7, 0, 0, 16]
        @test Array(bsr_from_triplets(2, 0, Int[], Int[], to(T[]))*to(T[])) == [0, 0]
        @test array_inner(x, x) == T(14)
        @test array_sum(x) == T(6)
        @test array_sum(to(T[])) == zero(T)
        @test array_inner(to(T[]), to(T[])) == zero(T)
        @test_throws DimensionMismatch bsr_mv!(x, A, y)
        @test_throws ArgumentError bsr_mv!(x, bsr_diag(x), x)
        @test_throws DimensionMismatch array_inner(x, y)

        m = Mat33{T}(1, 2, 3, 0, 5, 0, 0, 0, 9)
        I = one(m)
        B = bsr_from_triplets(2, 2, [1, 1, 2], [1, 2, 2], to([I, m, 3I]))
        p, q = V(1, 2, 3), V(2, 3, 4)
        v = to([p, q])
        @test Array(B*v) == [p+m*q, 3q]
        @test Array(bsr_transposed(B)*v) == [p, transpose(m)*p + 3q]
        @test array_inner(v, v) == dot(p, p)+dot(q, q)
        @test array_sum(v) == p+q
        soa = Vec3SoA(v)
        @test Array(copy(soa)) == [p, q]
        @test array_sum(soa) == p+q
        @test Array(array_sum!(similar(v, 1), soa)) == [p+q]
        @test array_inner(soa, soa) == array_inner(v, soa) == array_inner(soa, v) == array_inner(v, v)
        r = matrix_from_rows(p, q)
        rect = bsr_diag(to([r]))
        @test Array(rect*to([q])) == [Vec2{T}(dot(p, q), dot(q, q))]
        row = bsr_diag(to([matrix_from_rows(p)]))
        @test Array(row*to([q])) == [dot(p, q)]
        @test Array(bsr_transposed(row)*to(T[2])) == [2p]
        spatial = bsr_diag(to([one(SpatialMatrix{T})]))
        @test Array(spatial*to([SpatialVector(p, q)])) == [SpatialVector(p, q)]
    end

    @testset "Preconditioned and matrix-free CG ($T)" for T in (Float32, Float64)
        n = 41
        rows = [1:n; 1:(n-1); 2:n]
        cols = [1:n; 2:n; 1:(n-1)]
        values = [fill(T(4), n); fill(-one(T), 2n-2)]
        A = bsr_from_triplets(n, n, rows, cols, to(values))
        reference = T.(sin.(1:n))
        rhs = A * to(reference)
        tol = T == Float32 ? T(2e-5) : T(1e-11)
        x = to(zeros(T, n))
        w = CGWorkspace(x)
        matfree!(out, input) = launch!(tridiagonal!, out, input)
        for (op, M) in ((A, jacobi_preconditioner(A)), (matfree!, nothing))
            fill!(x, zero(T))
            result = cg!(x, op, rhs; M, tol, workspace=w)
            @test result.converged && result.reason == :converged
            @test 0 < result.iterations < n
            @test result.residual_norm <= tol*norm(Array(rhs))
            @test Array(x) ≈ reference rtol=3tol
            @test cg!(x, op, rhs; M, tol, workspace=w).iterations == 0
        end
        fill!(x, zero(T))
        @test cg!(x, A, rhs; maxiter=1, tol).reason == :iteration_limit
        @test cg!(x, A, to(zeros(T, n))).converged && all(iszero, Array(x))
        @test cg!(x, bsr_diag(to(fill(-one(T), n))), rhs).reason == :nonpositive_curvature
        @test cg!(x, A, rhs; M=bsr_diag(to(fill(-one(T), n)))).reason == :invalid_preconditioner
        @test_throws ArgumentError cg!(x, A, x)
        @test_throws ArgumentError cg!(x, A, rhs; tol=-1)
        @test_throws DimensionMismatch cg!(x, A, rhs; workspace=CGWorkspace(to(T[1])))
        @test_throws ArgumentError jacobi_preconditioner(bsr_diag(to(T[0, 1])))

        I = one(Mat33{T})
        D = bsr_diag(to([I, 2I, 4I]))
        b = to(fill(Vec3{T}(1, 2, 3), 3))
        y = to(fill(Vec3{T}(0), 3))
        status = cg!(y, D, b; M=jacobi_preconditioner(D), tol)
        @test status.converged && status.iterations == 1
        @test Array(D*y) ≈ Array(b)
    end
end

function test_linear_host()
    @testset "Sparse system validation" begin
        @test_throws ArgumentError bsr_from_triplets(2, 2, [0], [1], [2.0])
        @test_throws ArgumentError bsr_from_triplets(2, 2, [1], [3], [2.0])
        @test_throws ArgumentError bsr_from_triplets(2, 2, [1], [1], [1])
        @test_throws DimensionMismatch bsr_from_triplets(2, 2, [1], [1, 2], [1.0])
        @test_throws DimensionMismatch jacobi_preconditioner(bsr_from_triplets(1, 2, [1], [1], [1.0]))
        x = zeros(3)
        A = [4.0 -1 0; -1 4 -1; 0 -1 4]
        @test cg!(x, A, [2.0, 4, 10]).converged
        @test x ≈ [1, 2, 3]
        @test cg!(x, A, [Inf, 1.0, 1.0]).reason == :nonfinite
    end
end
