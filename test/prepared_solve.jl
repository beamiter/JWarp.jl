import LinearAlgebra

function prepared_problem(to, T, n, symmetric)
    diag = T[4 + sin(i) for i in 1:n]
    sub, sup = fill(-one(T), n-1), fill(symmetric ? -one(T) : T(0.5), n-1)
    a = bsr_from_triplets(n, n, [1:n; 2:n; 1:n-1], [1:n; 1:n-1; 2:n],
        to([diag; sub; sup]))
    return a, LinearAlgebra.Tridiagonal(sub, diag, sup)
end

function test_prepared_method(to, T, method)
    # Each CUDA block must process a full group and a short tail.
    n, nrhs = 259, 4
    a, mat = prepared_problem(to, T, n, method in (:cg, :cr))
    exact = T[j == 2 ? 0 : cos(i*j) + sin(i+j) for i in 1:n, j in 1:nrhs]
    b0 = mat*exact
    x, b = to(fill(T(NaN), size(b0))), to(copy(b0))
    guess = copy(exact)
    guess[:, 3:4] .= T(0.125)
    m = method in (:cg, :bicgstab) ? jacobi_preconditioner(a) : bsr_diag(to(inv.(mat.d)))
    restart = method == :gmres ? 4 : nothing
    tol = T == Float32 ? T(2e-5) : T(1e-10)
    s = KrylovSolve(a; nrhs, method, M=m, maxiter=80, tol, restart, residual=:fresh)
    @test all(r -> r.reason == :uninitialized, krylov_results(s))
    @test solve!(x, s, b; x0=to(guess), sync=true) === x
    @test Array(b) == b0
    @test Array(x) ≈ exact rtol=3tol
    results = krylov_results(s)
    iters = Array(s.iterations)
    @test iters[1:2] == [0, 0]
    @test all(k -> 0 < k <= 80, iters[3:4])
    @test all(r -> r.converged && r.reason == :converged, results)
    @test all(Array(s.converged))
    @test Array(s.stats) == [sum(iters), maximum(iters), 0, nrhs]
    @test Array(s.residual_maxima) == [maximum(Array(s.absolute_residual)), maximum(Array(s.relative_residual))]
    residuals = mat*Array(x) - b0
    for j in 1:nrhs
        norm_b = norm(b0[:, j])
        @test results[j].residual_norm ≈ norm(residuals[:, j]) atol=10eps(T)*norm_b
        @test results[j].residual_norm <= Array(s.tolerance)[j]
        @test Array(s.relative_residual)[j] ≈ (iszero(norm_b) ? zero(T) : results[j].residual_norm/norm_b)
    end
    # Reuse the same matrix and preconditioner after changing coefficients.
    # The RHS is also the output here. It must survive until the fresh check.
    bsr_scale!(a, 2)
    @test LinearAlgebra.ldiv!(b, s, b) === b
    @test Array(b) ≈ exact/2 rtol=3tol
    @test all(Array(s.converged))
    @test Array(s.stats)[4] == 2nrhs
    @test reset_stats!(s) === s
    @test all(iszero, Array(s.stats)) && all(iszero, Array(s.residual_maxima))
    @test all(Array(s.converged))
    solve!(b, s, to(b0); x0=b)
    @test all(iszero, Array(s.iterations))
    @test Array(s.stats) == [0, 0, 0, nrhs]
    @test Array(b) ≈ exact/2 rtol=3tol

    tail = with_nrhs(s, 2)
    @test tail.workspace === s.workspace
    @test tail.preconditioner === s.preconditioner
    @test all(iszero, Array(tail.stats))
    @test all(r -> r.reason == :uninitialized, krylov_results(tail))
    last_two = to(b0[:,3:4])
    solve!(last_two, tail, last_two)
    @test Array(last_two) ≈ exact[:,3:4]/2 rtol=3tol
    @test all(Array(tail.converged))
    @test Array(tail.stats)[4] == 2
    @test Array(s.stats) == [0, 0, 0, nrhs]
    @test all(iszero, Array(s.iterations))
    @test_throws ArgumentError with_nrhs(tail, 3)
    @test_throws ArgumentError with_nrhs(s, 0)
    @test_throws ArgumentError with_nrhs(s, true)
end

function test_prepared_solve(to)
    test_solve_storage(to)
    @testset "Prepared $method solves ($T)" for method in (:cg, :cr, :bicgstab, :gmres), T in (Float32, Float64)
        test_prepared_method(to, T, method)
    end
    @testset "Prepared block systems and mixed precision" begin
        block = Mat22d(4, -1, -1, 3)
        a = bsr_diag(to([block, 2block, 4block]))
        x0 = [Vec2d(1, 2), Vec2d(3, -1), Vec2d(1, 1)]
        b = a*to(x0)
        x = similar(b)
        s = KrylovSolve(a; M=jacobi_preconditioner(a), residual=:fresh)
        solve!(x, s, b)
        @test Array(x) ≈ x0
        @test only(krylov_results(s)).iterations == 1
        @test only(Array(s.converged))
        mixed = KrylovSolve(a; working_dtype=Float32, residual=:fresh, tol=1e-5)
        @test eltype(mixed.working_matrix) == Mat22f
        solve!(x, mixed, b)
        @test Array(x) ≈ x0 rtol=3e-5
        @test only(Array(mixed.absolute_residual)) ≈ norm(Array(a*x) - Array(b)) atol=1e-12
        bsr_scale!(a, 0.5)
        solve!(x, mixed, b)
        @test Array(x) ≈ 2x0 rtol=3e-5
        @test only(Array(mixed.converged))
        child = with_nrhs(mixed, 1)
        @test child.working_matrix === mixed.working_matrix
        solve!(x, child, b)
        @test Array(x) ≈ 2x0 rtol=3e-5

        # In single precision 1/3 rounds to a value with 3*x == 1.
        # The source matrix and a fresh double residual expose that rounding.
        d = bsr_diag(to([3.0]))
        b1 = to([1.0])
        x1 = similar(b1)
        s1 = KrylovSolve(d; working_dtype=Float32, tol=1e-10)
        s2 = KrylovSolve(d; working_dtype=Float32, tol=1e-10, residual=:fresh)
        solve!(x1, s1, b1)
        @test only(Array(s1.converged))
        solve!(x1, s2, b1)
        @test only(krylov_results(s2)).reason == :residual_mismatch
        @test only(Array(s2.absolute_residual)) == abs(1 - 3only(Array(x1)))
        @test Array(s2.stats) == [1, 1, 1, 1]
    end
    @testset "Independent failures and validation" begin
        a = bsr_diag(to([2.0, -2.0, 1.0]))
        b = to([1.0 0 1 Inf; 0 1 0 1; 0 0 1 2])
        y = similar(b)
        s = KrylovSolve(a; maxiter=1, nrhs=4)
        solve!(y, s, b)
        @test getfield.(krylov_results(s), :reason) ==
            [:converged, :nonpositive_curvature, :iteration_limit, :nonfinite]
        @test Array(y)[:, 1] == [0.5, 0, 0]
        @test Array(s.stats) == [2, 1, 3, 4]
        @test Array(s.residual_maxima) == [Inf, Inf]
        @test_throws ArgumentError KrylovSolve(a; tol=0, atol=0)
        @test_throws ArgumentError KrylovSolve(a; tol=NaN)
        @test_throws ArgumentError KrylovSolve(a; atol=-1)
        @test_throws ArgumentError KrylovSolve(a; maxiter=-1)
        @test_throws ArgumentError KrylovSolve(a; nrhs=0)
        @test_throws ArgumentError KrylovSolve(a; nrhs=true)
        @test_throws ArgumentError KrylovSolve(a; maxiter=true)
        @test_throws ArgumentError KrylovSolve(a; working_dtype=Float32, atol=-1e-100)
        @test_throws ArgumentError KrylovSolve(a; method=:other)
        @test_throws ArgumentError KrylovSolve(a; restart=1)
        @test_throws ArgumentError KrylovSolve(a; method=:gmres, restart=0)
        @test_throws ArgumentError KrylovSolve(a; method=:gmres, restart=true)
        @test_throws ArgumentError KrylovSolve(a; residual=:unknown)
        @test_throws ArgumentError KrylovSolve(a; working_dtype=Int32)
        @test_throws ArgumentError KrylovSolve(a; working_dtype=Float32, M=jacobi_preconditioner(a))
        @test_throws DimensionMismatch KrylovSolve(a; M=bsr_diag(to([1.0])))
        @test_throws DimensionMismatch KrylovSolve(bsr_diag(to(Float32[])))
        @test_throws DimensionMismatch KrylovSolve(bsr_from_triplets(2, 3, [1], [1], to([1.0])))
        @test_throws DimensionMismatch solve!(y, s, similar(b, 3, 3))
        @test_throws DimensionMismatch solve!(y, s, b; x0=similar(b, 2, 4))
        @test_throws DimensionMismatch solve!(y, s, vec(b))
        @test_throws ArgumentError solve!(y, s, similar(b, Float32))
        @test_throws ArgumentError solve!(s.workspace.x, s, b)
        @test_throws ArgumentError solve!(a.values, KrylovSolve(a), to(ones(3)))
        shared = to(zeros(3, 5))
        @test_throws ArgumentError solve!(view(shared, :, 1:4), s, view(shared, :, 2:5))
        @test_throws ArgumentError record!(() -> solve!(y, s, b), Tape())
    end
end

function test_solve_storage(to)
    @testset "Solution narrowing and stale solve buffers" begin
        # Only the second column overflows, and only the last lane's row.
        n = 263
        rhs = zeros(Float32, n, 2)
        rhs[1, 1] = 2
        rhs[n, 2] = floatmax(Float32)
        plan = KrylovSolve(to(fill(0.5f0, n)); nrhs=2, working_dtype=Float64)
        b = to(rhs)
        out = similar(b)
        solve!(out, plan, b)
        @test Array(out)[1,1] == 4f0
        @test Array(out)[n,2] == Inf32
        @test Array(plan.converged) == [true, false]
        @test Array(plan.absolute_residual) == [0, Inf]
        @test last(krylov_results(plan)).reason == :nonfinite
        @test Array(plan.stats)[3:4] == [1, 2]
        if to === identity
            for idx in (:, 1:3, 3:-1:1)
                data = ones(Float32, 3)
                v = tape_view(data, idx)
                a = LinearOperator(v)
                s = KrylovSolve(a)
                x = ones(Float32, 3)
                out = zeros(Float32, 3)
                resize!(data, 1)
                @test_throws BoundsError a*x
                @test_throws BoundsError solve!(out, s, x)
                @test_throws BoundsError solve!(out, KrylovSolve(x), v)
            end
            a, m = bsr_diag(ones(3)), bsr_diag(ones(3))
            s1 = KrylovSolve(a; M=m)
            j = jacobi_preconditioner(a)
            s2 = KrylovSolve(a; M=j)
            resize!(m.columns, 1)
            resize!(m.values, 1)
            resize!(j.inverse, 1)
            @test_throws ArgumentError solve!(zeros(3), s1, ones(3))
            @test_throws DimensionMismatch solve!(zeros(3), s2, ones(3))
        end
    end
end
