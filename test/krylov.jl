function test_krylov(to)
    @testset "Iterative linear solvers ($T)" for T in (Float32, Float64)
        n = 51
        tol = T == Float32 ? T(2e-5) : T(1e-11)
        rows, cols = [1:n; 1:(n-1); 2:n], [1:n; 2:n; 1:(n-1)]
        factory(upper) = bsr_from_triplets(
            n,
            n,
            rows,
            cols,
            to([T.(range(3, 5, length=n));
                fill(T(upper), n-1); fill(-one(T), n-1)]),
        )
        symmetric, asymmetric = factory(-1), factory(0.5)
        reference = T.(sin.(1:n))
        x = to(zeros(T, n))
        for (solve!, work, a) in ((cg!, CGWorkspace(x), symmetric),
            (cr!, CRWorkspace(x), symmetric),
            (bicgstab!, BiCGStabWorkspace(x), asymmetric),
            (gmres!, GMRESWorkspace(x; restart=4), asymmetric))
            rhs = a*to(reference)
            for op in (a, (out, v) -> bsr_mv!(out, a, v))
                fill!(x, T(0.25))
                M = jacobi_preconditioner(a)
                result = solve!(x, op, rhs; M, tol, workspace=work)
                @test result.converged && result.reason == :converged
                @test result.residual_norm <= tol*norm(Array(rhs))
                @test norm(Array(rhs)-Array(a*x)) <= tol*norm(Array(rhs))
                @test Array(x) ≈ reference rtol=3tol
                @test solve!(x, op, rhs; M, tol, workspace=work).iterations == 0
            end
            fill!(x, zero(T))
            @test solve!(x, a, rhs; maxiter=0, workspace=work).reason == :iteration_limit
            @test solve!(x, a, rhs; maxiter=1, tol, workspace=work).reason == :iteration_limit
            @test solve!(x, a, to(zeros(T, n)); workspace=work).converged
            @test all(iszero, Array(x))
            @test !solve!(x, bsr_diag(to(zeros(T, n))), rhs; workspace=work).converged
            @test solve!(x, a, to(fill(T(NaN), n)); workspace=work).reason == :nonfinite
            @test_throws ArgumentError solve!(x, a, x; workspace=work)
            @test_throws ArgumentError solve!(x, a, rhs; tol=-1, workspace=work)
        end
        for solve! in (cg!, cr!)
            b = symmetric*to(reference)
            fill!(x, zero(T))
            result = solve!(x, symmetric, b; restart=3, tol, maxiter=80)
            @test result.converged && result.iterations > 3
            @test norm(Array(b)-Array(symmetric*x)) <= tol*norm(Array(b))
            @test Array(x) ≈ reference rtol=3tol
            # Restarting after each step gives two independent one-step updates.
            fill!(x, zero(T))
            solve!(x, symmetric, b; maxiter=2, restart=1)
            expected = copy(x)
            fill!(x, zero(T))
            solve!(x, symmetric, b; maxiter=1)
            solve!(x, symmetric, b; maxiter=1)
            @test Array(x) ≈ Array(expected)
            @test_throws ArgumentError solve!(x, symmetric, b; restart=0)
            @test_throws ArgumentError solve!(x, symmetric, b; restart=true)
        end
        rhs = asymmetric*to(reference)
        fill!(x, T(0))
        result = gmres!(x, asymmetric, rhs; restart=2, tol)
        @test result.converged && result.iterations > 2
        @test Array(x) ≈ reference rtol=3tol
        @test_throws ArgumentError GMRESWorkspace(x; restart=0)
        @test_throws ArgumentError gmres!(
            x,
            asymmetric,
            rhs;
            restart=6,
            workspace=GMRESWorkspace(x; restart=4),
        )
        id = bsr_diag(to(ones(T, n)))
        fill!(x, T(0))
        @test bicgstab!(x, id, rhs).iterations == 1
        fill!(x, T(0))
        @test gmres!(x, id, rhs; tol).iterations == 1
        @test Array(x) ≈ Array(rhs)
        @test_throws ArgumentError record!(() -> cg!(x, id, rhs), Tape())
    end
end
