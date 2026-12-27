function test_solve_graph(method)
    # Conversion from double to single must stay in the graph and read
    # updated coefficients on every replay.
    n = 137
    a, mat = prepared_problem(CUDA.CuArray, Float64, n, true)
    x0 = [sin(i*j) for i in 1:n, j in 1:5]
    b = CUDA.CuArray(mat*x0)
    x = similar(b)
    solver = KrylovSolve(a; nrhs=5, method, tol=1e-5,
        residual=:fresh, working_dtype=Float32, maxiter=80)
    stream = CUDA.CuStream()
    original = CUDA.stream()
    solve!(x, solver, b; stream, sync=true)
    @test CUDA.stream() == original
    @test Array(x) ≈ x0 rtol=3e-5
    @test_throws ArgumentError solve!(x, solver, Array(b))
    @test_throws ArgumentError solve!(Array(x), solver, b)
    @test_throws ArgumentError solve!(x, solver, b; x0=Array(x))

    # Obtain ownership on the capture stream before starting capture.
    solve!(x, solver, b; sync=true)
    reset_stats!(solver; sync=true)
    exec = CUDA.instantiate(CUDA.capture() do
        solve!(x, solver, b)
    end)
    @test all(iszero, Array(solver.stats))
    for k in 1:3
        bsr_scale!(a, 2)
        copyto!(b, k*(mat*x0))
        CUDA.launch(exec)
        @test all(Array(solver.converged))
        @test Array(solver.stats)[4] == 5k
        @test Array(x) ≈ k*x0/(2^k) rtol=3e-5
        @test maximum(Array(solver.relative_residual)) <= 1e-5
    end
end

@testset "Prepared solves in a CUDA graph ($method)" for method in (:cg, :cr, :bicgstab, :gmres)
    test_solve_graph(method)
end

@testset "CUDA reductions across full warps and partial row groups" begin
    for n in (31, 259, 4099, 16391)
        a = bsr_diag(CUDA.CuArray(fill(Mat33d(2, 0, 0, 0, 3, 0, 0, 0, 4), n)))
        exact = [Vec3d(sin(i), 0.125, cos(i)) for i in 1:n]
        b = a * CUDA.CuArray(exact)
        s = KrylovSolve(a; maxiter=10, residual=:fresh)
        x = similar(b)
        solve!(x, s, b)
        @test only(Array(s.converged))
        @test Array(x) ≈ exact rtol=2e-12
        @test only(Array(s.iterations)) == 3
        fill!(b, Vec3d(0))
        solve!(x, s, b; x0=x)
        @test all(iszero, Array(x))
        @test only(Array(s.iterations)) == 0
    end
end

@testset "Matrix-free coefficient updates in a CUDA graph" begin
    a, ref = stencil_problem(CUDA.CuArray, 263, 1f0)
    b = Float32[cos(i*j) for i in 1:263, j in 1:3]
    rhs = CUDA.CuArray(b)
    x = similar(rhs)
    s = KrylovSolve(a; nrhs=3, tol=1f-5, residual=:fresh)
    solve!(x, s, rhs; sync=true)
    exec = CUDA.instantiate(CUDA.capture() do
        solve!(x, s, rhs)
    end)
    for k in 1:3
        a.values .+= 1f0
        a.args[1] .*= 0.5f0
        ref.d .+= 1f0
        ref.dl .*= 0.5f0
        ref.du .*= 0.5f0
        CUDA.launch(exec)
        @test all(Array(s.converged))
        @test Array(x) ≈ ref \ b rtol=2f-5
    end
    @test_throws ArgumentError LinearOperator(size(a), stencil_row, a.values, ref.dl, 1f0)
end
