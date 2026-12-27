@testset "CUDA FSAI updates, rollback and prepared solve" begin
    to = CUDA.CuArray
    a = fsai_test_matrix(to, [3.0 -0.5 0; -0.5 4 0.25; 0 0.25 2.0])
    m = FSAI(a; max_row_size=3, reuse_pattern=true, kap_tolerance=0, factor_dtype=Float32)
    b = to([1.0 0; 0 2; 3 1])
    out, x = similar(b), similar(b)
    solver = KrylovSolve(a; nrhs=2, M=m, tol=1e-8, maxiter=10, residual=:fresh)
    original, other = CUDA.stream(), CUDA.CuStream()
    fsai_update!(m; stream=other)
    fsai_apply!(out, m, b; stream=other, sync=true)
    @test CUDA.stream() == original
    @test Array(a*out) ≈ Array(b) rtol=2e-6
    @test_throws ArgumentError fsai_apply!(out, m, Array(b))

    function refit_and_solve!()
        fsai_update!(m; check=false)
        fsai_apply!(out, m, b)
        solve!(x, solver, b)
    end
    refit_and_solve!()
    exec = CUDA.instantiate(CUDA.capture(refit_and_solve!))
    for k in 1:3
        bsr_scale!(a, 2)
        CUDA.launch(exec)
        @test all(iszero, Array(m.update_status))
        @test all(Array(solver.converged))
        @test Array(a*x) ≈ Array(b) rtol=2e-8
        @test Array(a*out) ≈ Array(b) rtol=2e-6
    end

    # Capture a refit on its own. Invalid numerical data or row offsets
    # must leave both factors intact, even though no host check runs.
    update = CUDA.instantiate(CUDA.capture(() -> fsai_update!(m; check=false)))
    values, offsets = Array(a.values), Array(a.offsets)
    saved, saved_t = Array(m.G.values), Array(m.GT.values)
    fill!(a.values, -1.0)
    CUDA.launch(update)
    @test Array(m.update_status)[2] == 3
    @test Array(m.G.values) == saved && Array(m.GT.values) == saved_t
    copyto!(a.values, values)
    fill!(a.offsets, Int32(-5))
    CUDA.launch(update)
    @test Array(m.update_status)[1] > 0
    @test Array(m.G.values) == saved && Array(m.GT.values) == saved_t
    copyto!(a.offsets, offsets)
    CUDA.launch(update)
    @test all(iszero, Array(m.update_status))
end

@testset "Deferred selection on the first successful CUDA replay" begin
    n = 521
    a = bsr_from_triplets(n, n, [1:n; 2:n; 1:n-1], [1:n; 1:n-1; 2:n],
        CUDA.CuArray([fill(3.0f0, n); fill(-1.0f0, 2n-2)]))
    opts = (; max_row_size=6, max_step_size=3, reuse_pattern=true, kap_tolerance=0)
    ref = FSAI(a; opts...)
    values = copy(a.values)
    fill!(a.values, 0)
    m = FSAI(a; opts..., defer_pattern=true)
    b = CUDA.CuArray(Float32[sin(i*j) for i in 1:n, j in 1:3])
    x = similar(b)
    solver = KrylovSolve(a; nrhs=3, M=m, maxiter=20, tol=1e-5, residual=:fresh)
    function update_and_solve!()
        fsai_update!(m; check=false)
        solve!(x, solver, b)
    end
    update_and_solve!()
    exec = CUDA.instantiate(CUDA.capture(update_and_solve!))
    CUDA.launch(exec)
    @test only(Array(m.pattern_ready)) == 0
    @test Array(m.update_status)[2] == n
    copyto!(a.values, values)
    for k in 1:3
        k == 1 || bsr_scale!(a, 2)
        CUDA.launch(exec)
        @test only(Array(m.pattern_ready)) == 1
        @test all(iszero, Array(m.update_status))
        @test all(Array(solver.converged))
        @test Array(a*x) ≈ Array(b) rtol=2e-5
        fsai_update!(ref)
        for (f, expected) in ((m.G, ref.G), (m.GT, ref.GT))
            @test Array(f.offsets) == Array(expected.offsets)
            @test Array(f.columns)[1:bsr_nnz(f)] == Array(expected.columns)
            @test Array(f.values)[1:bsr_nnz(f)] ≈ Array(expected.values)
        end
    end
end
