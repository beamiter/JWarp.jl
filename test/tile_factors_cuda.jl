@testset "CUDA graph replay with changing tile pivots" begin
    a = CUDA.CuArray(Float32[4 1 0; 1 3 0; 0 0 2])
    rhs = CUDA.CuArray(Float32[1 0; 2 1; 0 -1])
    ld, p, info = tile_ldlt(a)
    x = similar(rhs)
    function factor_and_solve!()
        tile_ldlt!(ld, p, info, a)
        tile_ldlt_solve!(x, ld, p, rhs)
    end
    factor_and_solve!()
    @test Array(a)*Array(x) ≈ Array(rhs)
    exec = CUDA.instantiate(CUDA.capture(factor_and_solve!))

    copyto!(a, Float32[0 0 3; 0 2 1; 3 1 0])
    CUDA.launch(exec)
    @test Array(p) == [-3, -3, 3]
    @test only(Array(info)) == 0
    @test Array(a)*Array(x) ≈ Array(rhs)
    fill!(a, 0)
    CUDA.launch(exec)
    @test only(Array(info)) == 1
    @test all(isnan, Array(x))

    original, s = CUDA.stream(), CUDA.CuStream()
    copyto!(a, Float32[3 0 0; 1 2 0; 0 1 1])
    tile_lu!(ld, p, info, a; stream=s)
    tile_lu_solve!(x, ld, p, rhs; stream=s, sync=true)
    @test CUDA.stream() == original
    @test Array(a)*Array(x) ≈ Array(rhs)
    @test_throws ArgumentError tile_lu!(ld, Array(p), info, a)
    @test_throws ArgumentError tile_lu_solve!(x, ld, p, Array(rhs))
end

@testset "CUDA graph replay of a shifted Cholesky solve" begin
    # Cross the warp boundary and fail the final pivot on a later replay.
    n = 33
    matrix = Float32[2*(i==j) + mod(i+j, 3)/256 for i in 1:n, j in 1:n]
    a = CUDA.CuArray(matrix)
    shifts = CUDA.CuArray(fill(0.25f0, n))
    rhs = CUDA.CuArray(Float32[mod(i, 7)-3 for i in 1:n])
    factor, x = similar(a), similar(rhs)
    info = similar(rhs, Int32, 1)
    function shift_and_solve!()
        tile_diag_add!(factor, a, shifts)
        tile_cholesky!(factor; fill_mode=:upper, info)
        tile_cholesky_solve!(x, factor, rhs; fill_mode=:upper)
    end
    shift_and_solve!()
    graph = CUDA.instantiate(CUDA.capture(shift_and_solve!))
    for d in (0.5f0, -4.0f0, 1.0f0)
        delta = fill(0.25f0, n)
        delta[n] = d
        copyto!(shifts, delta)
        CUDA.launch(graph)
        if d < 0
            @test only(Array(info)) == n
            @test all(isnan, Array(x))
        else
            @test only(Array(info)) == 0
            result = Array(x)
            @test matrix*result + delta.*result ≈ Array(rhs)
        end
    end
end
