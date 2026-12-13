@testset "CUDA stream scopes and tape replay" begin
    original, s = CUDA.stream(), CUDA.CuStream()
    t = Tape()
    x, y, loss = record!(t; stream=s) do
        @test CUDA.stream() == s
        src = CUDA.CuArray(Float32[1, 2, 3, 4])
        prefix, result = similar(src), similar(src, 1)
        array_scan!(prefix, src)
        array_inner!(result, prefix, prefix)
        (src, prefix, result)
    end
    @test CUDA.stream() == original
    backward!(t, loss; stream=s)
    direction = jvp(t, loss, x => 1; stream=s, sync=true)
    @test CUDA.stream() == original
    @test Array(y) == [1, 3, 6, 10]
    @test only(Array(loss)) == 146
    @test only(Array(direction)) == 130
    @test Array(gradient(t, x)) == [40, 38, 32, 20]
    zero_grad!(t; stream=s, sync=true)
    @test CUDA.stream() == original
    @test iszero(Array(gradient(t, x)))
    @test_throws ErrorException record!(() -> error("abort"), t; stream=s)
    @test_throws DimensionMismatch backward!(t, loss; stream=s, seed=x)
    @test CUDA.stream() == original
end

@testset "Launch, validate and capture on a non-default stream" begin
    original, s = CUDA.stream(), CUDA.CuStream(; flags=CUDA.STREAM_NON_BLOCKING)
    x, v, a, r, d, normals = CUDA.stream!(s) do
        p = CUDA.fill(Vec3f(0), 513)
        (p, copy(p), CUDA.fill(Vec3f(1, 0, 0), length(p)), CUDA.ones(Float32, length(p)),
            CUDA.zeros(Float32, length(p)), copy(p))
    end
    function advance_and_query!()
        integrate_particles!(x, v, a, 1; stream=s)
        batch_sphere_contacts!(d, normals, x, r, a, r; stream=s)
    end
    advance_and_query!()
    @test CUDA.stream() == original
    @test_throws ArgumentError integrate_particles!(x, v, v, 1; stream=s)
    @test CUDA.stream() == original
    # Newer CUDA.jl versions use a dedicated capture stream by default.
    # Select s explicitly there. Older versions capture on the current stream.
    graph = if hasmethod(CUDA.capture, Tuple{typeof(advance_and_query!)}, (:stream,))
        CUDA.capture(advance_and_query!; stream=s)
    else
        CUDA.stream!(s) do
            CUDA.capture(advance_and_query!)
        end
    end
    exec = CUDA.instantiate(graph)
    CUDA.launch(exec, s)
    CUDA.launch(exec, s)
    CUDA.synchronize(s)
    @test CUDA.stream() == original
    @test all(==(Vec3f(6, 0, 0)), Array(x))
    @test all(==(3), Array(d))
    @test all(==(Vec3f(-1, 0, 0)), Array(normals))
end
