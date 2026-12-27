# Optional suite. Run in an environment containing JWarp and CUDA.
using Test, JWarp
import CUDA

CUDA.functional() || error("CUDA parity tests require a functional GPU")
CUDA.allowscalar(false)
include("portable.jl")
include("streams.jl")
include("sort_workspace_cuda.jl")
include("mesh_winding_cuda.jl")
include("spatial_workspace_cuda.jl")
include("prepared_solve_cuda.jl")
include("fsai_cuda.jl")
include("sparse_buffer_cuda.jl")
include("sparse_pattern_cuda.jl")
include("isosurface_cuda.jl")
include("volume_transfer_cuda.jl")
include("volume_workspace_cuda.jl")
include("tile_factors_cuda.jl")
@testset "CUDA runtime" begin
    x = CUDA.CuArray(fill(zero(Vec3f), 1025))
    v, a = copy(x), CUDA.CuArray(fill(Vec3f(1, 0, 0), length(x)))
    @test_throws ArgumentError integrate_particles!(x, v, Array(a), 1)
    @test_throws ArgumentError integrate_particles!(view(x, 1:1024), view(x, 2:1025), view(v, 1:1024), 1)
    @test_throws ArgumentError integrate_particles!(view(x, 1:2:1023), view(x, 3:514), view(v, 1:512), 1)
    original, s = CUDA.stream(), CUDA.CuStream()
    integrate_particles!(x, v, a, 1; stream=s, sync=true)
    @test CUDA.stream() == original
    @test all(==(Vec3f(1, 0, 0)), Array(x))
    # Warm up on the capture stream before recording. Graph capture must
    # neither advance the particles during recording nor synchronize the host.
    integrate_particles!(x, v, a, 0; sync=true)
    graph = CUDA.capture() do
        integrate_particles!(x, v, a, 1)
    end
    exec = CUDA.instantiate(graph)
    CUDA.launch(exec)
    CUDA.launch(exec)
    CUDA.synchronize()
    @test all(==(Vec3f(6, 0, 0)), Array(x))
    if length(CUDA.devices()) > 1
        other = first(d for d in CUDA.devices() if d != CUDA.device())
        CUDA.device!(other) do
            @test_throws ArgumentError integrate_particles!(x, v, a, 1)
        end
    end
end

@testset "Graph replay with changing triplet values" begin
    plan = BSRAssemblyPlan(2, 3, CUDA.CuArray(Int32[2, 1, 2, 1]), CUDA.CuArray(Int32[3, 1, 3, 2]))
    values = CUDA.CuArray(Float32[1, 2, 3, 4])
    a = bsr_from_triplets(plan, values)
    x = CUDA.CuArray(Float32[1, 5, -2])
    y = similar(x, 2)
    function assemble_and_multiply!()
        bsr_assemble!(a, plan, values)
        bsr_mv!(y, a, x)
    end
    assemble_and_multiply!()
    @test Array(y) == Float32[22, -8]
    graph = CUDA.capture(assemble_and_multiply!)
    exec = CUDA.instantiate(graph)
    copyto!(values, Float32[2, 7, 5, -3])
    CUDA.launch(exec)
    @test Array(y) == Float32[-8, -14]
    fill!(values, 1.0f0)
    fill!(x, 3.0f0)
    CUDA.launch(exec)
    @test Array(y) == Float32[6, 6]
end

@testset "Graph replay with a fixed index plan" begin
    plan = IndexPlan(4, CUDA.CuArray(Int32[2, 2, 4, 1, 1, 2]))
    x = CUDA.CuArray(Float32[2, 4, 6, 8])
    tmp = similar(x, 6)
    y = similar(x)
    function accumulate!()
        array_gather!(tmp, x, plan)
        array_scatter_add!(y, tmp, plan; clear=true)
    end
    accumulate!()
    @test Array(y) == [4, 12, 0, 8]
    @test_throws ArgumentError IndexedArray(x, IndexPlan(4, Int32[1, 2]))
    exec = CUDA.instantiate(CUDA.capture(accumulate!))
    for k in (3, 5)
        fill!(x, Float32(k))
        CUDA.launch(exec)
        @test Array(y) == [2k, 3k, 0, k]
    end
end

@testset "A captured command keeps its launch arguments" begin
    x, y = CUDA.CuArray(Float32[1, 2]), CUDA.zeros(Float32, 2)
    cmd = Launch(prepared_affine!; dim=2, inputs=(x, 2.0f0, 1.0f0), outputs=(y,))
    launch!(cmd; stream=CUDA.CuStream(), sync=true)
    @test Array(y) == [3, 5]
    # Move both input and output storage back to the capture stream first.
    # CUDA.jl can synchronize when an allocation changes streams.
    launch!(cmd; sync=true)
    graph = CUDA.capture() do
        launch!(cmd)
    end
    exec = CUDA.instantiate(graph)
    set_param!(cmd, 2, 4.0f0)
    fill!(x, 3.0f0)
    CUDA.launch(exec)
    @test Array(y) == [7, 7]
    launch!(cmd)
    @test Array(y) == [13, 13]
    if length(CUDA.devices()) > 1
        other = first(d for d in CUDA.devices() if d != CUDA.device())
        CUDA.device!(other) do
            @test_throws ArgumentError launch!(cmd)
        end
    end
end

"--extras-only" in ARGS || test_backend(x -> CUDA.CuArray(x))
