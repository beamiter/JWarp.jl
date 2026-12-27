@testset "CUDA integer voxel transfers" begin
    a, b, c, missing = (0,0,0), (1,0,0), (2,0,0), (0,-1,0)
    volume = Volume([a,b,c], CUDA.zeros(Float32, 3); background=CUDA.zeros(Float32, 1))
    fixed = CUDA.CuArray([a,b,a,c])
    moving = CUDA.CuArray([b,b,c,missing])
    stream = CUDA.CuStream()
    plan = VolumeLookupPlan(volume, fixed; stream, sync=true)
    x = CUDA.CuArray(Float32[1,2,3,4])
    y = CUDA.CuArray(Float32[5,7,11,13])
    out = similar(x)
    refresh!() = begin
        batch_volume_store!(volume, plan, x)
        batch_volume_add!(volume, moving, y; accumulate_background=true)
        batch_volume_lookup!(out, volume, moving)
    end
    refresh!()
    exec = CUDA.instantiate(CUDA.capture(refresh!))
    fill!(volume.background, -2.0f0)
    fill!(fixed, missing)
    CUDA.launch(exec)
    @test Array(volume.data) == Float32[3,14,15]
    @test Array(out) == Float32[14,14,15,11]
    copyto!(x, Float32[3,-1,2,0])
    copyto!(moving, [a,missing,missing,b])
    fill!(volume.background, 1.0f0)
    CUDA.launch(exec)
    @test Array(volume.data) == Float32[7,12,0]
    @test Array(out) == Float32[7,19,19,12]
    batch_volume_store!(volume, moving, y; stream)
    batch_volume_lookup!(out, volume, plan; stream, sync=true)
    @test Array(out) == Float32[5,13,5,0]
    @test_throws ArgumentError VolumeLookupPlan(volume, [a,b])
    @test_throws ArgumentError batch_volume_add!(volume, moving, Array(y))
    @test_throws ArgumentError batch_volume_lookup!(out, volume, Array(moving))

    workspace = VolumeStoreWorkspace(moving)
    write_moving!() = batch_volume_store!(volume, moving, y; workspace)
    write_moving!()
    exec = CUDA.instantiate(CUDA.capture(write_moving!))
    copyto!(moving, [a,b,a,c])
    CUDA.launch(exec)
    @test Array(volume.data) == Float32[11,7,13]
    copyto!(moving, [missing,b,c,c])
    CUDA.launch(exec)
    @test Array(volume.data) == Float32[11,7,13]
    copyto!(moving, [missing,c,c,b])
    CUDA.launch(exec)
    @test Array(volume.data) == Float32[11,13,11]
end
