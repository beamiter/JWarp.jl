function test_volume_workspace_capture(kind)
    a, b, c, missing = (0,0,0), (8,0,0), (1,8,2), (4096,0,0)
    # Padded input and a partial third sort tile exercise two merge passes
    # and a device prefix carried across more than one workgroup.
    input = vcat([a,b,c,missing],fill(a,517))
    points = CUDA.CuArray(input)
    point_mask = CUDA.ones(Int32,length(points))
    count = CUDA.CuArray(Int32[3])
    limits = kind == :voxels ? (; max_active_voxels=3) : (; max_tiles=3)
    w = VolumeWorkspace(points; kind, count, point_mask, limits...)
    coords = similar(points, NTuple{3,Int32}, volume_capacity(w))
    origins = similar(coords,3)
    bg = CUDA.CuArray(Float32[-1])
    field = volume_field(w; background=bg)
    refresh!() = begin
        rebuild!(w,points; point_mask, count, field)
        volume_voxels!(coords,w)
        volume_tiles!(origins,w)
    end
    refresh!()
    exec = CUDA.instantiate(CUDA.capture(refresh!))
    fill!(field.data, 12f0)
    fill!(bg, 3f0)
    CUDA.launch(exec)
    @test only(Array(w.status)) == 0
    @test Array(coords) == Array(volume_voxels(w))
    @test sort(Array(origins)) == [(0,0,0),(0,8,0),(8,0,0)]
    @test all(==(3),Array(field.data))
    before = Array(coords)
    fill!(field.data, 21f0)
    fill!(count, Int32(4))
    CUDA.launch(exec)
    @test only(Array(w.status)) == 9
    @test Array(coords) == before
    @test all(==(21),Array(field.data))
    fill!(count, Int32(length(points)+1))
    CUDA.launch(exec)
    @test only(Array(w.status)) == VOLUME_REBUILD_INVALID_INPUT
    @test Array(coords) == before

    # Collapse to one occupied tile. Enumeration writes only the active
    # prefix and the later valid build clears the old failure flags.
    fill!(count, Int32(length(points)))
    copyto!(point_mask, Int32[isodd(i) && i != 3 for i in eachindex(input)])
    sentinel = (Int32(-1),Int32(-1),Int32(-1))
    fill!(coords,sentinel)
    fill!(origins,sentinel)
    CUDA.launch(exec)
    @test only(Array(w.status)) == 0
    n = kind == :voxels ? 1 : 512
    @test volume_voxel_count(w) == n
    @test Array(origins) == [a,sentinel,sentinel]
    @test Array(coords)[1:n] == Array(volume_voxels(w))
    @test all(==(sentinel), Array(coords)[n+1:end])
    @test all(==(3),Array(field.data))

    # Capture consecutive rebuild, deterministic overwrite and gather in
    # one graph. Both sites and topology can move between launches.
    sites = CUDA.CuArray([a,a,b,c,missing])
    workspace = VolumeStoreWorkspace(sites)
    x = CUDA.CuArray(Float32[1,2,3,4,5])
    out = similar(x)
    transfer!() = begin
        rebuild!(w,points; point_mask, count, field)
        batch_volume_store!(field,sites,x; workspace)
        batch_volume_lookup!(out,field,sites)
    end
    transfer!()
    transfers = CUDA.instantiate(CUDA.capture(transfer!))
    fill!(bg, -2f0)
    fill!(point_mask, Int32(1))
    fill!(count, Int32(3))
    CUDA.launch(transfers)
    @test Array(out) == Float32[2,2,3,4,-2]
    copyto!(points, vcat([b,missing,missing],input[4:end]))
    copyto!(sites, [c,b,missing,b,a])
    CUDA.launch(transfers)
    @test Array(out) == Float32[-2,4,3,4,-2]
    stream = CUDA.CuStream()
    rebuild!(w,points; count=0, stream)
    @test volume_active_stats(w; stream).voxel_count == 0
    @test_throws ArgumentError rebuild!(w,input)
    @test_throws ArgumentError rebuild!(w,points; count=Int32[1])
    @test_throws ArgumentError rebuild!(w,points; point_mask=ones(Int32,length(points)))
end

@testset "CUDA rebuildable sparse volumes" begin
    test_volume_workspace_capture(:voxels)
    test_volume_workspace_capture(:tiles)
end
