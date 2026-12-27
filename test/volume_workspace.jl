import Random

@kernel function _test_volume_slots!(slots, counts, w, field, coords)
    i = @index(Global, Linear)
    @inbounds begin
        x, y, z = coords[i]
        slots[i] = (volume_lookup_index(w,x,y,z), volume_lookup_index(field,x,y,z))
        if i == 1
            counts[1] = volume_voxel_count(w)
            counts[2] = volume_voxel_count(field)
            counts[3] = volume_tile_count(w)
            counts[4] = volume_tile_count(field)
            counts[5] = volume_capacity(w)
            counts[6] = volume_capacity(field)
        end
    end
end

_test_volume_blocks(coords, k) = sort!(unique([fld.(Int.(p), k) .* k for p in coords]))
function _test_volume_stats(coords)
    return (; voxel_count=length(coords), leaf_node_count=length(_test_volume_blocks(coords, 8)),
        lower_node_count=length(_test_volume_blocks(coords, 128)),
        upper_node_count=length(_test_volume_blocks(coords, 4096)))
end

function test_volume_records(to)
    rng = Random.Xoshiro(200)
    scattered = [(rand(rng,-9000:9000),rand(rng,-260:260),rand(rng,-8:8)) for _ in 1:1600]
    # Exercise all 96 coordinate bits. Repeated and masked inputs span
    # multiple workgroups and an incomplete final merge.
    hi, lo = Int(typemax(Int32)), Int(typemin(Int32))
    extreme = [(hi,lo,hi), (lo,lo,hi), (hi-1,lo+1,0), (lo,0,0)]
    points = vcat(scattered, reverse(scattered), [(0,0,0)], extreme)
    mask = Int32[i%5 for i in eachindex(points)]
    mask[end-3:end] .= 1
    coords = to(points)
    w = VolumeWorkspace(coords; point_mask=to(mask), max_points=4099)
    active = sort!(unique(points[mask .!= 0]))
    stats = _test_volume_stats(active)
    @test only(Array(w.status)) == VOLUME_REBUILD_SUCCESS
    @test Array(w.required) == collect(values(stats))
    @test volume_active_stats(w) == stats
    @test volume_rebuild_info(w) == (; kind=:voxels, max_voxel_count=4099,
        max_leaf_node_count=4099, max_lower_node_count=4099, max_upper_node_count=4099)
    @test volume_capacity(w) == 4099
    @test volume_voxel_count(w) == length(active)
    voxels = volume_voxels(w)
    tiles = volume_tiles(w)
    @test sort(Array(voxels)) == active
    @test sort(Array(tiles)) == _test_volume_blocks(active,8)
    @test volume_tile_count(w) == length(tiles)
    sentinel = (Int32(1),Int32(-1),Int32(1))
    output = to(fill(sentinel, volume_capacity(w)))
    @test volume_voxels!(output,w) === output
    @test Array(output) == [Array(voxels); fill(sentinel,length(output)-length(voxels))]
    fill!(output, sentinel)
    @test volume_tiles!(output,w) === output
    @test Array(output) == [Array(tiles); fill(sentinel,length(output)-length(tiles))]
    data = to(Float32.(1:volume_capacity(w)))
    field = volume_field(w, data; background=to(Float32[-3]))
    slots = similar(data, NTuple{2,Int}, length(active))
    counts = similar(data, Int, 6)
    launch!(_test_volume_slots!, slots, counts, w, field, voxels)
    @test Array(slots) == [(i,i) for i in eachindex(active)]
    @test Array(counts) == [length(voxels),length(voxels),length(tiles),length(tiles),4099,4099]
    out = similar(data, length(active))
    batch_volume_lookup!(out,field,voxels)
    @test Array(out) == Float32.(1:length(active))
    snapshot = volume_snapshot(field)
    topology = volume_snapshot(w)
    @test Array(volume_voxels(topology)) == Array(volume_voxels(snapshot)) == active
    @test volume_active_stats(snapshot) == stats
    @test volume_tile_count(topology) == stats.leaf_node_count
    @test Set(Array(volume_tiles(topology))) == Set(Array(tiles))
    @test Array(batch_volume_lookup!(out,snapshot,voxels)) == Float32.(1:length(active))
    @test_throws ArgumentError VolumeLookupPlan(field, voxels)
    @test_throws DimensionMismatch volume_field(w, out)
    @test_throws DimensionMismatch volume_voxels!(similar(output,2), w)
    @test_throws ArgumentError rebuild!(w, coords; count=length(coords)+1)
    @test_throws ArgumentError rebuild!(w, coords; count=true)
    @test_throws ArgumentError rebuild!(w, coords; count=to(Bool[true]))
    @test_throws DimensionMismatch rebuild!(w, coords; point_mask=similar(coords, Int32, 1))
    @test_throws DimensionMismatch rebuild!(w, similar(coords,4100))
    @test_throws ArgumentError rebuild!(w, coords; field=snapshot)
    rebuild!(w, coords; count=1, field)
    @test Array(volume_voxels(w)) == [points[1]]
    @test all(==(-3), Array(field.data))
    fill!(field.background, 4.0f0)
    @test Array(snapshot.background) == [-3]
    @test Array(batch_volume_lookup!(out,snapshot,voxels)) == Float32.(1:length(active))
end

function test_volume_overflow(to)
    points = to([(1,2,3),(4,5,6),(8,9,10),(130,125,1),(4096,0,0)])
    count = to(Int32[1])
    for kind in (:voxels,:tiles)
        limits = kind == :voxels ? (; max_active_voxels=2,max_leaf_nodes=1) : (; max_tiles=1)
        w = VolumeWorkspace(points; kind, count, limits...)
        field = volume_field(w; background=2f0)
        fill!(field.data, 42f0)
        old = Array(volume_voxels(w))
        oldstats = volume_active_stats(w)
        @test only(Array(w.status)) == 0
        fill!(count, Int32(5))
        @test rebuild!(w, points; count, field) === w
        @test only(Array(w.status)) == 0x0f
        @test Array(w.required) == [kind == :voxels ? 5 : 2048,4,3,2]
        @test volume_active_stats(w) == oldstats
        @test Array(volume_voxels(w)) == old
        @test all(==(42),Array(field.data))
        for bad in (-1, 6)
            fill!(count, Int32(bad))
            rebuild!(w, points; count)
            @test only(Array(w.status)) == VOLUME_REBUILD_INVALID_INPUT
            @test Array(volume_voxels(w)) == old
        end
        badpoints = to([(2^32,0,0)])
        rebuild!(w, badpoints)
        @test only(Array(w.status)) == VOLUME_REBUILD_INVALID_INPUT
        rebuild!(w, badpoints; point_mask=to(Int32[0]), field)
        @test only(Array(w.status)) == 0
        @test isempty(volume_voxels(w)) && isempty(volume_tiles(w))
        @test all(==(2),Array(field.data))
        fill!(count, Int32(1))
        rebuild!(w, points; count)
        @test Array(volume_voxels(w)) == old
        @test_throws ArgumentError rebuild!(w, badpoints; point_mask=w.status)
    end
    failed = VolumeWorkspace(points; max_active_voxels=0)
    @test only(Array(failed.status)) == 0x0f
    @test volume_voxel_count(failed) == 0
    @test isempty(volume_voxels(failed))
    empty = VolumeWorkspace(to(NTuple{3,Int}[]))
    @test only(Array(empty.status)) == 0
    @test volume_active_stats(empty) == _test_volume_stats(NTuple{3,Int}[])
    @test isempty(volume_snapshot(empty).indices)
    @test_throws ArgumentError VolumeWorkspace(points; kind=:cells)
    @test_throws ArgumentError VolumeWorkspace(points; kind=:tiles, max_active_voxels=1)
    @test_throws ArgumentError VolumeWorkspace(points; max_tiles=1)
    @test_throws ArgumentError VolumeWorkspace(points; max_points=-1)
    @test_throws ArgumentError VolumeWorkspace(points; kind=:tiles,max_tiles=typemax(Int32))
    @test_throws DimensionMismatch VolumeWorkspace(to(zeros(Int32,4,2)))
end

function test_volume_tile_builds(to)
    V = Vec3d
    origin = V(-0.5, 1, 0)
    basis = matrix_from_cols(V(-1,0,0), V(0.5,2,0), V(0,0.5,4))
    offsets = [-16.5, -8.75, -8.5, -7.5, -0.5, -0.25, 0.5, 7.25, 7.5, 15.5]
    world = [origin + basis*V(x,16i,0) for (i,x) in enumerate(offsets)]
    active = [(floor(Int,x+0.5),16i,0) for (i,x) in enumerate(offsets)]
    sites = to(vcat(world, [V(NaN)]))
    point_mask = to([ones(Int32,length(world)); Int32(0)])
    voxels = VolumeWorkspace(sites; origin, basis, point_mask)
    @test sort(Array(volume_voxels(voxels))) == active
    matrix = to(permutedims(reduce(hcat,collect.(world))))
    rebuild!(voxels, matrix)
    @test sort(Array(volume_voxels(voxels))) == active
    @test Array(volume_voxels(IndexVolume(matrix; origin,basis))) == active
    tiles = VolumeWorkspace(matrix; kind=:tiles, origin,basis)
    expected_tiles = _test_volume_blocks(active,8)
    @test sort(Array(volume_tiles(tiles))) == expected_tiles
    activated = sort!([p .+ (x,y,z) for p in expected_tiles for x in 0:7 for y in 0:7 for z in 0:7])
    @test volume_active_stats(tiles) == _test_volume_stats(activated)
    @test sort(Array(volume_voxels(tiles))) == activated
    @test volume_capacity(tiles) == 512length(expected_tiles)
    @test volume_rebuild_info(tiles).max_leaf_node_count == length(world)
    bg = to([V(1,2,3)])
    field = volume_field(tiles; background=bg)
    @test all(==(V(1,2,3)), Array(field.data))
    first = to(active)
    values = to([V(i,0,1) for i in eachindex(active)])
    batch_volume_store!(field, first, values)
    @test Array(batch_volume_lookup!(similar(values),field,first)) == Array(values)
    fill!(bg,V(4,5,6))
    rebuild!(tiles, matrix; field)
    @test all(==(V(4,5,6)), Array(field.data))

    integer = to(Int32[0 0 0; -1 0 0; 7 0 7; 8 1 1])
    static = volume_by_tiles(integer; background=Int32(-1))
    @test volume_tile_count(static) == 3
    @test volume_voxel_count(static) == 3*512
    @test all(==(-1),Array(static.data))
    coords = Array(volume_voxels(static))
    @test issorted(coords)
    @test firstindex(coords) == 1 && coords[1] == (-8,0,0) && coords[end] == (15,7,7)
    index = volume_by_tiles(integer; background=nothing)
    @test Array(volume_voxels(index)) == coords
    matvolume = Volume(integer,to(Float32[10,20,30,40]))
    @test Array(matvolume.data) == Float32[20,10,30,40]
    @test_throws ArgumentError volume_by_tiles(sites; origin,basis,background=nothing)
    @test_throws DimensionMismatch IndexVolume(to(zeros(Int32, 3, 2)))

    dense = Volume(to(zeros(Float32,3,7,4)); index_origin=(-1,127,4094))
    nodes = Array(volume_voxels(dense))
    @test volume_active_stats(dense) == _test_volume_stats(nodes)
    @test sort(Array(volume_tiles(dense))) == _test_volume_blocks(nodes,8)
    out = similar(dense.data, NTuple{3,Int32}, length(nodes))
    @test Array(volume_voxels!(out, dense)) == nodes
    empty = Volume(to(zeros(Float32,3,0,4)); index_origin=(-1,127,4094))
    @test isempty(volume_tiles(empty))
    @test volume_tile_count(empty) == 0
end

function test_volume_rebuild_derivatives(to)
    w = VolumeWorkspace(to([(0,0,0)]); max_points=5, max_active_voxels=2)
    data, bg = to(Float32[-1,13]), to(Float32[1])
    field = volume_field(w, data; background=bg)
    p = to([Vec3f(0.5)])
    y, out = similar(data, 1), similar(data, 1)
    tape = Tape()
    batch_volume_sample!(y, field, p; tape)
    @test Array(y) == [0.75f0]
    batch_volume_lookup!(out, field, to([(0,0,0)]); tape)
    @test Array(out) == [-1f0]
    @test length(SparseCellGrid(w)) == 8
    surfacetape = Tape()
    verts, ids = sparse_marching_cubes(field; tape=surfacetape)
    @test length(verts) == 6 && length(ids) == 24

    # Replacing both records and values must preserve the discrete stencil
    # and samples of each previously recorded operation.
    rebuild!(w, to([(5,4,3), (0,0,2)]); field)
    fill!(bg, 8f0)
    backward!(tape, y=>1f0, out=>2f0)
    @test Array(gradient(tape, data)) == [2.125f0,0f0]
    @test Array(gradient(tape, bg)) == [0.875f0]
    @test Array(gradient(tape, p)) == [Vec3f(0.5)]
    @test Array(jvp(tape, y, data=>2f0, bg=>4f0)) == [3.75f0]
    backward!(surfacetape, verts; seed=verts)
    @test Array(gradient(surfacetape, data)) == [-0.75f0,0f0]
    @test Array(gradient(surfacetape, bg)) == [-0.75f0]

    reset!(tape)
    rebuild!(w, to([(1,2,3)]); field, tape)
    @test tape_bytes(tape) == sizeof(UInt32)
    rebuild!(w, to([(1,2,3), (2,3,4), (3,4,5)]); field)
    @test !iszero(only(Array(w.status)))
    backward!(tape, data; seed=2f0)
    @test Array(gradient(tape, data)) == [0f0,0f0]
    @test Array(gradient(tape, bg)) == [4f0]
    @test Array(jvp(tape, data, data=>1f0, bg=>3f0)) == [3f0,3f0]

    reset!(tape)
    rebuild!(w, to([(1,2,3), (2,3,4), (3,4,5)]); field, tape)
    rebuild!(w, to([(1,2,3)]); field)
    backward!(tape, data; seed=2f0)
    @test Array(gradient(tape, data)) == [2f0,2f0]
    @test Array(gradient(tape, bg)) == [0f0]
    @test Array(jvp(tape, data, data=>1f0, bg=>3f0)) == [1f0,1f0]

    reset!(tape)
    init = to([Vec3f(1,2,3)])
    vector_field = volume_field(w; background=init, tape)
    backward!(tape, vector_field.data; seed=Vec3f(1,2,3))
    @test Array(gradient(tape, init)) == [Vec3f(2,4,6)]
    @test Array(jvp(tape, vector_field.data, init=>Vec3f(1))) == fill(Vec3f(1),2)
end

function test_volume_workspace(to)
    @testset "Rebuildable volume" begin
        test_volume_records(to)
        test_volume_overflow(to)
        test_volume_tile_builds(to)
        test_volume_rebuild_derivatives(to)
    end
end
