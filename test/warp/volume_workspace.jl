function volume_workspace_results(to)
    raw = [
        ((i%5-2)*4096 + ((i÷5)%4)*128 + ((i÷20)%2)*8 + i%3,
         ((i÷40)%2-1)*128 + i%7, ((i÷80)%2-1)*8 + i%5)
        for i in 0:448
    ]
    coordinates = vcat(raw,reverse(raw[1:3:end]))
    points = to(coordinates)
    point_mask = to(Int32[i%4 for i in 0:length(points)-1])
    initial = to([(1,2,3)])
    grid = VolumeWorkspace(initial; max_points=length(points), max_active_voxels=512,
        max_leaf_nodes=192, max_lower_nodes=96, max_upper_nodes=24)
    rebuild!(grid,points; point_mask)
    @assert only(Array(grid.status)) == 0
    xyz = Array(volume_voxels(grid))
    order = sortperm(xyz)
    rebuilt_voxels = reinterpret(Int32, xyz[order])
    rebuilt_leaves = reinterpret(Int32, sort(Array(volume_tiles(grid))))
    labels = zeros(Int32, volume_capacity(grid))
    labels[order] .= 1:length(xyz)
    indexed = volume_field(grid,to(labels))
    rebuilt_slots = batch_volume_lookup!(similar(points,Int32,length(points)), indexed, points)
    info = volume_rebuild_info(grid)
    stats = Int32[values(volume_active_stats(grid))..., info.max_voxel_count,
        info.max_leaf_node_count, info.max_lower_node_count, info.max_upper_node_count]

    origin, voxel_size = Vec3f(1,-2,0.25), Vec3f(0.5,2,0.25)
    offsets = [-8.5,-8.25,-0.5,7.25,7.5,15.5]
    world = to([origin+cw_mul(voxel_size, Vec3f(x,16(i-1)+0.125,0.25)) for (i,x) in enumerate(offsets)])
    tiles = VolumeWorkspace(world; kind=:tiles, origin, voxel_size, max_tiles=8)
    @assert only(Array(tiles.status)) == 0
    rebuilt_tile_nodes = reinterpret(Int32, sort(Array(volume_voxels(tiles))))
    origins = sort(Array(volume_tiles(tiles)))
    rebuilt_tiles = reinterpret(Int32, origins)
    rebuilt_stats = append!(stats, values(volume_active_stats(tiles)))
    addresses = to(origins)
    field = volume_field(tiles; background=2.5f0)
    writes = to(Float32.(0:length(origins)-1))
    batch_volume_store!(field, addresses, writes)
    before = batch_volume_lookup!(similar(writes),field,addresses)
    rebuild!(tiles, world; field)
    after = batch_volume_lookup!(similar(writes),field,addresses)
    rebuilt_payloads = [Array(before); Array(after)]

    small = VolumeWorkspace(initial; max_points=3, max_active_voxels=2,
        max_leaf_nodes=1, max_lower_nodes=1, max_upper_nodes=1)
    rebuilt_flags = Int32[]
    for input in ([(1,2,3),(3,3,3),(4,5,6)], [(0,0,0),(8,0,0)],
        [(0,0,0),(128,0,0)], [(0,0,0),(4096,0,0),(8192,0,0)], [(1,2,3)])
        rebuild!(small,to(input))
        push!(rebuilt_flags, only(Array(small.status)))
    end
    return (; rebuilt_voxels, rebuilt_leaves, rebuilt_slots, rebuilt_tile_nodes, rebuilt_tiles,
        rebuilt_stats, rebuilt_payloads, rebuilt_flags)
end
