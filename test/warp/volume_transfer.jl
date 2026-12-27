function volume_transfer_results(to)
    axis = 0:7
    block = [(x,y,z) for x in axis for y in axis for z in axis]
    initial = Float32[(3x+5y-7z)/32 for x in axis, y in axis, z in axis]
    payload = Volume(to(initial); background=-1.25)
    writes = [(x,y,z) for (x,y,z) in block if mod(x+2y-3z,5) == 0]
    values = to(Float32[(i%13-6)/8 for i in 0:length(writes)-1])
    batch_volume_store!(payload, to(writes), values)
    probes = to(vcat(block, [(-1,0,0), (0,8,7), (123,-1,0)]))
    payload_transfer = batch_volume_lookup!(similar(values, length(probes)), payload, probes)

    axis = -2:2
    box = [(x,y,z) for x in axis for y in axis for z in axis]
    active = [(x,y,z) for (x,y,z) in box if mod(x-y+z,4) != 0]
    topology = IndexVolume(to(active))
    data = to(Float32[(x*y-z)/8 for (x,y,z) in active])
    background = to(Float32[-0.75])
    volume = volume_field(topology, data; background)
    queries = to(vcat(box, box[end:-3:1], [(0,0,0), (4097,-4,17)]))
    plan = VolumeLookupPlan(topology, queries)
    n = length(queries)
    increments = to(Float32[(i%11-5)/8 for i in 0:n-1])
    voxel_transfer = similar(increments)
    tape = Tape()
    batch_volume_add!(volume, plan, increments; accumulate_background=true, tape)
    batch_volume_lookup!(voxel_transfer, volume, plan; tape)
    backward!(tape, voxel_transfer; seed=to(Float32[(i%17-8)/4 for i in 0:n-1]))
    return (; payload_transfer, voxel_transfer, dvoxel_increments=gradient(tape, increments),
        dvoxel_payload=gradient(tape, data), dvoxel_background=gradient(tape, background))
end
