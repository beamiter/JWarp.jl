_voxel_test_value(::Type{T}, x) where {T<:Real} = T(x)
_voxel_test_value(::Type{T}, x) where {T<:Vec3} = T(x, 2x, -x)

function test_volume_transfer_rules(to, E, dense)
    values(xs...) = [_voxel_test_value(E, x) for x in xs]
    # Adjacent integer coordinates cannot all be represented by Float32.
    start = 2^24
    active = [(start+i, -2, 1) for i in 0:2]
    queries = [active[2], (start-1,-2,1), active[1], active[2], (0,0,0)]
    coords = dense ? to(queries) : to(permutedims(reduce(hcat, collect.(queries))))
    background = to(values(-2))
    data = to(values(3,-4,8))
    if dense
        volume = Volume(reshape(data, 3, 1, 1); index_origin=first(active), background)
        # Another payload, with the same index layout but a different world frame.
        layout = Volume(similar(volume.data); index_origin=first(active), origin=(1,2,3))
    else
        layout = IndexVolume(to(reverse(active)); precision=E <: Vec3 ? eltype(E) : E)
        volume = volume_field(layout, data; background)
    end
    plan = VolumeLookupPlan(layout, coords)
    @test length(plan) == length(queries)
    @test Array(plan.indices) == [2,0,1,2,0]
    @test Array(plan.last) == [false,false,true,true,false]
    out = similar(data, length(queries))
    @test batch_volume_lookup!(out, volume, plan) === out
    @test Array(out) == values(-4,-2,3,-4,-2)

    x, y = to(values(5,6,7,8,9)), to(values(-2,1,5,4,8))
    for sites in (coords, plan)
        copyto!(vec(volume.data), values(3,-4,8))
        copyto!(background, values(-2))
        tape = Tape(checkpoint_interval=5)
        record!(tape) do
            @test batch_volume_store!(volume, sites, x) === volume
            @test vec(Array(volume.data)) == values(7,8,8)
            @test Array(background) == values(-2)
            @test batch_volume_add!(volume, sites, y; accumulate_background=true) === volume
            batch_volume_lookup!(out, volume, sites)
        end
        @test length(tape) == 3
        @test tape_bytes(tape) == (sites === plan ? 0 : length(queries)*(3sizeof(Int)+sizeof(Bool)))
        @test vec(Array(volume.data)) == values(12,10,8)
        @test Array(background) == values(7)
        @test Array(out) == values(10,7,12,10,7)

        # Raw mapping snapshots and the prepared plan must both be independent
        # of later query edits. Linear replay also needs no old payload values.
        fill!(coords, dense ? (0,0,0) : 0)
        fill!(volume.data, zero(E))
        fill!(background, zero(E))
        fill!(x, zero(E))
        fill!(y, zero(E))
        out_seed = to(values(2,-1,3,-4,6))
        data_seed = reshape(to(values(0,0,7)), size(volume.data))
        backward!(tape, out => out_seed, volume.data => data_seed)
        @test Array(gradient(tape, x)) == values(0,0,3,-2,0)
        @test Array(gradient(tape, y)) == values(-2,5,3,-2,5)
        @test Array(gradient(tape, background)) == values(5)
        @test vec(Array(gradient(tape, volume.data))) == values(0,0,7)
        seeds = (x => out_seed, y => to(values(5,1,2,3,-1)),
            volume.data => reshape(to(values(4,5,6)), size(volume.data)),
            background => only(values(-1)))
        @test Array(jvp(tape, out, seeds...)) == values(4,-1,5,4,-1)
        @test vec(Array(jvp(tape, volume.data, seeds...))) == values(5,4,6)
        backward!(tape, out; seed=out_seed)
        @test all(iszero, Array(gradient(tape, volume.data)))
        copyto!(x, values(5,6,7,8,9))
        copyto!(y, values(-2,1,5,4,8))
    end
    tape = Tape()
    batch_volume_add!(volume, plan, x; tape)
    @test vec(Array(volume.data)) == values(7,13,0)
    @test Array(background) == values(0)
    backward!(tape, volume.data; seed=only(values(1)))
    @test Array(gradient(tape, x)) == values(1,0,1,1,0)
    @test vec(Array(gradient(tape, volume.data))) == values(1,1,1)
    @test vec(Array(jvp(tape, volume.data, x => y))) == values(5,2,0)
end

function test_volume_transfer(to)
    @testset "Integer voxel transfers" begin
        test_volume_transfer_rules(to, Float32, true)
        test_volume_transfer_rules(to, Vec3d, false)
        coords = to([(0,0,0), (1,0,0), (0,0,0)])
        field = Volume(to(reshape(Int32[1,2,3], 3, 1, 1)); background=Int32(-1))
        plan = VolumeLookupPlan(field, coords)
        x = to(Int32[5,6,7])
        batch_volume_store!(field, plan, x)
        @test vec(Array(field.data)) == Int32[7,6,3]
        batch_volume_add!(field, coords, x)
        @test vec(Array(field.data)) == Int32[19,12,3]
        @test Array(batch_volume_lookup!(similar(x), field, coords)) == Int32[19,12,19]
        outside = to([(Int(typemin(Int32))-1,0,0), (2^32,0,0)])
        @test Array(batch_volume_lookup!(similar(x, 2), field, outside)) == Int32[-1,-1]
        unsigned = to([(typemax(UInt), UInt(0), UInt(0))])
        @test Array(VolumeLookupPlan(field, unsigned).indices) == [0]
        @test_throws ArgumentError batch_volume_store!(field, coords, x; tape=Tape())
        @test_throws ArgumentError batch_volume_add!(field, coords, x; accumulate_background=true)
        @test_throws ArgumentError batch_volume_lookup!(to(zeros(Float32,3)), field, coords)
        @test_throws DimensionMismatch batch_volume_store!(field, coords, similar(x,2))
        @test_throws DimensionMismatch VolumeLookupPlan(field, to(ones(Int, 2, 2)))
        @test_throws ArgumentError batch_volume_lookup!(vec(field.data), field, plan)
        @test_throws ArgumentError batch_volume_add!(field, coords, vec(field.data))
        @test_throws ArgumentError batch_volume_store!(field, plan, vec(field.data))
        workspace = VolumeStoreWorkspace(coords)
        @test length(workspace) == length(coords)
        @test_throws ArgumentError batch_volume_store!(field, plan, x; workspace)
        @test_throws DimensionMismatch batch_volume_store!(field, unsigned, similar(x, 1); workspace)
        @test_throws ArgumentError batch_volume_add!(field, coords, x; workspace)
        shifted = Volume(similar(field.data); index_origin=(1,0,0))
        @test_throws ArgumentError batch_volume_lookup!(x, shifted, plan)
        a = IndexVolume(coords)
        b = IndexVolume(copy(coords))
        @test_throws ArgumentError batch_volume_lookup!(x,
            volume_field(b, similar(x,2)), VolumeLookupPlan(a, coords))

        # Inactive storage, all-missing queries and empty query batches.
        emptyvol = Volume(NTuple{3,Int}[], to(Float64[]); background=to([2.0]))
        y = to(ones(3))
        tape = Tape()
        batch_volume_add!(emptyvol, coords, y; accumulate_background=true, tape)
        out = similar(y)
        batch_volume_lookup!(out, emptyvol, coords; tape)
        @test Array(out) == fill(5.0, 3)
        backward!(tape, out; seed=1.0)
        @test Array(gradient(tape, y)) == fill(3.0, 3)
        @test Array(gradient(tape, emptyvol.background)) == [3.0]
        emptyplan = VolumeLookupPlan(emptyvol, to(NTuple{3,Int}[]))
        @test isempty(batch_volume_lookup!(similar(y, 0), emptyvol, emptyplan))
        @test batch_volume_store!(emptyvol, emptyplan, similar(y, 0)) === emptyvol
        @test batch_volume_add!(emptyvol, emptyplan, similar(y, 0)) === emptyvol

        # A later store using the same scratch must not affect its recorded
        # mapping or duplicate selection mask.
        xs = to(Float32[2,3,7])
        first = Volume(to(zeros(Float32,3,1,1)))
        tape = Tape()
        batch_volume_store!(first, coords, xs; workspace, tape)
        @test vec(Array(first.data)) == Float32[7,3,0]
        batch_volume_store!(first, to([(2,0,0),(2,0,0),(8,0,0)]), xs; workspace)
        @test vec(Array(first.data)) == Float32[7,3,3]
        backward!(tape, first.data; seed=1.0f0)
        @test Array(gradient(tape, xs)) == Float32[0,1,1]
        @test vec(Array(gradient(tape, first.data))) == Float32[0,0,1]
        @test tape_bytes(tape) == 3*(sizeof(Int)+sizeof(Bool))
    end
end
