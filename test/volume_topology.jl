@kernel function _test_voxel_lookup!(out, topo, coords)
    i = @index(Global, Linear)
    @inbounds out[i] = volume_lookup_index(topo, coords[i]...)
end

@kernel function _test_external_field!(out, grad, grid, field, points, bg)
    i = @index(Global, Linear)
    @inbounds begin
        out[i] = volume_sample_index(grid, points[i], VOLUME_LINEAR, field, bg)
        _, grad[i] = volume_sample_grad_index(grid, points[i], VOLUME_LINEAR, field, bg)
    end
end

function test_volume_topology(to)
    @testset "Active voxel coordinates and ordering on $to" begin
        coords = [(Int64(i%5)-2, Int64(9-i%17), Int64(-15+i%67)) for i in 1:2051]
        append!(coords, [(typemin(Int32), 0, 1), (typemax(Int32), 2, 3)])
        expected = sort(coords)
        @test allunique(expected)
        input = to(reverse(vcat(coords, coords[1:1024], coords)))
        top = IndexVolume(input)
        fill!(input, (Int64(0), Int64(0), Int64(0)))
        @test volume_voxel_count(top) == length(coords)
        sorted = volume_voxels(top)
        @test Array(sorted) == expected
        ids = to(zeros(Int32, length(expected)))
        launch!(_test_voxel_lookup!, ids, top, sorted)
        @test Array(ids) == collect(1:length(coords))
        raw = to(coords)
        values = to(Float32.(1:length(coords)))
        field = Volume(raw, values)
        fill!(values, 0)
        @test Array(volume_voxels(field)) == expected
        @test Array(field.data) == Float32.(sortperm(coords))
        @test_throws ArgumentError Volume(to([coords; coords[1:2]]), to(zeros(Float32, length(coords)+2)))
        @test_throws ArgumentError IndexVolume(to([(0, 1, Int(typemax(Int32))+1)]))
        @test_throws ArgumentError IndexVolume(to([(0, 1, Int(typemin(Int32))-1)]))
        @test_throws ArgumentError IndexVolume(to([(UInt64(0), UInt64(1), typemax(UInt64))]))
        @test_throws ArgumentError IndexVolume(raw; precision=Float16)
        @test_throws ArgumentError volume_field(top, to(zeros(Float64, length(coords))))
        @test_throws DimensionMismatch volume_field(top, to(Float32[]))
        @test_throws DimensionMismatch volume_field(top, values; background=to(Float32[]))
        empty = IndexVolume(to(NTuple{3,Int32}[]))
        @test isempty(Array(volume_voxels(empty)))
        @test volume_voxel_count(empty) == 0
        data = to(Float32[])
        v = volume_field(empty, data; background=to(Float32[-4]))
        xyz = to([Vec3f(0), Vec3f(0.5), Vec3f(NaN)])
        out = to(zeros(Float32, 3))
        t = Tape()
        batch_volume_sample!(out, v, xyz; tape=t)
        @test Array(out) == fill(-4.0f0, 3)
        backward!(t, out; seed=1)
        @test Array(gradient(t, v.background)) == Float32[3]
        @test isempty(Array(gradient(t, data)))
        @test all(iszero, Array(gradient(t, xyz)))
        @test Array(jvp(t, out, v.background=>2)) == fill(2.0f0, 3)

        # Masks apply before deduplication and before checking range.
        xy = to([(0, 2, 3), (0, 2, 3), (2, 2, 2), (Int(typemax(Int32))+1, 1, 1)])
        mask = to(Int32[0, -1, 0, 0])
        @test Array(volume_voxels(IndexVolume(xy; point_mask=mask))) == [(0, 2, 3)]
        @test_throws DimensionMismatch IndexVolume(xy; point_mask=to(Int32[1]))
        fill!(mask, 0)
        @test volume_voxel_count(IndexVolume(xy; point_mask=mask)) == 0
        fill!(mask, 1)
        @test_throws ArgumentError IndexVolume(xy; point_mask=mask)
        @test_throws ArgumentError IndexVolume(to([Vec3f(Inf)]))
        @test_throws ArgumentError IndexVolume(to([Vec3f(NaN)]))
        @test_throws ArgumentError IndexVolume(to([Vec3f(1.0f30)]))
        @test volume_voxel_count(IndexVolume(to([Vec3f(NaN)]); point_mask=to(Int32[0]))) == 0
    end

    @testset "Shared topology and external fields on $to ($T)" for T in (Float32, Float64)
        V = Vec3{T}
        coords = vec([(i, j, k) for i in -1:2, j in 0:2, k in -2:2])
        origin, basis = V(2, 3, 4), Mat33{T}(0, 2, 0, 1, 0, 0, 0, 0, 0.5)
        g1 = Volume(to(zeros(T, 4, 3, 5)); index_origin=(-1, 0, -2), origin, basis)
        g2 = IndexVolume(to(reverse(coords)); precision=T, origin, basis)
        @test Array(volume_voxels(g1)) == coords
        @test Array(volume_voxels(g2)) == sort(coords)
        samples = T[-3.5, -2.5, -1.5, -0.5, -0.51, -0.49, 0.5, 1.5, 2.5, 3.5, 3.33, 3.8]
        rounded = [-3, -2, -1, 0, -1, 0, 1, 2, 3, 4, 3, 4]
        world_points = [origin+basis*V(x, 4i, 0) for (i, x) in pairs(samples)]
        mask = Int32[i%3 for i in eachindex(samples)]
        active = sort([(rounded[i], 4i, 0) for i in eachindex(mask) if mask[i]!=0])
        from_world = IndexVolume(to(world_points); origin, basis, point_mask=to(mask))
        @test Array(volume_voxels(from_world)) == active
        all_active = sort([(rounded[i], 4i, 0) for i in eachindex(samples)])
        @test Array(volume_voxels(IndexVolume(Vec3SoA(to(world_points)); origin, basis))) == all_active
        points = V[V(0, 0.5, -1), V(1.25, 1.5, 0.25), V(-0.25, 1.25, 1.75)]
        f(x, y, z) = T(7x-3y+5z+1)
        for grid in (g1, g2)
            xyz = Array(volume_voxels(grid))
            data = to([f(q...) for q in xyz])
            field = volume_field(grid, data)
            @test field.data === data
            @test field.indices === grid.indices
            y, dy = to(zeros(T, 3)), to(fill(V(0), 3))
            launch!(_test_external_field!, y, dy, grid, data, to(points), T(0))
            @test Array(y) ≈ [f(q...) for q in points]
            @test Array(dy) ≈ fill(V(7, -3, 5), 3)
            world = to([origin+basis*q for q in points])
            tape = Tape()
            batch_volume_sample!(y, field, world; world=true, tape)
            backward!(tape, y; seed=1)
            @test Array(gradient(tape, world)) ≈ fill(transpose(inv(basis))*V(7, -3, 5), 3)
            @test Array(jvp(tape, y, data=>T(2))) ≈ fill(T(2), 3)
            fill!(data, T(-2))
            batch_volume_sample!(y, field, world; world=true)
            @test Array(y) == fill(T(-2), 3)
        end
        # The eight weights for the first sample are equal. A single
        # active voxel leaves seven contributions to the background.
        topo = IndexVolume(to([(0, 0, 0)]); precision=T)
        positions = to(V[V(0.5), V(0.25, 0, 0), V(1.5), V(Inf)])
        data = Vec3SoA(to([V(3, -1, 7)]))
        bg = Vec3SoA(to([V(1, 1, 1)]))
        field = volume_field(topo, data; background=bg)
        out = to(fill(V(0), 4))
        for mode in (VOLUME_LINEAR, VOLUME_CLOSEST)
            weights = mode == VOLUME_LINEAR ? T[1/8, 3/4, 0, 0] : T[0, 1, 0, 0]
            tape = Tape()
            batch_volume_sample!(out, field, positions; mode, tape)
            @test Array(out) == [V(1)+w*V(2, -2, 6) for w in weights]
            seed = V(-1, 2, 0.5)
            backward!(tape, out; seed)
            @test Array(gradient(tape, data)) == [sum(weights)*seed]
            @test Array(gradient(tape, bg)) == [(4-sum(weights))*seed]
            @test Array(jvp(tape, out, bg=>seed)) == [(1-w)*seed for w in weights]
            @test Array(jvp(tape, out, bg=>seed, data=>seed)) == fill(seed, 4)
        end
    end
end
