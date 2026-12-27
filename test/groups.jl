import Random

@kernel function _test_group_queries!(out, roots, tree, groups, cuts)
    i = @index(Global, Linear)
    @inbounds begin
        root = bvh_get_group_root(tree, groups[i])
        roots[i] = root
        if root != -1
            p = Vec3f(cuts[i], 0, 0)
            for k in bvh_query_aabb(tree, p, p, root)
                out[k, i] += 1
            end
            for k in bvh_query_sphere(tree, p, 0.0f0, root)
                out[k, i] += 2
            end
            for k in bvh_query_ray(tree, p, Vec3f(1, 0, 0), Inf32, root)
                out[k, i] += 4
            end
        end
    end
end

function _check_group_hits(to, b, labels, limits)
    ids = Int32[-2, 0, 1, 7, 9, 13, typemax(Int32)]
    n = length(limits)
    groups = repeat(ids, inner=5)
    cuts = repeat([0, 2, n÷2, n, n+1], length(ids))
    roots = to(zeros(Int32, length(groups)))
    out = to(zeros(Int32, n, length(groups)))
    launch!(_test_group_queries!, out, roots, b, to(groups), to(cuts); ndrange=length(groups))
    @test Array(out) == [labels[i]==groups[j] && limits[i]>=cuts[j] ? 7 : 0
           for i in 1:n, j in eachindex(groups)]
    @test (Array(roots) .== -1) == [!(g in labels) for g in groups]
    return Array(roots)
end

@kernel function _test_group_signs!(results, m, p, labels)
    i = @index(Global, Linear)
    @inbounds begin
        T = eltype(results)
        root = mesh_get_group_root(m, labels[i])
        z = zero(T)
        inside = Vec3{T}(0.1)
        d = Vec3{T}(1, 0, 0)
        results[1, i] = mesh_winding_number(m, p, root)
        results[2, i] = mesh_query_point(m, p, T(2), root).sign
        results[3, i] = mesh_query_point_sign_normal(m, p, T(2), T(0.001), root).sign
        results[4, i] = mesh_query_point_sign_parity(m, p, T(2), 3, T(0.1), root).sign
        results[5, i] = mesh_query_point_sign_winding_number(m, p, T(2), 2, T(0.5), root).sign
        results[6, i] = mesh_query_ray_count_intersections(m, inside, d, root)
        results[7, i] = mesh_query_ray_anyhit(m, inside, d, T(1), root)
        results[8, i] = mesh_query_furthest_point_no_sign(m, Vec3{T}(z), z, root).distance
        results[9, i] = mesh_sdf(m, p, T(2), root)
        results[10, i] = norm(mesh_sdf_gradient(m, p, T(2), root))
    end
end

function test_groups(to)
    _test_group_morton(to, Float32)
    _test_group_morton(to, Float64)
    @testset "Grouped BVH traversal, refit and rebuild on $to" begin
        rng = Random.Xoshiro(32)
        ids = Int32[-2, 0, 1, 7, 9, typemax(Int32)]
        for n in (0, 1, 2, 3, 7, 8, 9, 29, 127, 263, 513), builder in (:median, :morton)
            limits = collect(1:n)
            labels = n == 2 ? Int32[7, 1] : rand(rng, ids, n)
            boxes = AABB{Float32}[AABB(Vec3f(-i), Vec3f(i)) for i in limits]
            src = to(copy(labels))
            b = BVH(to(boxes); groups=src, builder)
            fill!(src, 0)
            roots = _check_group_hits(to, b, labels, limits)
            n in (2, 9, 263) || continue
            refit!(b, to(reverse(boxes)))
            @test _check_group_hits(to, b, labels, reverse(limits)) == roots
            rebuild!(b, to(boxes); builder=builder == :median ? :morton : :median)
            @test _check_group_hits(to, b, labels, limits) == roots
        end
        p = to(fill(Vec3f(0), 3))
        @test_throws DimensionMismatch BVH(p, p; groups=to(Int32[1]))
        @test_throws ArgumentError BVH(p, p; groups=to(Int64[0, 1, Int64(typemax(Int32))+1]))
        @test_throws ArgumentError BVH(p, p; groups=to(UInt64[0, 1, typemax(UInt64)]))
        b = BVH(Array(p), Array(p); groups=1:3)
        @test bvh_get_group_root(b, 42) == -1
        @test sort(collect(bvh_query_aabb(b, AABB(Vec3f(0), Vec3f(0)), -1))) == 1:3
        @test isempty(collect(bvh_query_sphere(b, Vec3f(0), 1, 0)))
        @test bvh_get_group_root(BVH(Array(p), Array(p)), 1) == -1
    end

    _test_group_mesh(to, Float32)
    _test_group_mesh(to, Float64)
end

function _test_group_morton(to, ::Type{T}) where {T}
    @testset "Per-group Morton bounds ($T)" begin
        # Interleave widely separated clusters and coincident centroids.
        # Include runs on both sides of a workgroup boundary, with their
        # first item unaligned, and labels at the limits of Int32.
        counts = (1, 2, 127, 128, 129, 130, 255, 256, 257, 513, 2051)
        ids = Int32[typemin(Int32), -90, -18, -7, -1, 0, 7, 11, 42, 137, typemax(Int32)]
        rng = Random.Xoshiro(534)
        labels = Int32[]
        boxes = AABB{T}[]
        for (i, n) in enumerate(counts), j in 1:n
            push!(labels, ids[i])
            p = Vec3{T}((i-6)*8192) + Vec3{T}(rand(rng, 0:7, 3)...)
            push!(boxes, AABB(p, p+Vec3{T}(1)))
        end
        perm = Random.randperm(rng, length(labels))
        labels, boxes = labels[perm], boxes[perm]
        order(b) = collect(bvh_query_aabb(JWarp.Adapt.adapt(Array, b),
            Vec3{T}(-65536), Vec3{T}(65536)))
        # Each run must be ordered just like a tree built in isolation.
        expected = Int[]
        for id in ids
            local_ids = findall(==(id), labels)
            append!(expected, local_ids[order(BVH(boxes[local_ids]; builder=:morton))])
        end
        device_boxes = to(boxes)
        tree = BVH(device_boxes; groups=to(labels), builder=:morton)
        @test order(tree) == expected
        @test Array(tree.groups.order) == sortperm(labels)
        rebuild!(tree, device_boxes; builder=:median)
        @test Array(tree.groups.order) == sortperm(labels)
        rebuild!(tree, to(fill(first(boxes), length(boxes))); builder=:morton)
        @test order(tree) == sortperm(labels)
        rebuild!(tree, device_boxes; builder=:morton)
        @test order(tree) == expected
        # A long run with opposite finite extrema overflows a direct width.
        xs = T[floatmax(T), -floatmax(T), 0, floatmax(T)/2, -floatmax(T)/2]
        points = repeat([Vec3{T}(x) for x in xs], 29)
        tree = BVH(to(points), to(points); groups=fill(-8, length(points)), builder=:morton)
        host = JWarp.Adapt.adapt(Array, tree)
        @test collect(bvh_query_aabb(host, Vec3{T}(-Inf), Vec3{T}(Inf))) ==
            sortperm(getproperty.(points, :x))
    end
end

function _test_group_mesh(to::F, ::Type{T}) where {F,T}
    @testset "Grouped mesh queries and adjoints ($T)" begin
        V = Vec3{T}
        u, v, w = V(1, 0, 0), V(0, 1, 0), V(0, 0, 1)
        # Interleaved faces of two concentric tetrahedra. The probe lies
        # inside the larger one only. Sign queries must share the scope.
        tet = [(1, 3, 2), (1, 2, 4), (1, 4, 3), (2, 3, 4)]
        faces = [f .+ offset for f in tet for offset in (0, 4)]
        nested = Mesh(to([V(0), u, v, w, V(0), 2u, 2v, 2w]), faces; groups=repeat([7, 3], 4))
        result = to(zeros(T, 10, 2))
        probe = V(0.32, 0.37, 0.45)
        launch!(_test_group_signs!, result, nested, probe, to(Int32[7, 3]); ndrange=2)
        r = Array(result)
        @test r[1, :] ≈ T[0, 1] atol=32eps(T)
        @test r[2:5, :] == repeat(T[1 -1], 4, 1)
        @test r[6:8, :] == T[1 1; 1 0; 1 2]
        @test r[9, :] ≈ T[0.14/sqrt(3), -0.32] atol=16eps(T)
        @test r[10, :] ≈ ones(T, 2)

        # Select one of three coincident projections, or a missing group.
        p = to([V(0), u, v, w, u+w, v+w, 2w, u+2w, v+2w])
        layers = [(1, 2, 3), (4, 5, 6), (7, 8, 9)]
        m = Mesh(p, layers; groups=to(Int32[7, 3, 1]))
        origins = to(fill(V(0.25, 0.25, 3), 4))
        dirs = to(fill(-w, 4))
        labels = to(Int32[7, 3, 1, 13])
        hits = similar(p, MeshQueryRay{T}, 4)
        batch_mesh_rays!(hits, m, origins, dirs; groups=labels)
        @test getproperty.(Array(hits), :face) == [1, 2, 3, 0]
        closest = similar(p, MeshQueryPoint{T}, 4)
        batch_mesh_points!(closest, m, origins; signed=false, groups=labels)
        @test getproperty.(Array(closest), :face) == [1, 2, 3, 0]
        depth = similar(p, T, 4)
        dist = similar(depth)
        batch_mesh_rays!(depth, m, origins, dirs; groups=3)
        @test Array(depth) == fill(T(2), 4)
        batch_mesh_distances!(dist, m, origins; signed=false)
        @test Array(dist) == ones(T, 4)
        tap = Tape()
        record!(tap) do
            batch_mesh_rays!(depth, m, origins, dirs; groups=labels, max_t=5)
            batch_mesh_distances!(dist, m, origins; groups=labels, max_dist=5, signed=false)
        end
        @test Array(depth) == Array(dist) == T[3, 2, 1, 5]
        backward!(tap, depth=>one(T), dist=>one(T))
        @test Array(gradient(tap, origins)) ≈ [2w, 2w, 2w, V(0)]
        @test Array(gradient(tap, p)) ≈ repeat([-w, -w/2, -w/2], 3)
        @test Array(jvp(tap, depth, p=>w)) ≈ T[-1, -1, -1, 0]
        @test Array(jvp(tap, dist, p=>w)) ≈ T[-1, -1, -1, 0]
        @test_throws DimensionMismatch batch_mesh_rays!(depth, m, origins, dirs; groups=to(Int32[1]))
        @test_throws ArgumentError batch_mesh_points!(closest, m, origins; groups=one(T))
        @test_throws ArgumentError batch_mesh_rays!(depth, Mesh(p, layers), origins, dirs; groups=1)
    end
end
