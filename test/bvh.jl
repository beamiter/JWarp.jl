@kernel function bvh_masks!(masks, bvh, origins, dirs, half, radius)
    i = @index(Global, Linear)
    @inbounds begin
        p = origins[i]
        boxes, spheres, rays = UInt64(0), UInt64(0), UInt64(0)
        for id in bvh_query_aabb(bvh, p-half, p+half)
            boxes |= UInt64(1) << (id-1)
        end
        for id in bvh_query_sphere(bvh, p, radius)
            spheres |= UInt64(1) << (id-1)
        end
        for id in bvh_query_ray(bvh, p, dirs[i])
            rays |= UInt64(1) << (id-1)
        end
        masks[i] = (boxes, spheres, rays)
    end
end

function test_bvh(to)
    @testset "Morton order and rebuild ($T)" for T in (Float32, Float64)
        V = Vec3{T}
        # A partial last level containing two leaves. Degenerate y and z
        # extents also test the flat-axis branch of the Morton encoder.
        n = 513
        points = [V(i, 0, 0) for i in 1:n]
        boxes = to([AABB(p, p) for p in reverse(points)])
        tree = BVH(boxes; builder=:morton)
        original_nodes = tree.nodes
        ids() = collect(bvh_query_aabb(JWarp.Adapt.adapt(Array, tree), V(-1), V(n+1)))
        @test ids() == n:-1:1
        @test rebuild!(tree, to(points), to(points); builder=:morton, sync=true) === tree
        @test tree.nodes === original_nodes && ids() == 1:n
        @test rebuild!(tree, boxes; builder=:median) === tree
        @test sort(ids()) == 1:n
        # Coincident centroids have the same key prefix. Original item IDs
        # break ties independently of the backend's choice of sort algorithm.
        rebuild!(tree, to(fill(AABB(V(0), V(1)), n)); builder=:morton)
        @test ids() == 1:n
        @test_throws ArgumentError rebuild!(tree, boxes; builder=:unknown)
        @test_throws DimensionMismatch rebuild!(tree, to(AABB{T}[]))
        @test_throws ArgumentError BVH(to([AABB(V(2), V(1))]); builder=:morton)
        @test_throws ArgumentError BVH(to([AABB(V(NaN), V(1))]); builder=:morton)
    end
    @testset "BVH traversal and refit ($T)" for T in (Float32, Float64)
        V = Vec3{T}
        points = [V(sin(i), cos(i), sin(i/3)) for i in 1:55]
        extent = V(0.13, 0.22, 0.15)
        boxes = [AABB(p-extent, p+extent) for p in points]
        origins = [V(cos(i), sin(i/2), cos(i/5)) for i in 1:73]
        dirs = [-p for p in origins]
        dirs[3] = zero(V)
        dirs[5] = V(0, 0, 1)
        out = to(Vector{NTuple{3,UInt64}}(undef, length(origins)))
        r = T(0.45)
        for n in (0, 1, 2, 3, 7, 8, 9, 55)
            current = boxes[1:n]
            tree = BVH(to(current))
            @test length(tree) == n
            @test_throws DimensionMismatch refit!(tree, to(AABB{T}[current; boxes[1]]))
            for stage in 1:3
                if stage == 2
                    current = reverse(current)
                    refit!(tree, to(current))
                elseif stage == 3
                    current = AABB{T}[AABB(b.lower+extent, b.upper+extent) for b in current]
                    refit!(
                        tree,
                        to(V[b.lower for b in current]),
                        to(V[b.upper for b in current]);
                        sync=true,
                    )
                end
                launch!(bvh_masks!, out, tree, to(origins), to(dirs), extent, r; sync=true)
                masks = Array(out)
                for i in eachindex(origins)
                    p = origins[i]
                    m1 = m2 = m3 = UInt64(0)
                    for (id, box) in enumerate(current)
                        bit = UInt64(1) << (id-1)
                        overlaps(AABB(p-extent, p+extent), box) && (m1 |= bit)
                        norm(p-clamp.(p, box.lower, box.upper)) <= r && (m2 |= bit)
                        ray_aabb_hit(p, dirs[i], box).hit && (m3 |= bit)
                    end
                    @test masks[i] == (m1, m2, m3)
                end
            end
        end
    end
end

function test_bvh_host()
    @testset "BVH construction" begin
        lo, hi = Vec3f(0), Vec3f(1)
        @test_throws ArgumentError BVH([AABB(hi, lo)])
        @test_throws ArgumentError BVH([AABB(lo, Vec3f(NaN))])
        @test_throws DimensionMismatch BVH([lo], Vec3f[])
        for builder in (:median, :morton), n in (0:65..., 255, 256, 257, 2049)
            tree = BVH(fill(lo, n), fill(hi, n); builder)
            @test sort(collect(bvh_query_aabb(tree, lo, hi))) == 1:n
            @test isempty(collect(bvh_query_ray(tree, lo, lo)))
            @test isempty(collect(bvh_query_ray(tree, -hi, hi, 0.9f0)))
            @test isempty(collect(bvh_query_sphere(tree, lo, -1)))
        end
    end
end
