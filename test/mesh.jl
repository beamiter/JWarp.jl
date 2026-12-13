@kernel function mesh_sample!(samples, mesh, coords)
    i = @index(Global, Linear)
    @inbounds begin
        r = coords[i]
        p = mesh_eval_position(mesh, 1, r.x, r.y)
        v = mesh_eval_velocity(mesh, 1, r.x, r.y)
        n = mesh_eval_face_normal(mesh, 1)
        samples[i] = (p, v, n, mesh_query_ray_anyhit(mesh, p+n, -n))
    end
end

function test_mesh(to)
    @testset "Triangle mesh ($T)" for T in (Float32, Float64)
        V = Vec3{T}
        a, b, c, d = V(0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1)
        vertices = [a, b, c, d]
        faces = [(1, 3, 2), (1, 2, 4), (1, 4, 3), (2, 3, 4)]
        m = Mesh(to(copy(vertices)), faces; velocities=to(2 .* vertices))
        uv = [V(0.25, 0.125, 0), V(0.125, 0.625, 0), V(0, 0, 0)]
        samples = to(Vector{Tuple{V,V,V,Bool}}(undef, length(uv)))
        launch!(mesh_sample!, samples, m, to(uv); sync=true)
        for (r, (p, v, n, hit)) in zip(uv, Array(samples))
            @test p == V(1-r.x-r.y, r.y, 0)
            @test v == 2p && n == -d && hit
        end

        # Known distances to an outward-facing tetrahedron.
        points = [V(0.125, 0.25, 0.0625), V(-1, 0.25, 0.25), V(1), V(0.25, -2, 0.25)]
        hits = to(Vector{MeshQueryPoint{T}}(undef, length(points)))
        @test batch_mesh_points!(hits, m, to(points); sync=true) === hits
        host = Array(hits)
        @test all(q -> q.result, host)
        @test [q.face for q in host] == [1, 3, 4, 2]
        @test [q.sign for q in host] == [-1, 1, 1, 1]
        @test [q.distance for q in host] ≈ T[0.0625, 1, 2/sqrt(3), 2]
        for (h, p) in zip(host, points)
            i, j, k = faces[h.face]
            q = h.u*vertices[i] + h.v*vertices[j] + (1-h.u-h.v)*vertices[k]
            @test norm(q-p) ≈ h.distance
        end
        batch_mesh_points!(hits, m, to(points); max_dist=1, signed=false, sync=true)
        host = Array(hits)
        @test [q.result for q in host] == [true, false, false, false]
        @test all(q -> q.sign == 0, host)

        origins = [V(0.25, 0.25, 2), V(0.25, 0.25, 0.25), V(0.25, 0.25, -1), V(-1), V(0.25)]
        dirs = [-2d, -d, d, -b, a]
        rays = to(Vector{MeshQueryRay{T}}(undef, length(origins)))
        batch_mesh_rays!(rays, m, to(origins), to(dirs); sync=true)
        hostr = Array(rays)
        @test [h.result for h in hostr] == [true, true, true, false, false]
        @test [h.face for h in hostr] == [4, 1, 1, 0, 0]
        @test [h.t for h in hostr] == T[0.75, 0.25, 1, Inf, Inf]
        @test [h.sign for h in hostr] == T[1, -1, 1, 0, 0]
        @test hostr[1].normal ≈ normalize(V(1))
        @test hostr[1].u ≈ hostr[1].v ≈ T(0.25)
        @test_throws DimensionMismatch batch_mesh_rays!(rays, m, to(origins), to(V[]))
        @test_throws DimensionMismatch batch_mesh_points!(hits, m, to(V[]))

        # Moving the top vertex above the old bounds must affect both ray
        # and closest-point tests, including leaves in different subtrees.
        copyto!(m.points, [a, b, c, 4d])
        @test refit!(m; sync=true) === m
        batch_mesh_rays!(rays, m, to(fill(V(0.125, 0.125, 5), 5)), to(fill(-d, 5)); sync=true)
        @test all(h -> h.result && h.t ≈ T(2), Array(rays))
        batch_mesh_points!(hits, m, to(fill(5d, 4)); max_dist=1.1, signed=false, sync=true)
        @test all(h -> h.result && h.distance ≈ one(T), Array(hits))

        # Use backend-resident input topology in all three accepted layouts.
        raw = Int32.(collect(Iterators.flatten(faces))) .- Int32(1)
        triples = collect(reinterpret(NTuple{3,Int32}, raw))
        for indices in (raw, reshape(raw, 3, :), triples)
            moved = Mesh(to(copy(vertices)), to(indices); index_base=0, builder=:morton)
            @test Array(moved.indices) == raw .+ 1
            copyto!(moved.points, [a, b, c, 4d])
            @test rebuild!(moved; builder=:morton, sync=true) === moved
            batch_mesh_rays!(rays, moved, to(fill(V(0.125, 0.125, 5), 5)), to(fill(-d, 5)))
            @test all(h -> h.result && h.face == 4 && h.t ≈ T(2), Array(rays))
        end
        soa = Mesh(Vec3SoA(to(copy(vertices))), to(triples); index_base=0)
        batch_mesh_rays!(rays, soa, to(origins), to(dirs))
        @test Array(rays) == hostr
        @test_throws ArgumentError Mesh(to(vertices), to(Int32[1, 2, 5]))
        @test_throws ArgumentError Mesh(to([a, b, V(NaN)]), to(Int32[1, 2, 3]))
        @test_throws ArgumentError Mesh(to(vertices), faces; builder=:unknown)

        for empty_mesh in (Mesh(to(V[]), Int[]), Mesh(to([a, b, c]), [1, 1, 2]))
            batch_mesh_points!(hits, empty_mesh, to(points); sync=true)
            @test all(h -> !h.result && h.face == 0 && isinf(h.distance), Array(hits))
            batch_mesh_rays!(rays, empty_mesh, to(origins), to(dirs); sync=true)
            @test all(h -> !h.result && h.face == 0 && isinf(h.t), Array(rays))
        end
    end
end

function test_mesh_host()
    @testset "Mesh indexing and clipping" begin
        a, b, c, d = Vec3f(0), Vec3f(1, 0, 0), Vec3f(0, 1, 0), Vec3f(0, 0, 1)
        verts = [a, b, c, d]
        @test_throws ArgumentError Mesh(verts, [1, 2, 0])
        @test_throws ArgumentError Mesh(verts, [1, 2, 5])
        @test_throws ArgumentError Mesh(verts, [1, 2, 3]; index_base=2)
        @test_throws ArgumentError Mesh([a, b, Vec3f(NaN)], [1, 2, 3])
        @test_throws DimensionMismatch Mesh(verts, [1, 2, 3, 4])
        @test_throws DimensionMismatch Mesh(verts, [1 2 3])
        @test_throws DimensionMismatch Mesh(verts, [1, 2, 3]; velocities=Vec3f[])
        m = Mesh(verts, [0 0; 1 1; 2 2]; index_base=0)
        @test length(m) == 2 && length(mesh_get_bvh(m)) == 2
        @test mesh_get_index(m, 4) == 1
        @test mesh_get_point(m, 2) == b
        @test mesh_get_velocity(m, 3) == a
        @test mesh_eval_velocity(m, 2, 0.5, 0.25) == a
        @test_throws BoundsError mesh_eval_position(m, 0, 0, 0)
        @test sort(collect(mesh_query_aabb(m, a, b))) == [1, 2]
        @test isempty(collect(mesh_query_sphere(m, d, 0.5)))
        p = Vec3f(0.2, 0.3, 1)
        @test !mesh_query_ray_anyhit(m, p, -d, 1)
        @test mesh_query_ray(m, p, -d).face == 1
        @test !mesh_query_point_no_sign(m, p, 1).result
        @test mesh_query_point_no_sign(m, p).face == 1
    end
end
