import Random

@kernel function _mesh_signs!(out, m, points)
    i = @index(Global, Linear)
    @inbounds begin
        p = points[i]
        parity = mesh_query_point_sign_parity(m, p, 10, 5)
        wn = mesh_query_point_sign_winding_number(m, p)
        normal = mesh_query_point_sign_normal(m, p)
        far = mesh_query_furthest_point_no_sign(m, p)
        vertex = mesh_eval_position(m, far.face, far.u, far.v)
        out[i] = (parity.sign, wn.sign, normal.sign, mesh_winding_number(m, p), far.distance, vertex)
    end
end

# Independent, exhaustive Float64 reference. Project onto each triangle's
# plane and check inward half-spaces. Outside the face, compare all edges.
function _brute_queries(triangles, p, dir)
    best = ray_t = Inf
    for (a, b, c) in triangles
        n = cross(b-a, c-a)
        plane_distance = dot(p-a, n)
        projected = p - n*(plane_distance/dot(n, n))
        t = -plane_distance/dot(dir, n)
        hit = p + t*dir
        inside = true
        for (u, v) in ((a, b), (b, c), (c, a))
            e = v-u
            inward = cross(n, e)
            inside &= dot(projected-u, inward) >= 0
            if dot(hit-u, inward) < 0
                t = Inf
            end
            point = u + e*clamp(dot(p-u, e)/dot(e, e), 0, 1)
            best = min(best, norm(point-p))
        end
        inside && (best = min(best, norm(projected-p)))
        t >= 0 && (ray_t = min(ray_t, t))
    end
    return best, ray_t
end

function test_mesh_queries(to)
    @testset "Scale-invariant mesh queries ($T)" for T in (Float32, Float64)
        V = Vec3{T}
        # The edge lengths are representable even when the area or the
        # squared area of the same triangle would overflow or underflow.
        scales = T === Float32 ? T[1e-24, 1e-12, 1, 1e12, 1e24] :
                 T[1e-180, 1e-90, 1, 1e90, 1e180]
        for s in scales
            mesh = Mesh(to([V(0), V(s, 0, 0), V(0, s, 0)]), [(1, 2, 3)])
            p = to([s*V(0.125, 0.25, 1), s*V(0.375, -0.5, 0)])
            points = to(Vector{MeshQueryPoint{T}}(undef, 2))
            rays = to(Vector{MeshQueryRay{T}}(undef, 2))
            batch_mesh_points!(points, mesh, p; signed=false)
            batch_mesh_rays!(rays, mesh, p, to(fill(V(0, 0, -s), 2)))
            q, edge = Array(points)
            hit, miss = Array(rays)
            @test q.result && q.face == 1
            @test q.distance/s ≈ one(T)
            @test Vec2{T}(q.u, q.v) ≈ Vec2{T}(0.625, 0.125)
            @test edge.result && edge.distance/s ≈ T(0.5)
            @test Vec2{T}(edge.u, edge.v) ≈ Vec2{T}(0.625, 0.375)
            @test hit.result && !miss.result
            @test hit.t ≈ one(T)
            @test Vec2{T}(hit.u, hit.v) ≈ Vec2{T}(0.625, 0.125)
            @test hit.normal == V(0, 0, 1)
        end
    end

    @testset "Mesh signs and furthest points ($T)" for T in (Float32, Float64)
        V = Vec3{T}
        verts = [V(0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1)]
        faces = [(1, 3, 2), (1, 2, 4), (1, 4, 3), (2, 3, 4)]
        host = Mesh(verts, faces)
        mesh = Mesh(to(copy(verts)), faces)
        points = [V(0.13, 0.2, 0.1), V(0.01, 0.05, 0.04), V(0.75, 0.1, 0.1),
            V(-0.2, 0.15, 0.1), V(1), V(-1), V(-0.1, -0.1, 0.2)]
        out = to(Vector{Tuple{T,T,T,T,T,V}}(undef, length(points)))
        launch!(_mesh_signs!, out, mesh, to(points); sync=true)
        for (i, (parity, wn, normal, w, d, v)) in enumerate(Array(out))
            @test parity == wn == normal == (i <= 3 ? -1 : 1)
            @test w ≈ (i <= 3 ? 1 : 0) atol=32eps(T)
            @test d ≈ maximum(norm(x-points[i]) for x in verts)
            @test v in verts && norm(v-points[i]) ≈ d
        end
        p = V(0.25, 0.15, -1)
        @test mesh_query_ray_count_intersections(host, p, V(0, 0, 2)) == 2
        @test mesh_query_ray_count_intersections(host, p, V(0)) == 0
        @test mesh_query_ray_count_intersections(host, points[1], V(0, 0, -0.2)) == 1
        @test !mesh_query_furthest_point_no_sign(host, V(0), 1).result
        @test !mesh_query_furthest_point_no_sign(Mesh(verts, [1, 1, 2]), V(0)).result
        @test !mesh_query_point_sign_normal(host, p, 0.1).result
        @test !mesh_query_point_sign_parity(host, p, 0.1).result
        @test !mesh_query_point_sign_winding_number(host, p, 0.1).result
        reversed = Mesh(verts, reverse.(faces))
        @test mesh_query_point_sign_parity(reversed, points[1]).sign == -1
        @test mesh_winding_number(reversed, points[1]) ≈ -1
        open = Mesh(verts, [1, 2, 3])
        @test mesh_query_point_sign_normal(open, p).sign == -1
    end

    @testset "Mesh versus exhaustive projection and ray tests ($T)" for T in (Float32, Float64)
        V = Vec3{T}
        rng = Random.Xoshiro(103)
        vector() = V(rand(rng, 3) .* 2 .- 1)
        triangles = [(vector(), vector(), vector()) for _ in 1:97]
        vertices = collect(Iterators.flatten(triangles))
        reference = [Vec3d.(tri) for tri in triangles]
        m = Mesh(to(vertices), Int32.(1:length(vertices)))
        n = 151
        origins = [vector()*2 for _ in 1:n]
        dirs = [i % 2 == 0 ? vector() : vector()/4-origins[i] for i in 1:n]
        results = to(Vector{MeshQueryPoint{T}}(undef, n))
        rays = to(Vector{MeshQueryRay{T}}(undef, n))
        batch_mesh_points!(results, m, to(origins); signed=false)
        batch_mesh_rays!(rays, m, to(origins), to(dirs); sync=true)
        tol = T == Float32 ? 3e-5 : 3e-12
        for (p, d, q, r) in zip(origins, dirs, Array(results), Array(rays))
            dist, t = _brute_queries(reference, Vec3d(p), Vec3d(d))
            @test q.result && isapprox(q.distance, dist; atol=tol)
            @test r.result == isfinite(t)
            @test r.t ≈ t atol=tol
            if r.result
                a, b, c = triangles[r.face]
                @test r.u*a + r.v*b + (1-r.u-r.v)*c ≈ p + r.t*d atol=tol
            end
        end
    end
end
