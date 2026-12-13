@kernel function geometry_kernel!(out, queries, a, b, c)
    i = @index(Global, Linear)
    @inbounds begin
        p = queries[i]
        h = ray_triangle_hit(p, a-p, a, b, c)
        q = closest_point_triangle(p, a, b, c)
        out[i] = (q.position, h.t, box_sdf(p, a, b+c), capsule_sdf(p, a, b, p.z))
    end
end

@kernel function sphere_scale_kernel!(out, radii, offsets)
    i = @index(Global, Linear)
    @inbounds begin
        r = radii[i]
        o = Vec3(-3r, offsets[i]*r, zero(r))
        d = Vec3(r, zero(r), zero(r))
        out[i] = ray_sphere_hit(o, d, zero(o), r)
    end
end

function test_geometry_kernel(to)
    @testset "Analytic geometry on backend ($T)" for T in (Float32, Float64)
        V = Vec3{T}
        points = [V(i/16, i/32, i/8) for i in 1:32]
        a, b, c = V(0), V(1, 0, 0), V(0, 1, 0)
        out = to(Vector{Tuple{V,T,T,T}}(undef, length(points)))
        launch!(geometry_kernel!, out, to(points), a, b, c; sync=true)
        host = Array(out)
        for i in eachindex(points)
            p = points[i]
            q, t, box, capsule = host[i]
            s = clamp((p.x+p.y-1)/2, zero(T), p.y)
            @test q ≈ V(p.x-s, p.y-s, 0)
            @test t ≈ one(T)
            @test box ≈ norm(V(max(p.x-1, 0), 0, p.z))
            @test capsule ≈ norm(V(max(p.x-1, 0), p.y, p.z)) - p.z
        end

        # Scaling the ray and sphere together preserves t and the unit normal.
        scales = T[16floatmin(T), 1, 4sqrt(floatmax(T)), floatmax(T)/4]
        offsets = T[0, 0.6, 1, 2]
        hits = to(Vector{RayHit{T}}(undef, length(scales)*length(offsets)))
        launch!(sphere_scale_kernel!, hits, to(repeat(scales; inner=length(offsets))),
            to(repeat(offsets, length(scales))); sync=true)
        for (center, oblique, tangent, miss) in eachcol(reshape(Array(hits), length(offsets), :))
            @test center.hit && center.t ≈ T(2) && center.normal ≈ -b
            @test oblique.hit && oblique.t ≈ T(2.2) && oblique.normal ≈ V(-0.8, 0.6, 0)
            @test tangent.hit && tangent.t ≈ T(3) && tangent.normal ≈ c
            @test !miss.hit && isinf(miss.t)
        end
    end
end

function test_geometry()
    @testset "Geometry boundaries ($T)" for T in (Float32, Float64)
        V = Vec3{T}
        z, e = zero(T), one(T)
        a, b, c, d = V(0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1)
        p = V(0.25, 0.5, 1)
        @test sphere_sphere_contact(a, e, c*eps(T), e).normal == c
        @test !ray_sphere_hit(a, a, a, e).hit
        @test ray_sphere_hit(b, b, a, e).t == z
        @test ray_sphere_hit(a, 2b, a, e).t == e/2
        @test ray_sphere_hit(-3b, b*T(1e-8), a, e).t ≈ T(2e8)
        @test ray_sphere_hit(b + c, -b, a, e).normal == c
        @test ray_sphere_hit(-10000b, b, a, e).t == T(9999)
        @test !ray_sphere_hit(2b, b, a, e).hit
        @test ray_sphere_hit(-b, b, a, z).t == e
        @test !ray_sphere_hit(-b + c*floatmin(T), b, a, z).hit
        @test !ray_sphere_hit(-b, b, a, -e).hit
        @test ray_plane_hit(3b, -2b, b, e).t == e
        @test !ray_plane_hit(b, c, b, e).hit

        box = AABB(-V(1), V(1))
        @test ray_aabb_hit(a, 2b, box).t == e/2
        @test ray_aabb_hit(a, -2b, box).normal == -b
        @test ray_aabb_hit(3b+c, -b, box).normal == b
        @test !ray_aabb_hit(3b+2c, -b, box).hit
        @test !ray_aabb_hit(a, a, box).hit
        @test overlaps(box, AABB(b, 2b))
        @test !overlaps(box, AABB(2b, 3b))
        @test box_sdf(a, a, V(1)) == -e
        @test box_sdf(2b+2c, a, V(1)) ≈ sqrt(T(2))
        @test box_sdf_gradient(a, a, V(1)) == b
        @test box_sdf_gradient(-2b-2c, a, V(1)) ≈ normalize(-b-c)
        @test capsule_sdf(p, a, a, e) == sphere_sdf(p, a, e)
        @test capsule_sdf_gradient(c, a, b) == c
        @test closest_point_segment(b, c, c) == c
        @test closest_point_edge_edge(-c, c, -b, b) == V(0.5, 0.5, 0)
        @test closest_point_edge_edge(a, a, b, b) == V(0, 0, 1)
        @test closest_point_edge_edge(a, b, c, c+b) == V(0, 0, 1)
        @test closest_point_edge_edge(a, b, c+2b, 2b) == V(1, 1, 1)

        for (x, expected) in ((p, p-d), (2b, b), (-c, a), (2c, c), (b+c, (b+c)/2),
            (b/2-c, b/2), (c/2-b, c/2))
            q = closest_point_triangle(x, a, b, c)
            @test q.position ≈ expected
            @test q.u*a + q.v*b + (1-q.u-q.v)*c ≈ expected
        end
        @test closest_point_triangle(p, a, a, a).position == a
        @test closest_point_triangle(p, a, b, 2b).position == b/4
        hit = ray_triangle_hit(p, -2d, a, b, c)
        @test hit.hit && hit.sign == e && hit.t == e/2
        @test hit.u == hit.v == e/4 && hit.normal == d
        @test ray_triangle_hit(p, -d, c, b, a).sign == -e
        @test ray_triangle_hit(a, d, a, b, c).t == 0
        @test ray_triangle_hit((b+c)/2 + d, -d, a, b, c).hit
        @test !ray_triangle_hit(p, -d, a, b, c, e).hit
        @test !ray_triangle_hit(p, -d, a, b, 2b).hit
        @test !ray_triangle_hit(p, b, a, b, c).hit
        @test !ray_triangle_hit(p, a, a, b, c).hit
    end
end
