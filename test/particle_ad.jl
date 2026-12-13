function test_particle_ad(to)
    @testset "Analytic particle trajectories ($to, $T)" for T in (Float32, Float64)
        V = Vec3{T}
        n, steps, h = 257, 19, T(1/16)
        p0, v0, a0 = V(-1, 0, 2), V(1, 2, -3), V(0, -2, 1)
        p = to(fill(p0, n))
        v = Vec3SoA(to(fill(v0, n)))
        a = to(fill(a0, n))
        t = Tape(checkpoint_interval=5)
        record!(t) do
            for _ in 1:steps
                integrate_particles!(p, v, a, h; workgroupsize=64)
            end
        end
        time, k = steps*h, steps*(steps+1)*h^2/2
        @test length(t) == steps
        @test iszero(tape_bytes(t))
        @test Array(p) == fill(p0 + v0*time + a0*k, n)
        @test Array(v) == fill(v0 + a0*time, n)
        dp, dv, da = V(1, 2, 3), V(-1, 0, 2), V(3, 0, 1)
        backward!(t, p=>dp, v=>dv, a=>da)
        @test Array(gradient(t, p)) == fill(dp, n)
        @test Array(gradient(t, v)) == fill(dv + dp*time, n)
        @test Array(gradient(t, a)) == fill(da + dv*time + dp*k, n)
        @test Array(jvp(t, p, p=>dp, v=>dv, a=>da)) == fill(dp + dv*time + da*k, n)
        @test Array(jvp(t, v, v=>dv, a=>da)) == fill(dv+da*time, n)
        backward!(t, p; seed=dp)
        @test Array(gradient(t, a)) == fill(dp*k, n)
        @test Array(v) == fill(v0 + a0*time, n)
        @test Array(a) == fill(a0, n)
        initial = Array(p)
        @test_throws ArgumentError integrate_particles!(p, v, a, h; workgroupsize=0, tape=t)
        @test Array(p) == initial
        @test length(t) == steps
    end

    @testset "Sphere separation and normal derivatives ($to, $T)" for T in (Float32, Float64)
        V = Vec3{T}
        a0, b0 = V(0, 1, 2), V(-1, 4, 0)
        ra0, rb0 = T(0.25), T(0.5)
        n = 67
        ca, cb = Vec3SoA(to(fill(a0, n))), to(fill(b0, n))
        ra, rb = to(fill(ra0, n)), to(fill(rb0, n))
        d, normal = similar(ra), Vec3SoA(to(fill(V(0), n)))
        t = Tape()
        batch_sphere_contacts!(d, normal, ca, ra, cb, rb; tape=t)
        gd, gn = T(-2), V(0.5, 1.5, 3)
        backward!(t, d=>gd, normal=>gn)
        @test tape_bytes(t) == n*sizeof(V)
        @test Array(gradient(t, d)) == zeros(T, n)
        @test Array(gradient(t, normal)) == fill(V(0), n)
        @test Array(gradient(t, ra)) == Array(gradient(t, rb)) == fill(-gd, n)
        @test Array(gradient(t, ca)) == -Array(gradient(t, cb))

        # Differentiate the original geometry expression independently of the rule.
        function objective(a, b, r, s)
            q = b-a
            l = sqrt(sum(abs2, q))
            gd*(l-r-s) + dot(gn, q/l)
        end
        h = cbrt(eps(T))
        e = (V(1, 0, 0), V(0, 1, 0), V(0, 0, 1))
        expected = V(
            ntuple(
                j -> (objective(a0+h*e[j], b0, ra0, rb0) -
                      objective(a0-h*e[j], b0, ra0, rb0))/(2h), 3),
        )
        @test Array(gradient(t, ca)) ≈ fill(expected, n) rtol=30h^2
        pa, pb, pr, ps = V(1, 0, -1), V(1, -2, 3), T(0.25), T(0.75)
        seeds = (ca=>pa, cb=>pb, ra=>pr, rb=>ps)
        jd = Array(jvp(t, d, seeds...))
        jn = Array(jvp(t, normal, seeds...))
        @test jd*gd + dot.(Ref(gn), jn) ≈ fill(dot(expected, pa-pb)-gd*(pr+ps), n) rtol=50h^2
        @test all(abs.(dot.(Array(normal), jn)) .< 16eps(T))

        # Reverse replay uses saved displacements even if a later taped
        # operation overwrites one set of centers.
        vel = to(fill(V(5), n))
        accel = to(fill(V(-2), n))
        integrate_particles!(cb, vel, accel, T(0.5); tape=t)
        backward!(t, d=>gd, normal=>gn)
        @test Array(gradient(t, ca)) ≈ fill(expected, n) rtol=30h^2
        @test all(iszero, Array(gradient(t, vel)))
        @test Array(jvp(t, normal, seeds...)) == jn

        # A shared radius occurs twice. Coincident centers have a chosen
        # zero subgradient and a fixed +x normal.
        for b in (ca, to(fill(a0, n)))
            reset!(t)
            batch_sphere_contacts!(d, normal, ca, ra, b, ra; tape=t)
            @test Array(normal) == fill(V(1, 0, 0), n)
            @test Array(d) == fill(-2ra0, n)
            backward!(t, d=>gd, normal=>gn)
            @test Array(gradient(t, ra)) == fill(-2gd, n)
            @test all(iszero, Array(gradient(t, ca)))
            @test all(iszero, Array(gradient(t, b)))
            @test all(iszero, Array(jvp(t, normal, ca=>V(1))))
            @test Array(jvp(t, d, ra=>T(2))) == fill(T(-4), n)
        end

        # A finite displacement can have an unrepresentable length. Its
        # unit normal and the corresponding distance derivative still exist.
        reset!(t)
        origin = to(fill(V(0), n))
        fill!(cb, V(floatmax(T), floatmax(T), 0))
        batch_sphere_contacts!(d, normal, origin, ra, cb, rb; tape=t)
        expected_normal = normalize(V(1, 1, 0))
        @test Array(normal) ≈ fill(expected_normal, n)
        backward!(t, d; seed=one(T))
        @test Array(gradient(t, cb)) ≈ fill(expected_normal, n)
        @test Array(jvp(t, d, cb=>expected_normal)) ≈ ones(T, n)
    end
end
