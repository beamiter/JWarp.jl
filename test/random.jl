@kernel function random_draws!(out, cdf, seed)
    i = @index(Global, Linear)
    r = rand_init(seed, i-1)
    @inbounds out[i] = (randu(r), randi(r), randf(r), randi(r, -7, 9), sample_cdf(r, cdf))
end

@kernel function random_points!(out, seed)
    i = @index(Global, Linear)
    r = rand_init(seed, i-1)
    @inbounds out[i] = (sample_triangle(r), sample_unit_disk(r), sample_unit_sphere_surface(r),
        sample_unit_sphere(r), sample_unit_hemisphere(r), randn(r))
end

function test_random(to)
    @testset "Per-worker random streams on $to" begin
        n = 2049
        seed = Int32(-44)
        cdf = Float32[0.4, 0.7, 1]
        draws = to(Vector{Tuple{UInt32,Int32,Float32,Int32,Int}}(undef, n))
        launch!(random_draws!, draws, to(cdf), seed; sync=true, workgroupsize=64)
        reference = map(0:(n-1)) do i
            r = rand_init(seed, i)
            (randu(r), randi(r), randf(r), randi(r, -7, 9), sample_cdf(r, cdf))
        end
        @test Array(draws) == reference
        @test all(d -> 0 <= d[3] < 1 && -7 <= d[4] < 9 && 1 <= d[5] <= 3, reference)
        points = to(Vector{Tuple{Vec2f,Vec2f,Vec3f,Vec3f,Vec3f,Float32}}(undef, n))
        launch!(random_points!, points, seed; sync=true)
        host = Array(points)
        @test all(p -> minimum(p[1]) >= 0 && sum(p[1]) <= 1, host)
        @test all(p -> norm(p[2]) <= 1 && norm(p[3]) ≈ 1.0f0, host)
        @test all(p -> norm(p[4]) <= 1 && norm(p[5]) <= 1 && p[5].z >= 0, host)
        reference_n = map(0:(n-1)) do i
            rng = rand_init(seed, i)
            sample_triangle(rng)
            sample_unit_disk(rng)
            sample_unit_sphere_surface(rng)
            sample_unit_sphere(rng)
            sample_unit_hemisphere(rng)
            randn(rng)
        end
        @test all(isapprox.(last.(host), reference_n; atol=2.0f-6, rtol=2.0f-6))
        @test abs(sum(p[6] for p in host)/n) < 0.1
        @test abs(sum(p[6]^2 for p in host)/n-1) < 0.1
    end
end

function test_random_host()
    @testset "PCG reference and API" begin
        @test [randf(rand_init(123, i)) for i in 0:2] == Float32[0.1415146, 0.9632247, 0.6449367]
        r = rand_init(42, 0)
        @test (randf(r), randf(r)) == (0.86597514f0, 0.1859147f0)
        @test randu(rand_init(123, 0)) == UInt32(607800717)
        # A continuous stream from test/warp/reference.py, NVIDIA Warp 1.20.1.
        # Verify the direction, the order of the radius draw and state advance.
        r0 = rand_init(123, 0)
        for _ in 1:11
            randu(r0)
        end
        @test sample_unit_sphere_surface(r0) ≈ Vec3f(0.54194623, 0.77714258, 0.31991199) atol=2.0f-6
        @test sample_unit_sphere(r0) ≈ Vec3f(-0.74795657, 0.34021014, -0.27351353) atol=2.0f-6
        @test sample_unit_hemisphere(r0) ≈ Vec3f(-0.21449876, -0.33953297, 0.68166697) atol=2.0f-6
        @test sample_unit_cube(r0) == Vec3f(0.16479522, 0.42530233, 0.0119224787)
        @test rand(rand_init(42), Float32) == randf(rand_init(42))
        @test rand(rand_init(42), UInt32) == randu(rand_init(42))
        @test rand(rand_init(42), Int32) == randi(rand_init(42))
        @test randu(r, 7, 8) == 7
        @test randi(r, -5, -4) == -5
        @test_throws ArgumentError randi(r, 1, 1)
        @test_throws ArgumentError randu(r, 2, 1)
        @test sample_cdf(r, Float32[]) == 0
        @test sample_cdf(r, Float32[0, 0, 1]) == 3
        @test norm(sample_unit_ring(r)) ≈ 1.0f0
        @test all(x -> -0.5 <= x < 0.5, sample_unit_square(r))
        @test all(x -> -0.5 <= x < 0.5, sample_unit_cube(r))
    end
end
