using Test
using JWarp

# Define the kernel at module top level to keep macro-generated methods global.
@kernel function square_kernel!(out, input)
    i = @index(Global, Linear)
    @inbounds out[i] = input[i] * input[i]
end

@kernel function row_col_kernel!(out, input)
    i, j = @index(Global, NTuple)
    @inbounds out[i, j] = input[i, j] + 10i + j
end

@testset "JWarp.jl proof of concept" begin
    @testset "Vec3 and geometry" begin
        a = Vec3f(1, 2, 3)
        b = Vec3f(3, 2, 1)
        @test isbitstype(typeof(a))
        @test a + b == Vec3f(4, 4, 4)
        @test a - b == Vec3f(-2, 0, 2)
        @test 2f0 * a == Vec3f(2, 4, 6)
        @test dot3(a, b) == 10f0
        @test cross3(Vec3f(1, 0, 0), Vec3f(0, 1, 0)) == Vec3f(0, 0, 1)
        @test norm3(Vec3f(3, 4, 0)) == 5f0
        @test normalize3(Vec3f(0, 0, 0)) == Vec3f(0, 0, 0)
        @test sphere_sdf(Vec3f(2, 0, 0), Vec3f(0, 0, 0), 1f0) == 1f0
        @test sphere_sdf_gradient(Vec3f(2, 0, 0), Vec3f(0, 0, 0)) == Vec3f(1, 0, 0)
        @test plane_sdf(Vec3f(1, 2, 3), Vec3f(0, 0, 1), 1f0) == 2f0
    end

    @testset "Scalar contact / ray queries" begin
        c = sphere_sphere_contact(Vec3f(0, 0, 0), 1f0, Vec3f(1.5, 0, 0), 1f0)
        @test c.signed_distance == -0.5f0
        @test c.normal == Vec3f(1, 0, 0)
        coincident = sphere_sphere_contact(Vec3f(0, 0, 0), 1f0, Vec3f(0, 0, 0), 1f0)
        @test coincident.signed_distance == -2f0
        @test coincident.normal == Vec3f(1, 0, 0)

        hit = ray_sphere_hit(Vec3f(-3, 0, 0), Vec3f(1, 0, 0), Vec3f(0, 0, 0), 1f0)
        @test hit.hit
        @test hit.t ≈ 2f0
        @test hit.normal == Vec3f(-1, 0, 0)
        miss = ray_sphere_hit(Vec3f(-3, 3, 0), Vec3f(1, 0, 0), Vec3f(0, 0, 0), 1f0)
        @test !miss.hit
        @test isinf(miss.t)
    end

    @testset "Ray direction scaling and boundary cases" begin
        for T in (Float32, Float64)
            makevec(x, y, z) = Vec3{T}(T(x), T(y), T(z))
            center = makevec(0, 0, 0)
            origin = makevec(-3, 0, 0)
            for scale in T.((1e-30, 1e-4, 1, 1e30))
                dir = makevec(scale, 0, 0)
                hit = ray_sphere_hit(origin, dir, center, one(T))
                @test hit.hit
                @test hit.t ≈ T(2) / scale
                @test (origin + dir * hit.t).x ≈ -one(T)
                @test hit.normal == makevec(-1, 0, 0)
            end
            inside = ray_sphere_hit(center, makevec(2, 0, 0), center, one(T))
            @test inside.hit && inside.t ≈ T(0.5)
            @test inside.normal == makevec(1, 0, 0)
            tangent = ray_sphere_hit(makevec(-3, 1, 0), makevec(2, 0, 0), center, one(T))
            @test tangent.hit && tangent.t ≈ T(1.5)
            @test tangent.normal == makevec(0, 1, 0)
            boundary = ray_sphere_hit(makevec(0, 1, 0), makevec(2, 0, 0), center, one(T))
            @test boundary.hit && iszero(boundary.t)
            for dir in (center, makevec(-1, 0, 0), makevec(Inf, 0, 0), makevec(NaN, 0, 0),
                        makevec(nextfloat(zero(T)), 0, 0))
                miss = ray_sphere_hit(origin, dir, center, one(T))
                @test !miss.hit && miss.t == T(Inf) && miss.normal == center
            end
        end
    end

    @testset "Geometry normals across scales" begin
        for T in (Float32, Float64)
            center = zero(Vec3{T})
            x = Vec3{T}(one(T), zero(T), zero(T))
            y = Vec3{T}(zero(T), one(T), zero(T))
            small = eps(T) / T(2)
            tiny = ldexp(one(T), T === Float32 ? -80 : -600)
            large = inv(tiny)
            for distance in (small, nextfloat(zero(T)), tiny, large)
                other = y * distance
                contact = sphere_sphere_contact(center, zero(T), other, zero(T))
                swapped = sphere_sphere_contact(other, zero(T), center, zero(T))
                @test contact.signed_distance == swapped.signed_distance == distance
                @test contact.normal == y
                @test swapped.normal == -y
            end
            for scale in (tiny, large)
                diagonal = (x * T(3) + y * T(4)) * scale
                contact = sphere_sphere_contact(center, zero(T), diagonal, zero(T))
                @test contact.signed_distance ≈ T(5) * scale
                @test contact.normal.x ≈ T(0.6)
                @test contact.normal.y ≈ T(0.8)
                @test norm3(contact.normal) ≈ one(T)
            end
            @test normalize3(y * small) == center

            r = ldexp(one(T), T === Float32 ? -30 : -60)
            origin = -x * (T(3) * r)
            hit = ray_sphere_hit(origin, x, center, r)
            @test hit.hit && hit.t == T(2) * r
            @test origin + x * hit.t == -x * r
            @test hit.normal == -x
            point_hit = ray_sphere_hit(-x, x, center, zero(T))
            @test point_hit.hit && point_hit.t == one(T) && point_hit.normal == center

            far_hit = ray_sphere_hit(-x * T(8192), x, center, one(T))
            @test far_hit.hit && far_hit.t == T(8191) && far_hit.normal == -x

            distances = zeros(T, 2)
            normals = fill(center, 2)
            batch_sphere_contacts!(distances, normals,
                                   fill(center, 2), zeros(T, 2),
                                   [y * tiny, y * large], zeros(T, 2); sync = true)
            @test distances == [tiny, large]
            @test normals == [y, y]
        end
    end

    @testset "User-defined kernel API (CPU)" begin
        input = Float32[1, 2, 3, 4]
        output = zeros(Float32, 4)
        launch!(square_kernel!, output, input; ndrange = 4, sync = true)
        @test output == Float32[1, 4, 9, 16]
    end

    @testset "CPU launch sizes and ordering" begin
        for n in (0, 1, 257)
            input = Float32.(1:n)
            output = fill(-1f0, n)
            scratch = similar(output)
            @test launch!(square_kernel!, scratch, input; sync = false) === scratch
            @test launch!(square_kernel!, output, scratch; sync = true) === output
            @test output == input .^ 4
        end

        input = reshape(Float32.(1:15), 3, 5)
        output = fill(-1f0, size(input))
        launch!(row_col_kernel!, output, input; ndrange = size(input),
                workgroupsize = 4, sync = true)
        @test output == [input[i, j] + 10i + j for i in 1:3, j in 1:5]
    end

    @testset "Symplectic Euler integration (CPU)" begin
        n = 128
        x = fill(Vec3f(0, 0, 0), n)
        v = fill(Vec3f(1, 0, 0), n)
        a = fill(Vec3f(0, -9.8f0, 0), n)
        integrate_particles!(x, v, a, 0.1f0; sync = true)
        @test all(p -> p.x ≈ 0.1f0 && p.y ≈ -0.098f0, x)
        @test all(p -> p.y ≈ -0.98f0, v)
        @test_throws DimensionMismatch integrate_particles!(x, v[1:10], a, 0.1f0)
        before = (copy(x), copy(v))
        @test isfinite(floatmax(Float64))
        @test_throws ArgumentError integrate_particles!(x, v, a, floatmax(Float64); sync = true)
        @test (x, v) == before
        empty = Vec3f[]
        @test_throws ArgumentError integrate_particles!(empty, empty, empty, floatmax(Float64))
    end

    @testset "Integrator rejects aliasing before writing (CPU)" begin
        x = fill(Vec3f(1, 0, 0), 3)
        v = fill(Vec3f(2, 0, 0), 3)
        a = fill(Vec3f(3, 0, 0), 3)
        before = (copy(x), copy(v), copy(a))
        @test_throws ArgumentError integrate_particles!(x, x, a, 1f0)
        @test_throws ArgumentError integrate_particles!(x, v, x, 1f0)
        @test_throws ArgumentError integrate_particles!(x, v, v, 1f0)
        @test (x, v, a) == before

        storage = [Vec3f(i, 0, 0) for i in 1:4]
        left = view(storage, 1:3)
        right = view(storage, 2:4)
        saved = copy(storage)
        @test_throws ArgumentError integrate_particles!(left, right, a, 1f0)
        @test_throws ArgumentError integrate_particles!(left, v, right, 1f0)
        @test_throws ArgumentError integrate_particles!(x, left, right, 1f0)
        @test storage == saved && (x, v, a) == before

        empty = Vec3f[]
        @test integrate_particles!(empty, empty, empty, 1f0) === (empty, empty)
        @test integrate_particles!(view(x, :), view(v, :), view(a, :), 0.5f0; sync = true)[1] == x
        @test x == fill(Vec3f(2.75, 0, 0), 3)
        @test v == fill(Vec3f(3.5, 0, 0), 3)
        @test a == before[3]

        data = Float32[2, 3, 4]
        @test launch!(square_kernel!, data, data; sync = true) === data
        @test data == Float32[4, 9, 16]
    end

    @testset "Batched contacts (CPU)" begin
        n = 100
        a = fill(Vec3f(0, 0, 0), n)
        b = fill(Vec3f(1.5, 0, 0), n)
        ra, rb = fill(1f0, n), fill(1f0, n)
        d = zeros(Float32, n)
        normals = fill(Vec3f(0, 0, 0), n)
        batch_sphere_contacts!(d, normals, a, ra, b, rb; sync = true)
        @test all(==(-0.5f0), d)
        @test all(==(Vec3f(1, 0, 0)), normals)
    end
end

include("warp_fixtures.jl")
