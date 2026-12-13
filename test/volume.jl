@kernel function volume_field!(out, volume, points)
    i = @index(Global, Linear)
    @inbounds begin
        p = points[i]
        uvw = volume_world_to_index(volume, p)
        value, g = volume_sample_world_grad(volume, p)
        nearest = volume_sample(volume, uvw, VOLUME_CLOSEST)
        out[i] = (value, g, nearest)
    end
end

@kernel function volume_write!(written, v, values)
    i = @index(Global, Linear)
    @inbounds written[i] = volume_store!(v, i-4, 0, 0, values[i])
end

function test_volume(to)
    @testset "Dense and sparse volumes ($T)" for T in (Float32, Float64)
        V = Vec3{T}
        origin = V(-0.25, 2, 0.125)
        basis = Mat33{T}(0, 2, 0, -1, 0, 0, 0, 0, 0.5)
        coords = vec([(i, j, k) for i in -2:2, j in -2:2, k in -2:2])
        points = [V(i/16, i/32, -i/64) for i in -25:25]
        world = to([origin + basis * p for p in points])
        for vector in (false, true)
            # Linear functions must be reproduced exactly with constant
            # derivatives throughout all interior cells, including negatives.
            f = vector ? p -> V(p.x+p.y, p.z-p.y, 2p.x) : p -> p.x + 2p.y + 3p.z + T(1)
            values = [f(V(xyz...)) for xyz in coords]
            E = eltype(values)
            g = vector ? Mat33{T}(1, 0, 2, 1, -1, 0, 0, 1, 0) : V(1, 2, 3)
            world_grad = vector ? g*inv(basis) : transpose(inv(basis))*g
            out = to(Vector{Tuple{E,typeof(g),E}}(undef, length(points)))
            dense = Volume(to(reshape(copy(values), 5, 5, 5)); index_origin=(-2, -2, -2), origin, basis)
            sparse = Volume(reverse(coords), to(reverse(values)); origin, basis)
            for vol in (dense, sparse)
                @test volume_voxel_count(vol) == 125
                launch!(volume_field!, out, vol, world; sync=true)
                for (p, (value, gradient, nearest)) in zip(points, Array(out))
                    @test value ≈ f(p)
                    @test gradient ≈ world_grad
                    @test nearest == f(round.(p, RoundNearestTiesAway))
                end
                written = to(fill(false, 7))
                launch!(volume_write!, written, vol, to(fill(E(10), 7)); sync=true)
                @test Array(written) == [false, true, true, true, true, true, false]
                launch!(volume_field!, out, vol, world; sync=true)
                @test Array(out)[26][1] == E(10)
            end
        end
    end
end

function test_volume_host()
    @testset "Volume boundary and transform" begin
        data = zeros(Float32, 3, 3, 3)
        v = Volume(data; origin=Vec3f(2, 3, 4), voxel_size=Vec3f(1, 2, 4), background=-2.0f0)
        @test volume_store!(v, 0, 0, 0, 2.0f0) && data[1, 1, 1] == 2.0f0
        @test volume_lookup_index(v, 1, 1, 1) == 14
        @test volume_lookup(v, -1, 0, 0) == -2.0f0
        @test volume_sample(v, Vec3f(-0.5, 0, 0)) == 0.0f0
        @test volume_sample(v, Vec3f(1.0f30)) == -2.0f0
        @test volume_sample_grad(v, Vec3f(NaN)) == (-2.0f0, zero(Vec3f))
        p = Vec3f(0.3, -1, 4)
        @test volume_world_to_index(v, volume_index_to_world(v, p)) ≈ p
        @test volume_world_to_index_dir(v, volume_index_to_world_dir(v, p)) ≈ p
        s = Volume([(-1, 0, 1), (10, 2, 4)], Int32[4, 5]; background=Int32(-1))
        @test volume_lookup_index(s, 10, 2, 4) == 2
        @test volume_sample(s, Vec3f(-1, 0, 1)) == Int32(4)
        @test volume_lookup(s, 0, 0, 0) == Int32(-1)
        @test !volume_store!(s, 0, 0, 0, Int32(1))
        @test_throws ArgumentError volume_sample(s, Vec3f(0), VOLUME_LINEAR)
        @test_throws ArgumentError Volume(data; voxel_size=0)
        @test_throws ArgumentError Volume(data; basis=zero(Mat33f))
        @test_throws ArgumentError Volume([(1, 2, 3), (1, 2, 3)], Float32[1, 2])
        @test_throws DimensionMismatch Volume([(1, 2, 3)], Float32[])
        # Full trilinear function, including xyz, validates all eight weights.
        f(x, y, z) = x*y*z + 4y*z + x - y - 2z
        vol = Volume([f(x, y, z) for x in 0.0:1, y in 0.0:1, z in 0.0:1])
        x, y, z = 0.23, 0.42, 0.57
        value, g = volume_sample_grad(vol, Vec3d(x, y, z))
        @test value ≈ f(x, y, z)
        @test g ≈ Vec3d(y*z+1, x*z+4z-1, x*y+4y-2)
    end
end
