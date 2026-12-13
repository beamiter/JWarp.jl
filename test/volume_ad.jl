function test_volume_ad(to)
    @testset "Differentiable volume sampling ($T)" for T in (Float32, Float64)
        V = Vec3{T}
        points = [V(0.25, 0.5, 0.75), V(0.75, 0.5, 0.25), V(0.5, 0.5, 0.5)]
        origin = V(-0.25, 1, 1)
        basis = Mat33{T}(0, 2, 0, -1, 0, 0, 0, 0, 0.5)
        coords = vec([(i, j, k) for i in 0:1, j in 0:1, k in 0:1])
        values = [T(2i-3j+4k) for (i, j, k) in coords]
        v = Volume(to(reshape(values, 2, 2, 2)); origin, basis, background=2)
        world = to([origin + basis*p for p in points])
        y = to(zeros(T, 3))
        tape = Tape(checkpoint_interval=5)
        batch_volume_sample!(y, v, world; world=true, tape)
        @test Array(y) ≈ [dot(V(2, -3, 4), p) for p in points]
        seed = T[1, 2, -1]
        backward!(tape, y; seed=to(seed))
        g = transpose(inv(basis))*V(2, -3, 4)
        @test Array(gradient(tape, world)) ≈ [s*g for s in seed]
        function weight(p, xyz)
            return prod(i -> xyz[i]==1 ? p[i] : 1-p[i], 1:3)
        end
        expected = [sum(seed[j]*weight(points[j], xyz) for j in 1:3) for xyz in coords]
        @test vec(Array(gradient(tape, v.data))) ≈ expected
        @test Array(jvp(tape, y, v.data=>one(T), world=>V(1, 0, 0))) ≈ fill(one(T)+g.x, 3)
        @test tape_bytes(tape) == 2sizeof(world)
        reset!(tape)
        batch_volume_sample!(y, v, world; world=true, mode=VOLUME_CLOSEST, tape)
        backward!(tape, y; seed=T(1))
        @test all(iszero, Array(gradient(tape, world)))
        @test sum(Array(gradient(tape, v.data))) == T(3)

        # Warp rounds nearest-neighbor ties away from zero. The same choice
        # must be used for voxel lookup, tangent sampling and adjoint scatter.
        reset!(tape)
        line = Volume(to(reshape(T[2, 3, 7], 3, 1, 1)); index_origin=(-1, 0, 0))
        at = to([V(-0.5, 0, 0), V(0.5, 0, 0), V(prevfloat(T(0.5)), 0, 0)])
        batch_volume_sample!(y, line, at; mode=VOLUME_CLOSEST, tape)
        @test Array(y) == T[2, 7, 3]
        backward!(tape, y; seed=to(seed))
        @test vec(Array(gradient(tape, line.data))) == T[1, -1, 2]
        @test Array(jvp(tape, y, line.data=>line.data)) == T[2, 7, 3]

        reset!(tape)
        # One active vector voxel surrounded by a nonzero constant background.
        sparse = Volume([(0, 0, 0)], to([V(4, 5, 6)]); background=V(2))
        probes = to([V(0.5), V(10), V(NaN)])
        out = similar(probes)
        batch_volume_sample!(out, sparse, probes; tape)
        @test Array(out) ≈ [V(2, 2, 2)+V(2, 3, 4)/8, V(2), V(2)]
        grad = V(1, 2, 3)
        backward!(tape, out; seed=grad)
        @test Array(gradient(tape, sparse.data)) ≈ [grad/8]
        @test Array(gradient(tape, probes)) ≈ [V(-5), V(0), V(0)]
        @test Array(jvp(tape, out, sparse.data=>grad)) ≈ [grad/8, V(0), V(0)]
        @test Array(jvp(tape, out, probes=>V(1, 0, 0))) ≈ [-V(2, 3, 4)/4, V(0), V(0)]
    end
    @testset "Integer volume sampling" begin
        v = Volume(to(reshape(Int32[3, 4], 2, 1, 1)))
        out = to(zeros(Int32, 2))
        q = to([Vec3f(0), Vec3f(1, 0, 0)])
        @test Array(batch_volume_sample!(out, v, q)) == Int32[3, 4]
        @test_throws ArgumentError batch_volume_sample!(out, v, q; mode=VOLUME_LINEAR)
        @test_throws ArgumentError batch_volume_sample!(out, v, q; tape=Tape())
    end
end
