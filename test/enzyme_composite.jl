include("composite.jl")

@kernel function rescale_x!(x, weights)
    i = @index(Global, Linear)
    @inbounds x[i] *= weights[i]
end

function test_composite_ad(to, T)
    @testset "Composite and SoA checkpoint replay on $to ($T)" begin
        n = 67
        V = Vec3{T}
        p0, v0, a0 = V(1, 2, -3), V(1, 0, 1), V(0, 2, 0)
        p, v, a = map(x -> Vec3SoA(to(fill(x, n))), (p0, v0, a0))
        weights = to(fill(T(2), n))
        dt = T(0.5)
        state = ParticleState((position=p, forces=(a,)), v, dt)
        t = Tape(checkpoint_interval=3)
        record!(t) do
            launch!(advance_state!; dim=n, inputs=(state,), workgroupsize=32)
            # Direct access to a component reuses the saved array.
            launch!(rescale_x!, p.x, weights; workgroupsize=32)
            integrate_particles!(p, v, a, dt; workgroupsize=32)
        end
        @test tape_bytes(t) == 10n*sizeof(T)
        @test Array(p) == fill(V(3.5, 3.5, -2), n)
        d = V(1, 2, -3)
        seed = to(fill(d, n))
        backward!(t, p; seed)
        @test gradient(t, p).x === gradient(t, p.x)
        @test Array(gradient(t, p)) == fill(V(2, 2, -3), n)
        @test Array(gradient(t, v)) == fill(V(1.5, 2, -3), n)
        @test Array(gradient(t, a)) == fill(V(1, 1.5, -2.25), n)
        @test Array(gradient(t, weights)) == fill(T(1.5), n)
        @test Array(seed) == fill(d, n)
        @test Array(jvp(t, p, p=>d)) == fill(V(2, 2, -3), n)
        @test Array(jvp(t, p, v=>seed)) == fill(V(1.5, 2, -3), n)
        @test Array(jvp(t, p, a=>Vec3SoA(seed))) == fill(V(1, 1.5, -2.25), n)
        @test Array(jvp(t, p.x, weights=>one(T))) == fill(T(1.5), n)
        @test_throws ArgumentError backward!(t, p=>d, p.x=>one(T))
        @test_throws ArgumentError jvp(t, p, v.x=>one(T), v=>d)
        @test_throws DimensionMismatch backward!(t, p; seed=to(V[d]))
        backward!(t, p; seed=Vec3SoA(seed), accumulate=true)
        @test Array(gradient(t, p)) == fill(V(4, 4, -6), n)
        @test Array(p) == fill(V(3.5, 3.5, -2), n)
        zero_grad!(t)
        @test all(iszero, Array(gradient(t, p)))

        reset!(t)
        packed = record!(t) do
            aos(p)
        end
        backward!(t, packed; seed=Vec3SoA(seed))
        @test Array(gradient(t, p)) == fill(d, n)
        @test Array(jvp(t, packed, p=>d)) == fill(d, n)
    end
end

for T in (Float32, Float64)
    test_composite_ad(identity, T)
    if "--cuda" in ARGS
        test_composite_ad(CUDA.CuArray, T)
    end
end
