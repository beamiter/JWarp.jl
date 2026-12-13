# A struct containing a named tuple, an array and a scalar. The outer
# constructor must be able to rebuild it with device array views.
struct ParticleState{P,V,T}
    fields::P
    velocity::V
    scale::T
end
@kernel_struct ParticleState

@kernel function advance_state!(state)
    i = @index(Global, Linear)
    @inbounds begin
        x = state.fields.position
        dv = state.fields.forces[1][i]
        state.velocity[i] += dv*state.scale
        x[i] += state.velocity[i]*state.scale
    end
end

function test_composite(to)
    @testset "Nested kernel arguments" begin
        n = 259
        x = Vec3SoA(to(fill(Vec3f(1, 2, -3), n)))
        v = to(fill(Vec3f(1, 0, 1), n))
        a = to(fill(Vec3f(0, 2, 0), n))
        state = ParticleState((position=x, forces=(a,)), v, 0.5f0)
        t = Tape(checkpoint_interval=3)
        # No top-level array argument, storage is inferred recursively.
        @test launch!(advance_state!; dim=n, inputs=(state,), tape=t) === ()
        @test Array(x) == fill(Vec3f(1.5, 2.5, -2.5), n)
        @test Array(v) == fill(Vec3f(1, 1, 1), n)
        @test tape_bytes(t) == 3n*sizeof(Vec3f)
        launch!(advance_state!; dim=n, inputs=(state,), tape=t)
        @test tape_bytes(t) == 3n*sizeof(Vec3f)
        @test Array(x) == fill(Vec3f(2, 3.5, -2), n)
        aliased = ParticleState((position=x, forces=(v,)), v, 0.5f0)
        @test_throws ArgumentError launch!(advance_state!; dim=n, inputs=(aliased,), tape=t)
        @test length(t) == 2
        if to !== identity
            mixed = ParticleState((position=x, forces=(Array(a),)), v, 0.5f0)
            @test_throws ArgumentError launch!(advance_state!; dim=n, inputs=(mixed,))
        end
    end
end
