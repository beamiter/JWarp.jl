# Optional extension suite. Pass --cuda to exercise both execution backends.
using Test, JWarp
import Enzyme

@kernel function weighted_square!(out, x, weight)
    i = @index(Global, Linear)
    @inbounds out[i] = weight * x[i] * x[i]
end

@kernel function energy!(out, x)
    i = @index(Global, Linear)
    @inbounds out[i] = dot(x[i], x[i]) / 2
end

function test_ad(to, T)
    @testset "Reverse replay on $to ($T)" begin
        # A non-block-sized domain also exercises partial workgroups.
        n = 67
        start = T.(range(-1, 1, length=n))
        seed = T.(range(1, 2, length=n))
        x, y = to(copy(start)), to(zeros(T, n))
        t = Tape()
        record!(t) do
            launch!(weighted_square!, y, x, T(2); workgroupsize=32)
            launch!(weighted_square!, x, y, T(3); workgroupsize=32)
        end
        @test length(t) == 2
        @test tape_bytes(t) == 4n*sizeof(T)
        final = Array(x)
        @test final ≈ 12 .* start .^ 4
        @test_throws ArgumentError backward!(t, x)
        @test_throws DimensionMismatch backward!(t, x; seed=to(T[1]))
        @test_throws ArgumentError backward!(t, copy(x); seed=1)
        device_seed = to(copy(seed))
        backward!(t, x; seed=device_seed)
        @test Array(x) == final
        @test Array(device_seed) == seed
        reference = 48 .* start .^ 3 .* seed
        @test Array(gradient(t, x)) ≈ reference
        @test all(iszero, Array(gradient(t, y)))
        backward!(t, x; seed=device_seed, accumulate=true)
        @test Array(gradient(t, x)) ≈ 2 .* reference
        zero_grad!(t)
        @test all(iszero, Array(gradient(t, x)))
        backward!(t, x; seed=one(T))
        @test Array(gradient(t, x)) ≈ 48 .* start .^ 3
        @test Array(x) == final

        # Scalar seed default and a central finite difference oracle.
        reset!(t)
        input, loss = to(T[0.7]), to(T[0])
        launch!(weighted_square!, loss, input, T(-1.5); tape=t, workgroupsize=32)
        backward!(t, loss)
        f(s) = -T(1.5)*s*s
        h = cbrt(eps(T))
        numerical = (f(T(0.7)+h) - f(T(0.7)-h)) / (2h)
        @test only(Array(gradient(t, input))) ≈ numerical rtol=8h^2

        # In-place multistep dynamics, including reused accelerations.
        reset!(t)
        V = Vec3{T}
        p0, v0, a0 = V(1, 2, -1), V(2, 0.5, -1), V(0, -2, 1.5)
        p, v, a = to(fill(p0, n)), to(fill(v0, n)), to(fill(a0, n))
        energies = to(zeros(T, n))
        dt, steps = T(0.125), 5
        record!(t) do
            for _ in 1:steps
                integrate_particles!(p, v, a, dt; workgroupsize=32)
            end
            launch!(energy!, energies, p; workgroupsize=32)
        end
        pfinal = Array(p)
        backward!(t, energies; seed=one(T))
        @test Array(p) == pfinal
        @test Array(gradient(t, p)) ≈ pfinal
        @test Array(gradient(t, v)) ≈ (dt*steps) .* pfinal
        da = Array(gradient(t, a))
        @test da ≈ (dt^2*steps*(steps+1)/2) .* pfinal
        function trajectory(s)
            p, v, a = [p0], [v0], [a0 + V(0, s, 0)]
            for _ in 1:steps
                integrate_particles!(p, v, a, dt)
            end
            return length_sq(only(p))/2
        end
        fd = (trajectory(h)-trajectory(-h))/(2h)
        @test first(da).y ≈ fd rtol=32h^2
        @test length(t) == steps+1
        reset!(t)
        @test_throws ArgumentError gradient(t, p)
    end
end

for T in (Float32, Float64)
    test_ad(identity, T)
end
if "--cuda" in ARGS
    import CUDA
    CUDA.functional() || error("CUDA parity tests require a functional GPU")
    CUDA.allowscalar(false)
    for T in (Float32, Float64)
        test_ad(CUDA.CuArray, T)
    end
end

function test_directions(to, T)
    @testset "Forward and reverse consistency on $to ($T)" begin
        x = to(T[1, 2, -3, 4])
        y, z, loss = similar(x), similar(x), to(T[0])
        t = Tape()
        record!(t) do
            launch!(weighted_square!, y, x, T(2); workgroupsize=32)
            launch!(weighted_square!, z, x, T(3); workgroupsize=32)
            array_sum!(loss, y)
        end
        @test only(Array(loss)) ≈ T(60)
        @test tape_bytes(t) == 4sizeof(x)
        backward!(t, loss)
        @test Array(gradient(t, x)) ≈ 4 .* Array(x)
        direction = to(T[-1, 0.5, -2, 3])
        directional = jvp(t, loss, x => direction)
        @test only(Array(directional)) ≈ array_inner(gradient(t, x), direction)
        @test Array(jvp(t, z, x => direction)) ≈ 6 .* Array(x) .* Array(direction)
        backward!(t, loss=>T(2), z=>one(T))
        @test Array(gradient(t, x)) ≈ 14 .* Array(x)
        @test_throws ArgumentError backward!(t, loss=>T(1), loss=>T(2))
        @test Array(x) == T[1, 2, -3, 4]

        V = Vec3{T}
        centers = to([V(1, 2, 3), V(3, 4, 0)])
        targets = to([V(0), V(0)])
        r1, r2 = to(T[1, 2]), to(T[0.5, 1])
        d, normals = similar(r1), similar(centers)
        reset!(t)
        record!(t) do
            batch_sphere_contacts!(d, normals, centers, r1, targets, r2; workgroupsize=32)
            array_sum!(loss, d)
        end
        backward!(t, loss)
        @test Array(gradient(t, centers)) ≈ normalize.(Array(centers))
        @test Array(gradient(t, r1)) == Array(gradient(t, r2)) == fill(-one(T), 2)
        @test Array(gradient(t, targets)) ≈ -Array(gradient(t, centers))
        @test only(Array(jvp(t, loss, r1=>one(T)))) ≈ T(-2)
    end
end
for T in (Float32, Float64)
    test_directions(identity, T)
    if "--cuda" in ARGS
        test_directions(CUDA.CuArray, T)
    end
end

function test_checkpointing(to)
    @testset "Checkpointed nonlinear trajectory on $to" begin
        for interval in (1, 3, 5, 16, 32)
            initial = [0.99999, 0.99995, 0.9999]
            x = to(copy(initial))
            y = similar(x)
            loss = to([0.0])
            tape = Tape(checkpoint_interval=interval)
            # Alternate the same two arrays. The derivative of the final
            # value depends on every intermediate overwrite.
            record!(tape) do
                for _ in 1:8
                    launch!(weighted_square!, y, x, 1.0; workgroupsize=32)
                    launch!(weighted_square!, x, y, 1.0; workgroupsize=32)
                end
                array_sum!(loss, x)
            end
            @test tape_bytes(tape) == cld(16, interval)*2*sizeof(x)
            expected = 65536 .* initial .^ 65535
            @test Array(x) ≈ initial .^ 65536
            backward!(tape, loss)
            @test Array(gradient(tape, x)) ≈ expected
            @test only(Array(jvp(tape, loss, x=>1.0))) ≈ sum(expected)
            backward!(tape, loss; seed=2.0)
            @test Array(gradient(tape, x)) ≈ 2 .* expected
        end
    end
end

test_checkpointing(identity)
if "--cuda" in ARGS
    test_checkpointing(CUDA.CuArray)
end

@kernel function place_rays!(origins, heights)
    i = @index(Global, Linear)
    @inbounds origins[i] = Vec3{eltype(heights)}(0.25, 0.25, heights[i])
end

function test_mixed_replay(to, T)
    @testset "Compiler AD and operator rules on $to ($T)" begin
        V = Vec3{T}
        start = T.(range(0.5, 1, length=17))
        n = length(start)
        x = to(copy(start))
        heights, depth, state, energy = ntuple(_ -> similar(x), 4)
        origins, dirs = to(fill(V(0), n)), to(fill(V(0, 0, -2), n))
        mesh = Mesh(to([V(0), V(1, 0, 0), V(0, 1, 0)]), [(1, 2, 3)])
        a = bsr_diag(to(fill(T(2), n)))
        loss = to(T[0])
        tape = Tape(checkpoint_interval=5)
        record!(tape) do
            launch!(weighted_square!, heights, x, one(T); workgroupsize=32)
            launch!(place_rays!, origins, heights; workgroupsize=32)
            batch_mesh_rays!(depth, mesh, origins, dirs)
            array_scan!(depth, depth)
            solve_spd!(state, a, depth)
            launch!(weighted_square!, energy, state, T(0.5); workgroupsize=32)
            array_sum!(loss, energy)
        end
        @test length(tape) == 7
        y = cumsum(start .^ 2)/4
        @test Array(state) ≈ y
        expected = start .* reverse(cumsum(reverse(y))) ./ 2
        backward!(tape, loss)
        @test Array(gradient(tape, x)) ≈ expected
        @test only(Array(jvp(tape, loss, x=>one(T)))) ≈ sum(expected)
        @test all(iszero, Array(gradient(tape, depth)))
        @test Array(x) == start
    end
end

for T in (Float32, Float64)
    test_mixed_replay(identity, T)
    if "--cuda" in ARGS
        test_mixed_replay(CUDA.CuArray, T)
    end
end

include("enzyme_composite.jl")
include("enzyme_jets.jl")
include("enzyme_views.jl")

function test_record_command(to)
    @testset "Prepared launch snapshots on $to" begin
        x = to(Float32[1, 2, 3])
        y = to(zeros(Float32, 3))
        z = similar(y)
        t = Tape(checkpoint_interval=2)
        cmd = record!(t) do
            launch!(weighted_square!; dim=3, inputs=(y, x, 2.0f0), record_cmd=true)
        end
        @test length(t) == 0 && Array(y) == [0, 0, 0]
        record!(t) do
            launch!(cmd)
            set_params!(cmd; inputs=(z, y, 0.5f0))
            launch!(cmd)
        end
        @test length(t) == 2 && tape_bytes(t) == 3sizeof(y)
        set_params!(cmd; inputs=(x, y, -3.0f0), dim=1)
        @test Array(z) == [2, 32, 162]
        backward!(t, z; seed=1)
        @test Array(gradient(t, x)) == [8, 64, 216]
        @test Array(jvp(t, z, x=>1)) == [8, 64, 216]
    end
end

test_record_command(identity)
"--cuda" in ARGS && test_record_command(CUDA.CuArray)

include("enzyme_checkpoints.jl")
