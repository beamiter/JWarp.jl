# Fit the initial velocities of a batch of particles from their final positions.
# Requires Enzyme. Add --cuda to run the same forward/backward pass on a GPU.
using JWarp
import Enzyme
include("backend.jl")

@kernel function endpoint_loss!(x, target, losses)
    i = @index(Global, Linear)
    @inbounds begin
        error = x[i] - target[i]
        losses[i] = 0.5f0 * dot(error, error)
    end
end

function fit_velocity(n=257)
    steps, dt = 8, 0.125f0
    known = [Vec3f(sin(i), 1 + cos(i), 0.5) for i in 1:n]
    gravity = Vec3f(0, -9.81, 0)
    # Exact endpoint of the discrete semi-implicit integrator.
    target = to_device([v*(dt*steps) + gravity*(dt^2*steps*(steps+1)/2) for v in known])
    guess = to_device(fill(zero(Vec3f), n))
    x, v, a = similar(guess), similar(guess), to_device(fill(gravity, n))
    losses, loss = similar(guess, Float32), similar(guess, Float32, 1)
    tape = Tape()
    for iteration in 1:8
        fill!(x, zero(Vec3f))
        copyto!(v, guess)
        reset!(tape)
        record!(tape) do
            for _ in 1:steps
                integrate_particles!(x, v, a, dt)
            end
            launch!(endpoint_loss!; dim=n, inputs=(x, target), outputs=(losses,))
            array_sum!(loss, losses)
        end
        backward!(tape, loss)
        # v has been overwritten by integration. Its gradient is with
        # respect to v at the start of the recorded trajectory.
        guess .-= 0.75f0 .* gradient(tape, v)
        println("iteration ", iteration, "   mean loss = ", only(Array(loss))/n)
    end
    error = maximum(norm.(Array(guess) - known))
    println("maximum velocity error = ", error)
    @assert error < 1.0f-4
end

fit_velocity()
