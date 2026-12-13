# Matched with particles_warp.py. Report the first launch separately from
# the median of seven synchronized batches. Allocation is outside timing.
using JWarp
import CUDA, KernelAbstractions
CUDA.functional() || error("CUDA device unavailable")
CUDA.allowscalar(false)

# The small case measures queued launch throughput. Both step counts keep
# the position sum exactly representable in Float32 for the final assertion.
const COUNT = "--small" in ARGS ? 16 : 2^22
const STEPS = "--small" in ARGS ? 512 : 64
const SAMPLES = 7
const H = 1.0f0/1024

function first_point(x::Vec3SoA)
    return Vec3f(ntuple(i -> only(Array(view(getfield(x, i), 1:1))), 3))
end
first_point(x) = only(Array(view(x, 1:1)))

function measure(layout)
    points(p) =
        layout == :aos ? CUDA.fill(p, COUNT) :
        Vec3SoA(CUDA.fill(p.x, COUNT), CUDA.fill(p.y, COUNT), CUDA.fill(p.z, COUNT))
    x, v, a = points(Vec3f(0)), points(Vec3f(1, 0, 0)), points(Vec3f(0, -1, 0))
    CUDA.synchronize()
    first_time = @elapsed begin
        integrate_particles!(x, v, a, H)
        CUDA.synchronize()
    end
    samples = Float64[]
    for _ in 1:SAMPLES
        t = @elapsed begin
            for _ in 1:STEPS
                integrate_particles!(x, v, a, H)
            end
            CUDA.synchronize()
        end
        push!(samples, t)
    end
    steps = 1 + SAMPLES*STEPS
    @assert first_point(x) == Vec3f(steps*H, -steps*(steps+1)*H^2/2, 0)
    @assert first_point(v) == Vec3f(1, -steps*H, 0)
    median = sort(samples)[(SAMPLES+1)÷2]
    rate = COUNT*STEPS/median
    println(layout, "   first_ms=", round(first_time*1000; digits=3),
        "   warm_us_per_step=", round(median*1e6/STEPS; digits=3),
        "   Gupdates/s=", round(rate/1e9; digits=3),
        "   logical_GB/s=", round(60rate/1e9; digits=1))
end

println("Julia ", VERSION, "   JWarp ", pkgversion(JWarp),
    "   KernelAbstractions ", pkgversion(KernelAbstractions),
    "   CUDA.jl ", pkgversion(CUDA), "   ", CUDA.name(CUDA.device()))
println("CUDA runtime ", CUDA.runtime_version(), "   driver API ", CUDA.driver_version())
println(COUNT, " particles, ", SAMPLES, " batches of ", STEPS, " steps")
measure(:aos)
measure(:soa)
