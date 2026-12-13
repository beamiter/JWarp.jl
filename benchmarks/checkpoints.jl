# In-place trajectories with independent particle updates. Run in an
# environment containing JWarp, KernelAbstractions and Enzyme. Add CUDA
# and pass --cuda to measure the process's CUDA pool high-water mark.
using JWarp
import Enzyme, KernelAbstractions
if "--cuda" in ARGS
    import CUDA
    CUDA.functional() || error("CUDA device unavailable")
    CUDA.allowscalar(false)
    const transfer = CUDA.CuArray
else
    const transfer = identity
end

const PARTICLES = 32768
const STEPS = 64
const H = 1.0f0 / STEPS
const INTERVALS = (1, 4, 8, 16, 64)

# Compare a user kernel differentiated by Enzyme to the same update with
# a state-independent analytic rule. Keep array shapes and launches equal.
@kernel function euler_step!(x, v, a, h)
    i = @index(Global, Linear)
    @inbounds begin
        v1 = v[i] + a[i]*h
        v[i] = v1
        x[i] += v1*h
    end
end

function reset_peak()
    "--cuda" in ARGS || return nothing
    current = CUDA.used_memory()
    ismissing(current) && return nothing
    pool = CUDA.memory_pool(CUDA.device())
    CUDA.attribute!(pool, CUDA.MEMPOOL_ATTR_USED_MEM_HIGH, UInt64(0))
    return (pool, current)
end

function peak_growth(state)
    state === nothing && return missing
    pool, baseline = state
    return Int(CUDA.attribute(UInt64, pool, CUDA.MEMPOOL_ATTR_USED_MEM_HIGH)) - baseline
end

function trial(n, interval)
    analytic = isnothing(interval)
    x = transfer(fill(Vec3f(0), n))
    v = transfer(fill(Vec3f(1, 0, 0), n))
    a = transfer(fill(Vec3f(0, -1, 0), n))
    loss = transfer(zeros(Float32, 1))
    backend = KernelAbstractions.get_backend(x)
    tape = Tape(checkpoint_interval=something(interval, 1))
    # Start with live primal inputs. Keep the saved states and adjoints
    # until both replays finish. Do not force collection between stages.
    GC.gc(true)
    KernelAbstractions.synchronize(backend)
    mark = reset_peak()
    recording = @timed begin
        record!(tape) do
            for _ in 1:STEPS
                if analytic
                    integrate_particles!(x, v, a, H)
                else
                    launch!(euler_step!, x, v, a, H)
                end
            end
            array_inner!(loss, x, x)
        end
        KernelAbstractions.synchronize(backend)
    end
    reverse = @timed backward!(tape, loss; sync=true)
    forward = @timed jvp(tape, loss, a=>Vec3f(1, 0, 0); sync=true)
    peak = peak_growth(mark)
    k = (STEPS + 1) * H/2
    endpoint = Vec3f(1, -k, 0)
    @assert all(==(endpoint), Array(x))
    @assert all(==(2endpoint), Array(gradient(tape, x)))
    @assert Array(gradient(tape, v)) ≈ fill(2endpoint, n)
    @assert Array(gradient(tape, a)) ≈ fill(2k*endpoint, n)
    @assert only(Array(forward.value)) ≈ n*2k
    @assert only(Array(loss)) ≈ n*length_sq(endpoint)
    saved = tape_bytes(tape)
    expected = analytic ? 1 : 3cld(STEPS, interval)+1
    @assert saved == expected*n*sizeof(Vec3f)
    return (; saved, peak, recording, reverse, forward)
end

function report(result, interval)
    mib(bytes) = ismissing(bytes) ? "n/a" : string(round(bytes/2^20; digits=3))
    times = (result.recording, result.reverse, result.forward)
    ms = map(v -> round(1000v.time; digits=3), times)
    host = map(v -> round(v.bytes/2^20; digits=3), times)
    println("interval=", something(interval, "analytic"), "   saved_MiB=", mib(result.saved),
        "   pool_peak_growth_MiB=", mib(result.peak), "   ms=", ms, "   host_allocated_MiB=", host)
end

println("Julia ", VERSION, "   Enzyme ", pkgversion(Enzyme),
    "   KernelAbstractions ", pkgversion(KernelAbstractions), "   threads ", Threads.nthreads())
if "--cuda" in ARGS
    println("CUDA.jl ", pkgversion(CUDA), "   ", CUDA.name(CUDA.device()))
end
println(PARTICLES, " particles, ", STEPS, " steps. Stage order is record, backward, jvp.")
# Compile both replay paths before the reported trials.
for interval in (1, 8, nothing)
    trial(PARTICLES, interval)
end
for interval in (INTERVALS..., nothing)
    report(trial(PARTICLES, interval), interval)
    flush(stdout)
end
