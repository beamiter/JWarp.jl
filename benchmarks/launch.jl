# Warm launch throughput of a short particle step. Each timing includes
# one synchronization per batch. @allocated measures Julia host allocations.
using JWarp
import KernelAbstractions
if "--cuda" in ARGS
    import CUDA
    CUDA.functional() || error("CUDA device unavailable")
    CUDA.allowscalar(false)
    const transfer = CUDA.CuArray
else
    const transfer = identity
end

const BATCHES = 11
const STEPS = 1024
const STEP = 1.0f0/1024
const N = 16

@kernel function advance!(x, v, a, h)
    i = @index(Global, Linear)
    @inbounds begin
        v[i] += h*a[i]
        x[i] += h*v[i]
    end
end

function measure(name, step!::F, backend) where {F}
    step!()
    KernelAbstractions.synchronize(backend)
    bytes = @allocated step!()
    KernelAbstractions.synchronize(backend)
    times = Float64[]
    for _ in 1:BATCHES
        elapsed = @elapsed begin
            for _ in 1:STEPS
                step!()
            end
            KernelAbstractions.synchronize(backend)
        end
        push!(times, elapsed*1e9/STEPS)
    end
    median = sort!(times)[(BATCHES+1)÷2]
    println(rpad(name, 22), "warm_ns_per_step=", round(Int, median), "   host_bytes=", bytes)
end

function run_layout(layout, pack::F) where {F}
    points(v) = pack(transfer(fill(v, N)))
    x, v, a = points(Vec3f(0)), points(Vec3f(1, 0, 0)), points(Vec3f(0))
    backend = KernelAbstractions.get_backend(x)
    args = (x, v, a, STEP)
    command = Launch(advance!; dim=N, inputs=args)
    println(layout, " on ", backend)
    measure("launch!", () -> launch!(advance!; dim=N, inputs=args), backend)
    measure("launch!(command)", () -> launch!(command), backend)
    measure("integrate_particles!", () -> integrate_particles!(x, v, a, STEP), backend)
    n = 3*(BATCHES*STEPS+2)
    @assert all(==(Vec3f(n*STEP, 0, 0)), Array(x))
    @assert all(==(Vec3f(1, 0, 0)), Array(v))
end

println("Julia ", VERSION, "   KernelAbstractions ", pkgversion(KernelAbstractions),
    "   threads ", Threads.nthreads())
println(N, " particles, ", BATCHES, " batches of ", STEPS, " steps")
run_layout("AoS", identity)
run_layout("SoA", Vec3SoA)
