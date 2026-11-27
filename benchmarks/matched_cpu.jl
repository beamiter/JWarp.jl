# Measure the public particle integration API using resident CPU arrays.
using JWarp
using Statistics
import KernelAbstractions

Threads.nthreads(:default) == 1 || error("run with --threads=1")
const SAMPLES = 15

function measure(::Type{T}, n, repeats) where {T}
    dt = T(1 / 64)
    initial_p = Vec3{T}(1, -2, 3)
    initial_v = Vec3{T}(2, -1, 0)
    acceleration = Vec3{T}(1, 2, -1)
    p, v, a = fill(initial_p, n), fill(initial_v, n), fill(acceleration, n)
    integrate_particles!(p, v, a, dt; workgroupsize=256, sync=true)
    elapsed = Vector{Float64}(undef, SAMPLES)
    for sample in eachindex(elapsed)
        fill!(p, initial_p)
        fill!(v, initial_v)
        start = time_ns()
        for _ in 1:repeats
            integrate_particles!(p, v, a, dt; workgroupsize=256, sync=true)
        end
        elapsed[sample] = (time_ns() - start) / (1000 * repeats)
        expected_p = initial_p + initial_v * (repeats * dt) +
                     acceleration * (T(repeats * (repeats + 1) ÷ 2) * dt * dt)
        expected_v = initial_v + acceleration * (repeats * dt)
        all(==(expected_p), p) && all(==(expected_v), v) || error("incorrect result")
    end
    println(join((T, n, repeats, SAMPLES, median(elapsed), minimum(elapsed),
                  maximum(elapsed)), ','))
end

println("# Julia ", VERSION, ", KA ", pkgversion(KernelAbstractions),
        ", threads=", Threads.nthreads(:default), ", CPU=", Sys.CPU_NAME)
println("dtype,particles,steps_per_sample,samples,median_us,min_us,max_us")
for T in (Float32, Float64), (n, repeats) in ((255, 128), (256, 128), (257, 128),
                                          (65536, 8), (1000000, 3))
    measure(T, n, repeats)
end
