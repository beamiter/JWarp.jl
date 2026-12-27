# All samples exclude the first launch, and include one synchronization
# per batch. Host allocations refer to a single warmed invocation.
function sample_batch(step!::F, backend, name, reps) where {F}
    step!()
    KernelAbstractions.synchronize(backend)
    bytes = @allocated step!()
    KernelAbstractions.synchronize(backend)
    samples = Float64[]
    for _ in 1:7
        t = @elapsed begin
            for _ in 1:reps
                step!()
            end
            KernelAbstractions.synchronize(backend)
        end
        push!(samples, 1e6*t/reps)
    end
    println(rpad(name, 19), "median_us=", round(sort!(samples)[4]; digits=2),
        "  host_bytes=", bytes)
end
