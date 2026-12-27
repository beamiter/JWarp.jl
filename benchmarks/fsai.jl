# Run on CPU or pass --cuda. Compare with fsai_warp.py on the same device.
using JWarp
import KernelAbstractions
include("../examples/backend.jl")
include("sample_batch.jl")

function fsai_benchmark(n, width)
    # One-dimensional screened Poisson equation with homogeneous endpoints.
    # Diagonal and load entries are dyadic, including after the shift.
    i = 1:n
    a = bsr_from_triplets(n, n, [i; 2:n; 1:n-1], [i; 1:n-1; 2:n],
        to_device([fill(17f0,n); fill(-8f0,2n-2)]))
    opts = (; max_row_size=width, kap_tolerance=0.0, reuse_pattern=true)
    backend = KernelAbstractions.get_backend(a)
    println("backend=", backend, "  rows=", n, "  max_row_size=", width)
    sample_batch(backend, "build", 1) do
        FSAI(a; opts...)
    end
    m = FSAI(a; opts...)
    # Refit the same pattern for a changed reaction coefficient.
    @views a.values[1:3:end] .= 18f0
    sample_batch(backend, "checked refit", 4) do
        fsai_update!(m)
    end
    @assert all(iszero, Array(m.update_status))
    @assert bsr_nnz(m.G) == n*width - width*(width-1)÷2
    exact = Float32[(37j%127-63)/64 for j in 0:n-1]
    rhs = 18exact
    rhs[1:end-1] .-= 8 .* exact[2:end]
    rhs[2:end] .-= 8 .* exact[1:end-1]
    b = to_device(rhs)
    out = similar(b)
    @assert Array(a*to_device(exact)) == rhs
    sample_batch(backend, "apply", 16) do
        fsai_apply!(out, m, b)
    end
    println("factor entries=", bsr_nnz(m.G), "  max applied magnitude=", maximum(abs, Array(out)))
    for (name, M) in (("cg", nothing), ("cg with FSAI", m))
        plan = KrylovSolve(a; M, tol=1e-5, maxiter=96, residual=:fresh)
        sample_batch(backend, name, 4) do
            solve!(out, plan, b)
        end
        @assert only(Array(plan.converged)) && Array(plan.stats)[3] == 0
        @assert maximum(abs, Array(out) - exact) < 5e-4
        println("  relative residual=", only(Array(plan.relative_residual)))
    end
end

println("Julia ", VERSION, "  KernelAbstractions ", pkgversion(KernelAbstractions),
    "  threads=", Threads.nthreads())
fsai_benchmark(1023, 8)
fsai_benchmark(4095, 12)
