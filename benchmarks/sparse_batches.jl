# Run in the CPU project or pass --cuda in an environment with CUDA and
# KernelAbstractions. The paired Python benchmark uses the same dimensions.
using JWarp
import KernelAbstractions
include("../examples/backend.jl")
include("sample_batch.jl")

function sparse_batches(n, nrhs, repeats)
    # Dyadic entries let us check the product exactly before solving.
    exact = Float32[(mod(37i + 19j + 3i*j, 127)-63)/64 for i in 0:n-1, j in 0:nrhs-1]
    rhs = 4exact
    rhs[2:end, :] .-= exact[1:end-1, :]
    rhs[1:end-1, :] .-= exact[2:end, :]
    a = bsr_from_triplets(n, n, [1:n; 2:n; 1:n-1], [1:n; 1:n-1; 2:n],
        to_device([fill(4.0f0, n); fill(-1.0f0, 2n-2)]))
    x, b = to_device(copy(exact)), to_device(rhs)
    out = similar(b)
    backend = KernelAbstractions.get_backend(x)
    println("backend=", backend, "  rows=", n, "  nrhs=", nrhs, "  repeats=", repeats)
    for algorithm in (:auto, :columns, :loop)
        sample_batch(backend, "bsr_mv! $algorithm", repeats) do
            bsr_mv!(out, a, x; algorithm)
        end
        @assert Array(out) == rhs
    end
    s = KrylovSolve(a; nrhs, method=:cg, tol=1e-5, maxiter=32, residual=:fresh)
    sample_batch(backend, "KrylovSolve cg", repeats) do
        solve!(out, s, b)
    end
    @assert all(Array(s.converged)) && Array(s.stats)[3] == 0
    @assert maximum(abs, Array(out) - exact) < 1e-4
    println("maximum relative residual = ", maximum(Array(s.relative_residual)))
end

println("Julia ", VERSION, "  KernelAbstractions ", pkgversion(KernelAbstractions),
    "  threads=", Threads.nthreads())
sparse_batches(63, 2, 128)
sparse_batches(1025, 64, 16)
sparse_batches(32769, 4, 8)
