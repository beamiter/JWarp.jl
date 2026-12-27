# Reuse a sparse inverse for three changing reaction-diffusion operators.
# Run on CPU, or add --cuda in a project containing JWarp and CUDA.
using JWarp
include("backend.jl")

@kernel function diffusion_entries!(values, offsets, columns, diffusivity)
    i = @index(Global, Linear)
    @inbounds for k in offsets[i]:(offsets[i+1]-1)
        values[k] = columns[k] == i ? 1 + 2diffusivity : -diffusivity
    end
end

function inverse_diffusion(n=1023, loads=4)
    rows, cols = [1:n; 2:n; 1:n-1], [1:n; 1:n-1; 2:n]
    # The sparsity is known before the coefficients are available.
    a = bsr_from_triplets(n, n, rows, cols, to_device(zeros(3n-2)))
    m = FSAI(a; max_row_size=12, kap_tolerance=0, reuse_pattern=true,
        defer_pattern=true, factor_dtype=Float32)
    opts = (; nrhs=loads, tol=1e-8, maxiter=300, residual=:fresh)
    baseline = KrylovSolve(a; opts...)
    preconditioned = KrylovSolve(a; M=m, opts...)
    truth = [sin(i*j/37) + 0.125cos(0.13i*i*j) for i in 1:n, j in 1:loads]
    exact = to_device(truth)
    b, x = similar(exact), similar(exact)
    for kappa in (8.0, 16.0, 12.0)
        launch!(diffusion_entries!, a.values, a.offsets, a.columns, kappa; ndrange=n)
        bsr_mv!(b, a, exact)
        fsai_update!(m)
        @assert only(Array(m.pattern_ready)) == 1
        @assert all(iszero, Array(m.update_status))
        iters = map((baseline, preconditioned)) do solver
            solve!(x, solver, b)
            @assert all(Array(solver.converged))
            @assert isapprox(Array(x), truth; rtol=2e-6)
            maximum(Array(solver.iterations))
        end
        @assert iters[2] < iters[1]
        println("Diffusivity ", kappa, ", maximum iterations without FSAI ", iters[1],
            ", with FSAI ", iters[2], ", factor entries ", bsr_nnz(m.G))
    end
end

inverse_diffusion()
