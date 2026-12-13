# Matrix-free Dirichlet solve on a square with the five-point stencil.
using JWarp
include("backend.jl")

@kernel function negative_laplacian!(out, u, n)
    i, j = @index(Global, NTuple)
    k = i + (j-1)*n
    @inbounds begin
        value = 4u[k]
        i > 1 && (value -= u[k-1])
        i < n && (value -= u[k+1])
        j > 1 && (value -= u[k-n])
        j < n && (value -= u[k+n])
        out[k] = value
    end
end

function poisson(n=48)
    h = 1/(n+1)
    # For -Δu = f and u = sin(πx)sin(πy), f = 2π²u.
    exact = vec([sinpi(i*h)*sinpi(j*h) for i in 1:n, j in 1:n])
    rhs = to_device((2pi^2*h^2) .* exact)
    u = to_device(zeros(n*n))
    apply!(out, input) = launch!(negative_laplacian!, out, input, n;
        ndrange=(n, n), workgroupsize=(16, 16))
    status = cg!(u, apply!, rhs; tol=1e-9)
    @assert status.converged
    error = maximum(abs, Array(u)-exact)
    @assert error < h^2
    println("iterations = ", status.iterations, "   maximum discretization error = ", error)
end

poisson()
