# Solve a one-dimensional heat equation for four initial temperatures.
# Run on CPU, or add --cuda in an environment containing CUDA and JWarp.
using JWarp
include("backend.jl")

function batched_diffusion(n=127, steps=12, r=0.25)
    # Backward Euler with homogeneous Dirichlet boundaries. r = κ Δt / Δx².
    modes = (1, 3, 5, 11)
    u0 = [sinpi(i*m/(n+1)) for i in 1:n, m in modes]
    spectrum = [4sinpi(m/(2(n+1)))^2 for m in modes]
    rows = [1:n; 2:n; 1:n-1]
    cols = [1:n; 1:n-1; 2:n]
    laplace = [fill(2.0, n); fill(-1.0, 2n-2)]
    values = r*laplace
    values[1:n] .+= 1
    coeffs = to_device(values)
    plan = BSRAssemblyPlan(n, n, to_device(Int32.(rows)), to_device(Int32.(cols)))
    a = bsr_from_triplets(plan, coeffs)
    u = to_device(copy(u0))
    solver = KrylovSolve(a; nrhs=length(modes), tol=1e-10, residual=:fresh)
    for _ in 1:steps
        solve!(u, solver, u; x0=u)
    end
    stats = Array(solver.stats)
    @assert stats[3] == 0 && stats[4] == steps*length(modes)
    exact = u0 ./ transpose((1 .+ r*spectrum).^steps)
    @assert isapprox(Array(u), exact; rtol=2e-9)
    println("Solved ", stats[4], " systems. Maximum iterations per system = ", stats[2])

    # Differentiate the squared norm after one step through the equation.
    # All four columns contribute to the derivative of the same operator.
    rhs, out = to_device(u0), similar(u)
    energy = similar(coeffs, 1)
    tape = Tape()
    record!(tape) do
        bsr_assemble!(a, plan, coeffs)
        solve_spd!(out, a, rhs; tol=1e-10)
        array_inner!(energy, out, out)
    end
    backward!(tape, energy)
    denergy = dot(Array(gradient(tape, coeffs)), laplace)
    analytic = -(n+1)*sum(d -> d/(1+r*d)^3, spectrum)
    @assert isapprox(denergy, analytic; rtol=1e-8)
    println("d‖u₁‖²/dr = ", denergy, "   analytic = ", analytic)
end

batched_diffusion()
