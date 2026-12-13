# Solve -Δu = 2π² sin(πx) sin(πy) on the unit square with zero boundary data.
# The continuous solution is sin(πx) sin(πy). Compare two mesh resolutions.
using JWarp
include("backend.jl")
include("unit_square.jl")

function poisson_error(n)
    points, cells, _ = unit_square(n)
    space = P1Space(to_device(points), to_device(cells))
    exact = [sinpi(p.x)*sinpi(p.y) for p in points]
    stiffness = fem_assemble(space)
    mass = fem_assemble(space; diffusion=0, mass=1)
    rhs = mass * to_device((2pi^2) .* exact)
    fem_dirichlet!(stiffness, rhs, space, fem_boundary_mask(space))
    x = to_device(zeros(length(points)))
    status = cg!(x, stiffness, rhs; M=jacobi_preconditioner(stiffness), tol=1e-10)
    @assert status.converged
    err = maximum(abs, Array(x)-exact)
    println(length(cells), " triangles, ", status.iterations, " CG iterations, max error = ", err)
    return err
end

coarse = poisson_error(16)
fine = poisson_error(32)
@assert fine < 0.3*coarse && fine < 0.004
