# Infer the amplitude of a source from a measured steady-state field.
# Replay uses the adjoint linear system and requires no compiler AD package.
using JWarp
include("backend.jl")
include("unit_square.jl")

function fit_source(n=8)
    points, cells, boundary = unit_square(n)
    space = P1Space(to_device(points), cells)
    a = fem_assemble(space; diffusion=0.1, mass=1)
    mass = fem_assemble(space; diffusion=0, mass=1)
    load = mass * to_device([sinpi(p.x)*sinpi(p.y) for p in points])
    fem_dirichlet!(a, load, space, to_device(boundary))
    count = length(points)
    source = bsr_from_triplets(count, 1, 1:count, ones(Int, count), load)
    unit = solve_spd!(similar(load), a, load; tol=1e-10, jacobi=true)
    # Synthetic observations at a known source strength.
    target = 1.75 .* unit
    amplitude = to_device([0.0])
    optimizer = SGD(amplitude; lr=0.8/array_inner(unit, unit))
    tape = Tape()
    b, field = similar(load), similar(load)
    for iteration in 1:8
        reset!(tape)
        record!(tape) do
            bsr_mv!(b, source, amplitude)
            solve_spd!(field, a, b; tol=1e-10, jacobi=true)
        end
        residual = field .- target
        backward!(tape, field; seed=residual)
        step!(optimizer, tape)
        println("iteration ", iteration, "   loss = ", array_inner(residual, residual)/2)
    end
    fitted = only(Array(amplitude))
    println("estimated amplitude = ", fitted)
    @assert abs(fitted-1.75) < 1e-5
end

fit_source()
