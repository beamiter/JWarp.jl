# Recover two diffusion coefficients from a field on the unit square.
# The P1 assembly, boundary elimination and implicit solve all participate
# in the same derivative. No compiler AD dependency is needed.
using JWarp
include("backend.jl")
include("unit_square.jl")

function fit_material(n=8)
    points, cells, boundary = unit_square(n)
    space = P1Space(to_device(points), cells)
    # Each triangle takes its coefficient from the left or right material.
    regions = [sum(points[i].x for i in cell) < 1.5 ? 1 : 2 for cell in cells]
    selector = bsr_from_triplets(length(cells), 2, 1:length(cells), regions,
        to_device(ones(length(cells))))
    diffusion = to_device(zeros(length(cells)))
    fixed = to_device(boundary)
    mass = fem_assemble(space; diffusion=0, mass=1)
    load = mass * to_device([1+p.x for p in points])
    a = fem_assemble(space)
    b, x = similar(load), similar(load)
    function simulate!(parameters)
        bsr_mv!(diffusion, selector, parameters)
        fem_assemble!(a, space; diffusion)
        fem_dirichlet!(a, b, space, fixed)
        solve_spd!(x, a, b; jacobi=true, tol=1e-11)
    end
    known = [0.55, 1.8]
    copyto!(b, load)
    target = copy(simulate!(to_device(known)))

    estimate = [1.0, 1.0]
    parameters = to_device(copy(estimate))
    e1, e2 = to_device([1.0, 0.0]), to_device([0.0, 1.0])
    tape = Tape()
    for iteration in 1:10
        reset!(tape)
        copyto!(parameters, estimate)
        copyto!(b, load)
        record!(tape) do
            simulate!(parameters)
        end
        residual = x .- target
        loss = array_inner(residual, residual)/2
        println("iteration ", iteration, "   diffusion = ", estimate, "   loss = ", loss)
        loss < 1e-20 && break
        # Two Jacobian columns give a small Gauss-Newton system. Use the
        # reverse pass for the gradient and limit the step to stay positive.
        j1 = jvp(tape, x, parameters=>e1)
        j2 = jvp(tape, x, parameters=>e2)
        backward!(tape, x; seed=residual)
        g = Array(gradient(tape, parameters))
        p, q, r = array_inner(j1, j1), array_inner(j1, j2), array_inner(j2, j2)
        step = [p q; q r] \ g
        estimate .-= step ./ max(1.0, 2maximum(abs, step ./ estimate))
    end
    @assert maximum(abs, estimate - known) < 1e-7
end

fit_material()
