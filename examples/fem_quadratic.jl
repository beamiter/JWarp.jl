# Solve -Δu = 2π² sin(πx) sin(πy) on the unit square with zero boundary
# values. Measure both displacement and gradient errors inside each cell.
module QuadraticPoisson

using JWarp
include("unit_square.jl")

@kernel function source!(out, space)
    i = @index(Global, Linear)
    @inbounds begin
        p = fem_node_position(space, i)
        out[i] = 2pi^2 * sinpi(p.x) * sinpi(p.y)
    end
end

# Map a four-point Gauss rule in each coordinate of the unit square to
# the reference triangle. The Jacobian of the map is 1-r.
@kernel function squared_errors!(out, space, field)
    cell = @index(Global, Linear)
    @inbounds begin
        nodes = (0.06943184420297371, 0.33000947820757187,
            0.6699905217924281, 0.9305681557970262)
        weights = (0.1739274225687269, 0.3260725774312731,
            0.3260725774312731, 0.1739274225687269)
        area, _ = fem_cell_geometry(space, cell)
        ids = space.cells[cell]
        a = fem_node_position(space, ids[1])
        b = fem_node_position(space, ids[2])
        c = fem_node_position(space, ids[3])
        integral = zero(Vec2d)
        for i in 1:4, j in 1:4
            r, t = nodes[i], nodes[j]
            coords = ((1-r)*(1-t), r, (1-r)*t)
            p = coords[1]*a + coords[2]*b + coords[3]*c
            sx, sy = sinpi(p.x), sinpi(p.y)
            exact = sx*sy
            gradient = Vec3d(pi*cospi(p.x)*sy, pi*sx*cospi(p.y), 0)
            e = fem_value(space, field, cell, coords) - exact
            de = fem_gradient(space, field, cell, coords) - gradient
            integral += (1-r)*weights[i]*weights[j]*Vec2d(e^2, dot(de, de))
        end
        out[cell] = (2area)*integral
    end
end

function solve(to, n)
    points, cells, _ = unit_square(n)
    space = P2Space(to(points), to(cells))
    source = similar(space.starts, Float64, fem_dof_count(space))
    launch!(source!, source, space)
    stiffness = fem_assemble(space)
    mass = fem_assemble(space; diffusion=0, mass=1)
    rhs = mass*source
    fem_dirichlet!(stiffness, rhs, space, fem_boundary_mask(space))
    u = fill!(similar(source), 0.0)
    status = cg!(u, stiffness, rhs; M=jacobi_preconditioner(stiffness), tol=1e-11)
    status.converged || error("CG failed with $(status.reason)")
    errors = similar(u, Vec2d, length(space))
    launch!(squared_errors!, errors, space, u)
    l2, h1 = array_sum(errors)
    return (; n, dofs=length(u), status.iterations, l2=sqrt(l2), h1=sqrt(h1))
end

function convergence(to, sizes=(4, 8, 16, 32))
    runs = [solve(to, n) for n in sizes]
    rates = map(2:length(runs)) do i
        a, b = runs[i-1], runs[i]
        scale = log(b.n/a.n)
        (l2=log(a.l2/b.l2)/scale, h1=log(a.h1/b.h1)/scale)
    end
    return runs, rates
end

if abspath(PROGRAM_FILE) == @__FILE__
    include("backend.jl")
    runs, rates = convergence(to_device)
    for (i, run) in pairs(runs)
        println(run.n, " × ", run.n, ", ", run.dofs, " nodes, ", run.iterations,
            " CG iterations, L² error = ", run.l2, ", H¹ seminorm error = ", run.h1)
        if i > 1
            println("    orders = ", round(rates[i-1].l2; digits=3), ", ",
                round(rates[i-1].h1; digits=3))
        end
    end
    @assert last(rates).l2 > 2.9 && last(rates).h1 > 1.9
end

end # module QuadraticPoisson
