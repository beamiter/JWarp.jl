# The same tape samples the field, moves the edge midpoints and assembles
# a nonsymmetric tensor form. This exercises all routes into shared vertices.
function _p2_derivatives(to, T, cells, ref, xyz, space, coords, u)
    V, K = Vec3{T}, Mat33{T}
    points = space.geometry.points
    n, m = length(u), length(cells)
    materials = [K(2, 0.1, 0.4, -0.5, 1, 0.3, 0.2, 0.1, 2), K(1, -0.3, 0.1, 0.1, 3, 0, 0.2, 0.5, 1)]
    masses = T[0.4, 0.7]
    field, k, rho = to(copy(u)), to(copy(materials)), to(copy(masses))
    tape = Tape()
    nodes = fem_node_positions(space; tape)
    values = fem_value!(similar(field, m), space, field; barycentric=coords, tape)
    @test tape_bytes(tape) == 0
    grads = fem_gradient!(similar(nodes, m), space, field; barycentric=coords, tape)
    a = fem_assemble(space; diffusion=k, mass=rho, tape)
    @test tape_bytes(tape) == 2sizeof(xyz)+sizeof(u)+sizeof(materials)+sizeof(masses)

    dx = [V(sin(i), cos(i), i/7)/3 for i in eachindex(xyz)]
    du = T[sin(2i)/3 for i in eachindex(u)]
    dk = [K(ntuple(i -> T(cos(i+j)/7), 9)) for j in 1:m]
    drho = T[-0.1, 0.2]
    base = (Vec3d.(xyz), Float64.(u), Mat33d.(materials), Float64.(masses))
    dirs = (Vec3d.(dx), Float64.(du), Mat33d.(dk), Float64.(drho))
    function sample(h, active=0)
        x, f, material, mass = ntuple(4) do i
            active in (0, i) ? base[i] .+ h .* dirs[i] : base[i]
        end
        return _p2_reference(ref, x, cells, f, coords, material, mass)
    end
    ref0 = sample(0)
    tol = T == Float32 ? 3e-5 : 2e-11
    @test Array(nodes) ≈ ref0.nodes atol=tol
    @test Array(values) ≈ ref0.values atol=tol
    @test Array(grads) ≈ ref0.gradients atol=tol
    @test _fem_dense(a) ≈ ref0.matrix atol=tol
    @test norm(ref0.matrix-transpose(ref0.matrix)) > 1e-3 || length(first(cells)) == 2

    # Replay must use the recorded geometry, samples and coefficients.
    fill!(points, V(0))
    fill!(field, zero(T))
    fill!(k, zero(K))
    fill!(rho, zero(T))
    h = 1e-5
    plus, minus = sample(h), sample(-h)
    inputs = (points, field, k, rho)
    directions = (dx, du, dk, drho)
    seeds = map((x, d) -> x=>to(d), inputs, directions)
    tol = T == Float32 ? 8e-5 : 3e-8
    for (out, name) in ((nodes, :nodes), (values, :values), (grads, :gradients), (a.values, :matrix))
        tangent = jvp(tape, out, seeds...)
        result = name == :matrix ?
            _fem_dense(BSRMatrix(n, n, a.offsets, a.columns, tangent)) : Array(tangent)
        numerical = (getproperty(plus, name)-getproperty(minus, name))/(2h)
        @test result ≈ numerical atol=tol rtol=tol
    end

    sn = [V(i/10, sin(i), cos(i)) for i in 1:n]
    sv = T[0.2, -0.3]
    sg = [V(0.1, -1, 0.2), V(1, 0.5, -0.7)]
    weights = T[sin(2i+j) for i in 1:n, j in 1:n]
    offsets, columns = Array(a.offsets), Array(a.columns)
    sa = T[weights[i, columns[q]] for i in 1:n for q in offsets[i]:(offsets[i+1]-1)]
    backward!(tape, nodes=>to(sn), values=>to(sv), grads=>to(sg), a.values=>to(sa))
    objective(r) = dot(sn, r.nodes)+dot(sv, r.values)+dot(sg, r.gradients)+dot(weights, r.matrix)
    for i in 1:4
        adjoint = Array(gradient(tape, inputs[i]))
        fd = (objective(sample(h, i))-objective(sample(-h, i)))/(2h)
        @test dot(adjoint, directions[i]) ≈ fd atol=tol rtol=tol
    end
    @test sum(Array(gradient(tape, points))) ≈ sum(sn) atol=tol
    for out in (nodes, values, grads, a.values)
        @test all(iszero, Array(gradient(tape, out)))
    end
end

function _p2_dirichlet(to)
    V = Vec3d
    xyz = V[V(0), V(1, 0, 0), V(1, 1, 0), V(0, 1, 0), V(0.5, 0.5, 0)]
    cells = [(1, 2, 5), (2, 3, 5), (3, 4, 5), (4, 1, 5)]
    points = to(copy(xyz))
    space = P2Space(Mesh(points, cells))
    @test space.geometry.points === points
    trace = fem_boundary(space)
    @test trace.edges === space.edges
    @test length(trace) == 4
    n = fem_dof_count(space)
    @test n == fem_dof_count(trace) == 13
    ref = _p2_reference_mesh(length(xyz), cells)
    fixed = vcat(Bool[1, 1, 1, 1, 0], [b != 5 for (a, b) in ref.edges])
    mask = fem_boundary_mask(space)
    @test Array(mask) == fixed
    surface_mass = _fem_dense(fem_assemble(trace; diffusion=0, mass=1))
    @test vec(sum(surface_mass; dims=2)) ≈ [fixed[i]*(i <= 5 ? 1/3 : 2/3) for i in 1:n]
    # The harmonic polynomial is represented exactly, including all
    # interior edge midpoints and the vertex at the centre.
    exact = [1+x.x^2-x.y^2+2x.x*x.y+3x.x-4x.y for x in Array(fem_node_positions(space))]
    prescribed = to(copy(exact))
    k = to(ones(length(cells)))
    rhs = to(zeros(n))
    solution = similar(rhs)
    tape = Tape()
    a = fem_assemble(space; diffusion=k, tape)
    fem_dirichlet!(a, rhs, space, mask, prescribed; tape)
    solve_spd!(solution, a, rhs; tol=1e-12, jacobi=true, tape)
    @test Array(solution) ≈ exact atol=1e-11

    dx = [V(i/10, cos(i), sin(i))/4 for i in eachindex(xyz)]
    dk = [0.1, -0.5, 0.3, 0.4]
    db = [sin(i)/3 for i in 1:n]
    dp = [cos(2i)/5 for i in 1:n]
    function dense_solution(h)
        material = 1 .+ h .* dk
        m = _p2_reference(ref, xyz .+ h .* dx, cells, exact, (1/3, 1/3, 1/3),
            material, zeros(length(cells))).matrix
        x = exact .+ h .* dp
        free = .!fixed
        x[free] = m[free, free] \ (h*db[free] - m[free, fixed]*x[fixed])
        return x
    end
    numerical = (dense_solution(1e-5)-dense_solution(-1e-5))/2e-5
    tangent = jvp(tape, solution, points=>to(dx), k=>to(dk), rhs=>to(db), prescribed=>to(dp))
    @test Array(tangent) ≈ numerical atol=2e-8
    seed = [sin(i/3) for i in 1:n]
    backward!(tape, solution; seed=to(seed))
    inputs = ((points, dx), (k, dk), (rhs, db), (prescribed, dp))
    contraction = sum(dot(Array(gradient(tape, x)), d) for (x, d) in inputs)
    @test contraction ≈ dot(seed, numerical) atol=2e-8
    @test all(iszero, Array(gradient(tape, rhs))[fixed])
    @test all(iszero, Array(gradient(tape, prescribed))[.!fixed])
end
