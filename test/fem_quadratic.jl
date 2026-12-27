include("fem_quadratic_reference.jl")
include("fem_quadratic_ad.jl")
include("../examples/fem_quadratic.jl")

@kernel function _p2_geometry_samples!(measures, basis, s, coords)
    cell = @index(Global, Linear)
    @inbounds measures[cell], basis[cell] = fem_cell_geometry(s, cell, coords)
end

function _p2_case(to, T, cells)
    V = Vec3{T}
    N = length(first(cells))
    M = N*(N+1)÷2
    xyz = V[V(0), V(1, 0, 0.25), V(0.125, 1, -0.125),
        V(0.25, 0.25, 1), V(0.125, 0, -0.75)][1:N+1]
    ref = _p2_reference_mesh(length(xyz), cells)
    source = to([map(i -> i-1, c) for c in cells])
    s = P2Space(to(copy(xyz)), source; index_base=0)
    fill!(source, ntuple(_ -> 0, N))
    n = fem_dof_count(s)
    @test length(s) == length(cells)
    @test n == length(xyz)+length(ref.edges)
    @test length(s.incident) == M*length(cells)
    @test Array(s.edges) == ref.edges
    @test Array(s.cells) == Tuple.(ref.ids)
    ids = reduce(vcat, ref.ids)
    @test Array(s.incident) == sortperm(ids) .- 1
    @test Array(s.starts) == [1+count(<(i), ids) for i in 1:n+1]
    columns, offsets = Array(s.columns), Array(s.offsets)
    for i in 1:n
        row = sort!(unique([j for cell in ref.ids if i in cell for j in cell]))
        @test columns[offsets[i]:offsets[i+1]-1] == row
    end

    # Cardinal samples at all local nodes, including a shared midpoint.
    u = T[sin(i/3)+cos(i) for i in 1:n]
    field = to(copy(u))
    values = similar(field, length(cells))
    for (j, x) in enumerate(eachcol(ref.local_nodes))
        coords = (1-sum(x), Tuple(x)...)
        fem_value!(values, s, field; barycentric=coords)
        @test Array(values) == [u[c[j]] for c in ref.ids]
    end
    coords = ntuple(i -> T(i/sum(1:N)), N)
    gradients = similar(field, V, length(cells))
    fem_gradient!(gradients, s, to(ones(T, n)))
    @test all(iszero, Array(gradients))
    @test_throws DimensionMismatch fem_value!(values, s, field; barycentric=(1,))
    @test_throws DimensionMismatch fem_gradient!(gradients, s, to(T[1]))
    @test_throws ArgumentError fem_gradient!(gradients, s, field; barycentric=ntuple(_ -> 0, N))
    @test_throws ArgumentError fem_value!(values, s, field; barycentric=ntuple(_ -> NaN, N))
    @test_throws DimensionMismatch fem_node_positions!(gradients, s)
    @test_throws ArgumentError fem_value!(view(field, 1:length(cells)), s, field)

    m = length(cells)
    measures = similar(field, m)
    basis = similar(field, NTuple{M,V}, m)
    launch!(_p2_geometry_samples!, measures, basis, s, coords)
    _, deriv = _p2_cardinals(ref.coeffs, Float64[coords[i] for i in 2:N])
    tol = T == Float32 ? 3e-5 : 2e-11
    for (cell, c) in enumerate(cells)
        edges = hcat((collect(Vec3d(xyz[i])-Vec3d(xyz[c[1]])) for i in c[2:end])...)
        gram = transpose(edges)*edges
        @test Array(measures)[cell] ≈ sqrt(det(gram))/factorial(N-1) atol=tol
        observed = hcat(collect.(Array(basis)[cell])...)
        @test observed ≈ (edges/gram)*deriv atol=tol
    end
    expected(k, rho) = _p2_reference(ref, Vec3d.(xyz), cells, Float64.(u), coords, k, rho).matrix
    stiffness = expected(ones(m), zeros(m))
    mass = expected(zeros(m), ones(m))
    a = fem_assemble(s)
    @test _fem_dense(a) ≈ stiffness atol=tol
    @test norm(_fem_dense(a)*ones(n)) < tol
    @test fem_assemble!(a, s; diffusion=0, mass=1) === a
    @test _fem_dense(a) ≈ mass atol=tol
    @test LinearAlgebra.isposdef(LinearAlgebra.Symmetric(_fem_dense(a)))
    fem_assemble!(a, s; diffusion=0, mass=1, lumped=true)
    @test _fem_dense(a) ≈ LinearAlgebra.Diagonal(vec(sum(mass; dims=2))) atol=tol
    vertex_mass = diag(_fem_dense(a))[1:length(xyz)]
    @test N == 2 ? all(>(0), vertex_mass) : N == 3 ?
        all(iszero, vertex_mass) : all(<(0), vertex_mass)
    @test_throws DimensionMismatch fem_assemble!(a, s; diffusion=to(T[1]))
    @test_throws ArgumentError fem_assemble!(a, s.geometry)
    _p2_derivatives(to, T, cells, ref, xyz, s, coords, u)
end

function _p2_octahedron(to)
    # The two poles are boundary vertices. Their connecting edge crosses
    # the interior and is shared by all four tetrahedra.
    V = Vec3d
    xyz = V[V(0, 0, -1), V(0, 0, 1), V(1, 0, 0), V(0, 1, 0), V(-1, 0, 0), V(0, -1, 0)]
    cells = [(1, 2, 3, 4), (1, 2, 4, 5), (1, 2, 5, 6), (1, 2, 6, 3)]
    p1 = P1Space(to(xyz), to(cells))
    s = P2Space(p1)
    @test s.geometry === p1
    @test fem_dof_count(s) == 19
    @test first(Array(s.edges)) == (1, 2)
    @test all(c -> c[5] == 7, Array(s.cells))
    mask = Array(fem_boundary_mask(s))
    @test findall(!, mask) == [7]
    surface = fem_boundary(s)
    @test length(surface) == 8
    @test surface.edges === s.edges
    @test fem_dof_count(surface) == 19
    sides = Array(surface.cells)
    @test all(side -> 7 ∉ side, sides)
    @test all(i -> count(side -> i in side, sides) == 2, 8:19)
    @test all(iszero, Array(fem_boundary_mask(surface)))
    @test isempty(fem_boundary(surface).cells)
    surface_mass = _fem_dense(fem_assemble(surface; diffusion=0, mass=1))
    @test sum(surface_mass) ≈ 4sqrt(3)
    @test vec(sum(surface_mass; dims=2)) ≈ vcat(zeros(7), fill(sqrt(3)/3, 12)) atol=1e-14
    @test sum(Array(fem_assemble(s; diffusion=0, mass=1).values)) ≈ 4/3
end

function _p2_degenerate(to)
    V = Vec3f
    empty = P2Space(to(V[]), to(NTuple{3,Int}[]))
    @test fem_dof_count(empty) == 0
    @test isempty(fem_node_positions(empty))
    @test isempty(fem_boundary_mask(empty))
    @test Array(fem_boundary(empty).offsets) == [1]
    @test size(fem_assemble(empty)) == (0, 0)
    points = to([V(0), V(1, 0, 0), V(2, 0, 0)])
    isolated = P2Space(points, to(NTuple{3,Int}[]))
    a = fem_assemble(isolated)
    rhs = to(zeros(Float32, 3))
    fem_dirichlet!(a, rhs, isolated, to(fill(true, 3)), 2)
    @test Array(rhs) == fill(2f0, 3)
    @test _fem_dense(a) == Matrix{Float32}(LinearAlgebra.I, 3, 3)
    repeated = P2Space(points, to([(1, 1, 2)]))
    @test_throws ArgumentError fem_boundary(repeated)
    @test_throws ArgumentError fem_boundary_mask(repeated)
    @test_throws ArgumentError P2Space(points, to([(1, 2, 4)]))
    collapsed = P2Space(points, to([(1, 2, 3)]))
    tape = Tape()
    a = fem_assemble(collapsed; mass=1, tape)
    @test all(iszero, Array(a.values))
    grad = fem_gradient!(similar(points, 1), collapsed, to(Float32.(1:6)); tape)
    @test all(iszero, Array(grad))
    backward!(tape, a.values=>1f0, grad=>V(1))
    @test all(iszero, Array(gradient(tape, points)))

    # Midpoints follow moving geometry without changing topology.
    soa = Vec3SoA(copy(points))
    space = P2Space(soa, [(1, 2, 3)])
    out = Vec3SoA(to(fill(V(0), 6)))
    reset!(tape)
    fem_node_positions!(out, space; tape)
    @test Array(out) == [V(x, 0, 0) for x in (0, 1, 2, 0.5, 1, 1.5)]
    backward!(tape, out; seed=V(1))
    @test Array(gradient(tape, soa)) == fill(V(2), 3)
    @test Array(jvp(tape, out, soa=>V(1, 0, 0))) == fill(V(1, 0, 0), 6)
    copyto!(soa.y, Float32[0, 0, 1])
    @test Array(fem_node_positions(space))[6] == V(1.5, 0.5, 0)
    @test fem_dof_count(space.geometry) == 3
    @test Array(fem_node_positions(space.geometry)) == Array(soa)
    @test_throws ArgumentError fem_node_positions!(soa, space.geometry)
    field = to(Float32[1, 3, 5])
    sample = fem_value!(similar(field, 1), space.geometry, field; barycentric=(0.5, 0.25, 0.25))
    @test Array(sample) == [2.5f0]
    # Scalar sampling must reject shifted axes before reading a node.
    shifted = Base.IdentityUnitRange(0:2)
    @test_throws ArgumentError fem_value(space.geometry, field, 1, shifted)
    @test_throws ArgumentError fem_gradient(space.geometry, field, 1, shifted)
    @test_throws ArgumentError fem_cell_geometry(space, 1, shifted)
end

function test_fem_quadratic(to)
    @testset "P2 geometry, samples, forms and derivatives ($T)" for T in (Float32, Float64)
        _p2_case(to, T, [(1, 2), (3, 2)])
        _p2_case(to, T, [(1, 2, 3), (3, 2, 4)])
        _p2_case(to, T, [(1, 2, 3, 4), (1, 3, 2, 5)])
    end
    @testset "Quadratic boundaries and Dirichlet solve" begin
        _p2_dirichlet(to)
        _p2_octahedron(to)
        _p2_degenerate(to)
    end
    @testset "Quadratic Poisson convergence" begin
        runs, rates = QuadraticPoisson.convergence(to, (4, 8, 16, 32))
        @test all(x -> x.dofs == (2x.n+1)^2, runs)
        @test all(r -> 2.7 < r.l2 < 3.4, rates)
        @test all(r -> 1.8 < r.h1 < 2.2, rates)
        # Independent integration with eight Gauss points per axis gives
        # 8.617976e-6 and 2.109525e-3 on the 32×32 mesh.
        @test last(runs).l2 ≈ 8.618e-6 rtol=2e-3
        @test last(runs).h1 ≈ 2.110e-3 rtol=2e-3
    end
end
