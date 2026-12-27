function _p2_warp_case(to, points, cells)
    vertices = to(points)
    space = P2Space(vertices, to(cells); index_base=0)
    nodes = fem_node_positions(space)
    n = fem_dof_count(space)
    tensor = matrix_from_rows(Vec3f(2, 0.25, -0.5), Vec3f(0.5, 1, 0), Vec3f(0, -0.25, 3))

    field = to(Float32[(mod(7i+3, 17)-8)/16 for i in 0:(n-1)])
    y = similar(field)
    loss = similar(field, 1)
    tape = Tape()
    a = fem_assemble(space; diffusion=1.25, mass=0.75, tape)
    bsr_mv!(y, a, field; tape)
    array_inner!(loss, field, y; tape)
    backward!(tape, loss)

    matrices = (a, fem_assemble(space; diffusion=tensor),
        fem_assemble(space; diffusion=0, mass=1),
        fem_assemble(fem_boundary(space); diffusion=0, mass=1))
    basis = to(Float32[i == j for i in 1:n, j in 1:n])
    dense = map(m -> Array(bsr_mv!(similar(basis), m, basis)), matrices)
    return (Array(nodes), cat(dense...; dims=3), Array(loss),
        Array(gradient(tape, field)), Array(gradient(tape, vertices)))
end

function fem_quadratic_results(to)
    base = [Vec3f(0), Vec3f(1, 0, 0.25), Vec3f(0, 1, 0.125)]
    tri = _p2_warp_case(to, vcat(base, [Vec3f(1, 1, -0.125)]), [(0, 1, 2), (2, 1, 3)])
    tet = _p2_warp_case(to,
        vcat(base, [Vec3f(0.125, 0.25, 1), Vec3f(0.25, 0.25, -0.75)]), [(0, 1, 2, 3), (0, 2, 1, 4)])
    return (; p2_tri_nodes=tri[1], p2_tri_forms=tri[2], p2_tri_energy=tri[3],
        p2_tri_dofs=tri[4], p2_tri_shape=tri[5], p2_tet_nodes=tet[1], p2_tet_forms=tet[2],
        p2_tet_energy=tet[3], p2_tet_dofs=tet[4], p2_tet_shape=tet[5])
end
