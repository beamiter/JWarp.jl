const ISO_LOWER = (-1.5, 0.25, 3.0)
const ISO_UPPER = (2.0, 7.0, 4.5)

function iso_case_value(i, j, k)
    x, a = fldmod(i-1, 3)
    y, b = fldmod(j-1, 3)
    z, c = fldmod(k-1, 3)
    mask = x+8y+64z
    inside = max(a, b, c) < 2 && isodd(mask >> (a+2b+4c))
    return (inside ? -1 : 1) * (mod(5i+13j+11k, 17)+5)/16
end

function iso_gradient(to, tape, verts, field, order)
    weights = Vector{Vec3f}(undef, length(verts))
    for (i, id) in enumerate(order)
        p = i-1
        weights[id] = Vec3f(p%7-3, p%11-5, p%13-6)/8
    end
    backward!(tape, verts; seed=to(weights))
    return gradient(tape, field)
end

function check_rebuilt_surface(method, update!, field, verts, indices, topology)
    width = topology == :quad ? 4 : 3
    workspace = IsoSurfaceWorkspace(method, field; threshold=0.125, topology,
        lower=ISO_LOWER, upper=ISO_UPPER, max_vertices=length(verts),
        max_faces=length(indices)÷width)
    update!(workspace, field)
    rebuilt = surface_result(workspace)
    @assert Array(rebuilt.verts) == Array(verts)
    @assert Array(rebuilt.indices) == Array(indices)
end

function net_results(to, input, topology)
    field = to(input)
    tape = Tape()
    verts, indices = surface_nets(field; threshold=0.125, topology,
        lower=ISO_LOWER, upper=ISO_UPPER, tape)
    check_rebuilt_surface(IsoSurfaceNets, surface_nets!, field, verts, indices, topology)
    ids = Array(indices)
    order = collect(1:length(verts))
    if topology == :quad
        # Canonicalize only the vertex labels by first reference.
        order = unique(ids)
        @assert sort(order) == 1:length(verts)
        ids = Int32.(invperm(order)[ids])
    end
    return Array(verts)[order], ids, iso_gradient(to, tape, verts, field, order)
end

function mc_results(to, input)
    field = to(input)
    tape = Tape()
    verts, indices = marching_cubes(field; threshold=0.125, lower=ISO_LOWER, upper=ISO_UPPER, tape)
    check_rebuilt_surface(IsoSurfaceMarchingCubes, marching_cubes!, field, verts, indices, :triangle)
    return mc_fixture(to, field, tape, verts, indices, size(input) .- 1, ISO_LOWER, ISO_UPPER)
end

function mc_fixture(to, field, tape, verts, indices, dims, lower, upper)
    # These fixtures avoid threshold ties, so a triangle's centroid gives
    # its cell. Cancel the internal diagonals, retaining oriented contours.
    counts = zeros(Int32, prod(dims))
    boundary = Set{NTuple{3,Int32}}()
    points = Array(verts)
    for (a, b, c) in eachcol(reshape(Array(indices), 3, :))
        p = (points[a]+points[b]+points[c])/3
        xyz = ntuple(d -> floor(Int, (p[d]-lower[d])*dims[d]/(upper[d]-lower[d])), 3)
        @assert all(d -> 0 <= xyz[d] < dims[d], 1:3)
        cell = Int32(1 + xyz[1] + dims[1]*(xyz[2] + dims[2]*xyz[3]))
        counts[cell] += 1
        for (i, j) in ((a, b), (b, c), (c, a))
            @assert (cell, i, j) ∉ boundary
            if (cell, j, i) in boundary
                delete!(boundary, (cell, j, i))
            else
                push!(boundary, (cell, i, j))
            end
        end
    end
    contours = reinterpret(Int32, sort!(collect(boundary)))
    return points, counts, contours, iso_gradient(to, tape, verts, field, 1:length(verts))
end

function isosurface_results(to)
    smooth = Float32[((4i-4)^2+(3j-13)^2+(4k-13)^2-91)/64 for i in 0:7, j in 0:9, k in 0:6]
    masks = Float32[iso_case_value(i, j, k) for i in 0:24, j in 0:24, k in 0:12]
    net_open_verts, net_open_indices, net_open_grad = net_results(to, smooth, :triangle)
    net_cases_verts, net_cases_indices, net_cases_grad = net_results(to, masks, :quad)
    mc_open_verts, mc_open_counts, mc_open_contours, mc_open_grad = mc_results(to, smooth)
    mc_cases_verts, mc_cases_counts, mc_cases_contours, mc_cases_grad = mc_results(to, masks)
    return (; net_open_verts, net_open_indices, net_open_grad,
        net_cases_verts, net_cases_indices, net_cases_grad,
        mc_open_verts, mc_open_counts, mc_open_contours, mc_open_grad,
        mc_cases_verts, mc_cases_counts, mc_cases_contours, mc_cases_grad,
        sparse_mc_results(to)...)
end

@kernel function iso_ball_fixture!(out, positions)
    i = @index(Global, Linear)
    @inbounds out[i] = norm(positions[i]-Vec3f(0.125, 0.125, 0.1875))-0.59375f0
end

function sparse_mc_results(to)
    offsets = ((0,0,0), (1,0,0), (1,1,0), (0,1,0), (0,0,1), (1,0,1), (1,1,1), (0,1,1))
    cells = [(i,j,k) for i in -4:3 for j in -4:3 for k in -3:2]
    distance(i,j,k) = ((4i-1)^2+(3j+2)^2+(5k-2)^2-121.5)/64
    data = Float32[distance((c .+ offset)...) for c in cells, offset in offsets]
    active = reverse(findall(row -> minimum(row)<0.125<=maximum(row), eachrow(data)))
    field = to(data[active,:])
    tape = Tape()
    verts, indices = sparse_marching_cubes_from_cells(to(cells[active]), field;
        origin=(-1, 0.5, 2), cell_width=0.5, threshold=0.125, tape)
    mc_explicit_verts, mc_explicit_counts, mc_explicit_contours, mc_explicit_grad =
        mc_fixture(to, field, tape, verts, indices, (8, 8, 6), (-3., -1.5, 0.5), (1., 2.5, 3.5))

    # Differentiate with respect to the final batch of corner samples.
    samples = Ref{Any}()
    function evaluate(points)
        values = similar(points, Float32)
        launch!(iso_ball_fixture!, values, points; tape=nothing)
        samples[] = values
        return values
    end
    prototype = to(Float32[])
    leaves, width = lipschitz_octree(evaluate, (-1, -1, -1), 2, 4; prototype)
    octree_cells = reinterpret(Int32, Array(leaves))
    octree_width = Float32[width]
    lower, upper = (-1., -0.625, -1.25), (1., 0.625, 1.25)
    tape = Tape()
    verts, indices, stats = sparse_marching_cubes(evaluate, 17, 11, 11;
        lower, upper, prototype, tape, return_stats=true)
    mc_octree_verts, mc_octree_counts, mc_octree_contours, mc_octree_grad =
        mc_fixture(to, samples[], tape, verts, indices, (16, 10, 10), lower, upper)
    mc_octree_stats = Int32[stats.leaf_cells, stats.unique_corners, stats.field_evaluations,
        stats.resolution, stats.culled_cells]
    return (; mc_explicit_verts, mc_explicit_counts, mc_explicit_contours, mc_explicit_grad,
        octree_cells, octree_width, mc_octree_verts, mc_octree_counts,
        mc_octree_contours, mc_octree_grad, mc_octree_stats)
end
