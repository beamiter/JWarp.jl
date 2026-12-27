import LinearAlgebra

# Independent dense oracle. Construct cardinal functions by inverting a
# monomial Vandermonde matrix and integrate by Gauss quadrature. This avoids
# using the production barycentric basis and simplex moment formulas.
function _p2_monomials(x)
    d = length(x)
    m = (d+1)*(d+2)÷2
    values = ones(m)
    derivatives = zeros(d, m)
    for i in 1:d
        values[i+1] = x[i]
        derivatives[i, i+1] = 1
    end
    k = d+1
    for i in 1:d, j in i:d
        k += 1
        values[k] = x[i]*x[j]
        derivatives[i, k] += x[j]
        derivatives[j, k] += x[i]
    end
    return values, derivatives
end

function _p2_cardinals(coeffs, x)
    values, derivatives = _p2_monomials(x)
    return transpose(coeffs)*values, derivatives*coeffs
end

function _p2_quadrature(coeffs, d)
    a, b = sqrt((3+2sqrt(6/5))/7), sqrt((3-2sqrt(6/5))/7)
    nodes = ((1-a)/2, (1-b)/2, (1+b)/2, (1+a)/2)
    u, v = (18-sqrt(30))/72, (18+sqrt(30))/72
    weights = (u, v, v, u)
    samples = Tuple{Float64,Vector{Float64},Matrix{Float64}}[]
    for q in Iterators.product(ntuple(_ -> 1:4, d)...)
        x = zeros(d)
        scale = weight = 1.0
        for i in 1:d
            weight *= scale*weights[q[i]]
            x[i] = scale*nodes[q[i]]
            scale -= x[i]
        end
        push!(samples, (weight, _p2_cardinals(coeffs, x)...))
    end
    return samples
end

function _p2_reference_mesh(npoints, cells)
    n = length(first(cells))
    d = n-1
    pairs = [(i, j) for i in 1:n for j in i+1:n]
    edges = sort!(unique([minmax(c[i], c[j]) for c in cells for (i, j) in pairs]))
    ids = map(cells) do c
        mids = [npoints + findfirst(==(minmax(c[i], c[j])), edges) for (i, j) in pairs]
        vcat(collect(c), mids)
    end
    vertices = hcat(zeros(d), Matrix{Float64}(LinearAlgebra.I, d, d))
    midpoints = [(vertices[:, i]+vertices[:, j])/2 for (i, j) in pairs]
    local_nodes = hcat(vertices, midpoints...)
    rows = [transpose(first(_p2_monomials(x))) for x in eachcol(local_nodes)]
    coeffs = inv(reduce(vcat, rows))
    quadrature = _p2_quadrature(coeffs, d)
    return (; edges, ids, local_nodes, coeffs, quadrature)
end

function _p2_reference(ref, points, cells, field, coords, diffusion, mass)
    nodes = vcat(points, [(points[i]+points[j])/2 for (i, j) in ref.edges])
    matrix = zeros(length(nodes), length(nodes))
    values = zeros(length(cells))
    gradients = fill(Vec3d(0), length(cells))
    x = Float64[coords[i] for i in 2:length(coords)]
    basis, deriv = _p2_cardinals(ref.coeffs, x)
    for (cell, vertices) in pairs(cells)
        ids = ref.ids[cell]
        edges = hcat((collect(points[i]-points[first(vertices)]) for i in vertices[2:end])...)
        gram = transpose(edges)*edges
        jacobian = sqrt(det(gram))
        transform = edges/gram
        values[cell] = dot(basis, field[ids])
        gradients[cell] = Vec3d(transform*deriv*field[ids])
        k = diffusion[cell]
        for (weight, phi, dphi) in ref.quadrature
            g = transform*dphi
            elemental = transpose(g)*(k*g) + mass[cell]*phi*transpose(phi)
            matrix[ids, ids] .+= (jacobian*weight).*elemental
        end
    end
    return (; nodes, matrix, values, gradients)
end
