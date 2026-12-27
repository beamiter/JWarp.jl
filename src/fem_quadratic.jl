"""
    P2Space(points, cells; index_base=1)
    P2Space(linear::P1Space)
    P2Space(mesh)

Continuous piecewise quadratic scalar elements on straight segments,
flat triangles in 3D or affine tetrahedra. Each vertex and each distinct
edge midpoint owns one degree of freedom. Vertices come first, followed
by edges sorted by their one-based endpoint pairs.

The linear geometry shares the original vertex coordinates. Moving
vertices moves the midpoints without rebuilding the space. The cell
tuples contain all local node IDs, in vertex order then lexicographic
local edge order. Do not edit the topology or resize the coordinates.
"""
struct P2Space{N,M,T<:AbstractFloat,L<:P1Space{N,T},E<:AbstractVector{NTuple{2,Int32}},
    C<:AbstractVector{NTuple{M,Int32}},I} <: _SimplexSpace{N,T}
    geometry::L
    edges::E
    cells::C
    starts::I
    incident::I
    offsets::I
    columns::I
end

Adapt.@adapt_structure P2Space
get_backend(s::P2Space) = get_backend(s.geometry)
_buffers(s::P2Space) =
    (_buffers(s.geometry)..., s.edges, s.cells, s.starts, s.incident, s.offsets, s.columns)
_fem_geometry(s::P2Space) = s.geometry
_fem_edges(s::P2Space) = s.edges
_snapshot_space(s::P2Space) =
    P2Space(_snapshot_space(s.geometry), s.edges, s.cells, s.starts, s.incident, s.offsets, s.columns)

# A pair (i,i) denotes vertex i and (i,j) with i<j denotes the midpoint.
@inline _p2_pairs(::Val{2}) = ((1,1), (2,2), (1,2))
@inline _p2_pairs(::Val{3}) = ((1,1), (2,2), (3,3), (1,2), (1,3), (2,3))
@inline _p2_pairs(::Val{4}) =
    ((1,1), (2,2), (3,3), (4,4), (1,2), (1,3), (1,4), (2,3), (2,4), (3,4))

@kernel function _p2_edge_keys!(keys, cells, ::Val{N}, ::Val{M}) where {N,M}
    slot = @index(Global, Linear)
    cell, edge = divrem(slot-1, M-N)
    @inbounds begin
        i, j = _p2_pairs(Val(N))[N+edge+1]
        a, b = minmax(cells[cell+1][i], cells[cell+1][j])
        keys[slot] = (UInt64(a) << 32) | UInt64(b)
    end
end

@kernel function _p2_unique_edges!(edges, keys, ids)
    i = @index(Global, Linear)
    @inbounds if i == 1 || ids[i] != ids[i-1]
        edges[ids[i]] = (_key_high(keys[i]), _key_low(keys[i]))
    end
end

function _p2_edges(s::P1Space{N}, ::Val{M}) where {N,M}
    count = (M-N)*length(s)
    iszero(count) && return similar(s.cells, NTuple{2,Int32}, 0)
    keys = similar(s.starts, UInt64, count)
    ids = similar(s.starts, count)
    launch!(_p2_edge_keys!, keys, s.cells, Val(N), Val(M); tape=nothing)
    sort!(keys)
    launch!(_run_flags!, ids, keys; tape=nothing)
    array_scan!(ids, ids; tape=nothing)
    edges = similar(s.cells, NTuple{2,Int32}, Int(_last_scalar(ids)))
    launch!(_p2_unique_edges!, edges, keys, ids; ndrange=count, tape=nothing)
    return edges
end

@inline function _p2_cell(vertices::NTuple{N,Int32}, edges, count, ::Val{M}) where {N,M}
    return ntuple(Val(M)) do slot
        @inbounds begin
            slot <= N && return vertices[slot]
            i, j = _p2_pairs(Val(N))[slot]
            u, v = minmax(vertices[i], vertices[j])
            return Int32(count+lower_bound(edges, (u, v)))
        end
    end
end

@kernel function _p2_cells!(cells, slots, vertices, edges, count, ::Val{M}) where {M}
    i = @index(Global, Linear)
    @inbounds begin
        ids = _p2_cell(vertices[i], edges, count, Val(M))
        cells[i] = ids
        for j in 1:M
            slot = M*(i-1)+j
            slots[slot] = (UInt64(ids[j]) << 32) | UInt64(slot-1)
        end
    end
end

@kernel function _p2_starts!(starts, sorted)
    i = @index(Global, Linear)
    @inbounds starts[i] = lower_bound(sorted, UInt64(i) << 32)
end

function _p2_space(s::P1Space{N}, parent_edges=nothing) where {N}
    _check_backend(get_backend(s), s, parent_edges)
    m = length(_p2_pairs(Val(N)))
    length(s) <= (typemax(Int32)-1) ÷ m || throw(ArgumentError("too many quadratic cells"))
    edges = parent_edges === nothing ? _p2_edges(s, Val(m)) : parent_edges
    n = length(s.points) + length(edges)
    n < typemax(Int32) || throw(ArgumentError("too many quadratic nodes"))
    cells = similar(s.cells, NTuple{m,Int32}, length(s))
    slots = similar(s.starts, UInt64, m*length(s))
    launch!(_p2_cells!, cells, slots, s.cells, edges, length(s.points), Val(m); tape=nothing)
    isempty(slots) || sort!(slots)
    # Sorting by the zero-based local slot after the row preserves cell order.
    starts = similar(s.starts, n+1)
    launch!(_p2_starts!, starts, slots; tape=nothing)
    incident = _key_low.(slots)
    offsets, columns = _symbolic_pattern(starts, n, (cells, starts, incident), Val(m), Val(:p1))
    return P2Space(s, edges, cells, starts, incident, offsets, columns)
end

P2Space(geometry::P1Space) = _p2_space(geometry)
P2Space(points, cells; index_base::Integer=1) = P2Space(P1Space(points, cells; index_base))
P2Space(mesh::Mesh) = P2Space(P1Space(mesh))

"""
    fem_boundary(space::P2Space)

Return a quadratic trace space on the exterior facets of a triangular or
tetrahedral mesh. The trace uses the original global numbering, including
isolated interior vertices and edges.
"""
fem_boundary(s::P2Space) = _p2_space(fem_boundary(s.geometry), s.edges)

@inline _fem_endpoints(::P2Space{N}, i) where {N} = @inbounds _p2_pairs(Val(N))[i]

# The mean of a degree-r barycentric monomial with exponents m_i is
# prod(m_i!) / (N*(N+1)*...*(N+r-1)). Each occurrence contributes one
# plus the number of earlier occurrences of its index to the numerator.
@inline _p2_factor3(a, b, c) = (1+(a==b))*(1+(a==c)+(b==c))

# Assembly multiplies the weight by measure/N. Work with integer
# numerators until the final division to preserve exact zeros.
@inline function _mass_weight(::Type{T}, ::P2Space{N}, i, j, lumped) where {N,T}
    @inbounds begin
        a, b = _p2_pairs(Val(N))[i]
        c, d = _p2_pairs(Val(N))[j]
    end
    u, v = a == b, c == d
    if lumped
        return i == j ? T(4-(N+1)*u)/T(N+1) : zero(T)
    end
    # phi_i = p*lambda_a*lambda_b - u*lambda_a, with p=2 or 4.
    p, q = u ? 2 : 4, v ? 2 : 4
    abc = _p2_factor3(a, b, c)
    abcd = abc*(1+(a==d)+(b==d)+(c==d))
    cubic = p*v*abc + q*u*_p2_factor3(a, c, d)
    quad = u*v*(1+(a==c))
    return T(p*q*abcd - (N+3)*cubic + (N+2)*(N+3)*quad)/T((N+1)*(N+2)*(N+3))
end

# Each basis gradient has one or two terms (4*lambda_a-u)*grad(lambda_b).
# This is the exact mean of the product of their linear coefficients.
@inline function _p2_pair_weight(::Type{T}, n, a, b, u, v) where {T}
    return T(16*(1+(a==b)) - 4*(n+1)*(u+v) + n*(n+1)*u*v)/T(n*(n+1))
end

# Calling the same contraction with k=nothing returns the full gradient
# outer product needed by the tensor and shape pullbacks.
@inline function _fem_stiffness(::P2Space{N,M,T}, k, g, i, j) where {N,M,T}
    @inbounds begin
        a, b = _p2_pairs(Val(N))[i]
        c, d = _p2_pairs(Val(N))[j]
        u, v = a == b, c == d
        value = _p2_pair_weight(T, N, b, d, u, v)*_diffusion_form(k, g[a], g[c])
        if !v
            value += _p2_pair_weight(T, N, b, c, u, v)*_diffusion_form(k, g[a], g[d])
        end
        if !u
            value += _p2_pair_weight(T, N, a, d, u, v)*_diffusion_form(k, g[b], g[c])
            if !v
                value += _p2_pair_weight(T, N, a, c, u, v)*_diffusion_form(k, g[b], g[d])
            end
        end
        return value
    end
end
