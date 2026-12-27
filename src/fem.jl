# N counts geometry vertices, even when a higher-order field has more
# unknowns. The straight-sided mesh and the field share a cell ordering.
abstract type _SimplexSpace{N,T} end

Base.length(s::_SimplexSpace) = length(s.cells)

"""Number of global scalar degrees of freedom, including isolated nodes."""
fem_dof_count(s::_SimplexSpace) = length(s.starts)-1

"""
    P1Space(points, cells; index_base=1)
    P1Space(mesh)

Continuous piecewise linear finite elements on segments, surface triangles
or volume tetrahedra. Each cell is a tuple of 2, 3 or 4 vertex IDs. Each
vertex has one scalar degree of freedom. Topology is copied and indexed on
the device when both arrays are device-resident. Assembly reads the shared
points, so coordinates may move without rebuilding the space. Do not resize
or edit its topology.
"""
struct P1Space{N,T<:AbstractFloat,P<:AbstractVector{Vec3{T}},
    C<:AbstractVector{NTuple{N,Int32}},I} <: _SimplexSpace{N,T}
    points::P
    cells::C
    starts::I
    incident::I
    offsets::I
    columns::I
end

Adapt.@adapt_structure P1Space
get_backend(s::P1Space) = get_backend(s.points)
_fem_geometry(s::P1Space) = s
_fem_edges(::P1Space) = nothing
_buffers(s::P1Space) = (_buffers(s.points)..., s.cells, s.starts, s.incident, s.offsets, s.columns)

function P1Space(points::AbstractVector{Vec3{T}}, cells::AbstractVector{<:NTuple{N,<:Integer}};
    index_base::Integer=1) where {T<:Union{Float32,Float64},N}
    N in (2, 3, 4) || throw(ArgumentError("expected segments, triangles or tetrahedra"))
    Base.require_one_based_indexing(points, cells)
    _check_device(points)
    _check_device(cells)
    index_base in (0, 1) || throw(ArgumentError("index_base must be 0 or 1"))
    n = length(points)
    n < typemax(Int32) && length(cells) <= (typemax(Int32)-1) ÷ N ||
        throw(ArgumentError("too many vertices or cells for Int32 indices"))
    if !(get_backend(points) isa CPU || _index_backend(cells) isa CPU)
        return _device_p1(points, cells, Int(index_base), Val(N))
    end
    ids = Vector{NTuple{N,Int32}}(undef, length(cells))
    starts = zeros(Int32, n+1)
    starts[1] = 1
    for (i, c) in enumerate(_host_vector(cells))
        ids[i] = map(c) do id
            index_base <= id < index_base+n || throw(ArgumentError("vertex ID out of range"))
            row = Int(id)-Int(index_base)+1
            starts[row+1] += 1
            Int32(row)
        end
    end
    cumsum!(starts, starts)
    # Store cell and local node in a single zero-based incidence ID.
    cursor = copy(starts)
    incident = Vector{Int32}(undef, N*length(ids))
    for (i, cell) in pairs(ids), j in 1:N
        r = cell[j]
        incident[cursor[r]] = N*(i-1)+j-1
        cursor[r] += 1
    end

    offsets, columns = Vector{Int32}(undef, n+1), Int32[]
    offsets[1] = 1
    neighbors = Set{Int32}()
    for row in 1:n
        empty!(neighbors)
        push!(neighbors, row) # include a diagonal for isolated boundary nodes
        for k in starts[row]:(starts[row+1]-1)
            union!(neighbors, ids[incident[k]÷N+1])
        end
        append!(columns, neighbors)
        length(columns) < typemax(Int32) || throw(ArgumentError("too many sparse entries"))
        sort!(view(columns, offsets[row]:length(columns)))
        offsets[row+1] = length(columns)+1
    end
    return P1Space(points, _copy_like(points, ids), _copy_like(points, starts),
        _copy_like(points, incident), _copy_like(points, offsets), _copy_like(points, columns))
end

function P1Space(m::Mesh)
    _check_backend(get_backend(m), m)
    return P1Space(m.points, reinterpret(NTuple{3,Int32}, m.indices))
end

@inline function _simplex(a::Vec3{T}, b) where {T}
    edge = b-a
    measure = norm(edge)
    iszero(measure) && return zero(T), (zero(a), zero(a))
    g = (edge/measure)/measure
    return measure, (-g, g)
end

@inline function _simplex(a::Vec3{T}, b, c) where {T}
    u, v = b-a, c-a
    n = cross(u, v)
    twice = norm(n)
    iszero(twice) && return zero(T), (zero(a), zero(a), zero(a))
    unit = n/twice
    gb, gc = cross(v, unit)/twice, cross(unit, u)/twice
    return twice/T(2), (-(gb+gc), gb, gc)
end

@inline function _simplex(a::Vec3{T}, b, c, d) where {T}
    u, v, w = b-a, c-a, d-a
    six = dot(u, cross(v, w))
    iszero(six) && return zero(T), (zero(a), zero(a), zero(a), zero(a))
    gb, gc, gd = cross(v, w)/six, cross(w, u)/six, cross(u, v)/six
    return abs(six)/T(6), (-(gb+gc+gd), gb, gc, gd)
end

"""Cell measure and constant world-space gradients of its nodal basis. Collapsed cells give zeros."""
Base.@propagate_inbounds function fem_cell_geometry(s::P1Space, cell::Integer)
    ids = s.cells[cell]
    vertices = map(i -> (@inbounds s.points[i]), ids)
    return _simplex(vertices...)
end

_fem_coeff(s::_SimplexSpace{N,T}, c::Real) where {N,T} = T(c)
function _fem_coeff(s::_SimplexSpace{N,T}, c::AbstractVector{T}) where {N,T}
    _check_lengths(length(s), c)
    return c
end
_fem_coeff(::_SimplexSpace{N,T}, c) where {N,T} =
    throw(ArgumentError("expected a scalar or a vector of $T values per cell"))
_fem_diffusion(s, c) = _fem_coeff(s, c)
_fem_diffusion(::_SimplexSpace{N,T}, c::Mat33{S}) where {N,T,S<:Real} = Mat33{T}(c)
function _fem_diffusion(s::_SimplexSpace{N,T}, c::AbstractVector{Mat33{T}}) where {N,T}
    _check_lengths(length(s), c)
    return c
end
@inline _coeff(c::Real, i) = c
@inline _coeff(c::Mat33, i) = c
@inline _coeff(c::AbstractVector, i) = @inbounds c[i]
@inline _diffusion_form(k::Real, u, v) = k*dot(u, v)
@inline _diffusion_form(k::Mat33, u, v) = dot(u, k*v)
@inline _diffusion_form(::Nothing, u, v) = outer(u, v)
@inline _fem_stiffness(::P1Space, k, g, i, j) = @inbounds _diffusion_form(k, g[i], g[j])
@inline _mass_weight(::Type{T}, ::P1Space{N}, i, j, lumped) where {N,T} =
    lumped ? T(i==j) : T(1+(i==j))/T(N+1)

# One worker owns a complete sparse row. Accumulation order follows the
# original cell list even when many elements meet at a shared node.
@kernel function _assemble_fem!(values, a, space, diff, mass, lumped, direction, ::Val{N}) where {N}
    row = @index(Global, Linear)
    @inbounds begin
        T = eltype(values)
        M = fieldcount(eltype(space.cells))
        geometry = _fem_geometry(space)
        for k in a.offsets[row]:(a.offsets[row+1]-1)
            values[k] = zero(T)
        end
        for idx in space.starts[row]:(space.starts[row+1]-1)
            slot = Int(space.incident[idx])
            cell, i = slot ÷ M+1, slot % M+1
            measure, gradients = fem_cell_geometry(geometry, cell)
            if !iszero(measure)
                mu = _coeff(diff, cell)*measure
                rho = _coeff(mass, cell)*measure/T(N)
                if direction !== nothing
                    # H is the spatial gradient of the nodal displacement.
                    # Its trace gives the relative change of cell measure.
                    dx, ddiff, dmass = direction
                    vertices = geometry.cells[cell]
                    h = _cell_displacement(dx, vertices, gradients)
                    strain = _diffusion_strain(mu, h, geometry, vertices)
                    mu = mu*tr(h) + _coeff(ddiff, cell)*measure
                    rho = rho*tr(h) + _coeff(dmass, cell)*measure/T(N)
                end
                for j in 1:M
                    col = space.cells[cell][j]
                    k = bsr_block_index(a, row, col)
                    weight = _mass_weight(T, space, i, j, lumped)
                    value = _fem_stiffness(space, mu, gradients, i, j) + rho*weight
                    if direction !== nothing
                        value -= _fem_stiffness(space, strain, gradients, i, j)
                    end
                    values[k] += value
                end
            end
        end
    end
end

function _check_fem_matrix(a, s)
    a.offsets === s.offsets && a.columns === s.columns &&
    size(a) == (fem_dof_count(s), fem_dof_count(s)) && length(a.values) == length(s.columns) ||
        throw(ArgumentError("use a matrix returned by fem_assemble for this space"))
    _check_writable(a.values)
    _check_noalias(a.values, s)
end

"""
    fem_assemble(space; diffusion=1, mass=0, lumped=false, sync=false)

Assemble exact scalar P1 or P2 stiffness and mass forms into one CSR matrix.
Diffusion can be a scalar, a world-space `Mat33`, or a vector with one such
value per cell. The stiffness integrand in row i and column j is
`dot(grad_i, diffusion * grad_j)`. The matrix need not be symmetric, but
the SPD solver requires the assembled system to be symmetric positive definite.
Mass can be a scalar or a vector of scalars. For the consistent mass
matrix alone, set diffusion=0 and mass=1. Lumped mass uses the row sums
on the diagonal. With P2 elements this gives zero vertex weights on
triangles and negative vertex weights on tetrahedra. Use consistent mass
for a positive definite mass matrix. The matrix shares its pattern with space.
On a tape, the vertex positions and array coefficients are differentiable.
Coefficients passed by value are constant. Collapsed cells give zero derivatives.
"""
function fem_assemble(s::_SimplexSpace{N,T}; stream=nothing, kwargs...) where {N,T}
    return _with_stream(get_backend(s), stream) do
        n = fem_dof_count(s)
        values = similar(_fem_geometry(s).points, T, length(s.columns))
        a = BSRMatrix(n, n, s.offsets, s.columns, values)
        return fem_assemble!(a, s; kwargs...)
    end
end

"""Reassemble into existing storage after changing coordinates or coefficients."""
function fem_assemble!(a::BSRMatrix{T}, s::_SimplexSpace{N,T}; diffusion=1, mass=0,
    lumped::Bool=false, sync=false, stream=nothing,
    tape::Union{Nothing,Tape}=_current_tape()) where {N,T}
    return _with_stream(get_backend(a), stream) do
        _check_fem_matrix(a, s)
        diff, rho = _fem_diffusion(s, diffusion), _fem_coeff(s, mass)
        _check_noalias(a.values, diff, rho)
        if tape === nothing
            launch!(_assemble_fem!, a.values, a, s, diff, rho, lumped, nothing, Val(N);
                ndrange=a.nrow, sync, tape=nothing)
        else
            _record_assembly!(tape, a, s, diff, rho, lumped, sync)
        end
        return a
    end
end

@inline function _field_gradient(field, ids, g)
    result = zero(eltype(g))
    # Work with differences so a constant field has an exact zero gradient.
    @inbounds for i in 2:length(ids)
        result += (field[ids[i]]-field[ids[1]])*g[i]
    end
    return result
end

@kernel function _fem_gradient!(out, s, field, coords)
    i = @index(Global, Linear)
    @inbounds out[i] = fem_gradient(s, field, i, coords)
end

"""
    fem_gradient!(out, space, field; barycentric=nothing, sync=false, stream=nothing)

Compute the world-space gradient of a scalar field in each cell. The
default sample is the centroid. A tuple or static vector of barycentric
coordinates sets the reference sample for all cells. P1
gradients are constant. A tape differentiates nodal values and vertex
positions at fixed barycentric coordinates.
"""
function fem_gradient!(out::AbstractVector{Vec3{T}}, s::_SimplexSpace{N,T}, field::AbstractVector{T};
    barycentric=nothing, sync=false, stream=nothing,
    tape::Union{Nothing,Tape}=_current_tape()) where {N,T}
    coords = _fem_coordinates(s, barycentric)
    _check_lengths(fem_dof_count(s), field)
    _check_lengths(length(s), out)
    _check_writable(out)
    return _with_stream(get_backend(out), stream) do
        _check_noalias(out, s, field)
        if tape === nothing
            return launch!(_fem_gradient!, out, s, field, coords; sync, tape=nothing)
        end
        _record_field_gradient!(tape, out, s, field, coords, sync)
        return out
    end
end

@kernel function _dirichlet!(rhs, a, mask, prescribed)
    i = @index(Global, Linear)
    @inbounds begin
        T = eltype(rhs)
        fixed = mask[i]
        value = fixed ? _coeff(prescribed, i) : rhs[i]
        for k in a.offsets[i]:(a.offsets[i+1]-1)
            j = a.columns[k]
            if fixed
                a.values[k] = T(i==j)
            elseif mask[j]
                value -= a.values[k]*_coeff(prescribed, j)
                a.values[k] = zero(T)
            end
        end
        rhs[i] = value
    end
end

"""
    fem_dirichlet!(a, rhs, space, mask, prescribed=0)

Impose Dirichlet conditions on marked nodes, preserving symmetry. Remove
constrained columns from free rows and move their contributions to the right
hand side. Prescribed values may be constant or supplied at all nodes.
A tape differentiates matrix values, rhs and a prescribed array at a fixed mask.
"""
function fem_dirichlet!(a::BSRMatrix{T}, rhs::AbstractVector{T}, s::_SimplexSpace{N,T},
    mask::AbstractVector{Bool}, prescribed::Union{Real,AbstractVector{T}}=0;
    sync=false, stream=nothing, tape::Union{Nothing,Tape}=_current_tape()) where {N,T}
    return _with_stream(get_backend(a), stream) do
        _check_fem_matrix(a, s)
        _check_lengths(a.nrow, rhs, mask)
        prescribed isa Real || _check_lengths(a.nrow, prescribed)
        _check_writable(rhs)
        _check_noalias(rhs, a, s, mask, prescribed)
        _check_noalias(a.values, mask, prescribed)
        data = prescribed isa Real ? T(prescribed) : prescribed
        if tape === nothing
            launch!(_dirichlet!, rhs, a, mask, data; sync, tape=nothing)
        else
            _record_dirichlet!(tape, a, rhs, mask, data, sync)
        end
        return a, rhs
    end
end
