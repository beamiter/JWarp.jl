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
struct P1Space{N,T<:AbstractFloat,P<:AbstractVector{Vec3{T}},C<:AbstractVector{NTuple{N,Int32}},I}
    points::P
    cells::C
    starts::I
    incident::I
    offsets::I
    columns::I
end

Adapt.@adapt_structure P1Space
get_backend(s::P1Space) = get_backend(s.points)
Base.length(s::P1Space) = length(s.cells)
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

_fem_coeff(s::P1Space{N,T}, c::Real) where {N,T} = T(c)
function _fem_coeff(s::P1Space{N,T}, c::AbstractVector{T}) where {N,T}
    _check_lengths(length(s), c)
    return c
end
_fem_coeff(::P1Space{N,T}, c) where {N,T} =
    throw(ArgumentError("expected a scalar or a vector of $T values per cell"))
_fem_diffusion(s, c) = _fem_coeff(s, c)
_fem_diffusion(::P1Space{N,T}, c::Mat33{S}) where {N,T,S<:Real} = Mat33{T}(c)
function _fem_diffusion(s::P1Space{N,T}, c::AbstractVector{Mat33{T}}) where {N,T}
    _check_lengths(length(s), c)
    return c
end
@inline _coeff(c::Real, i) = c
@inline _coeff(c::Mat33, i) = c
@inline _coeff(c::AbstractVector, i) = @inbounds c[i]
@inline _diffusion_form(k::Real, u, v) = k*dot(u, v)
@inline _diffusion_form(k::Mat33, u, v) = dot(u, k*v)
@inline _mass_weight(::Type{T}, n, i, j, lumped) where {T} =
    lumped ? T(i==j) : T(1+(i==j))/T(n+1)

# One worker owns a complete sparse row. Accumulation order follows the
# original cell list even when many elements meet at a shared vertex.
@kernel function _assemble_p1!(values, a, space, diff, mass, lumped, direction, ::Val{N}) where {N}
    row = @index(Global, Linear)
    @inbounds begin
        T = eltype(values)
        for k in a.offsets[row]:(a.offsets[row+1]-1)
            values[k] = zero(T)
        end
        for idx in space.starts[row]:(space.starts[row+1]-1)
            slot = Int(space.incident[idx])
            cell, i = slot ÷ N+1, slot % N+1
            measure, gradients = fem_cell_geometry(space, cell)
            if !iszero(measure)
                mu = _coeff(diff, cell)*measure
                rho = _coeff(mass, cell)*measure/T(N)
                if direction !== nothing
                    # H is the spatial gradient of the nodal displacement.
                    # Its trace gives the relative change of cell measure.
                    dx, ddiff, dmass = direction
                    h = _cell_displacement(dx, space.cells[cell], gradients)
                    strain = _diffusion_strain(mu, h, space, space.cells[cell])
                    mu = mu*tr(h) + _coeff(ddiff, cell)*measure
                    rho = rho*tr(h) + _coeff(dmass, cell)*measure/T(N)
                end
                for j in 1:N
                    col = space.cells[cell][j]
                    k = bsr_block_index(a, row, col)
                    weight = _mass_weight(T, N, i, j, lumped)
                    value = _diffusion_form(mu, gradients[i], gradients[j]) + rho*weight
                    if direction !== nothing
                        value -= dot(gradients[i], strain*gradients[j])
                    end
                    values[k] += value
                end
            end
        end
    end
end

function _check_fem_matrix(a, s)
    a.offsets === s.offsets && a.columns === s.columns &&
    size(a) == (length(s.points), length(s.points)) && length(a.values) == length(s.columns) ||
        throw(ArgumentError("use a matrix returned by fem_assemble for this space"))
    _check_writable(a.values)
    _check_noalias(a.values, s)
end

"""
    fem_assemble(space; diffusion=1, mass=0, lumped=false, sync=false)

Assemble the scalar P1 stiffness and mass forms into one CSR matrix.
Diffusion can be a scalar, a world-space `Mat33`, or a vector with one such
value per cell. The stiffness integrand in row i and column j is
`dot(grad_i, diffusion * grad_j)`. The matrix need not be symmetric, but
the SPD solver requires the assembled system to be symmetric positive definite.
Mass can be a scalar or a vector of scalars. For the consistent mass
matrix alone, set diffusion=0 and mass=1. Lumped mass uses the row sums
on the diagonal. The returned matrix shares its sparsity pattern with space.
On a tape, the vertex positions and array coefficients are differentiable.
Coefficients passed by value are constant. Collapsed cells give zero derivatives.
"""
function fem_assemble(s::P1Space{N,T}; stream=nothing, kwargs...) where {N,T}
    return _with_stream(get_backend(s.points), stream) do
        n = length(s.points)
        values = similar(s.points, T, length(s.columns))
        a = BSRMatrix(n, n, s.offsets, s.columns, values)
        return fem_assemble!(a, s; kwargs...)
    end
end

"""Reassemble into existing storage after changing coordinates or coefficients."""
function fem_assemble!(a::BSRMatrix{T}, s::P1Space{N,T}; diffusion=1, mass=0, lumped::Bool=false,
    sync=false, stream=nothing, tape::Union{Nothing,Tape}=_current_tape()) where {N,T}
    return _with_stream(get_backend(a), stream) do
        _check_fem_matrix(a, s)
        diff, rho = _fem_diffusion(s, diffusion), _fem_coeff(s, mass)
        _check_noalias(a.values, diff, rho)
        if tape === nothing
            launch!(_assemble_p1!, a.values, a, s, diff, rho, lumped, nothing, Val(N);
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

@kernel function _p1_gradient!(out, s, field)
    i = @index(Global, Linear)
    @inbounds begin
        _, g = fem_cell_geometry(s, i)
        out[i] = _field_gradient(field, s.cells[i], g)
    end
end

"""Compute one constant gradient per cell. A tape differentiates nodal values and positions."""
function fem_gradient!(out::AbstractVector{Vec3{T}}, s::P1Space{N,T}, field::AbstractVector{T};
    sync=false, stream=nothing, tape::Union{Nothing,Tape}=_current_tape()) where {N,T}
    _check_lengths(length(s.points), field)
    _check_lengths(length(s), out)
    _check_writable(out)
    return _with_stream(get_backend(out), stream) do
        _check_noalias(out, s, field)
        if tape === nothing
            return launch!(_p1_gradient!, out, s, field; sync, tape=nothing)
        end
        _record_field_gradient!(tape, out, s, field, sync)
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

Impose Dirichlet conditions on marked vertices, preserving symmetry. Remove
constrained columns from free rows and move their contributions to the right
hand side. Prescribed values may be constant or supplied at all vertices.
A tape differentiates matrix values, rhs and a prescribed array at a fixed mask.
"""
function fem_dirichlet!(a::BSRMatrix{T}, rhs::AbstractVector{T}, s::P1Space{N,T},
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
