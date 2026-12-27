# Vertices carry geometry. Quadratic edge nodes follow their endpoints,
# including during replay with a velocity field as the tangent input.
Base.@propagate_inbounds function _node_position(points, edges, i)
    n = length(points)
    if edges === nothing || i <= n
        return points[i]
    end
    u, v = edges[i-n]
    @inbounds return points[u]/2 + points[v]/2
end

"""World position of one finite element node. Callable inside kernels."""
Base.@propagate_inbounds fem_node_position(s::_SimplexSpace, i::Integer) =
    _node_position(_fem_geometry(s).points, _fem_edges(s), i)

@kernel function _node_positions!(out, points, edges)
    i = @index(Global, Linear)
    @inbounds out[i] = _node_position(points, edges, i)
end

struct _RecordedNodes{O,P,E} <: _TapeEntry
    out::O
    points::P
    edges::E
end
_saved_bytes(::_RecordedNodes) = 0

@kernel function _node_positions_reverse!(out, dx, edges, n)
    i = @index(Global, Linear)
    @inbounds begin
        seed = out[i]
        if edges === nothing || i <= n
            _scatter_add!(dx, i, seed)
        else
            a, b = edges[i-n]
            _scatter_add!(dx, a, seed/2)
            _scatter_add!(dx, b, seed/2)
        end
        out[i] = zero(seed)
    end
end

function _reverse_launch!(e::_RecordedNodes, adjoints)
    dx = _scatter_storage(eltype(eltype(e.points)), adjoints[e.points])
    launch!(_node_positions_reverse!, adjoints[e.out], dx, e.edges, length(e.points); tape=nothing)
    return nothing
end

function _forward_launch!(e::_RecordedNodes, tangents)
    launch!(_node_positions!, tangents[e.out], tangents[e.points], e.edges; tape=nothing)
    return nothing
end

"""Return current world positions in global degree-of-freedom order."""
function fem_node_positions(s::_SimplexSpace{N,T}; stream=nothing, kwargs...) where {N,T}
    return _with_stream(get_backend(s), stream) do
        out = similar(s.starts, Vec3{T}, fem_dof_count(s))
        return fem_node_positions!(out, s; kwargs...)
    end
end

"""
    fem_node_positions!(out, space; sync=false, stream=nothing, tape=...)

Write the positions of all finite element nodes. The output must be
disjoint from the mesh points. On a tape each midpoint distributes
half its adjoint to each endpoint.
"""
function fem_node_positions!(out::AbstractVector{Vec3{T}}, s::_SimplexSpace{N,T};
    sync=false, stream=nothing, tape::Union{Nothing,Tape}=_current_tape()) where {N,T}
    _check_lengths(fem_dof_count(s), out)
    _check_writable(out)
    points, edges = _fem_geometry(s).points, _fem_edges(s)
    return _with_stream(get_backend(out), stream) do
        _check_noalias(out, s)
        tape === nothing || _validate_tape_args(tape, (out, points))
        launch!(_node_positions!, out, points, edges; sync, tape=nothing)
        tape === nothing || _commit!(tape, _RecordedNodes(out, points, edges), (out, points))
        return out
    end
end

@inline _fem_centroid(::_SimplexSpace{N,T}) where {N,T} = ntuple(_ -> inv(T(N)), Val(N))

# The local basis and connectivity both use one-based indices. Batched
# calls check their inputs once on the host before launching the kernel.
@inline function _check_sample_indices(a, n)
    firstindex(a) == 1 || throw(ArgumentError("finite element samples require one-based indexing"))
    length(a) == n || throw(DimensionMismatch("invalid finite element sample length"))
end

function _fem_coordinates(s::_SimplexSpace{N,T}, coords) where {N,T}
    coords === nothing && return _fem_centroid(s)
    coords isa Union{Tuple,StaticArrays.StaticVector} && all(x -> x isa Real, coords) ||
        throw(ArgumentError("expected a tuple or static vector of barycentric coordinates"))
    length(coords) == N || throw(DimensionMismatch("expected $N barycentric coordinates"))
    values = ntuple(i -> T(coords[i]), Val(N))
    all(isfinite, values) && isapprox(sum(values), one(T)) ||
        throw(ArgumentError("barycentric coordinates must be finite and sum to one"))
    return values
end

@inline _fem_basis_gradients(::P1Space, g, coords) = g
@inline function _fem_basis_gradients(::P2Space{N,M,T}, g, coords) where {N,M,T}
    return ntuple(Val(M)) do i
        @inbounds begin
            a, b = _p2_pairs(Val(N))[i]
            u, v = T(coords[a]), T(coords[b])
            a == b ? (4u-1)*g[a] : 4*(u*g[b] + v*g[a])
        end
    end
end

"""
    fem_cell_geometry(space::P2Space, cell[, barycentric])

Return cell measure and gradients of all local basis functions at a
barycentric sample, by default the centroid. Collapsed cells give zeros.
"""
Base.@propagate_inbounds function fem_cell_geometry(s::P2Space{N}, cell::Integer,
    coords=_fem_centroid(s)) where {N}
    @boundscheck _check_sample_indices(coords, N)
    measure, g = fem_cell_geometry(s.geometry, cell)
    return measure, _fem_basis_gradients(s, g, coords)
end

"""
    fem_gradient(space, field, cell[, barycentric])

Evaluate a scalar field's world gradient inside a kernel. Pass a tuple
or static vector of barycentric coordinates in local vertex order.
The default sample is the centroid.
"""
Base.@propagate_inbounds function fem_gradient(s::_SimplexSpace{N,T}, field::AbstractVector{T},
    cell::Integer, coords=_fem_centroid(s)) where {N,T}
    @boundscheck _check_sample_indices(field, fem_dof_count(s))
    @boundscheck _check_sample_indices(coords, N)
    _, g = fem_cell_geometry(_fem_geometry(s), cell)
    return _field_gradient(field, s.cells[cell], _fem_basis_gradients(s, g, coords))
end

@inline _fem_weights(::P1Space{N,T}, coords) where {N,T} = ntuple(i -> T(coords[i]), Val(N))
@inline function _fem_weights(::P2Space{N,M,T}, coords) where {N,M,T}
    return ntuple(Val(M)) do i
        @inbounds begin
            a, b = _p2_pairs(Val(N))[i]
            u, v = T(coords[a]), T(coords[b])
            a == b ? u*(2u-1) : 4u*v
        end
    end
end

@inline function _field_value(field, ids, weights)
    value = zero(eltype(field))
    @inbounds for i in 1:length(ids)
        value += weights[i]*field[ids[i]]
    end
    return value
end

"""
    fem_value(space, field, cell[, barycentric])

Interpolate scalar nodal values at a barycentric sample inside a kernel.
The default sample is the centroid.
"""
Base.@propagate_inbounds function fem_value(s::_SimplexSpace{N,T}, field::AbstractVector{T},
    cell::Integer, coords=_fem_centroid(s)) where {N,T}
    @boundscheck _check_sample_indices(field, fem_dof_count(s))
    @boundscheck _check_sample_indices(coords, N)
    return _field_value(field, s.cells[cell], _fem_weights(s, coords))
end

@kernel function _fem_values!(out, field, cells, weights)
    cell = @index(Global, Linear)
    @inbounds out[cell] = _field_value(field, cells[cell], weights)
end

struct _RecordedFieldValue{O,S,F,W} <: _TapeEntry
    out::O
    space::S
    field::F
    weights::W
end
_saved_bytes(::_RecordedFieldValue) = 0

@kernel function _field_value_reverse!(df, out, starts, incident, weights)
    i = @index(Global, Linear)
    @inbounds begin
        value = df[i]
        for k in starts[i]:(starts[i+1]-1)
            cell, slot = divrem(Int(incident[k]), length(weights))
            value += weights[slot+1]*out[cell+1]
        end
        df[i] = value
    end
end

function _reverse_launch!(e::_RecordedFieldValue, adjoints)
    out = adjoints[e.out]
    launch!(_field_value_reverse!, adjoints[e.field], out, e.space.starts, e.space.incident,
        e.weights; tape=nothing)
    fill!(out, zero(eltype(out)))
    return nothing
end

function _forward_launch!(e::_RecordedFieldValue, tangents)
    launch!(_fem_values!, tangents[e.out], tangents[e.field], e.space.cells, e.weights; tape=nothing)
    return nothing
end

"""
    fem_value!(out, space, field; barycentric=nothing, sync=false, stream=nothing)

Interpolate a scalar field in every cell at the same reference sample.
The default sample is the centroid. A tape differentiates nodal values
at fixed barycentric coordinates.
"""
function fem_value!(out::AbstractVector{T}, s::_SimplexSpace{N,T}, field::AbstractVector{T};
    barycentric=nothing, sync=false, stream=nothing,
    tape::Union{Nothing,Tape}=_current_tape()) where {N,T}
    weights = _fem_weights(s, _fem_coordinates(s, barycentric))
    _check_lengths(fem_dof_count(s), field)
    _check_lengths(length(s), out)
    _check_writable(out)
    return _with_stream(get_backend(out), stream) do
        _check_noalias(out, s, field)
        tape === nothing || _validate_tape_args(tape, (out, field))
        launch!(_fem_values!, out, field, s.cells, weights; sync, tape=nothing)
        if tape !== nothing
            _commit!(tape, _RecordedFieldValue(out, s, field, weights), (out, field))
        end
        return out
    end
end
