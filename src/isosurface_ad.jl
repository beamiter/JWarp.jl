struct _RecordedSurface{D,F,V,L,T,S,G} <: _TapeEntry
    dest::D
    data::F
    vertices::V
    threshold::L
    basis::Mat33{T}
    saved::S
    gate::G
    owns_vertices::Bool
end
function _saved_bytes(e::_RecordedSurface)
    return sizeof(e.saved) + (e.gate === nothing ? 0 : sizeof(e.gate)) +
        (e.owns_vertices ? sizeof(e.vertices) : 0) +
        (e.threshold isa AbstractVector ? sizeof(e.threshold) : 0)
end

@inline _iso_sample(saved::AbstractVector{NTuple{8,T}}, i, c, node) where {T} =
    @inbounds saved[i][c+1]
@inline _iso_sample(saved::AbstractVector{NTuple{2,T}}, i, c, node) where {T} =
    @inbounds saved[i][iszero(c) ? 1 : 2]
@inline _iso_sample(saved::AbstractArray{T}, i, c, node) where {T<:AbstractFloat} = @inbounds saved[node]

@inline function _iso_derivative(a::T, b::T, numerator) where {T}
    span = b-a
    if !isfinite(span)
        half = T(0.5)
        return -(half*numerator)/(half*b - half*a)
    end
    return -numerator/span
end

# On each contributing edge the crossing is (1-t)*a + t*b = threshold.
# Thus dt = -((1-t)*da + t*db)/(b-a), before averaging over the sheet.
@inline function _iso_edge_delta!(df, j, k, a, b, t, g, ::Val{Reverse}) where {Reverse}
    if Reverse
        atomic_add!(df, j, _iso_derivative(a, b, (one(t)-t)*g))
        atomic_add!(df, k, _iso_derivative(a, b, t*g))
        return zero(t)
    end
    @inbounds return _iso_derivative(a, b, (one(t)-t)*df[j] + t*df[k])
end

@inline function _iso_vertex_delta!(df, i, vertex::_IsoVertex, saved, level, seed, reverse)
    edges = vertex.edges
    n = eltype(df)(count_ones(edges))
    sy, sz = size(df, 1), size(df, 1)*size(df, 2)
    seed = seed/n
    tangent = zero(seed)
    @inbounds while !iszero(edges)
        e = trailing_zeros(edges)
        u, v = _iso_edge(e)
        j = Int(vertex.node)+_iso_offset(u, sy, sz)
        k = Int(vertex.node)+_iso_offset(v, sy, sz)
        a, b = _iso_sample(saved, i, u, j), _iso_sample(saved, i, v, k)
        t = _iso_fraction(a, b, level)
        dt = _iso_edge_delta!(df, j, k, a, b, t, seed[1+(e >> 2)], reverse)
        tangent += _iso_axis(e, dt)
        edges &= edges-UInt16(1)
    end
    return tangent/n
end

@kernel function _iso_derivatives!(dv, df, vertices, saved, level, basis, gate, reverse::Val{Reverse}) where {Reverse}
    i = @index(Global, Linear)
    ready = _iso_ready(gate)
    @inbounds if ready && _iso_active(gate, i)
        seed = Reverse ? transpose(basis)*dv[i] : zero(eltype(dv))
        tangent = _iso_vertex_delta!(df, i, vertices[i], saved, _iso_level(level), seed, reverse)
        dv[i] = Reverse ? zero(eltype(dv)) : basis*tangent
    elseif ready
        dv[i] = zero(eltype(dv))
    end
end

function _iso_replay!(e::_RecordedSurface, buffers, reverse)
    launch!(_iso_derivatives!, buffers[e.dest], buffers[e.data], e.vertices, e.saved,
        e.threshold, e.basis, e.gate, reverse; tape=nothing)
    return nothing
end
_reverse_launch!(e::_RecordedSurface, adjoints) = _iso_replay!(e, adjoints, Val(true))
_forward_launch!(e::_RecordedSurface, tangents) = _iso_replay!(e, tangents, Val(false))
