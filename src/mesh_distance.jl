# The closest point minimizes squared distance over a triangle's barycentric
# coordinates. The envelope theorem gives the derivative with the optimal
# weights held fixed, even on an edge, away from feature-selection ties.
struct _MeshDifferential{T}
    vertices::NTuple{3,Int32}
    u::T
    v::T
    normal::Vec3{T}
end

@inline function _mesh_distance(m::Mesh{T}, p::Vec3{T}, cutoff::T, signed) where {T}
    q = _point_query(m, p, cutoff, signed)
    if !q.result
        ids = (Int32(0), Int32(0), Int32(0))
        return cutoff, _MeshDifferential(ids, zero(T), zero(T), zero(p))
    end
    ids = _face_indices(m, q.face)
    position = @inbounds mesh_eval_position(m, q.face, q.u, q.v)
    s = signed === false ? one(T) : q.sign
    n = iszero(q.distance) ? zero(p) : s * normalize(p - position)
    return s * q.distance, _MeshDifferential(ids, q.u, q.v, n)
end

"""
    mesh_sdf(mesh, point, max_dist=Inf)

Signed distance to a closed outward-oriented triangle mesh. Returns a positive
`max_dist` on a miss, including for points deeper inside than the cutoff.
"""
@inline mesh_sdf(m::Mesh{T}, p::Vec3{T}, max_dist::Real=T(Inf)) where {T} =
    first(_mesh_distance(m, p, T(max_dist), true))

"""Point derivative of `mesh_sdf`, choosing zero on the surface and on a miss."""
@inline mesh_sdf_gradient(m::Mesh{T}, p::Vec3{T}, max_dist::Real=T(Inf)) where {T} =
    last(_mesh_distance(m, p, T(max_dist), true)).normal

struct _RecordedMeshDistance{D,P,V,S} <: _TapeEntry
    dest::D
    points::P
    vertices::V
    saved::S
end
_saved_bytes(e::_RecordedMeshDistance) = sizeof(e.saved)

@kernel function _mesh_distances!(dest, mesh, points, cutoff, signed, groups, saved)
    i = @index(Global, Linear)
    @inbounds begin
        distance, differential = _mesh_distance(_query_mesh(mesh, groups, i), points[i], cutoff, signed)
        dest[i] = distance
        if saved !== nothing
            saved[i] = differential
        end
    end
end

"""
    batch_mesh_distances!(out, mesh, points; signed=true, max_dist=Inf, groups=nothing, tape=...)

Compute signed distances or, for open surfaces, use `signed=false`. Choose
`signed=:winding`, `:parity` or `:normal` with the same method-specific
keywords as [`batch_mesh_points!`](@ref). A miss
returns `max_dist`. Tape replay differentiates query points and mesh vertices
while holding the discrete face and sign choices fixed. The derivative is
zero on the surface and on a miss. Shared vertex adjoints use atomic adds,
so floating point summation order may vary. Supply groups as one label or
a vector of labels. A missing label gives a miss and zero derivatives.
"""
function batch_mesh_distances!(out::AbstractVector{T}, m::Mesh{T}, points::AbstractVector{Vec3{T}};
    signed::Union{Bool,Symbol}=true, max_dist::Real=T(Inf), groups=nothing, workgroupsize=256,
    sync=false, stream=nothing, tape::Union{Nothing,Tape}=_current_tape(), options...) where {T}
    _check_lengths(length(out), out, points)
    _check_writable(out)
    _check_query_groups(m, length(out), groups)
    rule = _mesh_sign(T, signed; options...)
    return _with_stream(get_backend(out), stream) do
        _check_noalias(out, m, points, groups)
        cutoff = T(max_dist)
        cutoff >= 0 || throw(ArgumentError("max_dist must be nonnegative"))
        if tape === nothing
            saved = nothing
        else
            _validate_tape_args(tape, (out, points, m.points))
            saved = similar(out, _MeshDifferential{T})
        end
        launch!(_mesh_distances!, out, m, points, cutoff, rule, groups, saved;
            workgroupsize, sync, tape=nothing)
        if tape !== nothing
            entry = _RecordedMeshDistance(out, points, m.points, saved)
            _commit!(tape, entry, (out, points, m.points))
        end
        return out
    end
end

@kernel function _mesh_distance_reverse!(dd, dp, dv, saved)
    i = @index(Global, Linear)
    @inbounds begin
        s = saved[i]
        a, b, c = s.vertices
        if a != 0
            g = dd[i]*s.normal
            dp[i] += g
            _scatter_add!(dv, a, -s.u * g)
            _scatter_add!(dv, b, -s.v * g)
            _scatter_add!(dv, c, (s.u + s.v - one(s.u)) * g)
        end
        dd[i] = zero(eltype(dd))
    end
end

@kernel function _mesh_distance_forward!(dd, dp, dv, saved)
    i = @index(Global, Linear)
    @inbounds begin
        s = saved[i]
        a, b, c = s.vertices
        if a != 0
            vertex_motion = _barycentric(dv[a], dv[b], dv[c], s.u, s.v)
            dd[i] = dot(s.normal, dp[i] - vertex_motion)
        else
            dd[i] = zero(eltype(dd))
        end
    end
end

function _reverse_launch!(entry::_RecordedMeshDistance, adjoints)
    dv = _scatter_storage(eltype(entry.dest), adjoints[entry.vertices])
    launch!(_mesh_distance_reverse!, adjoints[entry.dest], adjoints[entry.points], dv,
        entry.saved; tape=nothing)
    return nothing
end

function _forward_launch!(entry::_RecordedMeshDistance, tangents)
    launch!(_mesh_distance_forward!, tangents[entry.dest], tangents[entry.points],
        tangents[entry.vertices], entry.saved; tape=nothing)
    return nothing
end
