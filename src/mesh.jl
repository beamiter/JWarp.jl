"""
    Mesh(points, indices; velocities=nothing, index_base=1, builder=:auto,
         groups=nothing, support_winding_number=false)

A triangle mesh sharing its vector of points and optional velocities. Indices
can be flat (three consecutive indices per face), a 3×N matrix or a vector
of triples. They are checked and copied to one-based Int32 storage on the
points' backend. Keep the copied topology intact and the shared vectors at
their original length. Use `index_base=0` for zero-based input. Face IDs in all
query results are one-based. Call `refit!(mesh)` after moving vertices or
`rebuild!(mesh)` to also reorder the hierarchy. Supply one integer group
label per face to restrict queries to independent scenes. See `BVH` for builders.
Set `support_winding_number=true` to maintain a hierarchy of area moments
for accelerated winding queries. Both refit and rebuild update these moments.
"""
struct Mesh{T<:AbstractFloat,P<:AbstractVector{Vec3{T}},I<:AbstractVector{Int32},V,B<:BVH{T},W}
    points::P
    indices::I
    velocities::V
    bvh::B
    winding::W
    npoints::Int
end

Mesh(points, indices, velocities, bvh::BVH) = Mesh(points, indices, velocities, bvh, nothing)
Mesh(points, indices, velocities, bvh::BVH, winding) =
    Mesh(points, indices, velocities, bvh, winding, Int(length(points)))
Adapt.@adapt_structure Mesh
get_backend(m::Mesh) = get_backend(m.points)
Base.length(m::Mesh) = length(m.bvh)

# Retaining the length checked during index conversion lets refits and
# captured launches validate shared vectors without a device reduction.
_check_spatial_points(n, a) = _check_lengths(n, a)
_check_spatial_points(n, a::Vec3SoA) = _check_lengths(n, a.x, a.y, a.z)
function _buffers(m::Mesh)
    _check_spatial_points(m.npoints, m.points)
    m.velocities === nothing || _check_spatial_points(m.npoints, m.velocities)
    _check_lengths(3length(m), m.indices)
    m.winding === nothing || _check_lengths(max(length(m)-1, 0), m.winding)
    return (_buffers(m.points)..., m.indices, _buffers(m.velocities)...,
        _buffers(m.bvh)..., _buffers(m.winding)...)
end

function _index_count(indices::AbstractVector{<:Integer})
    length(indices) % 3 == 0 || throw(DimensionMismatch("expected three indices per face"))
    return length(indices)
end
function _index_count(indices::AbstractMatrix{<:Integer})
    size(indices, 1) == 3 || throw(DimensionMismatch("expected a 3×N face matrix"))
    return length(indices)
end
_index_count(indices::AbstractVector{<:NTuple{3,<:Integer}}) = 3length(indices)
@inline _index_at(indices::AbstractArray{<:Integer}, i) = @inbounds indices[i]
@inline _index_at(indices::AbstractVector{<:NTuple{3,<:Integer}}, i) =
    @inbounds indices[(i-1)÷3+1][(i-1)%3+1]

@kernel function _convert_mesh_indices!(ids, indices, base, n)
    i = @index(Global, Linear)
    @inbounds begin
        id = _index_at(indices, i)
        ids[i] = base <= id < base+n ? Int32(Int(id)-base+1) : Int32(0)
    end
end

function _mesh_ids(points, indices, base)
    _check_device(indices)
    n = _index_count(indices)
    if _index_backend(indices) isa CPU || get_backend(points) isa CPU
        raw = _index_backend(indices) isa CPU ? indices : Array(indices)
        ids = Vector{Int32}(undef, n)
        for i in eachindex(ids)
            id = _index_at(raw, i)
            base <= id < length(points) + base ||
                throw(ArgumentError("vertex index $id is out of bounds"))
            ids[i] = Int32(Int(id)-base+1)
        end
        return _copy_like(points, ids)
    end
    ids = similar(points, Int32, n)
    launch!(_convert_mesh_indices!, ids, indices, base, length(points); tape=nothing)
    all(>(Int32(0)), ids) || throw(ArgumentError("vertex index out of bounds"))
    return ids
end

_finite_points(points) = all(p -> all(isfinite, p), points)
_finite_points(points::Vec3SoA) = all(x -> all(isfinite, x), _buffers(points))

@inline function _face_indices(m, face)
    offset = 3 * Int(face)
    return @inbounds (m.indices[offset-2], m.indices[offset-1], m.indices[offset])
end

Base.@propagate_inbounds function _vertices(points, indices, face)
    i = 3 * Int(face)
    return points[indices[i-2]], points[indices[i-1]], points[indices[i]]
end

@inline function _refit_box(points, indices::AbstractVector{Int32}, face)
    a, b, c = @inbounds _vertices(points, indices, face)
    return _triangle_bounds(a, b, c)
end

function Mesh(points::AbstractVector{Vec3{T}}, indices;
    velocities::Union{Nothing,AbstractVector{Vec3{T}}}=nothing, index_base::Integer=1,
    builder=:auto, groups=nothing, support_winding_number::Bool=false) where {T}
    Base.require_one_based_indexing(points, indices)
    _check_backend(get_backend(points), points, velocities)
    _check_spatial_points(length(points), points)
    velocities === nothing || _check_spatial_points(length(points), velocities)
    index_base in (0, 1) || throw(ArgumentError("index_base must be 0 or 1"))
    length(points) <= typemax(Int32) || throw(ArgumentError("too many vertices for Int32 indices"))
    ids = _mesh_ids(points, indices, Int(index_base))
    _finite_points(points) || throw(ArgumentError("vertices must be finite"))
    bounds = _bounds(points, ids, length(ids)÷3)
    tree = BVH(bounds; builder, groups)
    moments = support_winding_number ? similar(ids, _WindingMoment{T}, max(length(tree)-1, 0)) : nothing
    return _update_winding!(Mesh(points, ids, velocities, tree, moments))
end

"""Recompute the mesh hierarchy on its backend after updating vertex positions."""
function refit!(mesh::Mesh; workgroupsize=256, stream=nothing, sync=false)
    _check_backend(get_backend(mesh), mesh)
    _refit!(mesh.bvh, mesh.points, mesh.indices; workgroupsize, stream,
        sync=sync && !_has_moments(mesh))
    return _update_winding!(mesh; workgroupsize, stream, sync)
end

"""Rebuild the mesh hierarchy after large deformations without changing face IDs."""
function rebuild!(mesh::Mesh; stream=nothing, sync=false, kwargs...)
    backend = get_backend(mesh)
    _check_backend(backend, mesh)
    _with_stream(backend, stream) do
        boxes = _bounds(mesh.points, mesh.indices, length(mesh))
        rebuild!(mesh.bvh, boxes; sync=sync && !_has_moments(mesh), kwargs...)
        _update_winding!(mesh; sync)
    end
    return mesh
end

"""Return the mesh's triangle bounding volume hierarchy."""
@inline mesh_get_bvh(m::Mesh) = m.bvh
"""Return the one-based vertex ID at a one-based flat face-vertex slot."""
Base.@propagate_inbounds mesh_get_index(m::Mesh, i::Integer) = m.indices[i]
"""Read the position referred to by a flat face-vertex slot."""
Base.@propagate_inbounds mesh_get_point(m::Mesh, i::Integer) = m.points[m.indices[i]]
"""Read the velocity at a flat face-vertex slot, defaulting to zero."""
Base.@propagate_inbounds function mesh_get_velocity(m::Mesh{T}, i::Integer) where {T}
    return m.velocities === nothing ? zero(Vec3{T}) : m.velocities[m.indices[i]]
end

"""Interpolate position on a face with weights u, v and 1-u-v in vertex order."""
Base.@propagate_inbounds function mesh_eval_position(
    m::Mesh{T},
    face::Integer,
    u::Real,
    v::Real,
) where {T}
    a, b, c = _vertices(m.points, m.indices, face)
    return _barycentric(a, b, c, T(u), T(v))
end

"""Interpolate velocity on a face with weights u, v and 1-u-v. Missing velocities give zero."""
Base.@propagate_inbounds function mesh_eval_velocity(
    m::Mesh{T},
    face::Integer,
    u::Real,
    v::Real,
) where {T}
    m.velocities === nothing && return zero(Vec3{T})
    a, b, c = _vertices(m.velocities, m.indices, face)
    return _barycentric(a, b, c, T(u), T(v))
end

"""Compute the face's unit normal from vertex winding, choosing zero on a collapsed face."""
Base.@propagate_inbounds function mesh_eval_face_normal(m::Mesh, face::Integer)
    a, b, c = _vertices(m.points, m.indices, face)
    return _face_normal(a, b, c)
end

"""Iterate over face IDs whose bounds overlap the box, for broad-phase queries."""
@inline mesh_query_aabb(m::Mesh, args...) = bvh_query_aabb(m.bvh, args...)
"""Iterate over face IDs whose bounds intersect a closed sphere."""
@inline mesh_query_sphere(m::Mesh, p::Vec3, r::Real) = bvh_query_sphere(m.bvh, p, r)

"""Ray query result. On a miss, result is false, face is zero and t is infinite."""
struct MeshQueryRay{T<:AbstractFloat}
    result::Bool
    t::T
    u::T
    v::T
    sign::T
    normal::Vec3{T}
    face::Int32
end

@inline _mesh_miss(::Type{T}) where {T} =
    MeshQueryRay{T}(false, T(Inf), 0, 0, 0, zero(Vec3{T}), 0)

@inline function _mesh_ray(m::Mesh{T}, o::Vec3{T}, d::Vec3{T}, limit::T, any_hit) where {T}
    best = _mesh_miss(T)
    (limit > 0 && !iszero(d)) || return best
    i = _root(m.bvh)
    while i != 0
        face, i = _next_leaf(m.bvh, _RayBounds(o, d, min(limit, best.t)), i)
        face == 0 && break
        a, b, c = @inbounds _vertices(m.points, m.indices, face)
        h = ray_triangle_hit(o, d, a, b, c, limit)
        if h.hit && (h.t < best.t || (h.t == best.t && face < best.face))
            best = MeshQueryRay(true, h.t, h.u, h.v, h.sign, h.normal, face)
            any_hit && break
        end
    end
    return best
end

"""
    mesh_query_ray(mesh, origin, direction, max_t=Inf)

Find the closest triangle on [0, max_t). Parameter t is measured in multiples
of the direction. The face normal follows the vertex winding. On a tie the
lowest face index wins. Use `mesh_eval_position(mesh, hit.face, hit.u, hit.v)`
after checking `hit.result`.
"""
@inline mesh_query_ray(m::Mesh{T}, o::Vec3{T}, d::Vec3{T}, max_t::Real=T(Inf)) where {T} =
    _mesh_ray(m, o, d, T(max_t), false)

"""Return true as soon as a triangle hit is found on the ray interval [0,max_t)."""
@inline mesh_query_ray_anyhit(m::Mesh{T}, o::Vec3{T}, d::Vec3{T}, max_t::Real=T(Inf)) where {T} =
    _mesh_ray(m, o, d, T(max_t), true).result

"""Closest-point result with unsigned distance. Face zero denotes a miss."""
struct MeshQueryPoint{T<:AbstractFloat}
    result::Bool
    sign::T
    face::Int32
    u::T
    v::T
    distance::T
end

"""Closest nondegenerate face strictly nearer than max_dist, without classifying the sign."""
@inline function mesh_query_point_no_sign(m::Mesh{T}, p::Vec3{T}, max_dist::Real=T(Inf)) where {T}
    limit = T(max_dist)
    best = MeshQueryPoint{T}(false, 0, 0, 0, 0, T(Inf))
    limit > 0 || return best
    i = _root(m.bvh)
    while i != 0
        face, i = _next_leaf(m.bvh, _SphereBounds(p, limit), i)
        face == 0 && break
        a, b, c = @inbounds _vertices(m.points, m.indices, face)
        _collapsed(a, b, c) && continue
        q = closest_point_triangle(p, a, b, c)
        distance = norm(q.position-p)
        if distance < limit || (distance == limit && face < best.face)
            best = MeshQueryPoint{T}(true, 0, face, q.u, q.v, distance)
            limit = distance
        end
    end
    return best
end

"""
    mesh_query_point(mesh, p, max_dist=Inf)

Closest face and inside/outside sign for a closed mesh with outward winding.
The sign is negative inside. Classification uses a majority vote of the first
hit orientations along +x, +y, +z. A miss votes outside. The distance cutoff
applies only to the nearest point. For open surfaces use `mesh_query_point_no_sign`.
"""
@inline function mesh_query_point(m::Mesh{T}, p::Vec3{T}, max_dist::Real=T(Inf)) where {T}
    best = mesh_query_point_no_sign(m, p, max_dist)
    best.result || return best
    inside = 0
    for i in 1:3
        h = mesh_query_ray(m, p, _axis(T, i, one(T)))
        inside += h.sign < 0
    end
    return _classify(best, inside >= 2)
end

@kernel function _mesh_rays!(hits, mesh, origins, dirs, max_t, groups)
    i = @index(Global, Linear)
    @inbounds hits[i] = mesh_query_ray(_query_mesh(mesh, groups, i), origins[i], dirs[i], max_t)
end

"""Write one `MeshQueryRay` per origin and direction on the mesh's backend. Supply groups as a label or one per query."""
function batch_mesh_rays!(out::AbstractVector{MeshQueryRay{T}}, m::Mesh{T},
    origins::AbstractVector{Vec3{T}}, dirs::AbstractVector{Vec3{T}};
    max_t::Real=T(Inf), groups=nothing, workgroupsize=256, sync=false, stream=nothing) where {T}
    _check_lengths(length(out), out, origins, dirs)
    _check_writable(out)
    _check_query_groups(m, length(out), groups)
    return _with_stream(get_backend(out), stream) do
        _check_noalias(out, m, origins, dirs, groups)
        return launch!(_mesh_rays!, out, m, origins, dirs, T(max_t), groups; workgroupsize, sync)
    end
end

@kernel function _mesh_points!(hits, mesh, points, max_dist, signed, groups)
    i = @index(Global, Linear)
    @inbounds begin
        p = points[i]
        target = _query_mesh(mesh, groups, i)
        hits[i] = _point_query(target, p, max_dist, signed)
    end
end

"""
    batch_mesh_points!(out, mesh, points; max_dist=Inf, signed=true, groups=nothing, ...)

Write one `MeshQueryPoint` per point. Set `signed=false` for unsigned
queries. A missing group gives a miss. For another classification method
use `signed=:winding` with optional `accuracy` and `threshold` keywords,
`signed=:parity` with `n_sample` and `perturbation_scale`, or
`signed=:normal` with `epsilon`. Defaults match the corresponding scalar query.
"""
function batch_mesh_points!(out::AbstractVector{MeshQueryPoint{T}}, m::Mesh{T},
    points::AbstractVector{Vec3{T}}; max_dist::Real=T(Inf), signed::Union{Bool,Symbol}=true,
    groups=nothing, workgroupsize=256, sync=false, stream=nothing, options...) where {T}
    _check_lengths(length(out), out, points)
    _check_writable(out)
    _check_query_groups(m, length(out), groups)
    rule = _mesh_sign(T, signed; options...)
    return _with_stream(get_backend(out), stream) do
        _check_noalias(out, m, points, groups)
        return launch!(_mesh_points!, out, m, points, T(max_dist), rule, groups; workgroupsize, sync)
    end
end
