"""Look up a mesh group. A missing label returns -1, the global query root."""
@inline mesh_get_group_root(m::Mesh, group::Integer) = bvh_get_group_root(m.bvh, group)

# A scoped mesh shares positions, indices and bounds. Nested queries (the
# sign rays, normal neighborhood and winding sum) use the same range.
@inline _scoped_mesh(m::Mesh, root) =
    Mesh(m.points, m.indices, m.velocities, _scoped_bvh(m.bvh, root), m.winding)
@inline _intersects(::AABB, ::Nothing) = true
@inline _winding_faces(b::BVH) = b.groups isa _GroupWindow ? _BVHQuery(b, nothing) : Base.OneTo(length(b))

@inline mesh_query_ray(m::Mesh, p::Vec3, d::Vec3, max_t::Real, root::Integer) =
    mesh_query_ray(_scoped_mesh(m, root), p, d, max_t)
@inline mesh_query_ray_anyhit(m::Mesh, p::Vec3, d::Vec3, max_t::Real, root::Integer) =
    mesh_query_ray_anyhit(_scoped_mesh(m, root), p, d, max_t)
@inline mesh_query_ray_count_intersections(m::Mesh, p::Vec3, d::Vec3, root::Integer) =
    mesh_query_ray_count_intersections(_scoped_mesh(m, root), p, d)
@inline mesh_query_sphere(m::Mesh, p::Vec3, r::Real, root::Integer) =
    bvh_query_sphere(m.bvh, p, r, root)
@inline mesh_query_point(m::Mesh, p::Vec3, limit::Real, root::Integer) =
    mesh_query_point(_scoped_mesh(m, root), p, limit)
@inline mesh_query_point_no_sign(m::Mesh, p::Vec3, limit::Real, root::Integer) =
    mesh_query_point_no_sign(_scoped_mesh(m, root), p, limit)
@inline mesh_query_furthest_point_no_sign(m::Mesh, p::Vec3, limit::Real, root::Integer) =
    mesh_query_furthest_point_no_sign(_scoped_mesh(m, root), p, limit)
@inline mesh_query_point_sign_normal(m::Mesh, p::Vec3, limit::Real, eps::Real, root::Integer) =
    mesh_query_point_sign_normal(_scoped_mesh(m, root), p, limit, eps)
@inline mesh_query_point_sign_parity(
    m::Mesh,
    p::Vec3,
    limit::Real,
    n::Integer,
    scale::Real,
    root::Integer,
) =
    mesh_query_point_sign_parity(_scoped_mesh(m, root), p, limit, n, scale)
@inline mesh_query_point_sign_winding_number(m::Mesh, p::Vec3, limit::Real, accuracy::Real,
    threshold::Real,
    root::Integer) = mesh_query_point_sign_winding_number(_scoped_mesh(m, root), p, limit, accuracy, threshold)
@inline mesh_winding_number(m::Mesh, p::Vec3, root::Integer; accuracy=2) =
    mesh_winding_number(_scoped_mesh(m, root), p; accuracy)
@inline mesh_sdf(m::Mesh, p::Vec3, limit::Real, root::Integer) = mesh_sdf(_scoped_mesh(m, root), p, limit)
@inline mesh_sdf_gradient(m::Mesh, p::Vec3, limit::Real, root::Integer) =
    mesh_sdf_gradient(_scoped_mesh(m, root), p, limit)

function _check_query_groups(m, n, groups)
    groups === nothing && return
    m.bvh.groups isa _GroupIndex || throw(ArgumentError("mesh has no group labels"))
    if groups isa AbstractVector{<:Integer}
        _check_lengths(n, groups)
        _check_backend(get_backend(m), groups)
    elseif !(groups isa Integer)
        throw(ArgumentError("expected an integer group or a vector of integer groups"))
    end
    return nothing
end

@inline _query_mesh(m, ::Nothing, i) = m
@inline function _query_mesh(m, groups, i)
    group = groups isa Integer ? groups : (@inbounds groups[i])
    root = mesh_get_group_root(m, group)
    # A missing requested label must be a miss, never a global query.
    return _scoped_mesh(m, max(root, Int32(0)))
end
