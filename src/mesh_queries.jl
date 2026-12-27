"""Count all forward triangle hits. A ray exactly on a shared edge may count both faces."""
@inline function mesh_query_ray_count_intersections(m::Mesh{T}, p::Vec3{T}, d::Vec3{T}) where {T}
    count = Int32(0)
    for face in bvh_query_ray(m.bvh, p, d)
        a, b, c = @inbounds _vertices(m.points, m.indices, face)
        count += Int32(ray_triangle_hit(p, d, a, b, c).hit)
    end
    return count
end

@inline function _classify(q::MeshQueryPoint{T}, inside) where {T}
    s = inside ? -one(T) : one(T)
    return MeshQueryPoint(true, s, q.face, q.u, q.v, q.distance)
end

# Resolve the sign method once on the host. A concrete function and a
# small tuple let a device kernel specialize on just that query.
struct _MeshSign{F,A}
    query::F
    args::A
end
@inline _point_query(m, p, d, signed::Bool) =
    signed ? mesh_query_point(m,p,d) : mesh_query_point_no_sign(m,p,d)
@inline _point_query(m, p, d, rule::_MeshSign) = rule.query(m,p,d,rule.args...)

_mesh_sign(::Type, signed::Bool) = signed
function _mesh_sign(T, signed::Symbol; options...)
    signed === :winding && return _winding_rule(T; options...)
    signed === :parity && return _parity_rule(T; options...)
    signed === :normal && return _normal_rule(T; options...)
    throw(ArgumentError("signed must be true, false, :winding, :parity or :normal"))
end
function _winding_rule(T; accuracy::Real=2, threshold::Real=0.5)
    a, t = T(accuracy), T(threshold)
    a > 0 && isfinite(t) || throw(ArgumentError("expected positive accuracy and finite threshold"))
    return _MeshSign(mesh_query_point_sign_winding_number, (a, t))
end
function _parity_rule(T; n_sample::Integer=1, perturbation_scale::Real=0.1)
    s = T(perturbation_scale)
    n_sample > 0 || throw(ArgumentError("n_sample must be positive"))
    isfinite(s) && s >= 0 || throw(ArgumentError("expected finite nonnegative perturbation_scale"))
    return _MeshSign(mesh_query_point_sign_parity, (Int(n_sample), s))
end
function _normal_rule(T; epsilon::Real=0.001)
    e = T(epsilon)
    isfinite(e) && e >= 0 || throw(ArgumentError("expected finite nonnegative epsilon"))
    return _MeshSign(mesh_query_point_sign_normal, (e,))
end

"""
    mesh_query_point_sign_parity(mesh, p, max_dist=Inf, n_sample=1, perturbation_scale=0.1)

Classify a closed surface independently of face orientation. Cast deterministic
perturbations of the (1,1,1) ray. At least half the rays must hit an odd
number of triangles. Prefer a positive, odd sample count to avoid ties.
"""
@inline function mesh_query_point_sign_parity(m::Mesh{T}, p::Vec3{T}, max_dist::Real=T(Inf),
    n_sample::Integer=1, perturbation_scale::Real=T(0.1)) where {T}
    q = mesh_query_point_no_sign(m, p, max_dist)
    q.result || return q
    rng = rand_init(42)
    votes = 0
    for _ in 1:n_sample
        d = Vec3{T}(1) + T(2)*T(perturbation_scale)*Vec3{T}(sample_unit_cube(rng))
        votes += isodd(mesh_query_ray_count_intersections(m, p, d))
    end
    return _classify(q, 2votes >= n_sample)
end

"""
    mesh_query_point_sign_winding_number(mesh, p, max_dist=Inf, accuracy=2, threshold=0.5)

Classify by whether the oriented winding number exceeds `threshold`.
For a mesh with `support_winding_number=true`, refine the approximation
when the estimated truncation error could change the sign. See
`mesh_winding_number` for the accuracy parameter.
"""
@inline function mesh_query_point_sign_winding_number(m::Mesh{T}, p::Vec3{T}, max_dist::Real=T(Inf),
    accuracy::Real=2, threshold::Real=T(0.5)) where {T}
    q = mesh_query_point_no_sign(m, p, max_dist)
    q.result || return q
    return _classify(q, _winding_inside(m, p, T(accuracy), T(threshold)))
end

@inline function _corner_angle(a, b, c)
    u, v, _ = _scaled_edges(b-a, c-a)
    return atan(norm(cross(u, v)), dot(u, v))
end

@inline function _feature_angle(p::Vec3{T}, a, b, c, tolerance) where {T}
    _within_radius(p-a, tolerance) && return _corner_angle(a, b, c)
    _within_radius(p-b, tolerance) && return _corner_angle(b, c, a)
    _within_radius(p-c, tolerance) && return _corner_angle(c, a, b)
    if _within_radius(p-closest_point_segment(p, a, b), tolerance) ||
       _within_radius(p-closest_point_segment(p, b, c), tolerance) ||
       _within_radius(p-closest_point_segment(p, c, a), tolerance)
        return T(pi)
    end
    return T(2pi)
end

"""
    mesh_query_point_sign_normal(mesh, p, max_dist=Inf, epsilon=0.001)

Classify using an angle-weighted pseudo-normal of the closest feature.
The neighborhood radius is epsilon times the mean edge length of the
closest triangle. Use consistent winding. Open surfaces have a local side
but no globally defined interior.
"""
@inline function mesh_query_point_sign_normal(m::Mesh{T}, p::Vec3{T}, max_dist::Real=T(Inf),
    epsilon::Real=T(0.001)) where {T}
    q = mesh_query_point_no_sign(m, p, max_dist)
    q.result || return q
    a, b, c = @inbounds _vertices(m.points, m.indices, q.face)
    hit = _barycentric(a, b, c, q.u, q.v)
    tolerance = max(zero(T), T(epsilon)) * (norm(a-b)+norm(b-c)+norm(c-a))/T(3)
    normal = zero(p)
    for face in mesh_query_sphere(m, hit, tolerance)
        u, v, w = @inbounds _vertices(m.points, m.indices, face)
        _collapsed(u, v, w) && continue
        nearest = closest_point_triangle(hit, u, v, w)
        if face == q.face || _within_radius(hit-nearest.position, tolerance)
            weight = _feature_angle(hit, u, v, w, tolerance)
            normal += weight * _face_normal(u, v, w)
        end
    end
    return _classify(q, dot(normal, p-hit) < 0)
end

struct _FarBounds{T}
    center::Vec3{T}
    min_dist::T
end

@inline function _intersects(b::AABB, q::_FarBounds)
    # The farthest box corner gives an upper bound on the subtree distance.
    delta = max.(abs.(b.lower-q.center), abs.(b.upper-q.center))
    return norm(delta) >= q.min_dist
end

"""Farthest vertex of a nondegenerate face strictly beyond min_dist."""
@inline function mesh_query_furthest_point_no_sign(m::Mesh{T}, p::Vec3{T}, min_dist::Real=0) where {T}
    best = MeshQueryPoint{T}(false, 0, 0, 0, 0, T(Inf))
    limit = T(min_dist)
    i = _root(m.bvh)
    while i != 0
        face, i = _next_leaf(m.bvh, _FarBounds(p, limit), i)
        face == 0 && break
        a, b, c = @inbounds _vertices(m.points, m.indices, face)
        _collapsed(a, b, c) && continue
        da, db, dc = norm(a-p), norm(b-p), norm(c-p)
        far = max(da, db, dc)
        if far > limit || (far == limit && face < best.face)
            u, v = T(far == da), T(far != da && far == db)
            best = MeshQueryPoint{T}(true, 0, face, u, v, far)
            limit = far
        end
    end
    return best
end
