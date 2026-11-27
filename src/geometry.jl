"""Signed distance to a sphere: negative inside and positive outside."""
@inline sphere_sdf(point::Vec3{T}, center::Vec3{T}, radius::T) where {T} =
    norm3(point - center) - radius

"""Gradient of sphere SDF; chooses zero at the non-differentiable center."""
@inline sphere_sdf_gradient(point::Vec3{T}, center::Vec3{T}) where {T} =
    normalize3(point - center)

"""Signed distance to a plane with a unit normal and scalar plane offset."""
@inline plane_sdf(point::Vec3{T}, unit_normal::Vec3{T}, offset::T) where {T} =
    dot3(point, unit_normal) - offset

# Geometric normals distinguish an exact zero from any finite nonzero
# displacement. Scale before squaring; component-wise division does not
# overflow a reciprocal when the largest component is subnormal.
@inline function _geometry_length_normal(v::Vec3{T}, zero_normal::Vec3{T}) where {T}
    scale = max(abs(v.x), abs(v.y), abs(v.z))
    iszero(scale) && return (zero(T), zero_normal)
    scaled = Vec3{T}(v.x / scale, v.y / scale, v.z / scale)
    length_scaled = norm3(scaled)
    return (scale * length_scaled, scaled / length_scaled)
end

"""
Pairwise sphere contact. `normal` points from the center of A toward B.
`signed_distance < 0` represents penetration. For coincident centers,
the normal is deterministically chosen as the positive x-axis.
"""
struct SphereContact{T<:AbstractFloat}
    signed_distance::T
    normal::Vec3{T}
end

@inline function sphere_sphere_contact(
    center_a::Vec3{T}, radius_a::T,
    center_b::Vec3{T}, radius_b::T,
) where {T<:AbstractFloat}
    diff = center_b - center_a
    fallback = Vec3{T}(one(T), zero(T), zero(T))
    dist, normal = _geometry_length_normal(diff, fallback)
    return SphereContact{T}(dist - radius_a - radius_b, normal)
end

"""A ray-sphere result. `t` is +Inf on a miss; ray need not be normalized."""
struct RayHit{T<:AbstractFloat}
    hit::Bool
    t::T
    normal::Vec3{T}
end

@inline function _ray_miss(::Type{T}) where {T<:AbstractFloat}
    return RayHit{T}(false, T(Inf), zero(Vec3{T}))
end

"""
    ray_sphere_hit(origin, direction, center, radius)

Find the nearest non-negative ray parameter for a sphere intersection.
The direction need not be normalized. Multiplying it by a positive scale
keeps the hit point and rescales `t` inversely, up to floating-point
rounding. A zero or non-finite direction, or a non-finite hit parameter,
returns a miss. A hit with exactly zero radial displacement has a zero normal.
"""
@inline function ray_sphere_hit(
    origin::Vec3{T}, direction::Vec3{T},
    center::Vec3{T}, radius::T,
) where {T<:AbstractFloat}
    # Scale by the largest component before forming any squared norms. A
    # nonzero direction can be far smaller than eps(T), or large enough that
    # squaring it overflows. Divide components directly (no reciprocal of s).
    scale = max(abs(direction.x), abs(direction.y), abs(direction.z))
    isfinite(scale) && !iszero(scale) || return _ray_miss(T)
    d = Vec3{T}(direction.x / scale, direction.y / scale, direction.z / scale)
    oc = origin - center
    a = dot3(d, d)
    b = dot3(oc, d)
    c = dot3(oc, oc) - radius * radius
    # Use the perpendicular component instead of subtracting two large
    # axial terms in b^2 - a*c (the discriminant for the half-b form).
    perpendicular = cross3(oc, d)
    discriminant = a * (radius * radius) - dot3(perpendicular, perpendicular)
    isfinite(discriminant) && discriminant >= zero(T) || return _ray_miss(T)

    # Stable quadratic roots: use their product for the root that would
    # otherwise subtract nearly equal values. Handle the double root at 0.
    q = -b - copysign(sqrt(discriminant), b)
    u1 = q / a
    u2 = iszero(q) ? u1 : c / q
    near, far = minmax(u1, u2)
    u = near >= zero(T) ? near : far
    isfinite(u) && u >= zero(T) || return _ray_miss(T)
    t = u / scale
    isfinite(t) || return _ray_miss(T)

    _, normal = _geometry_length_normal(oc + d * u, zero(Vec3{T}))
    return RayHit{T}(true, t, normal)
end
