"""Signed distance to a sphere, negative inside and positive outside."""
@inline sphere_sdf(point::Vec3{T}, center::Vec3{T}, radius::T) where {T} =
    norm3(point - center) - radius

"""Sphere SDF gradient with a zero value at the center."""
@inline sphere_sdf_gradient(point::Vec3{T}, center::Vec3{T}) where {T} =
    normalize3(point - center)

"""Signed distance to a plane with a unit normal and scalar plane offset."""
@inline plane_sdf(point::Vec3{T}, unit_normal::Vec3{T}, offset::T) where {T} =
    dot3(point, unit_normal) - offset

"""
Pairwise sphere contact. `normal` points from the center of A toward B.
`signed_distance < 0` represents penetration. For coincident centers,
the normal is deterministically chosen as the positive x-axis.
"""
struct SphereContact{T<:AbstractFloat}
    signed_distance::T
    normal::Vec3{T}
end

"""Return the separation and unit normal from sphere A toward B, choosing +x at coincidence."""
@inline function sphere_sphere_contact(
    center_a::Vec3{T}, radius_a::T,
    center_b::Vec3{T}, radius_b::T,
) where {T<:AbstractFloat}
    diff = center_b - center_a
    dist = norm3(diff)
    normal = _normalize(diff, Vec3{T}(one(T), zero(T), zero(T)), dist)
    return SphereContact{T}(dist - radius_a - radius_b, normal)
end

"""A primitive ray hit with parameter t, infinite on a miss, and a surface normal."""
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
A zero direction or negative radius misses. Projecting onto the ray avoids
subtracting two large squared distances for distant spheres.
"""
@inline function ray_sphere_hit(
    origin::Vec3{T}, direction::Vec3{T},
    center::Vec3{T}, radius::T,
) where {T<:AbstractFloat}
    radius >= 0 || return _ray_miss(T)
    # Leave room for the center difference, projection and exit distance.
    # Scaling the direction as well preserves the ray parameter.
    if max(maximum(abs, origin), maximum(abs, center), maximum(abs, direction), radius) > floatmax(T)/8
        origin, center, direction, radius = origin/8, center/8, direction/8, radius/8
    end
    speed = norm(direction)
    speed > 0 || return _ray_miss(T)
    unit = direction / speed
    delta = center - origin
    along = dot(delta, unit)
    perp = delta - along * unit
    # Compute the half chord in units of the radius if its square would
    # overflow or underflow. A point sphere has no chord to rescale.
    if iszero(radius)
        iszero(perp) || return _ray_miss(T)
        h = zero(T)
    elseif sqrt(floatmin(T)) <= radius <= sqrt(floatmax(T))/T(2)
        h2 = radius * radius - dot(perp, perp)
        h2 >= 0 || return _ray_miss(T)
        h = sqrt(h2)
    else
        h2 = one(T) - length_sq(perp / radius)
        h2 >= 0 || return _ray_miss(T)
        h = radius * sqrt(h2)
    end
    offset = along >= h ? -h : h
    t = (along + offset) / speed
    t >= 0 || return _ray_miss(T)
    return RayHit{T}(true, t, normalize(offset * unit - perp))
end

"""Closest point on a segment. A zero-length segment reduces to its endpoint."""
@inline function closest_point_segment(p::Vec3{T}, a::Vec3{T}, b::Vec3{T}) where {T}
    return lerp(a, b, _segment_parameter(p, a, b))
end

@inline function _segment_parameter(p::Vec3{T}, a::Vec3{T}, b::Vec3{T}) where {T}
    ab = b - a
    m = maximum(abs, ab)
    # Detect extreme scales before the dot product. Some device compilers
    # assume finite operands even when a squared edge would overflow.
    if m < sqrt(floatmin(T)) || m > sqrt(floatmax(T))/T(2)
        iszero(m) && return zero(T)
        unit = ab/m
        return clamp(dot((p-a)/m, unit)/length_sq(unit), zero(T), one(T))
    end
    return clamp(dot(p - a, ab) / length_sq(ab), zero(T), one(T))
end

"""Distance to the surface of a capsule whose axis segment runs from a to b."""
@inline capsule_sdf(p::Vec3{T}, a::Vec3{T}, b::Vec3{T}, r::T) where {T} =
    norm(p - closest_point_segment(p, a, b)) - r
"""Return the outward direction from the nearest point of the axis segment, or zero on it."""
@inline capsule_sdf_gradient(p::Vec3, a::Vec3, b::Vec3) =
    normalize(p - closest_point_segment(p, a, b))

"""Signed distance to an axis-aligned box specified by center and half extents."""
@inline function box_sdf(p::Vec3{T}, center::Vec3{T}, half::Vec3{T}) where {T}
    q = abs.(p - center) - half
    return norm(max.(q, zero(T))) + min(maximum(q), zero(T))
end

@inline function _axis(::Type{T}, i, s) where {T}
    z = zero(T)
    return Vec3{T}(i == 1 ? s : z, i == 2 ? s : z, i == 3 ? s : z)
end

"""Outward box gradient, breaking interior ties in x, y, z order."""
@inline function box_sdf_gradient(p::Vec3{T}, center::Vec3{T}, half::Vec3{T}) where {T}
    v = p - center
    q = abs.(v) - half
    if maximum(q) > 0
        return normalize(v - clamp.(v, -half, half))
    end
    i = q.x >= max(q.y, q.z) ? 1 : (q.y >= q.z ? 2 : 3)
    return _axis(T, i, v[i] < 0 ? -one(T) : one(T))
end

"""Nearest forward intersection with a plane given by dot(p, unit_normal) = offset."""
@inline function ray_plane_hit(
    origin::Vec3{T},
    direction::Vec3{T},
    unit_normal::Vec3{T},
    offset::T,
) where {T}
    denom = dot(direction, unit_normal)
    iszero(denom) && return _ray_miss(T)
    t = -plane_sdf(origin, unit_normal, offset) / denom
    return t >= 0 ? RayHit{T}(true, t, unit_normal) : _ray_miss(T)
end

"""Axis-aligned closed box with componentwise lower and upper bounds."""
struct AABB{T<:AbstractFloat}
    lower::Vec3{T}
    upper::Vec3{T}
end

@inline _valid(b::AABB) = all(isfinite, b.lower) && all(isfinite, b.upper) && all(b.lower .<= b.upper)
@inline Base.union(a::AABB{T}, b::AABB{T}) where {T} =
    AABB(min.(a.lower, b.lower), max.(a.upper, b.upper))
"""Test two closed axis-aligned boxes for overlap, including tangencies."""
@inline overlaps(a::AABB, b::AABB) = all(a.lower .<= b.upper) && all(b.lower .<= a.upper)
@inline function _within_radius(delta::Vec3{T}, radius::T) where {T}
    iszero(radius) && return iszero(delta)
    if sqrt(floatmin(T)) <= radius <= sqrt(floatmax(T))/T(2)
        return length_sq(delta) <= radius*radius
    end
    return norm(delta) <= radius
end

# Explicit parallel-ray case also handles origins exactly on a slab: no 0 * Inf.
@inline function _slab(o::T, d::T, lo::T, hi::T) where {T}
    if iszero(d)
        return lo <= o <= hi ? (T(-Inf), T(Inf)) : (T(Inf), T(-Inf))
    end
    a, b = (lo - o) / d, (hi - o) / d
    return min(a, b), max(a, b)
end

@inline function _box_intervals(b::AABB{T}, o::Vec3{T}, d::Vec3{T}) where {T}
    x0, x1 = _slab(o.x, d.x, b.lower.x, b.upper.x)
    y0, y1 = _slab(o.y, d.y, b.lower.y, b.upper.y)
    z0, z1 = _slab(o.z, d.z, b.lower.z, b.upper.z)
    return Vec3{T}(x0, y0, z0), Vec3{T}(x1, y1, z1)
end

@inline function _ray_overlaps(b::AABB{T}, o::Vec3{T}, d::Vec3{T}, max_t::T) where {T}
    lo, hi = _box_intervals(b, o, d)
    return max(zero(T), maximum(lo)) <= min(max_t, minimum(hi))
end

"""Nearest forward box boundary, using the exit face for an interior origin."""
@inline function ray_aabb_hit(o::Vec3{T}, d::Vec3{T}, b::AABB{T}) where {T}
    lo, hi = _box_intervals(b, o, d)
    entry, leave = maximum(lo), minimum(hi)
    max(zero(T), entry) <= leave || return _ray_miss(T)
    t, faces, side = entry >= 0 ? (entry, lo, -one(T)) : (leave, hi, one(T))
    isfinite(t) || return _ray_miss(T)
    i = t == faces.x ? 1 : (t == faces.y ? 2 : 3)
    return RayHit{T}(true, t, _axis(T, i, side * sign(d[i])))
end

"""
    closest_point_edge_edge(a, b, c, d, epsilon=eps(T))

Return (s, t, distance) as a Vec3. The nearest points are a+s*(b-a)
and c+t*(d-c). Squared lengths at most epsilon are treated as zero.
"""
@inline function closest_point_edge_edge(a::Vec3{T}, b::Vec3{T}, c::Vec3{T}, d::Vec3{T},
    epsilon::T=eps(T)) where {T}
    u, v, w = b-a, d-c, a-c
    uu, uv, vv = dot(u, u), dot(u, v), dot(v, v)
    uw, vw = dot(u, w), dot(v, w)
    z, o = zero(T), one(T)
    if uu <= epsilon
        s, t = z, vv <= epsilon ? z : clamp(vw/vv, z, o)
    elseif vv <= epsilon
        s, t = clamp(-uw/uu, z, o), z
    else
        denom = uu*vv - uv*uv
        s = denom > 0 ? clamp((uv*vw - vv*uw)/denom, z, o) : z
        t = clamp((uv*s + vw)/vv, z, o)
        s = clamp((uv*t - uw)/uu, z, o)
    end
    return Vec3{T}(s, t, norm(w + s*u - t*v))
end
