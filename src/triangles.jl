"""A point with barycentric weights u, v, 1-u-v for vertices a, b, c."""
struct TrianglePoint{T<:AbstractFloat}
    position::Vec3{T}
    u::T
    v::T
end

@inline _barycentric(a, b, c, u, v) = c + u * (a-c) + v * (b-c)
@inline function _triangle_bounds(a::Vec3, b::Vec3, c::Vec3)
    return AABB(min.(a, b, c), max.(a, b, c))
end

# Squared area scales as the fourth power of the edge length. Work in a
# local frame at extreme scales, keeping the usual path free of divisions.
@inline function _rescale_triangle(m::T) where {T}
    small = T(8)*sqrt(sqrt(floatmin(T)))
    large = sqrt(sqrt(floatmax(T)))/T(8)
    return zero(T) < m < small || m > large
end
@inline function _scaled_edges(u::Vec3{T}, v::Vec3{T}) where {T}
    m = max(maximum(abs, u), maximum(abs, v))
    return _rescale_triangle(m) ? (u/m, v/m, m) : (u, v, one(T))
end
@inline function _face_normal(a, b, c)
    x, y, _ = _scaled_edges(b-a, c-a)
    return normalize(cross(x, y))
end

# Compare area and squared edge length in the same units. Mesh queries skip
# numerically collapsed faces. The scalar projection still handles their edges.
@inline function _collapsed(a::Vec3{T}, b::Vec3{T}, c::Vec3{T}) where {T}
    ab, ac, _ = _scaled_edges(b-a, c-a)
    longest2 = max(length_sq(ab), length_sq(ac), length_sq(ac-ab))
    return length_sq(cross(ab, ac)) <= (eps(T) * longest2)^2
end

"""
    closest_point_triangle(p, a, b, c)

Project p onto the closed triangle. For collinear or repeated vertices the
closest of the three segments is used, with deterministic edge ordering.
"""
@inline function closest_point_triangle(p::Vec3{T}, a::Vec3{T}, b::Vec3{T}, c::Vec3{T}) where {T}
    ca, cb, scale = _scaled_edges(a-c, b-c)
    cp = isone(scale) ? p-c : (p-c)/scale
    n = cross(ca, cb)
    d = length_sq(n)
    if d > 0
        u = dot(cross(cp, cb), n) / d
        v = dot(cross(ca, cp), n) / d
        if u >= 0 && v >= 0 && u + v <= 1
            return TrianglePoint(_barycentric(a, b, c, u, v), u, v)
        end
    end

    if !isone(scale) && all(isfinite, cp)
        edge = _closest_triangle_edge(cp, ca, cb, zero(c))
        return TrianglePoint(_barycentric(a, b, c, edge.u, edge.v), edge.u, edge.v)
    end
    return _closest_triangle_edge(p, a, b, c)
end

@inline function _closest_triangle_edge(p::Vec3{T}, a, b, c) where {T}
    s = _segment_parameter(p, a, b)
    t = _segment_parameter(p, b, c)
    r = _segment_parameter(p, c, a)
    x, y, z = lerp(a, b, s), lerp(b, c, t), lerp(c, a, r)
    dx, dy, dz = length_sq(p-x), length_sq(p-y), length_sq(p-z)
    if !isfinite(min(dx, dy, dz)) || min(dx, dy, dz) < floatmin(T)
        dx, dy, dz = norm(p-x), norm(p-y), norm(p-z)
    end
    if dx <= min(dy, dz)
        return TrianglePoint(x, one(T)-s, s)
    elseif dy <= dz
        return TrianglePoint(y, zero(T), one(T)-t)
    end
    return TrianglePoint(z, r, zero(T))
end

"""Two-sided triangle hit. A positive sign denotes the front face."""
struct TriangleHit{T<:AbstractFloat}
    hit::Bool
    t::T
    u::T
    v::T
    sign::T
    normal::Vec3{T}
end
@inline _triangle_miss(::Type{T}) where {T} =
    TriangleHit{T}(false, T(Inf), 0, 0, 0, zero(Vec3{T}))

"""
    ray_triangle_hit(origin, direction, a, b, c, max_t=Inf)

Intersect a ray with a triangle on the interval [0, max_t). The normal follows
the winding a, b, c and the ray direction need not be normalized.
"""
@inline function ray_triangle_hit(o::Vec3{T}, d::Vec3{T}, a::Vec3{T}, b::Vec3{T},
    c::Vec3{T}, max_t::Real=T(Inf)) where {T}
    # Shear the triangle into a coordinate system in which the ray is the
    # dominant axis. Shared edges then use the same projected endpoint values.
    ad = abs.(d)
    k = ad.x >= max(ad.y, ad.z) ? 1 : (ad.y >= ad.z ? 2 : 3)
    iszero(d[k]) && return _triangle_miss(T)
    i = k == 3 ? 1 : k+1
    j = i == 3 ? 1 : i+1
    sx, sy = d[i]/d[k], d[j]/d[k]
    x, y, z = a-o, b-o, c-o
    ax, ay = x[i] - sx*x[k], x[j] - sy*x[k]
    bx, by = y[i] - sx*y[k], y[j] - sy*y[k]
    cx, cy = z[i] - sx*z[k], z[j] - sy*z[k]
    scale = max(abs(ax), abs(ay), abs(bx), abs(by), abs(cx), abs(cy))
    if _rescale_triangle(scale)
        ax, ay = ax/scale, ay/scale
        bx, by = bx/scale, by/scale
        cx, cy = cx/scale, cy/scale
    end
    u, v, w = bx*cy - by*cx, cx*ay - cy*ax, ax*by - ay*bx
    if min(u, v, w) < 0 && max(u, v, w) > 0
        return _triangle_miss(T)
    end
    det = u + v + w
    iszero(det) && return _triangle_miss(T)
    t = ((u*x[k] + v*y[k] + w*z[k]) / det) / d[k]
    0 <= t < T(max_t) || return _triangle_miss(T)
    n = _face_normal(a, b, c)
    front = dot(n, d) < 0 ? one(T) : -one(T)
    return TriangleHit{T}(true, t, u/det, v/det, front, n)
end
