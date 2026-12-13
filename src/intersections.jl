"""Intersection of two closed axis-aligned boxes, including zero extents."""
@inline intersect_aabb_aabb(a::AABB, b::AABB) = overlaps(a, b)
@inline intersect_aabb_aabb(lo, hi, lower, upper) = overlaps(AABB(lo, hi), AABB(lower, upper))

"""Test a closed segment against an AABB. A segment of length zero is a point."""
@inline intersect_seg_aabb(p::Vec3{T}, q::Vec3{T}, box::AABB{T}) where {T} =
    _ray_overlaps(box, p, q-p, one(T))
@inline intersect_seg_aabb(p, q, lo, hi) = intersect_seg_aabb(p, q, AABB(lo, hi))

# Project about an endpoint of an edge perpendicular to the test axis.
# Two vertices then project to zero, leaving only the opposite projection.
# Using support corners avoids subtracting a rounded box center.
@inline function _box_axis(box, p, axis, opposite)
    a = (box.lower-p) .* axis
    b = (box.upper-p) .* axis
    return sum(min.(a, b)) <= max(zero(opposite), opposite) &&
           sum(max.(a, b)) >= min(zero(opposite), opposite)
end

@inline function _edge_box_axes(box, p, r, e::Vec3{T}) where {T}
    x, y, z = Vec3{T}(0, e.z, -e.y), Vec3{T}(-e.z, 0, e.x), Vec3{T}(e.y, -e.x, 0)
    d = r-p
    return _box_axis(box, p, x, dot(x, d)) && _box_axis(box, p, y, dot(y, d)) &&
           _box_axis(box, p, z, dot(z, d))
end

"""
    intersect_tri_aabb(a, b, c, lower, upper)
    intersect_tri_aabb(a, b, c, box)

Test the closed convex hull of a, b and c against an axis-aligned box.
Supports a triangle collapsed to a line or point. No margin is added.
"""
@inline function intersect_tri_aabb(a::Vec3{T}, b::Vec3{T}, c::Vec3{T}, box::AABB{T}) where {T}
    # Separating axes are the three coordinate axes, the face normal and
    # the nine cross products of a triangle edge with a coordinate axis.
    overlaps(_triangle_bounds(a, b, c), box) || return false
    ab, ac, scale = _scaled_edges(b-a, c-a)
    return _box_axis(box, a, cross(ab, ac), zero(T)) &&
           _edge_box_axes(box, a, c, ab) && _edge_box_axes(box, b, a, (c-b)/scale) &&
           _edge_box_axes(box, c, b, -ac)
end
@inline intersect_tri_aabb(a, b, c, lo, hi) = intersect_tri_aabb(a, b, c, AABB(lo, hi))

# Work with unnormalized plane values. For extreme edge lengths the
# normal is computed from scaled edges, so its tolerance scales too.
@inline function _intersection_plane(a, b, c, tol)
    u, v, scale = _scaled_edges(b-a, c-a)
    return cross(u, v), tol/scale/scale, scale
end

@inline function _plane_value(n, p, a, tol)
    d = dot(n, p-a)
    return abs(d) < tol ? zero(d) : d
end

@inline function _dominant_axis(v)
    x, y, z = abs(v.x), abs(v.y), abs(v.z)
    return x >= max(y, z) ? 1 : y >= z ? 2 : 3
end
@inline function _project2(v::Vec3{T}, k, scale) where {T}
    p = k == 1 ? Vec2{T}(v.y, v.z) : k == 2 ? Vec2{T}(v.z, v.x) : Vec2{T}(v.x, v.y)
    return isone(scale) ? p : p/scale
end

@inline function _orient2(a, b, c)
    u, v = b-a, c-a
    return u.x*v.y-u.y*v.x
end

@inline function _point_in_tri2(p, a, b, c)
    u, v, w = _orient2(a, b, p), _orient2(b, c, p), _orient2(c, a, p)
    return min(u, v, w) >= 0 || max(u, v, w) <= 0
end

@inline _straddles(a, b) = min(a, b) <= 0 <= max(a, b)
@inline function _segment_pair2(a, b, p, q)
    # The box test distinguishes disjoint collinear segments.
    return max(min(a.x, b.x), min(p.x, q.x)) <= min(max(a.x, b.x), max(p.x, q.x)) &&
           max(min(a.y, b.y), min(p.y, q.y)) <= min(max(a.y, b.y), max(p.y, q.y)) &&
           _straddles(_orient2(a, b, p), _orient2(a, b, q)) &&
           _straddles(_orient2(p, q, a), _orient2(p, q, b))
end

@inline _crosses_edges2(p, q, a, b, c) =
    _segment_pair2(p, q, a, b) ||
    _segment_pair2(p, q, b, c) || _segment_pair2(p, q, c, a)

# Evaluate each edge function at the cut without rounding the cut point
# first. An edge hit can otherwise move outside a closed triangle.
@inline _cut_side(a, b, u, v, wu, wv) = wu*_orient2(a, b, u) + wv*_orient2(a, b, v)

"""
    intersect_seg_tri(p, q, a, b, c, tol=1e-6)

Test a closed segment against a triangle, including endpoints, tangency and
coplanar overlap. A zero-length segment is a point. A zero-area triangle
returns false. Endpoint plane values with magnitude strictly below tol
are set to zero. For the unnormalized normal n, this corresponds to a
distance tolerance of tol/norm(n). There is no additional margin in the plane.
"""
@inline function intersect_seg_tri(p::Vec3{T}, q::Vec3{T}, a::Vec3{T}, b::Vec3{T}, c::Vec3{T},
    tol::Real=1e-6) where {T}
    n, cut, scale = _intersection_plane(a, b, c, tol)
    iszero(n) && return false
    dp, dq = _plane_value(n, p, a, cut), _plane_value(n, q, a, cut)
    _straddles(dp, dq) || return false
    k = _dominant_axis(n)
    v0, v1, v2 = zero(Vec2{T}), _project2(b-a, k, scale), _project2(c-a, k, scale)
    u, v = _project2(p-a, k, scale), _project2(q-a, k, scale)
    if iszero(dp) && iszero(dq)
        return _point_in_tri2(u, v0, v1, v2) || _point_in_tri2(v, v0, v1, v2) ||
               _crosses_edges2(u, v, v0, v1, v2)
    end
    iszero(dp) && return _point_in_tri2(u, v0, v1, v2)
    iszero(dq) && return _point_in_tri2(v, v0, v1, v2)
    wu, wv = abs(dq), abs(dp)
    m = max(wu, wv)
    if _rescale_triangle(m)
        wu, wv = wu/m, wv/m
    end
    x = _cut_side(v0, v1, u, v, wu, wv)
    y = _cut_side(v1, v2, u, v, wu, wv)
    z = _cut_side(v2, v0, u, v, wu, wv)
    return min(x, y, z) >= 0 || max(x, y, z) <= 0
end

@inline function _coplanar_triangles(a, b, c, p, q, r, n, scale)
    k = _dominant_axis(n)
    x, y, z = zero(Vec2{eltype(n)}), _project2(b-a, k, scale), _project2(c-a, k, scale)
    u, v, w = _project2(p-a, k, scale), _project2(q-a, k, scale), _project2(r-a, k, scale)
    return _point_in_tri2(x, u, v, w) || _point_in_tri2(u, x, y, z) ||
           _crosses_edges2(x, y, u, v, w) || _crosses_edges2(y, z, u, v, w) ||
           _crosses_edges2(z, x, u, v, w)
end

# The intersection of a noncoplanar triangle with a plane is an interval
# on the line shared by both planes. Project both intervals onto the same
# dominant coordinate and include a whole edge if it lies on the plane.
@inline _ratio_lt(a, b) = a[1]*b[2] < b[1]*a[2]
@inline function _plane_interval(vertices, d::NTuple{3,T}, k, origin) where {T}
    lo, hi = (T(Inf), one(T)), (T(-Inf), one(T))
    m = maximum(abs, d)
    if _rescale_triangle(m)
        d = (d[1]/m, d[2]/m, d[3]/m)
    end
    @inbounds for i in 1:3
        j = i == 3 ? 1 : i+1
        if iszero(d[i])
            x = (vertices[i][k]-origin, one(T))
        elseif d[i] < 0 < d[j] || d[j] < 0 < d[i]
            # Keep each endpoint as a numerator and positive denominator.
            # Test overlap by cross multiplication to preserve point contact.
            u, v = abs(d[j]), abs(d[i])
            x = (u*(vertices[i][k]-origin)+v*(vertices[j][k]-origin), u+v)
        else
            continue
        end
        lo = _ratio_lt(x, lo) ? x : lo
        hi = _ratio_lt(hi, x) ? x : hi
    end
    return lo, hi
end

"""
    intersect_tri_tri(a, b, c, p, q, r, tol=1e-6)

Return true for intersection of two closed triangles, including coplanar
overlap. A triangle of zero area gives false. The tolerance applies to
unnormalized plane values as in [`intersect_seg_tri`](@ref). Multiply tol
by the cube of a positive coordinate scale to keep the same convention.
These floating point predicates are discrete and have no derivative.
"""
@inline function intersect_tri_tri(a::Vec3{T}, b::Vec3{T}, c::Vec3{T},
    p::Vec3{T}, q::Vec3{T}, r::Vec3{T}, tol::Real=1e-6) where {T}
    n, cut, s = _intersection_plane(a, b, c, tol)
    iszero(n) && return false
    db = (_plane_value(n, p, a, cut), _plane_value(n, q, a, cut), _plane_value(n, r, a, cut))
    min(db...) <= 0 <= max(db...) || return false
    m, other, t = _intersection_plane(p, q, r, tol)
    iszero(m) && return false
    da = (_plane_value(m, a, p, other), _plane_value(m, b, p, other), _plane_value(m, c, p, other))
    min(da...) <= 0 <= max(da...) || return false
    all(iszero, db) && return _coplanar_triangles(a, b, c, p, q, r, n, s)
    all(iszero, da) && return _coplanar_triangles(p, q, r, a, b, c, m, t)
    k = _dominant_axis(cross(n, m))
    alo, ahi = _plane_interval((a, b, c), da, k, a[k])
    blo, bhi = _plane_interval((p, q, r), db, k, a[k])
    return !_ratio_lt(ahi, blo) && !_ratio_lt(bhi, alo)
end

@inline _has_vertex(ids, id) = id == ids[1] || id == ids[2] || id == ids[3]
@inline _other_vertices(v, i) = i == 1 ? (v[2], v[3]) : i == 2 ? (v[3], v[1]) : (v[1], v[2])
@inline _find_vertex(mask, match) = mask[1] == match ? 1 : mask[2] == match ? 2 : 3

"""
    intersect_tri_tri_self(a, b, c, p, q, r, ids_a, ids_b, tol=1e-6)

Test for intersection beyond the common vertex or edge of two mesh faces.
Pass triples of distinct vertex IDs in a common numbering scheme. Equal IDs
must refer to equal positions. Three common IDs indicate duplicate faces and
give true. Exclude a face paired with itself. Use nondegenerate triangles.
"""
@inline function intersect_tri_tri_self(a::Vec3{T}, b::Vec3{T}, c::Vec3{T},
    p::Vec3{T}, q::Vec3{T}, r::Vec3{T}, ids_a, ids_b, tol::Real=1e-6) where {T}
    ma = ntuple(i -> _has_vertex(ids_b, ids_a[i]), Val(3))
    count = sum(ma)
    count == 0 && return intersect_tri_tri(a, b, c, p, q, r, tol)
    count == 3 && return true
    mb = ntuple(i -> _has_vertex(ids_a, ids_b[i]), Val(3))
    ia, ib = _find_vertex(ma, count==1), _find_vertex(mb, count==1)
    va, vb = (a, b, c), (p, q, r)
    u, v = _other_vertices(va, ia)
    if count == 1
        # Any overlap beyond the shared vertex reaches at least one of
        # the two opposite edges by convexity.
        x, y = _other_vertices(vb, ib)
        return intersect_seg_tri(u, v, p, q, r, tol) || intersect_seg_tri(x, y, a, b, c, tol)
    end
    # A common edge is allowed unless the opposite vertices lie on the
    # same side of that edge in the common plane.
    x, y = va[ia], vb[ib]
    n, cut, _ = _intersection_plane(u, v, x, tol)
    m, other, _ = _intersection_plane(u, v, y, tol)
    return dot(n, m) > 0 && (iszero(_plane_value(n, y, u, cut)) || iszero(_plane_value(m, x, u, other)))
end
