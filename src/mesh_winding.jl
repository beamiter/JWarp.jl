# Normalized moments of oriented area. Each internal node uses its box
# center and enclosing radius as a local frame. The fields represent the
# coefficients of ∫(n⋅u)(δ⋅u)^k dA for k = 0,1,2. A symmetric polynomial
# needs only 3 + 6 + 10 coefficients. Leaves use exact solid angles.
struct _WindingMoment{T}
    radius::T
    area::T
    normal::Vec3{T}
    diag1::Vec3{T}
    pair1::Vec3{T}  # xy, yz, zx
    diag2::Vec3{T}
    xxy::Vec3{T}    # xxy, yyz, zzx
    xyy::Vec3{T}    # xyy, yzz, zxx
    xyz::T
end

@inline _has_moments(mesh) = mesh.winding !== nothing && !isempty(mesh.winding)

function _update_winding!(mesh; workgroupsize=256, stream=nothing, sync=false, status=nothing)
    _has_moments(mesh) || return mesh
    last = length(mesh.winding)
    while last > 0
        first = prevpow(2, last)
        launch!(_winding_parents!, mesh.winding, mesh.bvh.nodes, mesh.points, mesh.indices, first, status;
            ndrange=last-first+1, workgroupsize, stream, sync=sync && first==1, tape=nothing)
        last = first-1
    end
    return mesh
end

@inline _cycle3(x::Vec3{T}) where {T} = Vec3{T}(x.y, x.z, x.x)

# Symmetric polynomial products in the same cyclic order as the fields.
@inline _linear_product(a, b) = (a .* b, a .* _cycle3(b) + _cycle3(a) .* b)
@inline function _quadratic_product(a, diag, pairs)
    next = _cycle3(a)
    return (a .* diag, next .* diag + a .* pairs, a .* _cycle3(diag) + next .* pairs,
        dot(_cycle3(next), pairs))
end

@inline function _zero_moment(radius::T) where {T}
    v = zero(Vec3{T})
    return _WindingMoment(radius, zero(T), v, v, v, v, v, v, zero(T))
end

@inline function _triangle_moment(a, b, c, center, radius::T) where {T}
    _collapsed(a, b, c) && return _zero_moment(radius)
    x, y, z = (a-center)/radius, (b-center)/radius, (c-center)/radius
    e, f = b-a, c-a
    e = all(isfinite, e) ? e/radius : y-x
    f = all(isfinite, f) ? f/radius : z-x
    normal = T(0.5) * cross(e, f)
    s = x+y+z
    d1, p1 = _linear_product(normal, s/T(3))
    # Uniform barycentric coordinates satisfy E[λᵢ²]=1/6 and E[λᵢλⱼ]=1/12.
    d = (s.*s + x.*x + y.*y + z.*z) / T(12)
    q = (s.*_cycle3(s) + x.*_cycle3(x) + y.*_cycle3(y) + z.*_cycle3(z)) / T(6)
    d2, xxy, xyy, xyz = _quadratic_product(normal, d, q)
    return _WindingMoment(radius, norm(normal), normal, d1, p1, d2, xxy, xyy, xyz)
end

@inline function _translate_moment(m, shift, radius::T) where {T}
    # Changing frames scales area by h² and sends δ to shift + h*δ.
    h = m.radius/radius
    h2 = h*h
    h3, h4 = h2*h, h2*h2
    normal = h2*m.normal
    d, q = _linear_product(normal, shift)
    d1, p1 = h3*m.diag1, h3*m.pair1
    d2, xxy, xyy, xyz = _quadratic_product(shift, d+2d1, q+2p1)
    return _WindingMoment(radius, h2*m.area, normal, d+d1, q+p1,
        d2+h4*m.diag2, xxy+h4*m.xxy, xyy+h4*m.xyy, xyz+h4*m.xyz)
end

@inline function _child_moment(moments, nodes, points, indices, i, center, radius)
    node = @inbounds nodes[i]
    if node.item != 0
        a, b, c = @inbounds _vertices(points, indices, node.item)
        return _triangle_moment(a, b, c, center, radius)
    end
    offset = (_center(node.bounds)-center)/radius
    return @inbounds _translate_moment(moments[i], offset, radius)
end

@inline function _parent_moment(moments, nodes, points, indices, i)
    bounds = @inbounds nodes[i].bounds
    center = _center(bounds)
    radius = norm(max.(center-bounds.lower, bounds.upper-center))
    isfinite(radius) && radius > 0 || return _zero_moment(radius)
    a = _child_moment(moments, nodes, points, indices, 2i, center, radius)
    b = _child_moment(moments, nodes, points, indices, 2i+1, center, radius)
    return _WindingMoment(radius, a.area+b.area, a.normal+b.normal,
        a.diag1+b.diag1, a.pair1+b.pair1, a.diag2+b.diag2,
        a.xxy+b.xxy, a.xyy+b.xyy, a.xyz+b.xyz)
end

@kernel function _winding_parents!(moments, nodes, points, indices, first, status)
    j = @index(Global, Linear)
    i = first+j-1
    if _rebuild_valid(status)
        @inbounds moments[i] = _parent_moment(moments, nodes, points, indices, i)
    end
end

# Taylor expansion of the normal flux of r/|r|³, with r = center - p.
# Only symmetric tensor contractions occur. In particular, half the
# Laplacian of the cubic polynomial gives the linear trace term.
@inline function _moment_angle(m, u::Vec3{T}, h::T) where {T}
    d = u .* u
    pair = u .* _cycle3(u)
    first = dot(m.diag1, d) + dot(m.pair1, pair)
    second = dot(m.diag2, d.*u) + dot(m.xxy, pair.*u) +
        dot(m.xyy, pair.*_cycle3(u)) + m.xyz*u.x*u.y*u.z
    trace2 = 3m.diag2 + m.xyy + _cycle3(_cycle3(m.xxy))
    linear = sum(m.diag1) - 3first
    quadratic = T(7.5)*second - T(1.5)*dot(trace2, u)
    return h*h*(dot(m.normal, u) + h*(linear + h*quadratic))
end

@inline function _moment_remainder(m, h::T) where {T}
    # In the gradient of the Legendre expansion of 1/|r+δ|, term k
    # has norm at most (k+1)h^k/|r|². Sum the tail starting at k=3.
    return m.area * h^5 * (T(4)-3h) / (one(T)-h)^2
end

@inline function _angle_direction(a::Vec3{T}, p) where {T}
    r = a-p
    return normalize(all(isfinite, r) ? r : T(0.5)*a-T(0.5)*p)
end

@inline function _face_angle(m::Mesh{T}, p, face) where {T}
    a, b, c = @inbounds _vertices(m.points, m.indices, face)
    _collapsed(a, b, c) && return zero(T)
    u, v, w = a-p, b-p, c-p
    r, s, t = norm(u), norm(v), norm(w)
    if isfinite(max(r,s,t))
        iszero(min(r,s,t)) && return zero(T)
        x, y, z = u/r, v/s, w/t
        # A determinant of nearly parallel unit rays loses both factors
        # of the angular diameter in the far field. Subtract the shortest
        # unnormalized ray algebraically, keeping both scaled edges bounded.
        if r <= s && r <= t
            numerator = dot(x, cross((b-a)/s, (c-a)/t))
        elseif s <= t
            numerator = dot(y, cross((c-b)/t, (a-b)/r))
        else
            numerator = dot(z, cross((a-c)/r, (b-c)/s))
        end
        isfinite(numerator) || (numerator = dot(x, cross(y,z)))
    else
        x, y, z = _angle_direction(a,p), _angle_direction(b,p), _angle_direction(c,p)
        numerator = dot(x, cross(y, z))
    end
    denominator = one(T) + dot(x, y) + dot(y, z) + dot(z, x)
    return 2atan(numerator, denominator)
end

@inline function _sum_angle(total, compensation, angle)
    t = angle - compensation
    updated = total + t
    return updated, (updated-total) - t
end

@inline function _direct_winding(m::Mesh{T}, p) where {T}
    total, compensation = zero(T), zero(T)
    for face in _winding_faces(m.bvh)
        total, compensation = _sum_angle(total, compensation, _face_angle(m, p, face))
    end
    return total / T(4pi)
end

@inline function _winding_estimate(m::Mesh{T}, p, accuracy::T) where {T}
    if !_has_moments(m) || !isfinite(accuracy) || accuracy <= one(T)
        return _direct_winding(m, p), zero(T)
    end
    total, compensation, remainder = zero(T), zero(T), zero(T)
    tree = m.bvh
    i = _root(tree)
    while i != 0 && _within_group(tree.groups, i)
        node = @inbounds tree.nodes[i]
        if node.item != 0
            angle = _face_angle(m, p, node.item)
        else
            offset = _center(node.bounds) - p
            distance = norm(offset)
            moment = @inbounds m.winding[i]
            if !(distance > accuracy*moment.radius && isfinite(distance) &&
                    _within_subtree(tree.groups, i))
                i += i
                continue
            end
            h = moment.radius/distance
            angle = _moment_angle(moment, offset/distance, h)
            if !isfinite(angle)
                i += i
                continue
            end
            remainder += _moment_remainder(moment, h)
        end
        total, compensation = _sum_angle(total, compensation, angle)
        i = node.escape
    end
    return total/T(4pi), remainder/T(4pi)
end

"""
    mesh_winding_number(mesh, p[, root]; accuracy=2)

Generalized winding number from oriented solid angles. An outward-oriented
closed surface gives one inside and zero outside in exact arithmetic.
Points on the surface are singular.

By default, sum all faces directly. A mesh built with
`support_winding_number=true` uses second-order area moments when the
distance to a node's box center exceeds `accuracy` times the box radius.
Larger values visit more nodes. Use `accuracy=Inf` for the direct sum.
An optional group root restricts both exact and approximate terms.
"""
@inline function mesh_winding_number(m::Mesh{T}, p::Vec3{T}; accuracy::Real=2) where {T}
    return first(_winding_estimate(m, p, T(accuracy)))
end

@inline function _winding_inside(m::Mesh{T}, p, accuracy::T, threshold::T) where {T}
    w, error = _winding_estimate(m, p, accuracy)
    if _has_moments(m) && error > 0 && abs(w-threshold) <= error
        w, error = _winding_estimate(m, p, 2accuracy)
        if error > 0 && abs(w-threshold) <= error
            w = _direct_winding(m, p)
        end
    end
    return w > threshold
end
