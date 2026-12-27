"""
    Quat{T}(x, y, z, w)

Quaternion in vector-first, scalar-last order. Rotation functions assume unit
quaternions and angles in radians. Use `one(Quatf)` for the identity rotation.
"""
struct Quat{T<:_VecScalar} <: AbstractVec{4,T}
    x::T
    y::T
    z::T
    w::T
end

const Quatf, Quatd = Quat{Float32}, Quat{Float64}

Quat(x::Real, y::Real, z::Real, w::Real) = Quat(promote(float(x), float(y), float(z), float(w))...)
@inline Quat(v::Vec3{T}, w::Real) where {T} = Quat{T}(v.x, v.y, v.z, w)
@inline Quat{T}(v::Vec3, w::Real) where {T<:_VecScalar} = Quat{T}(v.x, v.y, v.z, w)
@inline _xyz(q::Union{Quat{T},Vec4{T}}) where {T} = Vec3{T}(q.x, q.y, q.z)
"""Identity rotation with scalar component one. The default component type is Float32."""
@inline quat_identity(::Type{T}=Float32) where {T} = Quat{T}(0, 0, 0, 1)
@inline Base.one(::Type{Quat{T}}) where {T} = quat_identity(T)
@inline Base.one(q::Quat) = one(typeof(q))

@inline normalize(q::Quat) = _normalize(q, one(q))

"""Hamilton product. The right-hand rotation is applied first."""
@inline function Base.:*(a::Quat{T}, b::Quat{T}) where {T}
    u, v = _xyz(a), _xyz(b)
    return Quat(a.w * v + b.w * u + cross(u, v), a.w * b.w - dot(u, v))
end

"""Conjugate of a quaternion, the inverse for unit quaternions."""
@inline quat_inverse(q::Quat{T}) where {T} = Quat{T}(-q.x, -q.y, -q.z, q.w)
@inline Base.conj(q::Quat) = quat_inverse(q)
@inline Base.inv(q::Quat) = quat_inverse(q) / length_sq(q)

"""Rotate v by the unit quaternion q."""
@inline function quat_rotate(q::Quat{T}, v::Vec3{T}) where {T}
    u = _xyz(q)
    # This extension away from the unit sphere agrees with Warp when all
    # four quaternion components are independent differentiation variables.
    return (T(2)*q.w*q.w - one(T))*v + (T(2)*dot(u, v))*u + (T(2)*q.w)*cross(u, v)
end
"""Undo the rotation of a unit quaternion."""
@inline quat_rotate_inv(q::Quat, v::Vec3) = quat_rotate(quat_inverse(q), v)

"""
    quat_between_vectors(a, b)

Shortest rotation taking the direction of a to the direction of b. Return
identity for a zero direction. For antiparallel directions choose a
deterministic perpendicular axis for the half turn.
"""
@inline function quat_between_vectors(a::Vec3{T}, b::Vec3{T}) where {T}
    x, y = normalize(a), normalize(b)
    if iszero(x) || iszero(y)
        return quat_identity(T)
    end
    c = dot(x, y)
    if c >= zero(T)
        return normalize(Quat(cross(x, y), one(T) + c))
    end
    # 1+cos(theta) loses relative accuracy near a half turn. Use
    # sin(theta)/(1-cos(theta)) for the cotangent of the half angle.
    axis = cross(x, x+y)
    s = norm(axis)
    if s <= T(4)*eps(T)
        return Quat(_orthogonal(x), zero(T))
    end
    return normalize(Quat(axis/s, s/(one(T)-c)))
end

"""Rotation by `angle` radians about a unit axis."""
@inline function quat_from_axis_angle(axis::Vec3{T}, angle::Real) where {T}
    s, c = sincos(T(angle) / T(2))
    return Quat(axis * s, c)
end

"""Shortest rotation as `(axis, angle)`. Identity has a zero axis."""
@inline function quat_to_axis_angle(q::Quat{T}) where {T}
    u = _xyz(q)
    s = norm(u)
    iszero(s) && return zero(u), zero(T)
    axis = (q.w < 0 ? -u : u) / s
    return axis, T(2) * atan(s, abs(q.w))
end

"""Compose roll about x, pitch about y and yaw about z, in that order."""
@inline function quat_rpy(roll::Real, pitch::Real, yaw::Real)
    r, p, y = promote(float(roll), float(pitch), float(yaw))
    T = typeof(r)
    sr, cr = sincos(r / T(2))
    sp, cp = sincos(p / T(2))
    sy, cy = sincos(y / T(2))
    return Quat{T}(sr*cp*cy - cr*sp*sy, cr*sp*cy + sr*cp*sy,
        cr*cp*sy - sr*sp*cy, cr*cp*cy + sr*sp*sy)
end

"""Roll, pitch and yaw in radians. At gimbal lock choose zero yaw."""
@inline function quat_to_rpy(q::Quat{T}) where {T}
    x, y, z, w = q.x, q.y, q.z, q.w
    sinp = T(2) * (w*y - x*z)
    sinr = T(2) * (w*x + y*z)
    cosr = one(T) - T(2) * (x*x + y*y)
    cosp = sqrt(sinr*sinr + cosr*cosr)
    if cosp <= T(8) * eps(T)
        return Vec3{T}(T(2) * atan(x, w), copysign(T(pi)/T(2), sinp), 0)
    end
    yaw = atan(T(2) * (w*z + x*y), one(T) - T(2) * (y*y + z*z))
    return Vec3{T}(atan(sinr, cosr), atan(sinp, cosp), yaw)
end

"""Spherical interpolation along the shorter arc, including antipodal inputs."""
@inline function quat_slerp(a::Quat{T}, b::Quat{T}, t::Real) where {T}
    axis, angle = quat_to_axis_angle(quat_inverse(a) * b)
    return a * quat_from_axis_angle(axis, T(t) * angle)
end

"""Project the rotation onto a unit twist axis."""
@inline quat_twist(axis::Vec3, q::Quat) = normalize(Quat(axis * dot(axis, _xyz(q)), q.w))

"""Return twice the signed half-angle about a unit twist axis, in radians."""
@inline function quat_twist_angle_signed(axis::Vec3{T}, q::Quat{T}) where {T}
    s = dot(axis, _xyz(q))
    return iszero(s) && iszero(q.w) ? zero(T) : T(2)*atan(s, q.w)
end
"""Return the magnitude of the signed twist angle, in radians."""
@inline quat_twist_angle(axis::Vec3, q::Quat) = abs(quat_twist_angle_signed(axis, q))

@inline function _check_axes(i, j, k)
    0 <= i <= 2 && 0 <= j <= 2 && 0 <= k <= 2 && i != j && j != k ||
        throw(ArgumentError("axis codes must be 0, 1 or 2 with adjacent axes distinct"))
end

"""
    quat_from_euler(angles, i=0, j=1, k=2)

Extrinsic rotations in order i, j, k. Warp axis codes 0, 1, 2 denote x, y,
z. The input vector stores angles by axis. A repeated first and last axis
therefore uses the same component twice.
"""
@inline function quat_from_euler(e::Vec3{T}, i::Integer=0, j::Integer=1, k::Integer=2) where {T}
    _check_axes(i, j, k)
    qi = quat_from_axis_angle(_axis(T, i+1, one(T)), e[i+1])
    qj = quat_from_axis_angle(_axis(T, j+1, one(T)), e[j+1])
    qk = quat_from_axis_angle(_axis(T, k+1, one(T)), e[k+1])
    return qk * qj * qi
end

"""
    quat_to_euler(q, i=0, j=1, k=2)

Decompose into fixed-axis Euler angles. At gimbal lock choose a zero final
angle. When i == k the third angle is returned in the unused component,
and may differ from the first angle.
"""
@inline function quat_to_euler(q::Quat{T}, i::Integer=0, j::Integer=1, k::Integer=2) where {T}
    _check_axes(i, j, k)
    a, b, c = i+1, j+1, 4-i-j  # one-based, c is the unused axis if i == k
    s = (b-a == 1 || b-a == -2) ? one(T) : -one(T)
    m = quat_to_matrix(q)
    if i == k
        sin_mid = sqrt(m[a, b]^2 + m[a, c]^2)
        mid = atan(sin_mid, m[a, a])
        singular = sin_mid <= T(8)*eps(T)
        first = atan(m[a, b], s*m[a, c])
        last = atan(m[b, a], -s*m[c, a])
    else
        cos_mid = sqrt(m[a, a]^2 + m[b, a]^2)
        mid = atan(-s*m[c, a], cos_mid)
        singular = cos_mid <= T(8)*eps(T)
        first = atan(s*m[c, b], m[c, c])
        last = atan(s*m[b, a], m[a, a])
    end
    if singular
        first = atan(-s*m[b, c], m[b, b])
        last = zero(T)
    end
    return _axis(T, a, first) + _axis(T, b, mid) + _axis(T, c, last)
end

"""Convert a unit quaternion to a 3×3 rotation matrix."""
@inline function quat_to_matrix(q::Quat{T}) where {T}
    x, y, z, w = q.x, q.y, q.z, q.w
    # Each column is quat_rotate applied to one basis vector, including
    # when differentiating with respect to the four unconstrained entries.
    d = T(2)*w*w - one(T)
    return Mat33{T}(
        d + T(2)*x*x, 2*(x*y + z*w), 2*(x*z - y*w),
        2*(x*y - z*w), d + T(2)*y*y, 2*(y*z + x*w),
        2*(x*z + y*w), 2*(y*z - x*w), d + T(2)*z*z,
    )
end

"""Recover a unit quaternion from the rotation block of a 3×3 or 4×4 matrix."""
@inline function quat_from_matrix(m::Union{Mat33{T},Mat44{T}}) where {T}
    # Choose a well-conditioned component even at rotations close to π.
    a, b, c = m[1, 1], m[2, 2], m[3, 3]
    o = one(T)
    u, v, w = m[3, 2]-m[2, 3], m[1, 3]-m[3, 1], m[2, 1]-m[1, 2]
    xy, xz, yz = m[1, 2]+m[2, 1], m[1, 3]+m[3, 1], m[2, 3]+m[3, 2]
    if a+b+c > 0
        q = Quat{T}(u, v, w, o+a+b+c)
    elseif a >= max(b, c)
        q = Quat{T}(o+a-b-c, xy, xz, u)
    elseif b >= c
        q = Quat{T}(xy, o+b-a-c, yz, v)
    else
        q = Quat{T}(xz, yz, o+c-a-b, w)
    end
    return normalize(q)
end

"""Rigid transformation with translation `p` and unit quaternion `q`."""
struct Transform{T<:_VecScalar}
    p::Vec3{T}
    q::Quat{T}
end

const Transformf, Transformd = Transform{Float32}, Transform{Float64}
@inline Transform() = Transformd()
@inline Transform{T}() where {T<:_VecScalar} = transform_identity(T)
"""Rigid identity transform with zero translation. The default component type is Float32."""
@inline transform_identity(::Type{T}=Float32) where {T} = Transform(zero(Vec3{T}), quat_identity(T))
@inline Base.one(::Type{Transform{T}}) where {T} = transform_identity(T)
@inline Base.one(x::Transform) = one(typeof(x))
@inline Base.zero(::Type{Transform{T}}) where {T} = Transform(zero(Vec3{T}), zero(Quat{T}))
@inline Base.zero(x::Transform) = zero(typeof(x))
"""Return the translation of a rigid transform."""
@inline transform_get_translation(x::Transform) = x.p
"""Return the rotation quaternion of a rigid transform."""
@inline transform_get_rotation(x::Transform) = x.q
"""Apply the linear part of a transform or homogeneous matrix, ignoring translation."""
@inline transform_vector(x::Transform, v::Vec3) = quat_rotate(x.q, v)
"""Transform a point, including translation."""
@inline transform_point(x::Transform, p::Vec3) = transform_vector(x, p) + x.p

"""Return the inverse rigid transform, assuming a unit quaternion."""
@inline function transform_inverse(x::Transform)
    q = quat_inverse(x.q)
    return Transform(quat_rotate(q, -x.p), q)
end
@inline Base.inv(x::Transform) = transform_inverse(x)

"""Compose two rigid transforms, applying the right-hand one first."""
@inline transform_multiply(a::Transform, b::Transform) = Transform(transform_point(a, b.p), a.q * b.q)
@inline Base.:*(a::Transform, b::Transform) = transform_multiply(a, b)

"""Homogeneous matrix for scale followed by rotation followed by translation."""
@inline function transform_compose(p::Vec3{T}, q::Quat{T}, s::Vec3{T}) where {T}
    r = quat_to_matrix(q)
    return Mat44{T}(
        r[1, 1]*s.x, r[2, 1]*s.x, r[3, 1]*s.x, 0,
        r[1, 2]*s.y, r[2, 2]*s.y, r[3, 2]*s.y, 0,
        r[1, 3]*s.z, r[2, 3]*s.z, r[3, 3]*s.z, 0,
        p.x, p.y, p.z, 1,
    )
end

"""Convert a rigid transform to a homogeneous 4×4 matrix."""
@inline transform_to_matrix(x::Transform{T}) where {T} = transform_compose(x.p, x.q, Vec3{T}(1))
@inline _translation(m::Mat44{T}) where {T} = Vec3{T}(m[1, 4], m[2, 4], m[3, 4])
"""Extract a rigid transform from a homogeneous matrix without scale or shear."""
@inline transform_from_matrix(m::Mat44) = Transform(_translation(m), quat_from_matrix(m))
@inline transform_point(m::Mat44{T}, v::Vec3{T}) where {T} = _xyz(m * Vec4{T}(v.x, v.y, v.z, 1))
@inline transform_vector(m::Mat44{T}, v::Vec3{T}) where {T} = _xyz(m * Vec4{T}(v.x, v.y, v.z, 0))

@inline function _orthogonal(v::Vec3{T}) where {T}
    # Choose an axis safely separated from the unit vector v.
    axis = abs(v.x) < T(0.75) ? Vec3{T}(1, 0, 0) : Vec3{T}(0, 1, 0)
    return normalize(cross(v, axis))
end

"""
    transform_decompose(matrix)

Recover translation, rotation and scale from a homogeneous matrix without
shear. A reflection is assigned to the x scale. When some axes collapse,
complete the remaining directions to a deterministic right-handed frame.
"""
@inline function transform_decompose(m::Mat44{T}) where {T}
    u = Vec3{T}(m[1, 1], m[2, 1], m[3, 1])
    v = Vec3{T}(m[1, 2], m[2, 2], m[3, 2])
    w = Vec3{T}(m[1, 3], m[2, 3], m[3, 3])
    sx, sy, sz = norm(u), norm(v), norm(w)
    x, y, z = normalize(u), normalize(v), normalize(w)
    if sx > 0 && sy > 0 && sz > 0
        if dot(cross(x, y), z) < 0
            x, sx = -x, -sx
        end
    elseif sx > 0
        if sy > 0
            z = cross(x, y)
        else
            z = sz > 0 ? z : _orthogonal(x)
            y = cross(z, x)
        end
    elseif sy > 0
        z = sz > 0 ? z : _orthogonal(y)
        x = cross(y, z)
    elseif sz > 0
        x = _orthogonal(z)
        y = cross(z, x)
    else
        return _translation(m), quat_identity(T), zero(Vec3{T})
    end
    return _translation(m), quat_from_matrix(matrix_from_cols(x, y, z)), Vec3{T}(sx, sy, sz)
end
