"""Construct a static diagonal matrix with the components of v on its diagonal."""
@inline function LinearAlgebra.diag(v::AbstractVec{N,T}) where {N,T}
    return StaticArrays.SMatrix{N,N,T}(ntuple(Val(N*N)) do i
        row, col = mod1(i, N), cld(i, N)
        row == col ? v[row] : zero(T)
    end)
end

@inline function _col(m::Mat33{T}, j) where {T}
    return Vec3{T}(m[1, j], m[2, j], m[3, j])
end

# Right-handed plane rotations in column-major order.
@inline _rot12(c::T, s::T) where {T} = Mat33{T}(c, -s, 0, s, c, 0, 0, 0, 1)
@inline _rot13(c::T, s::T) where {T} = Mat33{T}(c, 0, -s, 0, 1, 0, s, 0, c)
@inline _rot23(c::T, s::T) where {T} = Mat33{T}(1, 0, 0, 0, c, -s, 0, s, c)

@inline function _givens(x::T, y::T) where {T}
    s = max(abs(x), abs(y))
    iszero(s) && return one(T), zero(T)
    a, b = x/s, y/s
    r = sqrt(a*a+b*b)
    return a/r, b/r
end

"""
    qr3(a) -> (q, r)

Givens QR of a 3×3 matrix. The orthogonal factor is a proper rotation.
The last diagonal entry of r may be negative.
"""
@inline function qr3(a::Mat33{T}) where {T}
    g1 = _rot12(_givens(a[1, 1], a[2, 1])...)
    b = g1*a
    g2 = _rot13(_givens(b[1, 1], b[3, 1])...)
    c = g2*b
    g3 = _rot23(_givens(c[2, 2], c[3, 2])...)
    r = g3*c
    upper = Mat33{T}(r[1, 1], 0, 0, r[1, 2], r[2, 2], 0, r[1, 3], r[2, 3], r[3, 3])
    return transpose(g3*g2*g1), upper
end

# For [a b; b d], choose the smaller angle that annihilates b, avoiding
# cancellation in the quadratic formula for tan(angle).
@inline function _jacobi(a::T, b::T, d::T) where {T}
    iszero(b) && return one(T), zero(T)
    delta, off = d-a, T(2)*b
    scale = max(abs(delta), abs(off))
    x, y = delta/scale, off/scale
    t = y / (x + copysign(sqrt(x*x+y*y), x))
    c = inv(sqrt(one(T)+t*t))
    return c, c*t
end

"""
    eig3(a) -> (q, d)

Symmetric eigendecomposition by cyclic Jacobi rotations. The columns of
q are right-handed eigenvectors. The ordering is unspecified. The input
must be symmetric. Repeated eigenvalues have no unique eigenbasis.
"""
@inline function eig3(a::Mat33{T}) where {T}
    scale = maximum(abs, a)
    iszero(scale) && return one(a), zero(Vec3{T})
    b, q = a ./ scale, one(a)
    for _ in 1:10
        max(abs(b[1, 2]), abs(b[1, 3]), abs(b[2, 3])) <= eps(T) && break
        r = _rot12(_jacobi(b[1, 1], b[1, 2], b[2, 2])...)
        b, q = transpose(r)*b*r, q*r
        r = _rot13(_jacobi(b[1, 1], b[1, 3], b[3, 3])...)
        b, q = transpose(r)*b*r, q*r
        r = _rot23(_jacobi(b[2, 2], b[2, 3], b[3, 3])...)
        b, q = transpose(r)*b*r, q*r
    end
    return q, Vec3{T}(b[1, 1], b[2, 2], b[3, 3])*scale
end

# One-sided Jacobi updates orthogonalize columns directly, without forming
# the normal matrix. Track the rotation on the right singular vectors.
@inline function _orthogonalize(a, b, u, v)
    aa, ab, bb = dot(a, a), dot(a, b), dot(b, b)
    if abs(ab) <= eps(eltype(a))*sqrt(aa)*sqrt(bb)
        return a, b, u, v
    end
    c, s = _jacobi(aa, ab, bb)
    return c*a-s*b, s*a+c*b, c*u-s*v, s*u+c*v
end

@inline function _order_columns(a, b, u, v)
    # Swap and negate to preserve handedness.
    return norm(a) >= norm(b) ? (a, b, u, v) : (b, -a, v, -u)
end

"""
    svd2(a) -> (u, sigma, v)

2×2 SVD with descending nonnegative singular values, satisfying
`a ≈ u * diag(sigma) * transpose(v)`.
"""
@inline function svd2(a::Mat22{T}) where {T}
    V = Vec2{T}
    scale = maximum(abs, a)
    iszero(scale) && return one(a), zero(V), one(a)
    x, y = V(a[1, 1], a[2, 1])/scale, V(a[1, 2], a[2, 2])/scale
    x, y, u, v = _orthogonalize(x, y, V(1, 0), V(0, 1))
    x, y, u, v = _order_columns(x, y, u, v)
    e = normalize(x)
    f = V(-e.y, e.x)
    f = dot(f, y) < 0 ? -f : f
    return matrix_from_cols(e, f), V(norm(x), norm(y))*scale, matrix_from_cols(u, v)
end

"""
    svd3(a) -> (u, sigma, v)

3×3 signed SVD, satisfying `a ≈ u * diag(sigma) * transpose(v)`. Both
orthogonal factors are proper rotations. Magnitudes decrease along the
diagonal. A reflection is carried by the sign of the last singular value.
"""
@inline function svd3(a::Mat33{T}) where {T}
    V = Vec3{T}
    scale = maximum(abs, a)
    iszero(scale) && return one(a), zero(V), one(a)
    x, y, z = _col(a, 1)/scale, _col(a, 2)/scale, _col(a, 3)/scale
    u, v, w = V(1, 0, 0), V(0, 1, 0), V(0, 0, 1)
    for _ in 1:10
        x, y, u, v = _orthogonalize(x, y, u, v)
        x, z, u, w = _orthogonalize(x, z, u, w)
        y, z, v, w = _orthogonalize(y, z, v, w)
    end
    x, y, u, v = _order_columns(x, y, u, v)
    x, z, u, w = _order_columns(x, z, u, w)
    y, z, v, w = _order_columns(y, z, v, w)
    e = normalize(x)
    f = norm(y) <= eps(T)*norm(x) ? _orthogonal(e) : normalize(y-dot(e, y)*e)
    g = normalize(cross(e, f))
    sigma = V(norm(x), norm(y), copysign(norm(z), dot(g, z))) * scale
    return matrix_from_cols(e, f, g), sigma, matrix_from_cols(u, v, w)
end
