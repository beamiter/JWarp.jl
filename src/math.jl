# FieldVector keeps named components and the original packed Vec3 layout while
# reusing the typed, unrolled StaticArrays / LinearAlgebra operations.
abstract type AbstractVec{N,T} <: StaticArrays.FieldVector{N,T} end

"""A packed two-component floating point vector."""
struct Vec2{T<:AbstractFloat} <: AbstractVec{2,T}
    x::T
    y::T
end

"""A packed three-component floating point vector with fields x, y and z."""
struct Vec3{T<:AbstractFloat} <: AbstractVec{3,T}
    x::T
    y::T
    z::T
end

"""A packed four-component floating point vector."""
struct Vec4{T<:AbstractFloat} <: AbstractVec{4,T}
    x::T
    y::T
    z::T
    w::T
end

const Vec2f, Vec2d = Vec2{Float32}, Vec2{Float64}
const Vec3f, Vec3d = Vec3{Float32}, Vec3{Float64}
const Vec4f, Vec4d = Vec4{Float32}, Vec4{Float64}

@inline (::Type{V})() where {V<:AbstractVec} = zero(V)

Vec2(x::Real, y::Real) = Vec2(promote(float(x), float(y))...)
Vec3(x::Real, y::Real, z::Real) = Vec3(promote(float(x), float(y), float(z))...)
Vec4(x::Real, y::Real, z::Real, w::Real) = Vec4(promote(float(x), float(y), float(z), float(w))...)
@inline Vec2{T}(s::Real) where {T<:AbstractFloat} = Vec2{T}(s, s)
@inline Vec3{T}(s::Real) where {T<:AbstractFloat} = Vec3{T}(s, s, s)
@inline Vec4{T}(s::Real) where {T<:AbstractFloat} = Vec4{T}(s, s, s, s)

# Scalar arithmetic intentionally keeps the vector precision, as in v0.1.
@inline Base.:*(a::AbstractVec{N,T}, s::Real) where {N,T} = a .* T(s)
@inline Base.:*(s::Real, a::AbstractVec) = a * s
@inline Base.:/(a::AbstractVec{N,T}, s::Real) where {N,T} = a ./ T(s)

"""Dot product of two three-dimensional vectors."""
@inline dot3(a::Vec3, b::Vec3) = dot(a, b)
"""Right-handed cross product of two three-dimensional vectors."""
@inline cross3(a::Vec3, b::Vec3) = cross(a, b)
"""Euclidean length of a three-dimensional vector."""
@inline norm3(a::Vec3) = norm(a)
"""Squared Euclidean length of a packed vector."""
@inline length_sq(a::AbstractVec) = dot(a, a)

# Older StaticArrays releases take sqrt(dot(v,v)) even when squaring a
# representable length overflows or underflows. Keep the usual path short
# and rescale only in the exceptional exponent ranges.
@inline function LinearAlgebra.norm(v::AbstractVec{N,T}) where {N,T<:AbstractFloat}
    # Check components before squaring. A compiler that assumes finite
    # intermediate values can otherwise discard the overflow fallback.
    scale = maximum(abs, v)
    if sqrt(floatmin(T)) <= scale <= sqrt(floatmax(T))/T(N)
        return sqrt(length_sq(v))
    end
    (iszero(scale) || !isfinite(scale)) && return scale
    return scale * sqrt(length_sq(v / scale))
end

# Even when the true norm exceeds floatmax, a normalized vector is representable.
@inline function _normalize(v, fallback, d=norm(v))
    iszero(d) && return fallback
    if isinf(d) && all(isfinite, v)
        scaled = v / maximum(abs, v)
        return scaled / norm(scaled)
    end
    return v / d
end

"""Normalize a vector, returning zero at the origin."""
@inline normalize(v::AbstractVec) = _normalize(v, zero(v))

"""Return a unit direction, choosing a zero vector at the origin."""
@inline normalize3(v::Vec3) = normalize(v)
"""Componentwise product of two vectors of the same type."""
@inline cw_mul(a::V, b::V) where {V<:AbstractVec} = a .* b
"""Componentwise quotient of two vectors of the same type."""
@inline cw_div(a::V, b::V) where {V<:AbstractVec} = a ./ b
"""Linear interpolation from a at t=0 to b at t=1, with no clamping."""
@inline lerp(a, b, t::Real) = a + (b - a) * t

# Julia matrix constructors take scalars in column-major order. The explicit
# row/column helpers below avoid transpositions when porting kernel code.
"""Static 2×2 matrix in column-major order."""
const Mat22{T} = StaticArrays.SMatrix{2,2,T,4}
"""Static 3×3 matrix in column-major order."""
const Mat33{T} = StaticArrays.SMatrix{3,3,T,9}
"""Static 4×4 matrix in column-major order."""
const Mat44{T} = StaticArrays.SMatrix{4,4,T,16}
const Mat22f, Mat22d = Mat22{Float32}, Mat22{Float64}
const Mat33f, Mat33d = Mat33{Float32}, Mat33{Float64}
const Mat44f, Mat44d = Mat44{Float32}, Mat44{Float64}

"""Build a static matrix from one or more packed column vectors."""
@inline matrix_from_cols(a::V, vs::Vararg{V}) where {V<:AbstractVec} = hcat(a, vs...)
"""Build a static matrix from one or more packed row vectors."""
@inline matrix_from_rows(a::V, vs::Vararg{V}) where {V<:AbstractVec} =
    transpose(matrix_from_cols(a, vs...))
"""Return the matrix with entries a[i]*b[j]."""
@inline outer(a::AbstractVec, b::AbstractVec) = a * transpose(b)
"""Frobenius inner product of two real static matrices."""
@inline ddot(a::StaticArrays.StaticMatrix, b::StaticArrays.StaticMatrix) = dot(a, b)

"""The skew-symmetric matrix such that `skew(a) * b == cross(a, b)`."""
@inline function skew(a::Vec3{T}) where {T}
    z = zero(T)
    return Mat33{T}(z, a.z, -a.y, -a.z, z, a.x, a.y, -a.x, z)
end
