"""
    SpatialVector(angular, linear)

A six-vector with angular velocity (or torque) in its first three entries and
linear velocity (or force) in the last three entries.
"""
struct SpatialVector{T<:AbstractFloat} <: AbstractVec{6,T}
    wx::T
    wy::T
    wz::T
    vx::T
    vy::T
    vz::T
end

const SpatialVectorf, SpatialVectord = SpatialVector{Float32}, SpatialVector{Float64}
"""Static 6×6 matrix acting on angular-first spatial vectors."""
const SpatialMatrix{T} = StaticArrays.SMatrix{6,6,T,36}
const SpatialMatrixf, SpatialMatrixd = SpatialMatrix{Float32}, SpatialMatrix{Float64}
@inline SpatialVector(w::Vec3{T}, v::Vec3{T}) where {T} =
    SpatialVector{T}(w.x, w.y, w.z, v.x, v.y, v.z)
@inline SpatialVector{T}(w::Vec3, v::Vec3) where {T<:AbstractFloat} =
    SpatialVector{T}(w.x, w.y, w.z, v.x, v.y, v.z)
"""Extract the angular velocity or torque of a spatial vector."""
@inline spatial_top(s::SpatialVector{T}) where {T} = Vec3{T}(s.wx, s.wy, s.wz)
"""Extract the linear velocity or force of a spatial vector."""
@inline spatial_bottom(s::SpatialVector{T}) where {T} = Vec3{T}(s.vx, s.vy, s.vz)
"""Six-component inner product, equal to power for a paired twist and wrench."""
@inline spatial_dot(a::SpatialVector, b::SpatialVector) = dot(a, b)

"""Linear velocity of a point at offset r from the origin of a spatial twist."""
@inline velocity_at_point(twist::SpatialVector{T}, r::Vec3{T}) where {T} =
    spatial_bottom(twist) + cross(spatial_top(twist), r)

"""Lie bracket of two spatial velocities."""
@inline function spatial_cross(a::SpatialVector, b::SpatialVector)
    w, v = spatial_top(a), spatial_bottom(a)
    u, r = spatial_top(b), spatial_bottom(b)
    return SpatialVector(cross(w, u), cross(w, r) + cross(v, u))
end

"""Dual cross product of a spatial velocity and a wrench."""
@inline function spatial_cross_dual(a::SpatialVector, b::SpatialVector)
    w, v = spatial_top(a), spatial_bottom(a)
    t, f = spatial_top(b), spatial_bottom(b)
    return SpatialVector(cross(w, t) + cross(v, f), cross(w, f))
end

"""Block matrix `[r 0; s r]` mapping spatial velocities between frames."""
@inline spatial_adjoint(r::Mat33{T}, s::Mat33{T}) where {T} =
    vcat(hcat(r, zero(r)), hcat(s, r))
@inline function spatial_adjoint(x::Transform)
    r = quat_to_matrix(x.q)
    return spatial_adjoint(r, skew(x.p) * r)
end

"""Transform a twist by the rigid motion's spatial adjoint."""
@inline function transform_twist(x::Transform, a::SpatialVector)
    w = transform_vector(x, spatial_top(a))
    return SpatialVector(w, transform_vector(x, spatial_bottom(a)) + cross(x.p, w))
end

"""Transform a wrench by the inverse transpose of the motion's spatial adjoint."""
@inline function transform_wrench(x::Transform, a::SpatialVector)
    f = transform_vector(x, spatial_bottom(a))
    return SpatialVector(transform_vector(x, spatial_top(a)) + cross(x.p, f), f)
end
