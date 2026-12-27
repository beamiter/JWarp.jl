# StaticArrays normally switches a FieldVector to SVector when changing
# precision. Keep named components when lifting to jets or reading primals.
for (V, n) in ((:Vec2, 2), (:Vec3, 3), (:Vec4, 4), (:Quat, 4), (:SpatialVector, 6))
    @eval begin
        StaticArrays.similar_type(::Type{<:$V{<:Union{_JetFloat,_Jet}}}, ::Type{J},
            ::StaticArrays.Size{($n,)}) where {J<:_Jet} = $V{J}
        StaticArrays.similar_type(::Type{<:$V{<:_Jet}}, ::Type{T},
            ::StaticArrays.Size{($n,)}) where {T<:_JetFloat} = $V{T}

        @inline cw_mul(a::$V{<:_Jet}, b::$V{<:_JetFloat}) = a .* b
        @inline cw_mul(a::$V{<:_JetFloat}, b::$V{<:_Jet}) = a .* b
        @inline cw_div(a::$V{<:_Jet}, b::$V{<:_JetFloat}) = a ./ b
        @inline cw_div(a::$V{<:_JetFloat}, b::$V{<:_Jet}) = a ./ b
    end
end

@inline _jet_cast(::Type{T}, v::_JetComposite) where {T} = map(x -> _jet_cast(T, x), v)

@inline Base.:*(a::AbstractVec{N,T}, s::_Jet) where {N,T<:_JetFloat} = a .* s
@inline Base.:/(a::AbstractVec{N,T}, s::_Jet) where {N,T<:_JetFloat} = a ./ s

"""Rotate a planar vector counterclockwise by 90 degrees."""
@inline perp(v::Vec2{T}) where {T} = Vec2{T}(-v.y, v.x)
"""Signed parallelogram area of two planar vectors."""
@inline cross2(a::Vec2, b::Vec2) = a.x*b.y - a.y*b.x

# The Euclidean norm's Hessian is the projection onto the tangent plane,
# divided by the radius. Forming the projection first avoids overflow in the
# second derivative of sqrt(dot(v,v)) near zero.
@inline function LinearAlgebra.norm(v::AbstractVec{M,J}) where {M,N,T,H,J<:_Jet{N,T,H}}
    T === Float16 && return _jet_cast(T, norm(_jet_cast(Float32, v)))
    p = jet_value(v)
    radius = norm(p)
    (iszero(radius) || !isfinite(radius)) && return J(radius)
    unit = p/radius
    g = zero(StaticArrays.SVector{N,T})
    @inbounds for k in 1:M
        g += unit[k]*v[k].grad
    end
    if H === Nothing
        return J(radius, g, nothing)
    end
    # Split the radius between both factors so an outer product of very
    # small or very large direction vectors can still be represented.
    scale = inv(sqrt(radius))
    curvature, contracted = zero(H), zero(H)
    @inbounds for k in 1:M
        tangent = (v[k].grad - unit[k]*g)*scale
        curvature += _jet_outer(tangent, tangent)
        contracted += unit[k]*v[k].hess
    end
    return J(radius, g, contracted + curvature)
end
@inline Base.hypot(x::J, y::J) where {J<:_Jet} = norm(Vec2(x,y))

@inline function _normalize_jet(v::AbstractVec{M,J}, fallback) where {M,N,T,J<:_Jet{N,T}}
    T === Float16 && return _jet_cast(T, normalize(_jet_cast(Float32, v)))
    d = norm(v)
    return isnan(d) ? fallback : _normalize(v, fallback, d)
end
@inline normalize(v::AbstractVec{M,J}) where {M,J<:_Jet} = _normalize_jet(v, zero(v))
@inline normalize(q::Quat{J}) where {J<:_Jet} = _normalize_jet(q, one(q))

# Promote only the constant operand. For two inputs in the same space the
# ordinary quaternion methods operate directly on the scalar jets.
@inline Quat(v::Vec3{<:_JetFloat}, w::J) where {J<:_Jet} = Quat(Vec3{J}(v), w)
@inline Base.:*(a::Quat{J}, b::Quat{<:_JetFloat}) where {J<:_Jet} = a*Quat{J}(b)
@inline Base.:*(a::Quat{<:_JetFloat}, b::Quat{J}) where {J<:_Jet} = Quat{J}(a)*b
@inline quat_rotate(q::Quat{J}, v::Vec3{<:_JetFloat}) where {J<:_Jet} = quat_rotate(q, Vec3{J}(v))
@inline quat_rotate(q::Quat{<:_JetFloat}, v::Vec3{J}) where {J<:_Jet} = quat_rotate(Quat{J}(q), v)
@inline quat_from_axis_angle(axis::Vec3{<:_JetFloat}, a::J) where {J<:_Jet} =
    quat_from_axis_angle(Vec3{J}(axis), a)
@inline quat_slerp(a::Quat{T}, b::Quat{T}, t::J) where {T<:_JetFloat,J<:_Jet} =
    quat_slerp(Quat{J}(a), Quat{J}(b), t)

"""
    quat_exp_map(v)

Map a rotation vector to a unit quaternion. Its length is the rotation angle
in radians and its direction is the axis. The expansion at zero retains
both first and second derivatives with respect to the three components.
"""
@inline function quat_exp_map(v::Vec3{T}) where {T}
    r2 = length_sq(v)
    if r2 < T(0.01)
        # cos(theta/2) and sin(theta/2)/theta in even powers of theta.
        c = 1-r2/T(8)*(1-r2/T(48)*(1-r2/T(120)*(1-r2/T(224))))
        scale = (1-r2/T(24)*(1-r2/T(80)*(1-r2/T(168)*(1-r2/T(288)))))/T(2)
        return Quat(v*scale, c)
    end
    angle = norm(v)
    s, c = sincos(angle/T(2))
    return Quat(v*(s/angle), c)
end
