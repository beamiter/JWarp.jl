# A jet is a composite Real. Enzyme needs to see each floating-point field
# separately. Subtyping AbstractFloat would identify it as a primitive.
const _JetFloat = Union{Float16,Float32,Float64}
struct _Jet{N,T<:_JetFloat,H} <: Real
    value::T
    grad::StaticArrays.SVector{N,T}
    hess::H   # Nothing for a first-order jet, with no storage overhead.
end

# Preserve the usual precision constraint for ordinary packed vectors.
const _VecScalar = Union{AbstractFloat,_Jet}

# Numeric literals are constants in the precision and directions of the
# jet. There is deliberately no promotion between incompatible jet spaces.
Base.promote_rule(::Type{J}, ::Type{<:Union{Integer,Rational,_JetFloat}}) where {J<:_Jet} = J
@inline Base.zero(::Type{J}) where {J<:_Jet} = J(0)
@inline Base.one(::Type{J}) where {J<:_Jet} = J(1)
@inline Base.float(x::_Jet) = x
@inline Base.float(::Type{J}) where {J<:_Jet} = J
@inline Base.eps(::Type{J}) where {N,T,J<:_Jet{N,T}} = J(eps(T))
@inline Base.eps(x::J) where {J<:_Jet} = J(eps(x.value))
@inline Base.floatmin(::Type{J}) where {N,T,J<:_Jet{N,T}} = J(floatmin(T))
@inline Base.floatmax(::Type{J}) where {N,T,J<:_Jet{N,T}} = J(floatmax(T))
@inline Base.floatmin(x::J) where {J<:_Jet} = floatmin(J)
@inline Base.floatmax(x::J) where {J<:_Jet} = floatmax(J)
@inline Base.isfinite(x::_Jet) = isfinite(x.value)
@inline Base.isnan(x::_Jet) = isnan(x.value)
@inline Base.isinf(x::_Jet) = isinf(x.value)
@inline Base.iszero(x::_Jet) = iszero(x.value)
@inline Base.isone(x::_Jet) = isone(x.value)
@inline Base.signbit(x::_Jet) = signbit(x.value)
@inline Base.:(==)(a::J, b::J) where {J<:_Jet} = a.value == b.value
@inline Base.:<(a::J, b::J) where {J<:_Jet} = a.value < b.value
@inline Base.:<=(a::J, b::J) where {J<:_Jet} = a.value <= b.value
@inline Base.isless(a::J, b::J) where {J<:_Jet} = isless(a.value, b.value)
@inline Base.hash(x::_Jet, h::UInt) = hash(x.value, h)

# Precision changes for intermediate calculations, preserving the derivative
# layout. In particular a Float16 square or reciprocal can overflow even if
# the derivative finally written to memory is representable.
@inline function _jet_cast(::Type{T}, x::_Jet{N,S,H}) where {N,T,S,H}
    h = H === Nothing ? nothing : StaticArrays.SMatrix{N,N,T,N*N}(x.hess)
    return _Jet(T(x.value), StaticArrays.SVector{N,T}(x.grad), h)
end

@inline _jet_outer(a, b) = a * transpose(b)
@inline function _jet_symmetric(a, b)
    ab = _jet_outer(a, b)
    return ab + transpose(ab)
end

@inline Base.:+(x::_Jet) = x
@inline Base.:-(x::_Jet{N,T,H}) where {N,T,H} =
    _Jet(-x.value, -x.grad, H === Nothing ? nothing : -x.hess)
@inline function Base.:+(a::J, b::J) where {N,T,H,J<:_Jet{N,T,H}}
    return J(a.value+b.value, a.grad+b.grad, H === Nothing ? nothing : a.hess+b.hess)
end
@inline function Base.:-(a::J, b::J) where {N,T,H,J<:_Jet{N,T,H}}
    return J(a.value-b.value, a.grad-b.grad, H === Nothing ? nothing : a.hess-b.hess)
end
@inline function Base.:*(a::J, b::J) where {N,T,H,J<:_Jet{N,T,H}}
    T === Float16 && return _jet_cast(T, _jet_cast(Float32, a)*_jet_cast(Float32, b))
    g = a.value*b.grad + b.value*a.grad
    h = H === Nothing ? nothing :
        a.value*b.hess + b.value*a.hess + _jet_symmetric(a.grad, b.grad)
    return J(a.value*b.value, g, h)
end
@inline function Base.fma(a::J, b::J, c::J) where {J<:_Jet}
    y = a*b+c
    return J(fma(a.value,b.value,c.value), y.grad, y.hess)
end

# Differentiate b*q=a directly. Neither 1/b^2 nor 1/b^3 needs to fit.
@inline function Base.:/(a::J, b::J) where {N,T,H,J<:_Jet{N,T,H}}
    T === Float16 && return _jet_cast(T, _jet_cast(Float32, a)/_jet_cast(Float32, b))
    q = a.value/b.value
    g = (a.grad - q*b.grad)/b.value
    h = H === Nothing ? nothing :
        (a.hess - q*b.hess - _jet_symmetric(g, b.grad))/b.value
    return J(q, g, h)
end
@inline Base.inv(x::_Jet) = one(x)/x

# Univariate chain rule. The first-order specialization drops all work on
# the Hessian, including unused curvature expressions after inlining.
@inline function _jet_chain(x::_Jet{N,T,H}, value, slope, curvature) where {N,T,H}
    h = H === Nothing ? nothing : slope*x.hess + curvature*_jet_outer(x.grad, x.grad)
    return _Jet(value, slope*x.grad, h)
end

@inline function Base.sin(x::_Jet)
    s, c = sincos(x.value)
    return _jet_chain(x, s, c, -s)
end
@inline function Base.cos(x::_Jet)
    s, c = sincos(x.value)
    return _jet_chain(x, c, -s, -c)
end
@inline function Base.sincos(x::_Jet)
    s, c = sincos(x.value)
    return _jet_chain(x, s, c, -s), _jet_chain(x, c, -s, -c)
end
@inline function Base.sincospi(x::_Jet{N,T}) where {N,T}
    s, c = sincospi(x.value)
    k = T(pi)
    return _jet_chain(x, s, k*c, -k*k*s), _jet_chain(x, c, -k*s, -k*k*c)
end
@inline Base.sinpi(x::_Jet) = first(sincospi(x))
@inline Base.cospi(x::_Jet) = last(sincospi(x))
@inline function Base.tan(x::_Jet)
    t = tan(x.value)
    d = one(t)+t*t
    return _jet_chain(x, t, d, 2t*d)
end
@inline function Base.sinh(x::_Jet)
    y = sinh(x.value)
    return _jet_chain(x, y, cosh(x.value), y)
end
@inline function Base.cosh(x::_Jet)
    y = cosh(x.value)
    return _jet_chain(x, y, sinh(x.value), y)
end
@inline function Base.tanh(x::_Jet)
    t = tanh(x.value)
    # tanh rounds to ±1 while its derivative is still representable.
    if abs(x.value) > 4
        e = exp(-2*abs(x.value))
        d = 4*e / (1+e)^2
    else
        d = one(t)-t*t
    end
    return _jet_chain(x, t, d, -2t*d)
end
@inline function Base.exp(x::_Jet)
    y = exp(x.value)
    return _jet_chain(x, y, y, y)
end
@inline function Base.expm1(x::_Jet)
    d = exp(x.value)
    return _jet_chain(x, expm1(x.value), d, d)
end

# Scale the gradient before the outer product to keep small arguments safe.
@inline function _jet_log(x::_Jet{N,T,H}, value, arg, scale=one(T)) where {N,T,H}
    g = x.grad/arg
    h = H === Nothing ? nothing : x.hess/arg - _jet_outer(g, g)
    return _Jet(value, scale*g, H === Nothing ? nothing : scale*h)
end
@inline Base.log(x::_Jet) = _jet_log(x, log(x.value), x.value)
@inline Base.log1p(x::_Jet) = _jet_log(x, log1p(x.value), one(x.value)+x.value)
@inline function Base.log2(x::_Jet{N,T}) where {N,T}
    return _jet_log(x, log2(x.value), x.value, inv(log(T(2))))
end
@inline function Base.log10(x::_Jet{N,T}) where {N,T}
    return _jet_log(x, log10(x.value), x.value, inv(log(T(10))))
end
@inline function Base.sqrt(x::_Jet{N,T,H}) where {N,T,H}
    v = sqrt(x.value)
    g = x.grad/(2v)
    h = H === Nothing ? nothing : (x.hess/T(2) - _jet_outer(g, g))/v
    return _Jet(v, g, h)
end
@inline function Base.cbrt(x::_Jet{N,T,H}) where {N,T,H}
    v = cbrt(x.value)
    g = x.grad/(3v*v)
    h = H === Nothing ? nothing : (x.hess/(3v) - 2*_jet_outer(g, g))/v
    return _Jet(v, g, h)
end
@inline function Base.asin(x::J) where {N,T,J<:_Jet{N,T}}
    a = x.value
    abs(a) < one(T) || return J(asin(clamp(a, -one(T), one(T))))
    r = inv(sqrt(one(T)-a*a))
    return _jet_chain(x, asin(a), r, a*r*r*r)
end
@inline function Base.acos(x::J) where {N,T,J<:_Jet{N,T}}
    a = x.value
    abs(a) < one(T) || return J(acos(clamp(a, -one(T), one(T))))
    r = inv(sqrt(one(T)-a*a))
    return _jet_chain(x, acos(a), -r, -a*r*r*r)
end
@inline function Base.atan(x::_Jet{N,T,H}) where {N,T,H}
    a = x.value
    if abs(a) > one(T)
        # A large derivative seed can compensate for the small slope of
        # atan. Divide the seed by a before multiplying by 1/a again.
        u = inv(a)
        c = u/(one(T)+u*u)
        g = c*(u*x.grad)
        h = H === Nothing ? nothing : c*(u*x.hess - _jet_symmetric(g, x.grad))
        return _Jet(atan(a), g, h)
    end
    d = inv(one(a)+a*a)
    return _jet_chain(x, atan(a), d, -2a*d*d)
end

# atan(y,x) is scale invariant. Scale both coefficients, then divide once
# more by the scale when mapping derivatives back to the original inputs.
@inline function Base.atan(y::J, x::J) where {N,T,H,J<:_Jet{N,T,H}}
    T === Float16 && return _jet_cast(T, atan(_jet_cast(Float32, y), _jet_cast(Float32, x)))
    v = atan(y.value, x.value)
    scale = max(abs(x.value), abs(y.value))
    iszero(scale) && return J(v)
    a, b = x.value/scale, y.value/scale
    d = a*a + b*b
    g = ((a*y.grad - b*x.grad)/d)/scale
    h = H === Nothing ? nothing :
        ((a*y.hess - b*x.hess - _jet_symmetric(g, a*x.grad + b*y.grad))/d)/scale
    return J(v, g, h)
end

@inline function _jet_power(x::J, p) where {N,T,H,J<:_Jet{N,T,H}}
    iszero(p) && return one(J)
    isone(p) && return x
    p == 2 && return x*x
    # Guard the two constant exponents above before forming negative powers.
    # Keep integer powers on primitive values. Squaring a composite jet
    # in a loop can pack its floats into an integer register that a
    # subsequent Enzyme reverse pass on the GPU cannot differentiate.
    q = p-one(p)
    d = T(p)*x.value^q
    h = H === Nothing ? zero(T) : T(p)*T(q)*x.value^(q-one(p))
    return _jet_chain(x, x.value^p, d, h)
end
@inline function Base.:^(x::_Jet{N,T}, p::_JetFloat) where {N,T}
    T === Float16 && return _jet_cast(T, _jet_power(_jet_cast(Float32, x), Float32(p)))
    return _jet_power(x, T(p))
end
@inline function Base.:^(x::_Jet{N,T}, p::Integer) where {N,T}
    T === Float16 && return _jet_cast(T, _jet_cast(Float32, x)^p)
    if p < 0
        z = inv(x)
        # -(p+1) fits even for the most negative signed integer.
        return p == -1 ? z : z * _jet_power(z, -(p+one(p)))
    end
    return _jet_power(x, p)
end
@inline function Base.:^(x::J, y::J) where {N,T,H,J<:_Jet{N,T,H}}
    T === Float16 && return _jet_cast(T, _jet_cast(Float32, x)^_jet_cast(Float32, y))
    a, p = x.value, y.value
    z = _jet_power(x, p)
    a > zero(T) || return z
    l = log(a)
    dy = z.value*l
    g = z.grad + dy*y.grad
    h = H === Nothing ? nothing :
        z.hess + dy*y.hess + dy*l*_jet_outer(y.grad, y.grad) +
        a^(p-one(T))*(one(T)+p*l)*_jet_symmetric(x.grad, y.grad)
    return J(z.value, g, h)
end

# Follow Warp's documented branch choices at ties and singular points.
@inline Base.abs(x::J) where {J<:_Jet} =
    x.value < 0 ? -x : J(abs(x.value), x.grad, x.hess)
@inline Base.sign(x::_Jet) = x.value < 0 ? -one(x) : one(x)
@inline Base.floor(x::J) where {J<:_Jet} = J(floor(x.value))
@inline Base.ceil(x::J) where {J<:_Jet} = J(ceil(x.value))
@inline Base.round(x::J) where {J<:_Jet} = J(round(x.value))
@inline Base.trunc(x::J) where {J<:_Jet} = J(trunc(x.value))
@inline Base.min(x::J, y::J) where {J<:_Jet} =
    isnan(x) ? y : (isnan(y) || x < y) ? x : y
@inline Base.max(x::J, y::J) where {J<:_Jet} =
    isnan(x) ? y : (isnan(y) || x > y) ? x : y
@inline Base.clamp(x::J, lo::Real, hi::Real) where {J<:_Jet} = min(max(J(lo), x), J(hi))

for f in (:sin, :cos, :tan, :sinh, :cosh, :tanh, :exp, :expm1, :log, :log1p,
    :log2, :log10, :sqrt, :cbrt, :asin, :acos, :atan)
    @eval @inline Base.$f(x::_Jet{N,Float16}) where {N} =
        _jet_cast(Float16, Base.$f(_jet_cast(Float32, x)))
end
for f in (:sincos, :sincospi)
    @eval @inline function Base.$f(x::_Jet{N,Float16}) where {N}
        s, c = Base.$f(_jet_cast(Float32, x))
        return _jet_cast(Float16, s), _jet_cast(Float16, c)
    end
end

"""Cubic interpolation from zero to one on [a,b], constant beyond the endpoints."""
@inline function smoothstep(a::Real, b::Real, x::Real)
    t = (x-a)/(b-a)
    t <= 0 && return zero(t)
    t >= 1 && return one(t)
    return t*t*(3-2t)
end
