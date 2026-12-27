# Differentiate the identities A = U*diag(s)*V' and Q' A Q = diag(d).
# This avoids loss of derivatives when an iteration terminates immediately,
# e.g. for a matrix that happens to be diagonal at the expansion point.
@inline _jet_turn(x::T) where {T} = Mat22{T}(0, -x, x, 0)
@inline _jet_turn(x::T, y::T, z::T) where {T} = Mat33{T}(0, -x, -y, x, 0, -z, y, z, 0)
@inline _jet_diagonal(a::Mat22) = Vec2(a[1,1], a[2,2])
@inline _jet_diagonal(a::Mat33) = Vec3(a[1,1], a[2,2], a[3,3])
@inline _jet_svd_tol(::Type{Float64}) = 1e-12
@inline _jet_svd_tol(::Type{T}) where {T} = T(1e-6)

@inline function _jet_svd_turns(p::Mat22{J}, s::Vec2{T}) where {J,T}
    iszero(s.x) && return zero(p), zero(p)
    # The relative rotation U V' is differentiable at equal nonzero
    # singular values even though the two individual bases are not.
    sum_factor = 1+s.y/s.x
    gap = s.x-s.y
    relative = (p[1,2]-p[2,1])/(2sum_factor)/s.x
    common = gap > (_jet_svd_tol(T)*s.x)*sum_factor ? (p[1,2]+p[2,1])/2/gap : zero(J)
    return _jet_turn(relative-common), _jet_turn(-relative-common)
end

@inline function _jet_svd_pair(a::J, b::J, u::T, v::T) where {J,T}
    iszero(u) && return zero(J), zero(J)
    # u >= abs(v). Divide both sides by u before evaluating the squared
    # singular-value gap to avoid overflow in u^2 and v^2.
    r = v/u
    gap = max((u-abs(v))*(1+abs(r)), _jet_svd_tol(T)/u)
    return -(r*a+b)/gap, -(a+r*b)/gap
end

@inline function _jet_svd_turns(p::Mat33, s::Vec3)
    a, d = _jet_svd_pair(p[1,2], p[2,1], s.x, s.y)
    b, e = _jet_svd_pair(p[1,3], p[3,1], s.x, s.z)
    c, f = _jet_svd_pair(p[2,3], p[3,2], s.y, s.z)
    return _jet_turn(a,b,c), _jet_turn(d,e,f)
end

@inline function _jet_eigen_gap(gap::T) where {T}
    magnitude = max(abs(gap), T(1e-6))
    return inv(gap < 0 ? -magnitude : magnitude)
end

@inline function _jet_eigen_turns(p, s)
    gaps = _jet_turn(_jet_eigen_gap(s.y-s.x), _jet_eigen_gap(s.z-s.x), _jet_eigen_gap(s.z-s.y))
    turn = gaps .* p
    return turn, turn
end

# p has zero primal part. Its derivatives are the perturbations in the
# singular/eigenvector bases. For Hessians, write each rotation as
# exp(w) = I + w + w^2/2 through degree two, remove the quadratic residual
# from p, and solve the same small linear systems once more.
@inline function _jet_factors(turns, p::StaticArrays.SMatrix{M,M,J}, u, s, v) where {M,N,T,H,J<:_Jet{N,T,H}}
    w, z = turns(p, s)
    if H !== Nothing
        ww, zz = w*w/2, z*z/2
        d, delta = diag(s), diag(_jet_diagonal(p))
        p -= ww*d + d*zz - w*d*z + w*delta - delta*z
        w, z = turns(p, s)
        w += ww
        z += zz
    end
    return u+u*w, s+_jet_diagonal(p), v+v*z
end

@inline function _jet_svd(f, a::StaticArrays.SMatrix{M,M,J}) where {M,N,T,J<:_Jet{N,T}}
    T === Float16 && return map(x -> _jet_cast(T, x), f(_jet_cast(Float32, a)))
    value = jet_value(a)
    u, s, v = f(value)
    p = transpose(u)*(a-value)*v
    return _jet_factors(_jet_svd_turns, p, u, s, v)
end
@inline svd2(a::Mat22{<:_Jet}) = _jet_svd(svd2, a)
@inline svd3(a::Mat33{<:_Jet}) = _jet_svd(svd3, a)

@inline function eig3(a::Mat33{J}) where {N,T,J<:_Jet{N,T}}
    T === Float16 && return map(x -> _jet_cast(T, x), eig3(_jet_cast(Float32, a)))
    value = jet_value(a)
    q, d = eig3(value)
    p = transpose(q)*(a-value)*q
    basis, spectrum, _ = _jet_factors(_jet_eigen_turns, p, q, d, q)
    return basis, spectrum
end
