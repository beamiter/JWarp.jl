# Small independent systems. All state, including the pivoted LU, is local
# to the worker. Use ordinary Julia functions for the residual or field.
const _NewtonScalar = Union{Float32,Float64}
const _LevelPoint = Union{Vec2{<:_NewtonScalar},Vec3{<:_NewtonScalar}}
const _NewtonPoint = Union{_LevelPoint,Vec4{<:_NewtonScalar}}
const _NewtonValue = Union{_NewtonScalar,_NewtonPoint}

"""
    NewtonResult

The last accepted iterate `x`, its `residual_norm`, counts of accepted
`iterations` and step halvings (`backtracks`), and the termination status.
`converged` means `info == 0`. Positive `info` denotes a singular Jacobian
and gives its first zero pivot. Negative codes denote the iteration limit
(-1), no acceptable step (-2), nonfinite data (-3) or invalid tolerances
or limits (-4). `multiplier` is the Lagrange multiplier of a level-set
projection, or `nothing` for an ordinary root.
"""
struct NewtonResult{X<:_NewtonValue,T<:_NewtonScalar,L<:Union{Nothing,_NewtonScalar}}
    x::X
    residual_norm::T
    iterations::Int
    backtracks::Int
    info::Int32
    converged::Bool
    multiplier::L
end

@inline _newton_result(x, r, k, backtracks, info) =
    NewtonResult(x, r, k, backtracks, Int32(info), iszero(info), nothing)
@inline _newton_finite(x::Real) = isfinite(x)
@inline _newton_finite(x) = all(isfinite, x)
@inline _newton_norm(x::Real) = abs(x)
@inline _newton_norm(x) = norm(x)
@inline _newton_nan(x::X) where {X} = X(eltype(X)(NaN))
@inline _newton_space(::Type{X}) where {X} = JetSpace{_jet_count(X),eltype(X),Tuple{X}}()

@inline _newton_residual(f, x::X, args) where {X} = X(f(x, args...))
@inline function _newton_jacobian(f, x::X, args) where {X}
    space = _newton_space(X)
    # A constant component should give a zero row, including when the
    # whole residual happens to be independent of x on a branch.
    y = jet_type(space, X)(f(jet_seed(space, x), args...))
    return X <: Real ? y.grad[1] : jet_gradient(y)
end

@inline function _newton_solve(a::T, b::T, transposed) where {T<:_NewtonScalar}
    isfinite(a) && isfinite(b) || return zero(T), Int32(-3)
    iszero(a) && return zero(T), Int32(1)
    d = b/a
    return d, isfinite(d) ? Int32(0) : Int32(-3)
end

@inline function _newton_solve(a, b, transposed)
    _newton_finite(a) && _newton_finite(b) || return zero(b), Int32(-3)
    lu, pivots, info = tile_lu(a)
    _newton_finite(lu) || return zero(b), Int32(-3)
    iszero(info) || return zero(b), info
    d = tile_lu_solve(lu, pivots, b; transposed)
    return d, _newton_finite(d) ? Int32(0) : Int32(-3)
end

"""
    local_newton(f, x0, args...; atol, rtol, maxiter=20, maxbacktracks=12)

Solve `f(x, args...) = 0` inside a worker. Use a scalar, `Vec2`, `Vec3` or
`Vec4` in Float32 or Float64, with a matching residual. Write `f` so it
can also take a jet for `x`. A pivoted Newton step is halved until the
residual decreases sufficiently. The stopping threshold is
`max(atol, rtol*norm(f(x0, args...)))`. Both tolerances default to eight
times machine epsilon.

Check `result.converged` before using `result.x`. See [`NewtonResult`](@ref)
for failure codes, [`newton_jvp`](@ref) and [`newton_vjp`](@ref) for
implicit derivatives of a converged root.
"""
@inline function local_newton(f::F, x::X, args::Vararg{Any,K};
    atol=8eps(eltype(X)), rtol=8eps(eltype(X)), maxiter::Integer=20,
    maxbacktracks::Integer=12) where {F,X<:_NewtonValue,K}
    T = eltype(X)
    a, r = T(atol), T(rtol)
    if !(isfinite(a) && isfinite(r) && a >= 0 && r >= 0 && maxiter >= 0 && maxbacktracks >= 0)
        return _newton_result(x, T(Inf), 0, 0, -4)
    end
    _newton_finite(x) || return _newton_result(x, T(Inf), 0, 0, -3)
    residual = _newton_residual(f, x, args)
    magnitude = _newton_norm(residual)
    isfinite(magnitude) || return _newton_result(x, magnitude, 0, 0, -3)
    tolerance = max(a, r*magnitude)
    k, backtracks = 0, 0
    while magnitude > tolerance
        k < maxiter || return _newton_result(x, magnitude, k, backtracks, -1)
        jacobian = _newton_jacobian(f, x, args)
        direction, info = _newton_solve(jacobian, -residual, false)
        iszero(info) || return _newton_result(x, magnitude, k, backtracks, info)
        alpha = one(T)
        reductions = 0
        while true
            trial = x + alpha*direction
            trial == x && return _newton_result(x, magnitude, k, backtracks, -2)
            if _newton_finite(trial)
                y = _newton_residual(f, trial, args)
                n = _newton_norm(y)
                # The directional derivative of ||f|| along the Newton
                # step is -||f||. Compare norms directly to avoid squaring.
                if n <= tolerance || (n < magnitude && n <= (1-T(1e-4)*alpha)*magnitude)
                    x, residual, magnitude = trial, y, n
                    k += 1
                    break
                end
            end
            reductions < maxbacktracks || return _newton_result(x, magnitude, k, backtracks, -2)
            alpha *= T(0.5)
            reductions += 1
            backtracks += 1
        end
    end
    return _newton_result(x, magnitude, k, backtracks, 0)
end

# Introduce one multiplier for the constraint field(x) = 0. Line search
# needs the gradient, while the Newton matrix also needs the Hessian.
struct _LevelEquation{F}
    field::F
end

@inline _append_multiplier(p::Vec2, t) = Vec3(p.x, p.y, t)
@inline _append_multiplier(p::Vec3, t) = Vec4(p.x, p.y, p.z, t)
@inline _level_point(x::Vec3) = Vec2(x.x, x.y)
@inline _level_point(x::Vec4) = _xyz(x)

@inline function _newton_residual(f::_LevelEquation, z, args)
    p, x = first(args), _level_point(z)
    space = _newton_space(typeof(x))
    value = jet_type(space)(f.field(jet_seed(space, x), Base.tail(args)...))
    g = typeof(x)(value.grad)
    return _append_multiplier(x-p+z[end]*g, value.value)
end

@inline function _level_matrix(h::StaticArrays.SMatrix{N,N,T}, g, multiplier) where {N,T}
    m = N+1
    return StaticArrays.SMatrix{m,m,T,m*m}(ntuple(Val(m*m)) do k
        i, j = rem(k-1,m)+1, div(k-1,m)+1
        @inbounds if i == m
            j == m ? zero(T) : g[j]
        elseif j == m
            g[i]
        else
            muladd(multiplier, h[i,j], T(i == j))
        end
    end)
end

@inline function _newton_jacobian(f::_LevelEquation, z, args)
    x = _level_point(z)
    X = typeof(x)
    space = JetSpace2{_jet_count(X),eltype(X),Tuple{X}}()
    value = jet_type(space)(f.field(jet_seed(space, x), Base.tail(args)...))
    return _level_matrix(value.hess, value.grad, z[end])
end

"""
    project_level_set(field, p, args...; kwargs...)

Find a stationary point of the distance from `p` to `field(x, args...) = 0`.
For a `Vec2` or `Vec3` point, solve the constrained first-order conditions
starting at `p` with zero multiplier. `field` must be a scalar function of
the point and accept both first- and second-order jets. The keyword options
and status match [`local_newton`](@ref). `result.x` is the projected point.
Convergence establishes stationarity. Nonconvex fields may have multiple
stationary points, including ones that are not nearest.
"""
@inline function project_level_set(field::F, p::P, args::Vararg{Any,K};
    kwargs...) where {F,P<:_LevelPoint,K}
    z = _append_multiplier(p, zero(eltype(P)))
    r = local_newton(_LevelEquation(field), z, p, args...; kwargs...)
    return NewtonResult(_level_point(r.x), r.residual_norm, r.iterations, r.backtracks,
        r.info, r.converged, r.x[end])
end

"""
    newton_jvp(f, result, p, dp, args...)

Differentiate a converged `local_newton(f, x0, p, args...)` with respect
to `p` along `dp`. For `project_level_set(f, p, args...)`, differentiate
the projection with respect to the input point. Use the same arguments
as in the primal solve. Return NaNs for an unconverged or singular system.
"""
@inline function newton_jvp(f::F, result::NewtonResult{X,T,Nothing}, p::P, dp::P,
    args::Vararg{Any,K}) where {F,X,T,P<:_NewtonValue,K}
    eltype(P) === T || throw(ArgumentError("parameter and root precisions must match"))
    result.converged || return _newton_nan(result.x)
    s = JetSpace{1,T,Tuple{P}}()
    y = jet_type(s, X)(f(jet_constant(s, result.x), jet_directional(s, p, dp), args...))
    rhs = X <: Real ? y.grad[1] : map(a -> a.grad[1], y)
    a = _newton_jacobian(f, result.x, (p, args...))
    dx, info = _newton_solve(a, -rhs, false)
    return iszero(info) ? dx : _newton_nan(result.x)
end

"""
    newton_vjp(f, result, p, seed, args...)

Apply the transpose of the derivative in [`newton_jvp`](@ref) to `seed`.
The result has the shape of `p`. This solves the adjoint equation at the
accepted root, without differentiating step lengths or stopping decisions.
"""
@inline function newton_vjp(f::F, result::NewtonResult{X,T,Nothing}, p::P, seed::X,
    args::Vararg{Any,K}) where {F,X,T,P<:_NewtonValue,K}
    eltype(P) === T || throw(ArgumentError("parameter and root precisions must match"))
    result.converged || return _newton_nan(p)
    a = _newton_jacobian(f, result.x, (p, args...))
    v, info = _newton_solve(a, -seed, true)
    iszero(info) || return _newton_nan(p)
    s = _newton_space(P)
    y = jet_type(s, X)(f(jet_constant(s, result.x), jet_seed(s, p), args...))
    g = jet_gradient(X <: Real ? y*v : dot(y,v))
    return P <: Real ? g[1] : P(g)
end

@inline function _level_product(f, result, p, seed, args, transposed)
    result.converged || return _newton_nan(p)
    z = _append_multiplier(result.x, result.multiplier)
    a = _newton_jacobian(_LevelEquation(f), z, (p, args...))
    rhs = _append_multiplier(seed, zero(eltype(p)))
    v, info = _newton_solve(a, rhs, transposed)
    return iszero(info) ? _level_point(v) : _newton_nan(p)
end

@inline newton_jvp(f::F, r::NewtonResult{P,T,T}, p::P, dp::P,
    args::Vararg{Any,K}) where {F,P<:_LevelPoint,T,K} = _level_product(f, r, p, dp, args, false)
@inline newton_vjp(f::F, r::NewtonResult{P,T,T}, p::P, seed::P,
    args::Vararg{Any,K}) where {F,P<:_LevelPoint,T,K} = _level_product(f, r, p, seed, args, true)
