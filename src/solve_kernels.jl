# The group size must be a power of two. A portable single worker needs
# no barriers. CUDA supplies a block barrier inside the convergence loop,
# where counters and decisions have to stay uniform across the whole block.
_solve_width(backend, n) = 1
@inline _solve_barrier(backend) = nothing

struct _SolveGroup{W,B,A}
    backend::B
    scratch::A
    lane::Int
end
@inline _solve_group(::Val{W}, b, a, i) where {W} =
    _SolveGroup{W,typeof(b),typeof(a)}(b, a, Int(i))
@inline _solve_rows(g::_SolveGroup{W}, n) where {W} = g.lane:W:n
@inline _solve_sync(g) = _solve_barrier(g.backend)

@inline function _solve_reduce(g::_SolveGroup{W}, value::T, op) where {W,T}
    W == 1 && return value
    scratch, i = g.scratch, g.lane
    @inbounds begin
        scratch[i] = value
        _solve_sync(g)
        stride = W ÷ 2
        while stride > 0
            if i <= stride
                scratch[i] = op(T(scratch[i]), T(scratch[i+stride]))
            end
            _solve_sync(g)
            stride >>= 1
        end
        result = T(scratch[1])
        # Every lane must read the result before the next reduction.
        _solve_sync(g)
        return result
    end
end

function _solve_dot(g, x, y)
    v = zero(_scalar_type(eltype(x)))
    @inbounds for i in _solve_rows(g, length(x))
        v += dot(x[i], y[i])
    end
    return _solve_reduce(g, v, +)
end

@inline _max_component(v::Real) = abs(v)
@inline _max_component(v::AbstractVec) = maximum(abs, v)

function _solve_norm(g, x)
    sq = _solve_dot(g, x, x)
    if iszero(sq) || !isfinite(sq)
        # Keep a nonzero right-hand side from being mistaken for zero
        # when squaring a small component underflows.
        scale = zero(sq)
        @inbounds for i in _solve_rows(g, length(x))
            scale = max(scale, _max_component(x[i]))
        end
        scale = _solve_reduce(g, scale, max)
        (iszero(scale) || !isfinite(scale)) && return scale
        part = zero(scale)
        @inbounds for i in _solve_rows(g, length(x))
            v = x[i] / scale
            part += dot(v, v)
        end
        return scale * sqrt(_solve_reduce(g, part, +))
    end
    return sqrt(sq)
end

@inline _solve_row(::Nothing, x, i) = @inbounds x[i]
@inline _solve_row(m::_Jacobi, x, i) = @inbounds _block_mul(m.inverse[i], x[i])
@inline _solve_row(a::_BlockRows, x, i) = _bsr_row(a, x, i, 0, eltype(x))

function _solve_apply!(g, out, op, x)
    # A row may read entries produced by other lanes of this workgroup.
    _solve_sync(g)
    @inbounds for i in _solve_rows(g, length(out))
        out[i] = _solve_row(op, x, i)
    end
    _solve_sync(g)
    return nothing
end

function _solve_residual!(g, r, a, x, b)
    _solve_apply!(g, r, a, x)
    @inbounds for i in _solve_rows(g, length(r))
        r[i] = b[i] - r[i]
    end
    return _solve_norm(g, r)
end

# Device codes index this table with a zero-based offset. Keep the public
# reason symbols consistent with the single-system Krylov solvers.
const _SOLVE_REASONS = (:uninitialized, :converged, :iteration_limit, :breakdown,
    :nonfinite, :invalid_preconditioner, :nonpositive_curvature, :residual_mismatch)
const _SOLVED = UInt8(1)
const _LIMIT = UInt8(2)
const _BREAKDOWN = UInt8(3)
const _NONFINITE = UInt8(4)
const _BAD_PRECONDITIONER = UInt8(5)
const _CURVATURE = UInt8(6)
const _MISMATCH = UInt8(7)

# CG and CR share the solution and residual updates. CR also carries
# A*p and uses the preconditioned image of that direction in the denominator.
function _symmetric_solve!(g, a, m, w, opts, err, tol, ::Val{CR}) where {CR}
    x, r, z, p, ap = w.x, w.r, w.z, w.p, w.ap
    previous = one(err)
    restart = true
    @inbounds for k in 1:opts.maxiter
        _solve_apply!(g, z, m, r)
        if CR
            _solve_apply!(g, w.az, a, z)
            rho = _solve_dot(g, z, w.az)
        else
            rho = _solve_dot(g, r, z)
        end
        isfinite(rho) || return k-1, err, _NONFINITE
        iszero(rho) && return k-1, err, _BREAKDOWN
        !CR && rho < 0 && return k-1, err, _BAD_PRECONDITIONER
        beta = rho / previous
        for i in _solve_rows(g, length(x))
            p[i] = restart ? z[i] : z[i] + beta*p[i]
            if CR
                ap[i] = restart ? w.az[i] : w.az[i] + beta*ap[i]
            end
        end
        if CR
            _solve_apply!(g, w.map, m, ap)
            denom = _solve_dot(g, ap, w.map)
        else
            _solve_apply!(g, ap, a, p)
            denom = _solve_dot(g, p, ap)
        end
        isfinite(denom) || return k-1, err, _NONFINITE
        denom > 0 || return k-1, err, CR ? _BAD_PRECONDITIONER : _CURVATURE
        alpha = rho / denom
        isfinite(alpha) || return k-1, err, _NONFINITE
        for i in _solve_rows(g, length(x))
            x[i] += alpha*p[i]
            r[i] -= alpha*ap[i]
        end
        err = _solve_norm(g, r)
        # A converged implicit solve requires a true residual. If the
        # recurrence drifted below tolerance, restart with the corrected r.
        restart = opts.verify && (err <= tol || k == opts.maxiter)
        if restart
            err = _solve_residual!(g, r, a, x, w.b)
        end
        isfinite(err) || return k, err, _NONFINITE
        err <= tol && return k, err, _SOLVED
        previous = rho
    end
    return opts.maxiter, err, _LIMIT
end

@inline _solve_iterations!(::Val{:cg}, g, a, m, w, opts, err, tol) =
    _symmetric_solve!(g, a, m, w, opts, err, tol, Val(false))
@inline _solve_iterations!(::Val{:cr}, g, a, m, w, opts, err, tol) =
    _symmetric_solve!(g, a, m, w, opts, err, tol, Val(true))

function _solve_iterations!(::Val{:bicgstab}, g, a, m, w, opts, err, tol)
    x, r, p, v, s, t = w.x, w.r, w.p, w.v, w.s, w.t
    rows = _solve_rows(g, length(x))
    @inbounds for i in rows
        w.shadow[i] = r[i]
    end
    previous = alpha = omega = one(err)
    @inbounds for k in 1:opts.maxiter
        rho = _solve_dot(g, w.shadow, r)
        isfinite(rho) || return k-1, err, _NONFINITE
        iszero(rho) && return k-1, err, _BREAKDOWN
        beta = (rho / previous)*(alpha / omega)
        for i in rows
            p[i] = k == 1 ? r[i] : r[i] + beta*(p[i] - omega*v[i])
        end
        _solve_apply!(g, w.phat, m, p)
        _solve_apply!(g, v, a, w.phat)
        denom = _solve_dot(g, w.shadow, v)
        isfinite(denom) || return k-1, err, _NONFINITE
        iszero(denom) && return k-1, err, _BREAKDOWN
        alpha = rho/denom
        for i in rows
            s[i] = r[i] - alpha*v[i]
        end
        snorm = _solve_norm(g, s)
        isfinite(snorm) || return k-1, err, _NONFINITE
        if snorm <= tol
            for i in rows
                x[i] += alpha*w.phat[i]
            end
            return k, snorm, _SOLVED
        end
        _solve_apply!(g, w.shat, m, s)
        _solve_apply!(g, t, a, w.shat)
        tt = _solve_dot(g, t, t)
        isfinite(tt) || return k-1, err, _NONFINITE
        iszero(tt) && return k-1, err, _BREAKDOWN
        omega = _solve_dot(g, t, s)/tt
        isfinite(omega) || return k-1, err, _NONFINITE
        iszero(omega) && return k-1, err, _BREAKDOWN
        for i in rows
            x[i] += alpha*w.phat[i] + omega*w.shat[i]
            r[i] = s[i] - omega*t[i]
        end
        err = _solve_norm(g, r)
        isfinite(err) || return k, err, _NONFINITE
        err <= tol && return k, err, _SOLVED
        previous = rho
    end
    return opts.maxiter, err, _LIMIT
end

@inline _solve_slice(a::AbstractVector, batch) = a
@inline _solve_operator(m, batch) = m
@inline _solve_slice(a::AbstractMatrix, batch) = @inbounds view(a, :, batch)
@inline _solve_slice(a::AbstractArray{T,3}, batch) where {T} = @inbounds view(a, :, :, batch)

# The projected problem is small. One lane updates it and publishes
# coefficients to the rest of the block before the next vector operation.
function _solve_projected!(g, w, j)
    if g.lane == 1
        @inbounds for i in j:-1:1
            v = w.g[i]
            for k in (i+1):j
                v -= w.h[i, k]*w.g[k]
            end
            w.g[i] = v/w.h[i, i]
        end
    end
    _solve_sync(g)
    @inbounds for i in _solve_rows(g, length(w.z))
        v = zero(eltype(w.z))
        for k in 1:j
            v += w.g[k]*w.basis[i, k]
        end
        w.z[i] = v
    end
    return nothing
end

function _solve_iterations!(::Val{:gmres}, g, a, m, w, opts, err, tol)
    x, r, h, basis = w.x, w.r, w.h, w.basis
    rows = _solve_rows(g, length(x))
    k = 0
    @inbounds while k < opts.maxiter
        if g.lane == 1
            w.g[1] = err
        end
        for i in rows
            basis[i, 1] = r[i]/err
        end
        block = min(opts.restart, opts.maxiter-k)
        for j in 1:block
            v = _solve_slice(basis, j+1)
            _solve_apply!(g, w.z, m, _solve_slice(basis, j))
            _solve_apply!(g, v, a, w.z)
            initial = _solve_norm(g, v)
            mag = initial
            for pass in 1:2
                for i in 1:j
                    correction = _solve_dot(g, _solve_slice(basis, i), v)
                    if g.lane == 1
                        h[i, j] = pass == 1 ? correction : h[i, j]+correction
                    end
                    for row in rows
                        v[row] -= correction*basis[row, i]
                    end
                end
                mag = _solve_norm(g, v)
                mag > oftype(mag, 0.7)*initial && break
            end
            dependent = mag <= eps(typeof(mag))*initial
            if !dependent
                for row in rows
                    v[row] /= mag
                end
            end
            if g.lane == 1
                h[j+1, j] = mag
                _update_qr!((; h, w.c, w.s, rhs=w.g), j)
            end
            _solve_sync(g)
            diag = h[j, j]
            isfinite(diag) || return k, err, _NONFINITE
            iszero(diag) && return k, err, _BREAKDOWN
            k += 1
            if abs(w.g[j+1]) <= tol || dependent || j == block
                _solve_projected!(g, w, j)
                _solve_apply!(g, r, m, w.z)
                for i in rows
                    x[i] += r[i]
                end
                err = _solve_residual!(g, r, a, x, w.b)
                isfinite(err) || return k, err, _NONFINITE
                err <= tol && return k, err, _SOLVED
                dependent && return k, err, _BREAKDOWN
                break
            end
        end
    end
    return k, err, _LIMIT
end

function _solve_one!(g, a, m, w, opts, bnorm, tol)
    isfinite(bnorm) && isfinite(tol) || return 0, oftype(bnorm, Inf), _NONFINITE
    if iszero(bnorm)
        @inbounds for i in _solve_rows(g, a.nrow)
            w.x[i] = zero(eltype(w.x))
        end
        return 0, zero(bnorm), _SOLVED
    end
    err = _solve_residual!(g, w.r, a, w.x, w.b)
    isfinite(err) || return 0, err, _NONFINITE
    err <= tol && return 0, err, _SOLVED
    return _solve_iterations!(opts.method, g, a, m, w, opts, err, tol)
end

function _solve_measure!(::Val{false}, g, a, w, b, bnorm, err)
    return bnorm, err
end

# Mixed-precision solves round solution entries on read. This avoids
# materializing a second solution vector just for the residual.
struct _RoundedSolution{E,V} <: AbstractVector{E}
    x::V
end
Base.size(v::_RoundedSolution) = size(v.x)
@inline Base.getindex(v::_RoundedSolution{E}, i::Int) where {E} = convert(E, v.x[i])

function _solve_measure!(::Val{true}, g, a, w, b, bnorm, err)
    # Round the candidate to the caller's precision before computing A*x-b.
    # Read the original RHS before publishing any output, even for out === b.
    E = eltype(b)
    x = E === eltype(w.x) ? w.x : _RoundedSolution{E,typeof(w.x)}(w.x)
    _solve_sync(g)
    @inbounds for i in _solve_rows(g, a.nrow)
        w.fresh[i] = b[i] - _solve_row(a, x, i)
    end
    return _solve_norm(g, b), _solve_norm(g, w.fresh)
end

function _solve_column!(g, batch, out, rhs, x0, a, source, m, work, d, opts)
    w = map(v -> _solve_slice(v, batch), work)
    b = _solve_slice(rhs, batch)
    start = (batch-1)*a.nrow
    @inbounds for i in _solve_rows(g, a.nrow)
        w.b[i] = b[i]
        w.x[i] = x0 === nothing ? zero(eltype(w.x)) : x0[start+i]
    end
    bnorm = _solve_norm(g, w.b)
    tol = max(opts.atol, opts.tol*bnorm)
    k, err, reason = _solve_one!(g, a, _solve_operator(m, batch), w, opts, bnorm, tol)
    norm_b, measured = _solve_measure!(opts.fresh, g, source, w, b, bnorm, err)
    _solve_sync(g)
    # A finite working-precision solution can overflow when stored back
    # into narrower output elements, even with zero recurrence residual.
    narrow = sizeof(eltype(out)) < sizeof(eltype(w.x))
    overflow = false
    @inbounds for i in _solve_rows(g, a.nrow)
        value = convert(eltype(out), w.x[i])
        out[start+i] = value
        narrow && (overflow |= !isfinite(_max_component(value)))
    end
    if narrow && !iszero(_solve_reduce(g, typeof(err)(overflow), max))
        measured = oftype(measured, Inf)
    end
    if g.lane == 1
        R = eltype(d.absolute_residual)
        valid = isfinite(norm_b) && isfinite(measured) && isfinite(tol)
        abs_err = valid ? R(measured) : R(Inf)
        rel_err = !valid ? R(Inf) : iszero(norm_b) ?
            (iszero(abs_err) ? zero(R) : R(Inf)) : abs_err/R(norm_b)
        good = valid && abs_err <= tol && reason != _NONFINITE
        status = !valid ? _NONFINITE : good ? _SOLVED : reason == _SOLVED ? _MISMATCH : reason
        @inbounds begin
            d.iterations[batch] = k
            d.absolute_residual[batch] = abs_err
            d.relative_residual[batch] = rel_err
            d.tolerance[batch] = tol
            d.converged[batch] = good
            d.reasons[batch] = status
        end
    end
    return nothing
end

@kernel function _prepared_solve!(out, rhs, x0, a, source, m, work, d, opts, backend,
    width::Val{W}) where {W}
    batch = @index(Group, Linear)
    lane = @index(Local, Linear)
    scratch = @localmem eltype(d.absolute_residual) (W,)
    group = _solve_group(width, backend, scratch, lane)
    _solve_column!(group, batch, out, rhs, x0, a, source, m, work, d, opts)
end
