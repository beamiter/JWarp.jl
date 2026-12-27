"""Reusable storage for preconditioned conjugate residual iteration."""
struct CRWorkspace{V<:AbstractVector}
    r::V
    z::V
    p::V
    az::V
    ap::V
    map::V
end
CRWorkspace(x::AbstractVector) = CRWorkspace(ntuple(_ -> similar(x), 6)...)
_buffers(w::CRWorkspace) = (w.r, w.z, w.p, w.az, w.ap, w.map)

"""Reusable storage for right-preconditioned BiCGSTAB."""
struct BiCGStabWorkspace{V<:AbstractVector}
    r::V
    shadow::V
    p::V
    v::V
    phat::V
    s::V
    shat::V
    t::V
end
BiCGStabWorkspace(x::AbstractVector) = BiCGStabWorkspace(ntuple(_ -> similar(x), 8)...)
_buffers(w::BiCGStabWorkspace) = (w.r, w.shadow, w.p, w.v, w.phat, w.s, w.shat, w.t)

"""Restarted GMRES basis on the vector backend and small projected factors on the host."""
struct GMRESWorkspace{V<:AbstractVector,T}
    vectors::Vector{V}
    h::Matrix{T}
    c::Vector{T}
    s::Vector{T}
    rhs::Vector{T}
end

function GMRESWorkspace(x::AbstractVector; restart::Integer=min(31, max(1, length(x))))
    0 < restart <= max(1, length(x)) || throw(ArgumentError("restart must fit the vector length"))
    k, T = Int(restart), _scalar_type(eltype(x))
    return GMRESWorkspace(
        [similar(x) for _ in 1:(k+3)],
        zeros(T, k+1, k),
        zeros(T, k),
        zeros(T, k),
        zeros(T, k+1),
    )
end
_buffers(w::GMRESWorkspace) = w.vectors

@inline _failed(k, residual, reason=:breakdown) = KrylovResult(k, residual, false, reason)

function _verify_residual!(r, a, x, b, k, threshold, limit)
    residual = _residual!(r, a, x, b)
    if !isfinite(residual)
        return residual, _failed(k, residual, :nonfinite)
    elseif iszero(residual) && !all(iszero, r)
        return residual, _failed(k, residual, :underflow)
    elseif residual <= threshold
        return residual, KrylovResult(k, residual, true, :converged)
    elseif k >= limit
        return residual, _failed(k, residual, :iteration_limit)
    end
    return residual, nothing
end

"""
    cr!(x, A, b; M=nothing, tol, atol=0, maxiter=length(b), restart=nothing, workspace=CRWorkspace(x))

Conjugate residual iteration for a symmetric system. M applies an optional
symmetric positive definite inverse preconditioner. Indefinite problems can
break down. A positive `restart` interval periodically recomputes the true
residual and resets both search directions. Inspect the returned KrylovResult.
"""
function cr!(x::AbstractVector{E}, a, b::AbstractVector{E};
    M=nothing, tol::Real=sqrt(eps(_scalar_type(E))), atol::Real=0,
    maxiter::Integer=length(b), restart::Union{Nothing,Integer}=nothing,
    workspace::CRWorkspace=CRWorkspace(x)) where {E}
    interval = _restart_interval(restart)
    r, z, p, az, ap, map = _buffers(workspace)
    residual, threshold, status = _solver_setup(x, a, b, M, workspace, tol, atol, maxiter, r)
    status === nothing || return status
    reset, previous = true, zero(residual)
    for k in 1:Int(maxiter)
        _apply!(z, M, r)
        _apply!(az, a, z)
        rho = array_inner(z, az)
        isfinite(rho) || return _failed(k-1, residual, :nonfinite)
        iszero(rho) && return _failed(k-1, residual)
        if reset
            copyto!(p, z)
            copyto!(ap, az)
            reset = false
        else
            beta = rho/previous
            p .= z .+ beta .* p
            ap .= az .+ beta .* ap
        end
        previous = rho
        _apply!(map, M, ap)
        denom = array_inner(ap, map)
        isfinite(denom) || return _failed(k-1, residual, :nonfinite)
        denom > 0 || return _failed(k-1, residual, :invalid_preconditioner)
        alpha = rho/denom
        x .+= alpha .* p
        r .-= alpha .* ap
        residual = sqrt(array_inner(r, r))
        if residual <= threshold || !isfinite(residual) || k == maxiter ||
           (interval > 0 && k % interval == 0)
            residual, status = _verify_residual!(r, a, x, b, k, threshold, maxiter)
            status === nothing || return status
            reset = true
        end
    end
    return _failed(Int(maxiter), residual, :iteration_limit)
end

"""
    bicgstab!(x, A, b; M=nothing, tol, atol=0, maxiter=length(b), workspace=...)

Stabilized bi-conjugate gradient for nonsymmetric systems. M is a fixed
right inverse preconditioner. A and M may be matrices or in-place functions.
"""
function bicgstab!(x::AbstractVector{E}, a, b::AbstractVector{E};
    M=nothing, tol::Real=sqrt(eps(_scalar_type(E))), atol::Real=0,
    maxiter::Integer=length(b), workspace::BiCGStabWorkspace=BiCGStabWorkspace(x)) where {E}
    r, shadow, p, v, phat, s, shat, t = _buffers(workspace)
    residual, threshold, status = _solver_setup(x, a, b, M, workspace, tol, atol, maxiter, r)
    status === nothing || return status
    restart = true
    previous = alpha = omega = one(residual)
    for k in 1:Int(maxiter)
        restart && copyto!(shadow, r)
        rho = array_inner(shadow, r)
        isfinite(rho) || return _failed(k-1, residual, :nonfinite)
        iszero(rho) && return _failed(k-1, residual)
        if restart
            copyto!(p, r)
            restart = false
        else
            beta = (rho/previous)*(alpha/omega)
            p .= r .+ beta .* (p .- omega .* v)
        end
        previous = rho
        _apply!(phat, M, p)
        _apply!(v, a, phat)
        denom = array_inner(shadow, v)
        isfinite(denom) || return _failed(k-1, residual, :nonfinite)
        iszero(denom) && return _failed(k-1, residual)
        alpha = rho/denom
        s .= r .- alpha .* v
        snorm = sqrt(array_inner(s, s))
        isfinite(snorm) || return _failed(k-1, residual, :nonfinite)
        if snorm <= threshold
            x .+= alpha .* phat
            residual, status = _verify_residual!(r, a, x, b, k, threshold, maxiter)
            status === nothing || return status
            restart = true
            continue
        end
        _apply!(shat, M, s)
        _apply!(t, a, shat)
        tt = array_inner(t, t)
        iszero(tt) && return _failed(k-1, residual)
        omega = array_inner(t, s)/tt
        isfinite(tt) && isfinite(omega) || return _failed(k-1, residual, :nonfinite)
        iszero(omega) && return _failed(k-1, residual)
        x .+= alpha .* phat .+ omega .* shat
        r .= s .- omega .* t
        residual = sqrt(array_inner(r, r))
        if residual <= threshold || !isfinite(residual) || k == maxiter
            residual, status = _verify_residual!(r, a, x, b, k, threshold, maxiter)
            status === nothing || return status
            restart = true
        end
    end
    return _failed(Int(maxiter), residual, :iteration_limit)
end

# Modified Gram-Schmidt. A second pass when the vector shrinks noticeably
# limits loss of orthogonality on nearly dependent Krylov vectors.
function _arnoldi!(w, h, basis, j)
    initial = sqrt(array_inner(w, w))
    magnitude = initial
    for pass in 1:2
        for i in 1:j
            correction = array_inner(basis[i], w)
            h[i, j] += correction
            w .-= correction .* basis[i]
        end
        magnitude = sqrt(array_inner(w, w))
        magnitude > initial*0.7 && break
    end
    h[j+1, j] = magnitude
    dependent = magnitude <= eps(typeof(initial))*initial
    dependent || (w ./= magnitude)
    return dependent
end

function _update_qr!(work, j)
    h, c, s, g = work.h, work.c, work.s, work.rhs
    for i in 1:(j-1)
        a, b = h[i, j], h[i+1, j]
        h[i, j] = c[i]*a + s[i]*b
        h[i+1, j] = -s[i]*a + c[i]*b
    end
    c[j], s[j] = _givens(h[j, j], h[j+1, j])
    h[j, j] = c[j]*h[j, j]+s[j]*h[j+1, j]
    h[j+1, j] = 0
    g[j+1] = -s[j]*g[j]
    g[j] *= c[j]
end

function _gmres_update!(x, M, work, n)
    h, g, basis = work.h, work.rhs, work.vectors
    delta, tmp = basis[end-1], basis[end]
    fill!(delta, zero(eltype(x)))
    for i in n:-1:1
        v = g[i]
        for j in (i+1):n
            v -= h[i, j]*g[j]
        end
        g[i] = v/h[i, i]
        delta .+= g[i] .* basis[i]
    end
    # Fixed linear M lets us precondition once after combining the basis.
    _apply!(tmp, M, delta)
    x .+= tmp
end

"""
    gmres!(x, A, b; M=nothing, tol, atol=0, maxiter=length(b), restart, workspace=...)

Restarted GMRES with a fixed linear right inverse preconditioner. The basis
stays on the backend, while the small Hessenberg system is updated on the
host. With no workspace, restart defaults to min(31,length(b)) for nonempty
systems. A supplied workspace determines the default restart size.
"""
function gmres!(x::AbstractVector{E}, a, b::AbstractVector{E};
    M=nothing, tol::Real=sqrt(eps(_scalar_type(E))), atol::Real=0,
    maxiter::Integer=length(b), workspace::Union{Nothing,GMRESWorkspace}=nothing,
    restart::Integer=workspace === nothing ? min(31, max(1, length(b))) : length(workspace.c)) where {E}
    work = workspace === nothing ? GMRESWorkspace(x; restart) : workspace
    0 < restart <= length(work.c) || throw(ArgumentError("restart exceeds workspace capacity"))
    basis = work.vectors
    r, z = basis[end-1], basis[end]
    residual, threshold, status = _solver_setup(x, a, b, M, work, tol, atol, maxiter, r)
    status === nothing || return status
    k = 0
    while k < maxiter
        fill!(work.h, 0)
        fill!(work.rhs, 0)
        work.rhs[1] = residual
        basis[1] .= r ./ residual
        block = min(Int(restart), Int(maxiter)-k)
        for j in 1:block
            _apply!(z, M, basis[j])
            _apply!(basis[j+1], a, z)
            dependent = _arnoldi!(basis[j+1], work.h, basis, j)
            _update_qr!(work, j)
            isfinite(work.h[j, j]) || return _failed(k, residual, :nonfinite)
            iszero(work.h[j, j]) && return _failed(k, residual)
            k += 1
            if abs(work.rhs[j+1]) <= threshold || j == block || dependent
                _gmres_update!(x, M, work, j)
                residual, status = _verify_residual!(r, a, x, b, k, threshold, maxiter)
                status === nothing || return status
                dependent && return _failed(k, residual)
                break
            end
        end
    end
    return _failed(k, residual, :iteration_limit)
end
