# A Vec3SoA is an AbstractVector on the host. Generic mapreduce would scalar
# index each of its components, which is unsupported for device arrays.
_reduction_input(x) = x
_reduction_input(x::Vec3SoA) = launch!(_pack_points!, similar(x), x; tape=nothing)

"""Sum an array of scalars or packed vectors, returning a host value."""
function array_sum(x::AbstractArray)
    _check_device(x)
    return mapreduce(identity, +, _reduction_input(x); init=zero(eltype(x)))
end

"""Sum pairwise scalar products over arrays of matching shape, returning a host scalar."""
function array_inner(x::AbstractArray{E}, y::AbstractArray{E}) where {E}
    axes(x) == axes(y) || throw(DimensionMismatch("inner product shapes differ"))
    _check_backend(get_backend(x), x, y)
    lhs = _reduction_input(x)
    rhs = x === y ? lhs : _reduction_input(y)
    return mapreduce(dot, +, lhs, rhs; init=dot(zero(E), zero(E)))
end

"""Four reusable vectors for a matrix-free preconditioned CG solve."""
struct CGWorkspace{V<:AbstractVector}
    r::V
    z::V
    p::V
    ap::V
end
CGWorkspace(x::AbstractVector) = CGWorkspace(ntuple(_ -> similar(x), 4)...)
_buffers(w::CGWorkspace) = (w.r, w.z, w.p, w.ap)

"""Iterative solver status, including the unpreconditioned residual norm."""
struct KrylovResult{T}
    iterations::Int
    residual_norm::T
    converged::Bool
    reason::Symbol
end
"""Alias for the Krylov solver status returned by cg!."""
const CGResult = KrylovResult

struct _Jacobi{V}
    inverse::V
end
_buffers(m::_Jacobi) = (m.inverse,)
function (m::_Jacobi)(out, x)
    out .= _block_mul.(m.inverse, x)
    return out
end

"""Build an inverse block-diagonal preconditioner for a square BSR matrix."""
function jacobi_preconditioner(a::_BlockRows{B}) where {B}
    rows, cols = _block_shape(B)
    a.nrow == a.ncol && rows == cols ||
        throw(DimensionMismatch("Jacobi requires a square matrix with square blocks"))
    inverse = inv.(bsr_get_diag(a))
    all(_finite_block, inverse) || throw(ArgumentError("diagonal blocks must be finite and invertible"))
    return _Jacobi(inverse)
end
_finite_block(v::Real) = isfinite(v)
_finite_block(v::StaticArrays.StaticMatrix) = all(isfinite, v)

# Operators may be matrices with mul! methods or matrix-free in-place callables.
_apply!(out, a, x) = a(out, x)
_apply!(out, a::Union{AbstractMatrix,_BlockRows,LinearOperator}, x) = LinearAlgebra.mul!(out, a, x)
_apply!(out, ::Nothing, x) = copyto!(out, x)

function _residual!(r, a, x, b)
    _apply!(r, a, x)
    r .= b .- r
    return sqrt(array_inner(r, r))
end

function _check_solve(x, a, b, m, work)
    _current_tape() === nothing || throw(ArgumentError("iterative solvers cannot be recorded on a tape"))
    n = length(b)
    temps = _buffers(work)
    _check_lengths(n, x, b)
    backend = get_backend(x)
    _check_backend(backend, x, a, b, m)
    _check_writable(x)
    _check_noalias(x, b, a, m)
    for (i, v) in pairs(temps)
        _check_lengths(n, v)
        eltype(v) == eltype(x) || throw(ArgumentError("workspace precision differs from x"))
        _check_backend(backend, v)
        _check_writable(v)
        _check_noalias(v, a, x, b, m)
        for j in 1:(i-1)
            _check_noalias(v, temps[j])
        end
    end
    for op in (a, m)
        # A callable may write its own scratch on every application. The
        # original load and the other operator must survive these writes.
        for v in _solve_private(op)
            _check_noalias(v, b)
            a === m || _check_noalias(v, op === a ? m : a)
        end
        if op isa Union{AbstractMatrix,_BlockRows,LinearOperator}
            size(op) == (n, n) || throw(DimensionMismatch("operator must be $n × $n"))
        elseif op isa _Jacobi
            _check_lengths(n, op.inverse)
        end
    end
end

function _solver_setup(x, a, b, m, workspace, tol, atol, maxiter, r)
    _check_solve(x, a, b, m, workspace)
    T = _scalar_type(eltype(x))
    rel, abs_tol = T(tol), T(atol)
    isfinite(rel) && isfinite(abs_tol) && min(rel, abs_tol) >= 0 ||
        throw(ArgumentError("tolerances must be finite and nonnegative"))
    maxiter >= 0 || throw(ArgumentError("maxiter must be nonnegative"))
    bnorm = sqrt(array_inner(b, b))
    if iszero(bnorm) && all(iszero, b)
        fill!(x, zero(eltype(x)))
        return zero(T), zero(T), KrylovResult(0, zero(T), true, :converged)
    end
    threshold = max(abs_tol, rel*bnorm)
    residual = _residual!(r, a, x, b)
    if !(isfinite(residual) && isfinite(bnorm))
        status = KrylovResult(0, residual, false, :nonfinite)
    elseif iszero(bnorm) || (iszero(residual) && !all(iszero, r))
        status = KrylovResult(0, residual, false, :underflow)
    elseif residual <= threshold
        status = KrylovResult(0, residual, true, :converged)
    elseif iszero(maxiter)
        status = KrylovResult(0, residual, false, :iteration_limit)
    else
        status = nothing
    end
    return residual, threshold, status
end

function _restart_interval(restart)
    restart === nothing && return 0
    !(restart isa Bool) && 0 < restart <= typemax(Int) ||
        throw(ArgumentError("restart interval must be a positive integer"))
    return Int(restart)
end

"""
    cg!(x, A, b; M=nothing, tol=sqrt(eps(T)), atol=0, restart=nothing,
        maxiter=length(b), workspace=CGWorkspace(x))

Solve a symmetric positive definite system from the initial guess in `x`.
Both A and the optional *inverse* preconditioner M may be matrices or
callables writing `op!(out, input)`. They must use the current stream.
Returns a `CGResult`. Stopping requires a recomputed residual norm at most
`max(atol, tol*norm(b))`. A positive `restart` interval periodically recomputes
the residual and resets the search direction. Scalar reductions synchronize GPU execution.
"""
function cg!(x::AbstractVector{E}, a, b::AbstractVector{E};
    M=nothing, tol::Real=sqrt(eps(_scalar_type(E))), atol::Real=0,
    maxiter::Integer=length(b), restart::Union{Nothing,Integer}=nothing,
    workspace::CGWorkspace=CGWorkspace(x)) where {E}
    T = _scalar_type(E)
    interval = _restart_interval(restart)
    r, z, p, ap = _buffers(workspace)
    residual, threshold, status = _solver_setup(x, a, b, M, workspace, tol, atol, maxiter, r)
    status === nothing || return status

    reset = true
    previous = zero(T)
    for k in 1:Int(maxiter)
        _apply!(z, M, r)
        rho = array_inner(r, z)
        isfinite(rho) || return CGResult(k-1, residual, false, :nonfinite)
        rho > 0 || return CGResult(k-1, residual, false, :invalid_preconditioner)
        if reset
            copyto!(p, z)
            reset = false
        else
            beta = rho / previous
            p .= z .+ beta .* p
        end
        previous = rho
        _apply!(ap, a, p)
        curvature = array_inner(p, ap)
        isfinite(curvature) || return CGResult(k-1, residual, false, :nonfinite)
        curvature > 0 || return CGResult(k-1, residual, false, :nonpositive_curvature)
        alpha = rho / curvature
        x .+= alpha .* p
        r .-= alpha .* ap
        residual = sqrt(array_inner(r, r))
        if residual <= threshold || k == maxiter || (interval > 0 && k % interval == 0)
            # Repeated subtraction may drift below the true residual. Verify
            # before reporting convergence and restart if the check fails.
            residual, status = _verify_residual!(r, a, x, b, k, threshold, maxiter)
            status === nothing || return status
            reset = true
        end
        isfinite(residual) || return CGResult(k, residual, false, :nonfinite)
    end
    return CGResult(Int(maxiter), residual, false, :iteration_limit)
end

function _check_reduction(out, x)
    Base.require_one_based_indexing(out, x)
    ndims(out) <= ndims(x) && all(d -> size(out, d) in (1, size(x, d)), 1:ndims(x)) ||
        throw(DimensionMismatch("each output dimension must be one or match the input"))
    _check_writable(out)
    _check_noalias(out, x)
end

"""
    array_sum!(out, x; sync=false, tape=...)

Sum over dimensions that are singleton or absent in out. A one-element
vector receives the full sum. A recorded sum uses an explicit broadcast
adjoint and needs no saved array values.
"""
function array_sum!(out::AbstractArray{E}, x::AbstractArray{E}; sync::Bool=false, stream=nothing,
    tape::Union{Nothing,Tape}=_current_tape()) where {E}
    backend = get_backend(out)
    _with_stream(backend, stream) do
        _check_reduction(out, x)
        _check_backend(backend, out, x)
        if tape !== nothing
            _is_active(E) || throw(ArgumentError("recorded sums require differentiable elements"))
            _validate_tape_args(tape, (out, x))
        end
        target = out isa Vec3SoA ? similar(out) : out
        sum!(target, _reduction_input(x))
        target === out || launch!(_pack_points!, out, target; tape=nothing)
        sync && synchronize(backend)
    end
    tape === nothing || _commit!(tape, _RecordedSum(out, x), (out, x))
    return out
end

struct _RecordedInner{D,L,R,X,Y} <: _TapeEntry
    dest::D
    lhs::L
    rhs::R
    x::X
    y::Y
end
_saved_bytes(e::_RecordedInner) = sizeof(e.x) + (e.x === e.y ? 0 : sizeof(e.y))

"""
    array_inner!(out, x, y; sync=false, tape=...)

Sum pairwise scalar products over dimensions that are singleton or absent
in out. A one-element output computes the full inner product on the device.
Using x as both operands computes the sum of squared norms.
"""
function array_inner!(out::AbstractArray{T}, x::AbstractArray{E}, y::AbstractArray{E};
    sync=false, stream=nothing, tape::Union{Nothing,Tape}=_current_tape()) where {T,E}
    axes(x) == axes(y) || throw(DimensionMismatch("inner product shapes differ"))
    typeof(dot(zero(E), zero(E))) == T || throw(ArgumentError("inner product precision mismatch"))
    backend = get_backend(out)
    _with_stream(backend, stream) do
        _check_reduction(out, x)
        _check_noalias(out, y)
        _check_backend(backend, out, x, y)
        args = x === y ? (out, x) : (out, x, y)
        if tape !== nothing
            _is_active(T) ||
                throw(ArgumentError("recorded inner products require differentiable elements"))
            _validate_tape_args(tape, args)
        end
        lhs = _reduction_input(x)
        rhs = x === y ? lhs : _reduction_input(y)
        sum!(out, dot.(lhs, rhs))
        if tape !== nothing
            # A freshly packed SoA already provides a private snapshot.
            a = x === lhs ? copy(x) : lhs
            b = x === y ? a : y === rhs ? copy(y) : rhs
            _commit!(tape, _RecordedInner(out, x, y, a, b), args)
        end
        sync && synchronize(backend)
    end
    return out
end

@kernel function _add_vector_adjoint!(dx, dy, factor)
    i = @index(Global, Linear)
    @inbounds begin
        # A structure of arrays is one-dimensional. If the destination
        # has more dimensions, the seed broadcasts over the trailing ones.
        seed = dy[mod1(i, length(dy))]
        dx[i] += factor === nothing ? seed : seed * factor[i]
    end
end

function _add_reduction_adjoint!(dx, dy, factor=nothing)
    if dx isa Vec3SoA || dy isa Vec3SoA || factor isa Vec3SoA
        launch!(_add_vector_adjoint!, dx, dy, factor; tape=nothing)
    elseif factor === nothing
        dx .+= dy
    else
        dx .+= dy .* factor
    end
    return nothing
end

function _reverse_launch!(entry::_RecordedInner, adjoints)
    dy = adjoints[entry.dest]
    _add_reduction_adjoint!(adjoints[entry.lhs], dy, entry.y)
    _add_reduction_adjoint!(adjoints[entry.rhs], dy, entry.x)
    _clear_derivative!(dy)
    return nothing
end

function _forward_launch!(entry::_RecordedInner, tangents)
    dx = _reduction_input(tangents[entry.lhs])
    dy = entry.rhs === entry.lhs ? dx : _reduction_input(tangents[entry.rhs])
    terms = dot.(dx, entry.y) .+ dot.(entry.x, dy)
    sum!(tangents[entry.dest], terms)
    return nothing
end
