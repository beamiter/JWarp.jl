# A prepared solve uses one independent workgroup per right-hand side.
# No scalar reduction or Arnoldi coefficient passes through the host.
Adapt.@adapt_structure _Jacobi

"""
    KrylovSolve(A; nrhs=1, method=:cg, M=nothing, tol=nothing, atol=0,
                maxiter=1000, restart=nothing, working_dtype=nothing, residual=:recurrence)

Prepare repeated solves with a nonempty square BSR or dense matrix, a diagonal
vector or a [`LinearOperator`](@ref). Blocks must be square. Custom row
functions run in the coefficient precision.
Use [`solve!`](@ref) to supply new right-hand sides. Values may change in place.
Keep storage sizes and the preconditioner fixed. A [`BSRBuffer`](@ref)
can be reassembled between solves with a different active sparsity pattern.

Methods are `:cg` for positive definite systems, `:cr` for symmetric systems
and `:bicgstab` or restarted `:gmres` for general systems. M is an inverse
preconditioner, either an explicit matrix, a diagonal vector, a `LinearOperator`,
`jacobi_preconditioner(A)` or [`FSAI`](@ref).
It must match the working precision, which defaults to the matrix precision.
Use `residual=:fresh` to measure the final residual in the original precision.

The arrays `iterations`, `absolute_residual`, `relative_residual`, `tolerance` and
`converged` hold the latest per-column diagnostics on the matrix backend.
[`krylov_results`](@ref) copies the results to the host. One solve uses the full
workspace. Order calls on the same plan, including graph replays.
"""
struct KrylovSolve{A,B,M,W,O,I,V,C,F,S}
    source::A
    working_matrix::B
    preconditioner::M
    nrhs::Int
    capacity::Int
    inverse_capacity::Int
    workspace::W
    options::O
    iterations::I
    absolute_residual::V
    relative_residual::V
    tolerance::V
    converged::C
    reasons::F
    stats::S
    residual_maxima::V
end

get_backend(s::KrylovSolve) = get_backend(s.source)
_solve_value(::Val{V}) where {V} = V
function Base.show(io::IO, s::KrylovSolve)
    print(io, "KrylovSolve(", _solve_value(s.options.method), ", ", s.source.nrow,
        " block rows, ", s.nrhs, " right-hand sides, ", eltype(s.working_matrix), ")")
end

function _solver_workspace(method, prototype, E, T, n, nrhs, restart)
    vecs() = similar(prototype, E, n, nrhs)
    common = (; x=vecs(), b=vecs(), r=vecs())
    extra = if method == :cg
        (; z=vecs(), p=vecs(), ap=vecs())
    elseif method == :cr
        (; z=vecs(), p=vecs(), ap=vecs(), az=vecs(), map=vecs())
    elseif method == :bicgstab
        (; shadow=vecs(), p=vecs(), v=vecs(), phat=vecs(), s=vecs(), shat=vecs(), t=vecs())
    else
        k = restart
        (; z=vecs(), basis=similar(prototype, E, n, k+1, nrhs),
            h=similar(prototype, T, k+1, k, nrhs), c=similar(prototype, T, k, nrhs),
            s=similar(prototype, T, k, nrhs), g=similar(prototype, T, k+1, nrhs))
    end
    return merge(common, extra)
end

_solve_private(m) = ()
function _prepare_inverse(m, n, nrhs, E)
    m === nothing && return
    if m isa _Jacobi
        _check_lengths(n, m.inverse)
        B = eltype(m.inverse)
    elseif m isa Union{_BlockRows,LinearOperator}
        size(m) == (n, n) || throw(DimensionMismatch("preconditioner size must match A"))
        B = eltype(m)
    else
        throw(ArgumentError("expected a matrix, diagonal, linear operator, Jacobi or FSAI preconditioner"))
    end
    _mv_types(B) == (E, E) || throw(ArgumentError("preconditioner must match working block type"))
    return m
end

KrylovSolve(a::AbstractVecOrMat; kwargs...) = KrylovSolve(LinearOperator(a); kwargs...)
KrylovSolve(a::Union{_BlockRows,LinearOperator}; kwargs...) = _prepare_solve(a, false; kwargs...)

# The implicit solver needs the same device workspace but the stopping
# policy of cg!, including exact tolerances and a zero iteration budget.
function _prepare_solve(a, implicit::Bool; nrhs::Integer=1, method::Symbol=:cg, M=nothing,
    tol::Union{Nothing,Real}=nothing, atol::Real=0, maxiter::Integer=1000,
    restart::Union{Nothing,Integer}=nothing, working_dtype=nothing,
    residual::Symbol=:recurrence)
    B = eltype(a)
    n = a.nrow
    _check_block_type(B)
    rows, cols = _block_shape(B)
    0 < n == a.ncol && rows == cols ||
        throw(DimensionMismatch("A must be nonempty and square with square blocks"))
    _check_backend(get_backend(a), a, M)
    method in (:cg, :cr, :bicgstab, :gmres) ||
        throw(ArgumentError("expected :cg, :cr, :bicgstab or :gmres"))
    residual in (:recurrence, :fresh) || throw(ArgumentError("unknown residual policy"))
    !(maxiter isa Bool) && (implicit ? 0 : 1) <= maxiter <= typemax(Int32) ||
        throw(ArgumentError("invalid iteration limit"))
    !(nrhs isa Bool) && 0 < nrhs <= typemax(Int32) ||
        throw(ArgumentError("expected a positive Int32 batch size"))
    if restart !== nothing
        method == :gmres || throw(ArgumentError("restart applies only to GMRES"))
        !(restart isa Bool) && restart > 0 || throw(ArgumentError("restart must be positive"))
    end
    k = Int(min(something(restart, 64), maxiter, n*rows))
    T = something(working_dtype, _scalar_type(B))
    T in (Float32, Float64) || throw(ArgumentError("working_dtype must be Float32 or Float64"))
    (tol === nothing || tol >= 0) && atol >= 0 ||
        throw(ArgumentError("tolerances must be nonnegative"))
    rel = T(something(tol, T === Float32 ? 1e-6 : 1e-12))
    abs_tol = T(atol)
    isfinite(rel) && isfinite(abs_tol) && (implicit || max(rel, abs_tol) > 0) ||
        throw(ArgumentError("tolerances must be finite, nonnegative and not both zero"))
    implicit || (abs_tol = max(abs_tol, T === Float32 ? 1.0f-18 : 1e-36))
    E = _block_vector_type(T, Val(rows))
    inverse = _prepare_inverse(M isa AbstractVecOrMat ? LinearOperator(M) : M, n, Int(nrhs), E)
    matrix = if T == _scalar_type(B)
        a
    else
        block = B <: Real ? T : StaticArrays.SMatrix{rows,cols,T,rows*cols}
        _with_values(a, similar(a.values, block))
    end
    nr = Int(nrhs)
    work = _solver_workspace(method, a.values, E, T, n, nr, k)
    if residual == :fresh
        work = merge(work, (; fresh=similar(a.values, first(_mv_types(B)), n, nr)))
    end
    options = (; method=Val(method), width=Val(_solve_width(get_backend(a), n)),
        tol=rel, atol=abs_tol, maxiter=Int(maxiter),
        restart=k, fresh=Val(residual == :fresh), verify=implicit)
    R = promote_type(_scalar_type(B), T)
    inverse_capacity = inverse isa _BlockRows ? bsr_capacity(inverse) : 0
    return _solve_plan(a, matrix, inverse, nr, length(a.values), inverse_capacity, work, options, R)
end

function _solve_plan(a, matrix, inverse, nr, capacity, inverse_capacity, work, options, R)
    make(S, count=nr) = fill!(similar(a.values, S, count), zero(S))
    return KrylovSolve(a, matrix, inverse, nr, capacity, inverse_capacity, work, options, make(Int32),
        make(R), make(R), make(R), make(Bool), make(UInt8), make(Int64, 4), make(R, 2))
end

"""
    with_nrhs(solver::KrylovSolve, nrhs)

Prepare a plan for `1 <= nrhs <= solver.nrhs` using the existing Krylov
workspace, coefficients and preconditioner. The new plan owns its diagnostics
and statistics. Use it for a short last batch or a single vector. Create
the plan before graph capture. Order solves on plans sharing a workspace,
including across streams and graph replays.
"""
function with_nrhs(s::KrylovSolve, nrhs::Integer)
    !(nrhs isa Bool) && 1 <= nrhs <= s.nrhs ||
        throw(ArgumentError("nrhs must be positive and no greater than the prepared batch size"))
    _check_backend(get_backend(s), s.source, s.preconditioner)
    return _solve_plan(s.source, s.working_matrix, s.preconditioner, Int(nrhs),
        s.capacity, s.inverse_capacity, s.workspace, s.options, eltype(s.absolute_residual))
end

function _solve_diagnostics(s)
    return (; s.iterations, s.absolute_residual, s.relative_residual, s.tolerance,
        s.converged, s.reasons)
end

"""Read the latest per-column `KrylovResult`s on the host. This synchronizes device reads."""
function krylov_results(s::KrylovSolve)
    it, err, ok, reason = map(Array, (s.iterations, s.absolute_residual, s.converged, s.reasons))
    return [KrylovResult(Int(it[j]), err[j], ok[j], _SOLVE_REASONS[Int(reason[j])+1])
        for j in eachindex(it)]
end

"""
    reset_stats!(solver; sync=false, stream=nothing)

Clear cumulative `stats` (sum of iterations, maximum iterations, failures,
systems attempted) and `residual_maxima` (absolute, relative). Keep the
latest per-column diagnostics.
"""
function reset_stats!(s::KrylovSolve; sync=false, stream=nothing)
    backend = get_backend(s)
    _check_backend(backend, s.stats, s.residual_maxima)
    return _with_stream(backend, stream) do
        fill!(s.stats, 0)
        fill!(s.residual_maxima, 0)
        sync && synchronize(backend)
        return s
    end
end

@kernel function _update_solve_stats!(stats, maxima, d)
    @inbounds begin
        total, max_iters, failed = stats[1], stats[2], stats[3]
        abs_max, rel_max = maxima[1], maxima[2]
        for j in eachindex(d.iterations)
            total += d.iterations[j]
            max_iters = max(max_iters, d.iterations[j])
            failed += !d.converged[j]
            abs_max = max(abs_max, d.absolute_residual[j])
            rel_max = max(rel_max, d.relative_residual[j])
        end
        stats[1], stats[2], stats[3] = total, max_iters, failed
        stats[4] += length(d.iterations)
        maxima[1], maxima[2] = abs_max, rel_max
    end
end

@inline _check_solve_storage(::Tuple{}, io) = nothing
@inline function _check_solve_storage(storage::Tuple, io)
    _check_spans(_alias_spans(first(storage)), io)
    return _check_solve_storage(Base.tail(storage), io)
end

function _check_solve_shape(a::_BlockRows, capacity)
    length(a.offsets) == a.nrow+1 && length(a.columns) == length(a.values) == capacity ||
        throw(ArgumentError("matrix storage changed after preparation"))
end
_check_solve_shape(a::LinearOperator, capacity) = _check_operator_shape(a)

function _check_prepared_solve(s, out, rhs, x0)
    _current_tape() === nothing || throw(ArgumentError("use solve_spd! for differentiable solves"))
    a, m = s.source, s.preconditioner
    _check_solve_shape(a, s.capacity)
    if m isa Union{_BlockRows,LinearOperator}
        _check_solve_shape(m, s.inverse_capacity)
    elseif m isa _Jacobi
        _check_lengths(a.nrow, m.inverse)
    end
    _check_backend(get_backend(s), a, m, out, rhs, x0)
    _check_writable(out)
    E = first(_mv_types(eltype(a)))
    for v in (out, rhs, x0)
        v === nothing && continue
        Base.require_one_based_indexing(v)
        eltype(v) == E || throw(ArgumentError("solution and right-hand side must match A"))
        size(v, 1) == a.nrow && size(v, 2) == s.nrhs && ndims(v) == ndims(out) ||
            throw(DimensionMismatch("expected one column per right-hand side"))
        v === out || _check_noalias(out, v)
    end
    _check_noalias(out, a, m)
    io = (_alias_spans(out)..., _alias_spans(rhs)..., _alias_spans(x0)...)
    _check_solve_storage(values(s.workspace), io)
    _check_solve_storage(values(_solve_diagnostics(s)), io)
    _check_solve_storage((s.stats, s.residual_maxima), io)
    _check_solve_storage(_solve_private(m), io)
    if s.working_matrix !== a
        _check_noalias(s.working_matrix.values, out, rhs, x0)
    end
end

"""
    solve!(out, solver::KrylovSolve, rhs; x0=nothing, stream=nothing, sync=false)

Solve one system per column, sharing the matrix prepared by `solver`.
For one right-hand side vectors are also accepted. Use `x0=out` to warm
start or omit `x0` to start at zero. Exact in-place operation is supported.
Returns `out` even if some columns fail. Check `solver.converged` or use
[`krylov_results`](@ref) for details. No tape rule is provided.
"""
function solve!(out::AbstractVecOrMat, s::KrylovSolve, rhs::AbstractVecOrMat;
    x0::Union{Nothing,AbstractVecOrMat}=nothing, stream=nothing, sync=false)
    backend = get_backend(s)
    return _with_stream(backend, stream) do
        _check_prepared_solve(s, out, rhs, x0)
        a = s.working_matrix
        a === s.source || (a.values .= s.source.values)
        width = _solve_value(s.options.width)
        d = _solve_diagnostics(s)
        launch!(_prepared_solve!, out, rhs, x0, a, s.source, s.preconditioner,
            s.workspace, d, s.options, backend, s.options.width;
            ndrange=width*s.nrhs, workgroupsize=width, tape=nothing)
        launch!(_update_solve_stats!, s.stats, s.residual_maxima, d;
            ndrange=1, workgroupsize=1, sync, tape=nothing)
        return out
    end
end

LinearAlgebra.ldiv!(out::AbstractVecOrMat, s::KrylovSolve, rhs::AbstractVecOrMat) =
    solve!(out, s, rhs)
