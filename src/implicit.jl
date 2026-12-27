struct _RecordedSolve{X,A,B,S,M,O} <: _TapeEntry
    dest::X
    values::A
    rhs::B
    solution::S
    matrix::M
    options::O
end
_saved_bytes(e::_RecordedSolve) = sizeof(e.solution) + sum(sizeof, _buffers(e.matrix))

function _converged_solve(a, b, options)
    # The derivative is defined by the converged linear equation. Do not
    # append internal Krylov iterations to an enclosing recording.
    return task_local_storage(_TAPE_KEY, nothing) do
        rhs = _reduction_input(b)
        x = _zero_buffer(rhs)
        m = options.jacobi ? jacobi_preconditioner(a) : nothing
        result = cg!(x, a, rhs; M=m, tol=options.tol, atol=options.atol, maxiter=options.maxiter)
        result.converged || error(
            "CG failed after $(result.iterations) iterations ($(result.reason), residual $(result.residual_norm))",
        )
        x
    end
end

function _converged_solve(a, b::AbstractMatrix, options)
    return task_local_storage(_TAPE_KEY, nothing) do
        x = similar(b)
        isempty(x) && return x
        m = options.jacobi ? jacobi_preconditioner(a) : nothing
        solver = _prepare_solve(a, true; nrhs=size(b, 2), M=m, tol=options.tol,
            atol=options.atol, maxiter=options.maxiter)
        solve!(x, solver, b)
        if !all(solver.converged)
            results = krylov_results(solver)
            j = findfirst(r -> !r.converged, results)
            r = results[j]
            error("CG failed for column $j after $(r.iterations) iterations " *
                "($(r.reason), residual $(r.residual_norm))")
        end
        x
    end
end

"""
    solve_spd!(out, A, b; tol, atol=0, maxiter, jacobi=false, tape=...)

Solve a symmetric positive definite BSR system with zero initial guess.
Use vectors or matrices with one right-hand side per column. Overwrite out
only when every column converges. A failed solve raises an error. For
custom initial guesses and explicit convergence status, use `cg!` or `KrylovSolve`.

Tape replay differentiates the equation A*x=b at fixed sparsity. Directions
satisfy A*dx=db-dA*x. A reverse pass solves A*lambda=seed, accumulating
lambda into b and the stored blocks of -lambda*x' into A.values. Accuracy
depends on the conditioning of A and the solve tolerances. Parameterizations
that tie symmetric blocks must combine their two partial derivatives.
All columns contribute to the adjoint of the shared matrix.
"""
function solve_spd!(out::AbstractVecOrMat{E}, a::_BlockRows{B}, b::AbstractVecOrMat{E};
    tol::Real=sqrt(eps(_scalar_type(E))), atol::Real=0,
    maxiter::Integer=2size(b, 1)*first(_block_shape(B)), jacobi::Bool=false,
    stream=nothing, sync=false, tape::Union{Nothing,Tape}=_current_tape()) where {B,E}
    Base.require_one_based_indexing(out, b)
    size(out) == size(b) || throw(DimensionMismatch("solution shape must match b"))
    backend = get_backend(out)
    _check_backend(backend, out, a, b)
    _check_writable(out)
    maxiter >= 0 || throw(ArgumentError("maxiter must be nonnegative"))
    isfinite(tol) && isfinite(atol) && min(tol, atol) >= 0 ||
        throw(ArgumentError("tolerances must be finite and nonnegative"))
    _mv_types(B) == (E, E) || throw(ArgumentError("matrix blocks and vector types must agree"))
    size(a) == (size(b, 1), size(b, 1)) || throw(DimensionMismatch("A must be square and match b"))
    return _with_stream(backend, stream) do
        _check_noalias(out, a, b)
        args = (out, a.values, b)
        tape === nothing || _validate_tape_args(tape, args)
        options = (; tol, atol, maxiter, jacobi)
        x = _converged_solve(a, b, options)
        _copy_seed!(out, x)
        if tape !== nothing
            _commit!(tape, _RecordedSolve(out, a.values, b, x, copy(a), options), args)
        end
        sync && synchronize(backend)
        return out
    end
end

@kernel function _implicit_values!(dv, a, lambda, x)
    i = @index(Global, Linear)
    @inbounds begin
        for k in a.offsets[i]:(a.offsets[i+1]-1)
            j = a.columns[k]
            value = dv[k]
            for col in 1:size(x, 2)
                offset = (col-1)*a.nrow
                value -= _block_outer(eltype(dv), lambda[offset+i], x[offset+j])
            end
            dv[k] = value
        end
    end
end

function _reverse_launch!(entry::_RecordedSolve, adjoints)
    a, dx = entry.matrix, adjoints[entry.dest]
    lambda = _converged_solve(a, dx, entry.options)
    _add_reduction_adjoint!(adjoints[entry.rhs], lambda)
    launch!(_implicit_values!, adjoints[entry.values], a, lambda, entry.solution;
        ndrange=a.nrow, tape=nothing)
    _clear_derivative!(dx)
    return nothing
end

function _forward_launch!(entry::_RecordedSolve, tangents)
    a, db = entry.matrix, copy(tangents[entry.rhs])
    da = _with_values(a, tangents[entry.values])
    bsr_mv!(db, da, entry.solution; alpha=-1, beta=1, tape=nothing)
    _copy_seed!(tangents[entry.dest], _converged_solve(a, db, entry.options))
    return nothing
end
