# All solves use P*A*Q' = L*D*R. For LU only P is nontrivial. For
# LDLᵀ both permutations agree. Missing triangular factors and D are
# identities. A symmetric factor stores R as L' in the selected triangle.
@inline _tile_symmetric(kind) = kind === Val(:ldlt) || kind === Val(:cholesky)

@inline function _tri_entry(f, blocks, i, j, b, kind, upper, left, differential)
    if kind === (left ? Val(:upper) : Val(:lower))
        return i == j && !differential ? one(eltype(f)) : zero(eltype(f))
    end
    if i == j && (kind === Val(:ldlt) || (left && kind === Val(:lu)))
        return differential ? zero(eltype(f)) : one(eltype(f))
    end
    @inbounds if _tile_symmetric(kind)
        row, col = left ? (i, j) : (j, i)
        if kind === Val(:ldlt) && row == col+1 && blocks[col] == 2
            return zero(eltype(f)) # part of D, not part of L
        end
        return _tile_get(f, row, col, b, upper)
    else
        return f[i, j, b]
    end
end

@inline function _valid_tile_diagonal(blocks, f, b, n)
    @inbounds for k in 1:n
        if blocks[k] == 1
            d = f[k, k, b]
            isfinite(d) && !iszero(d) || return false
        end
    end
    return true
end

@inline function _valid_tile_solve!(perm, blocks, pivots, f, b, n, kind)
    return _tile_permutation!(perm, blocks, pivots, b, n, kind) &&
        _valid_tile_diagonal(blocks, f, b, n)
end

# In a workgroup, keep the pivot read-only so one barrier per column
# suffices. A sequential worker can write the divided value immediately.
@inline function _tri_update!(u, f, blocks, b, k, n, lane, width, kind, upper, forward, transposed,
    serial=false)
    left = forward != transposed
    kind === (left ? Val(:upper) : Val(:lower)) && return
    @inbounds begin
        v = u[k]/_tri_entry(f, blocks, k, k, b, kind, upper, left, false)
        serial && (u[k] = v)
        for i in (forward ? ((k+lane):width:n) : (lane:width:(k-1)))
            r, c = transposed ? (k, i) : (i, k)
            a = _tri_entry(f, blocks, r, c, b, kind, upper, left, false)
            u[i] = muladd(-a, v, u[i])
        end
    end
end

# CPU workers reuse one bounded workspace for every order. On the GPU
# specialize tiny solves to keep the substitution vector in registers.
@inline _serial_order(f, ::Nothing) = (size(f, 1), 64)
@inline _serial_order(f, ::Val{N}) where {N} = (N, N)

@kernel function _serial_solve_tiles!(out, f, pivots, rhs, nrhs, kind, upper, transposed, order)
    t = @index(Global, Linear)
    n, capacity = _serial_order(f, order)
    b = div(t-1, nrhs)+1
    offset = (t-1)*n
    perm = StaticArrays.MVector{capacity,Int32}(undef)
    blocks = StaticArrays.MVector{capacity,Int32}(undef)
    u = StaticArrays.MVector{capacity,eltype(f)}(undef)
    if _valid_tile_solve!(perm, blocks, pivots, f, b, n, kind)
        _serial_solve!(out, f, rhs, u, perm, blocks, b, offset, n, kind, upper, transposed)
    else
        @inbounds for i in 1:n
            out[offset+i] = eltype(f)(NaN)
        end
    end
end

@inline function _solve_diagonal!(u, f, blocks, b, i, kind, upper, transposed)
    @inbounds if kind === Val(:ldlt)
        if blocks[i] == 2
            u[i], u[i+1] = _solve_pivot_pair(f[i, i, b], _tile_get(f, i+1, i, b, upper),
                f[i+1, i+1, b], u[i], u[i+1])
        elseif blocks[i] == 1
            u[i] /= f[i, i, b]
        end
    else
        u[i] /= _tri_entry(f, blocks, i, i, b, kind, upper, !transposed, false)
    end
end

# One group per right-hand side. Coalesce the factor loads and pad
# the first dimension for fast access to the transposed triangle.
@kernel function _solve_tiles!(out, f, pivots, rhs, nrhs, kind, upper, transposed,
    ::Val{N}, ::Val{W}) where {N,W}
    t = @index(Group, Linear)
    lane = @index(Local, Linear)
    n = @uniform size(f, 1)
    tile = @localmem eltype(f) (N+1, N)
    u = @localmem eltype(f) N
    perm = @localmem Int32 N
    blocks = @localmem Int32 N
    valid = @localmem Bool 1
    @inbounds begin
        b = div(t-1, nrhs)+1
        if lane == 1
            valid[1] = _tile_permutation!(perm, blocks, pivots, b, n, kind)
        end
        row, col = rem(lane-1, 16)+1, div(lane-1, 16)+1
        for j in col:(W÷16):n, i in row:16:n
            if kind === Val(:lu) || (kind === Val(:upper) ? i <= j : i >= j)
                tile[i, j] = _tile_get(f, i, j, b, upper)
            end
        end
    end
    @synchronize
    @inbounds begin
        if lane == 1
            valid[1] &= _valid_tile_diagonal(blocks, tile, 1, n)
        end
        for i in lane:W:n
            j = transposed && kind === Val(:lu) ? i : perm[i]
            u[i] = rhs[(t-1)*n+j]
        end
    end
    @synchronize
    for k in 1:n
        _tri_update!(u, tile, blocks, 1, k, n, lane, W, kind, false, true, transposed)
        @synchronize
    end
    for i in lane:W:n
        _solve_diagonal!(u, tile, blocks, 1, i, kind, false, transposed)
    end
    @synchronize
    for k in n:-1:1
        _tri_update!(u, tile, blocks, 1, k, n, lane, W, kind, false, false, transposed)
        @synchronize
    end
    @inbounds for i in lane:W:n
        j = !transposed && kind === Val(:lu) ? i : perm[i]
        d = _tri_entry(tile, blocks, i, i, 1, kind, false, transposed, false)
        out[(t-1)*n+j] = valid[1] ? u[i]/d : eltype(f)(NaN)
    end
end

function _launch_solves!(out, f, pivots, rhs, nrhs, kind, upper, transposed)
    n, count = size(f, 1), nrhs*size(f, 3)
    args = (out, f, pivots, rhs, nrhs, kind, upper, transposed)
    if get_backend(out) isa CPU
        launch!(_serial_solve_tiles!, args..., nothing; ndrange=count, workgroupsize=1, tape=nothing)
    elseif n <= 8
        launch!(_serial_solve_tiles!, args..., Val(n); ndrange=count, tape=nothing)
    else
        _factor_launch!(_solve_tiles!, args...; n, count, width=n <= 32 ? 32 : 128)
    end
end

function _tile_rhs_count(f, rhs)
    n = size(f, 1)
    ndims(rhs) in (ndims(f)-1, ndims(f)) && size(rhs, 1) == n ||
        throw(DimensionMismatch("invalid tile right-hand side shape"))
    ndims(f) == 2 || size(rhs, ndims(rhs)) == size(f, 3) ||
        throw(DimensionMismatch("right-hand side and factor batch sizes differ"))
    return ndims(rhs) == ndims(f) ? size(rhs, 2) : 1
end

function _tile_solve!(out, f, pivots, rhs, kind; fill_mode=:lower, transposed::Bool=false,
    sync::Bool=false, stream=nothing, tape::Union{Nothing,Tape}=_current_tape())
    _factor_order(f)
    upper = _factor_upper(fill_mode)
    upper && !_tile_symmetric(kind) &&
        throw(ArgumentError("fill_mode applies to symmetric factorizations"))
    transposed && kind !== Val(:lu) &&
        throw(ArgumentError("transposed applies to LU solves"))
    pivots === nothing || _check_pivots(pivots, f)
    Base.require_one_based_indexing(out, rhs)
    nrhs = _tile_rhs_count(f, rhs)
    size(out) == size(rhs) || throw(DimensionMismatch("solution and right-hand side shapes differ"))
    eltype(out) == eltype(f) == eltype(rhs) || throw(ArgumentError("tile solve precisions differ"))
    _check_writable(out)
    backend = get_backend(out)
    _check_backend(backend, out, rhs, f, pivots)
    return _with_stream(backend, stream) do
        _check_noalias(out, f, pivots)
        out === rhs || _check_noalias(out, rhs)
        args = out === rhs ? (out, f, pivots) : (out, f, rhs, pivots)
        tape === nothing || _validate_tape_args(tape, args)
        _launch_solves!(out, f, pivots, rhs, nrhs, kind, upper, transposed)
        if tape !== nothing
            entry = _RecordedTileSolve(out, f, rhs, copy(out), copy(f),
                pivots === nothing ? nothing : copy(pivots), kind, upper, transposed, nrhs)
            _commit!(tape, entry, args)
        end
        sync && synchronize(backend)
        return out
    end
end

"""
    tile_lu_solve(lu, pivots, b; transposed=false, sync=false, stream=nothing, tape=...)

Solve a nonsingular system from [`tile_lu`](@ref) factors. For a single
matrix use b of shape (n,) or (n,nrhs). For a batch append the batch
dimension to either shape. Each column has its own solution. Pass
transposed=true to solve transpose(a)*x = b with the same factors. Check info
from the factorization before using the results. A zero diagonal or an
invalid pivot sequence gives NaN for the affected system.
"""
tile_lu_solve(lu, pivots, b; kwargs...) = tile_lu_solve!(similar(b), lu, pivots, b; kwargs...)

"""Write [`tile_lu_solve`](@ref) to x, optionally overwriting b."""
function tile_lu_solve!(x, lu, pivots::AbstractArray, b=x; kwargs...)
    return _tile_solve!(x, lu, pivots, b, Val(:lu); kwargs...)
end

"""
    tile_ldlt_solve(ld, pivots, b; fill_mode=:lower, kwargs...)

Solve from [`tile_ldlt`](@ref) factors using the same fill mode. Supports
2×2 diagonal blocks. Right-hand sides follow [`tile_lu_solve`](@ref).
"""
tile_ldlt_solve(ld, pivots, b; kwargs...) = tile_ldlt_solve!(similar(b), ld, pivots, b; kwargs...)

"""Write [`tile_ldlt_solve`](@ref) to x, optionally overwriting b."""
function tile_ldlt_solve!(x, ld, pivots::AbstractArray, b=x; kwargs...)
    return _tile_solve!(x, ld, pivots, b, Val(:ldlt); kwargs...)
end

"""
    tile_cholesky_solve(f, b; fill_mode=:lower, kwargs...)

Solve from [`tile_cholesky`](@ref) factors, reading only the selected
triangle. Right-hand sides follow [`tile_lu_solve`](@ref).
"""
tile_cholesky_solve(f, b; kwargs...) = tile_cholesky_solve!(similar(b), f, b; kwargs...)

"""Write [`tile_cholesky_solve`](@ref) to x, optionally overwriting b."""
tile_cholesky_solve!(x, f, b=x; kwargs...) = _tile_solve!(x, f, nothing, b, Val(:cholesky); kwargs...)

"""Solve L*x = b using only the lower triangle. Shapes follow [`tile_lu_solve`](@ref)."""
tile_lower_solve(l, b; kwargs...) = tile_lower_solve!(similar(b), l, b; kwargs...)
"""Write [`tile_lower_solve`](@ref) to x, optionally overwriting b."""
tile_lower_solve!(x, l, b=x; kwargs...) = _tile_solve!(x, l, nothing, b, Val(:lower); kwargs...)

"""Solve U*x = b using only the upper triangle. Shapes follow [`tile_lu_solve`](@ref)."""
tile_upper_solve(u, b; kwargs...) = tile_upper_solve!(similar(b), u, b; kwargs...)
"""Write [`tile_upper_solve`](@ref) to x, optionally overwriting b."""
tile_upper_solve!(x, u, b=x; kwargs...) = _tile_solve!(x, u, nothing, b, Val(:upper); kwargs...)
