# Static tile values live inside a single kernel invocation. The sequential
# loops use the same pivoting, update and substitution rules as the groups.
@inline function _serial_factor!(f, pivots, batch, n, kind)
    state = StaticArrays.MVector{3,Int32}(0, 0, 0)
    @inbounds for k in 1:n
        _select_tile_pivot!(f, state, pivots, batch, k, n, kind)
        width = Int(state[2])
        iszero(width) && continue
        start = k+width
        p = Int(state[1])
        if kind !== Val(:cholesky) && p != start-1
            for j in 1:n
                _tile_swap!(f, start-1, p, j, kind)
            end
        end
        for i in start:n
            _tile_multipliers!(f, i, k, width, kind)
        end
        for j in start:n, i in (kind === Val(:lu) ? start : j):n
            _tile_schur!(f, i, j, k, width, kind)
        end
    end
    @inbounds return state[3]
end

_tile_local_precision(::Type{T}) where {T} = T
_tile_local_precision(::Type{<:_Jet{D,T}}) where {D,T} = T

@inline function _local_tile_factor(a::StaticArrays.SMatrix{N,M,T}, kind, upper) where {N,M,T}
    _factor_order(a, _tile_local_precision(T))
    f = StaticArrays.MMatrix(upper ? transpose(a) : a)
    p = kind === Val(:cholesky) ? nothing : StaticArrays.MVector{N,Int32}(undef)
    info = _serial_factor!(f, p, 1, N, kind)
    if kind !== Val(:lu)
        @inbounds for j in 1:N, i in 1:(j-1)
            f[i, j] = zero(T)
        end
    end
    packed = StaticArrays.SMatrix(f)
    return upper ? transpose(packed) : packed, p === nothing ? nothing : StaticArrays.SVector(p), info
end

"""
    tile_lu(a::SMatrix)

Factor one immutable matrix inside a kernel. The result holds an SMatrix
`lu`, an SVector of one-based `pivots` and a scalar Int32 `info`.
"""
@inline function tile_lu(a::StaticArrays.SMatrix)
    lu, pivots, info = _local_tile_factor(a, Val(:lu), false)
    return (; lu, pivots, info)
end

"""Factor one immutable symmetric matrix in a kernel. Returns `ld`, `pivots` and scalar `info`."""
@inline function tile_ldlt(a::StaticArrays.SMatrix; fill_mode=:lower)
    ld, pivots, info = _local_tile_factor(a, Val(:ldlt), _factor_upper(fill_mode))
    return (; ld, pivots, info)
end

"""Return a triangular Cholesky factor of an immutable matrix inside a kernel."""
@inline function tile_cholesky(a::StaticArrays.SMatrix; fill_mode=:lower)
    return first(_local_tile_factor(a, Val(:cholesky), _factor_upper(fill_mode)))
end

@inline function _serial_solve!(out, f, rhs, u, perm, blocks, b, offset, n, kind, upper, transposed)
    @inbounds for i in 1:n
        j = transposed && kind === Val(:lu) ? i : perm[i]
        u[i] = rhs[offset+j]
    end
    for k in 1:n
        _tri_update!(u, f, blocks, b, k, n, 1, 1, kind, upper, true, transposed, true)
    end
    if kind === Val(:ldlt)
        for i in 1:n
            _solve_diagonal!(u, f, blocks, b, i, kind, upper, transposed)
        end
    end
    for k in n:-1:1
        _tri_update!(u, f, blocks, b, k, n, 1, 1, kind, upper, false, transposed, true)
    end
    @inbounds for i in 1:n
        j = !transposed && kind === Val(:lu) ? i : perm[i]
        out[offset+j] = u[i]
    end
end

const _LocalTileRHS = Union{StaticArrays.StaticVector,StaticArrays.SMatrix}

@inline function _local_tile_solve(f::StaticArrays.SMatrix{N,M,T}, p, rhs, kind, upper,
    transposed=false) where {N,M,T}
    _factor_order(f, _tile_local_precision(T))
    p === nothing || _check_pivots(p, f)
    size(rhs, 1) == N || throw(DimensionMismatch("invalid tile right-hand side shape"))
    eltype(rhs) === T || throw(ArgumentError("tile solve precisions differ"))
    nrhs = size(rhs, 2)
    perm = StaticArrays.MVector{N,Int32}(undef)
    blocks = StaticArrays.MVector{N,Int32}(undef)
    u = StaticArrays.MVector{N,T}(undef)
    out = StaticArrays.MMatrix{N,nrhs,T}(undef)
    if _valid_tile_solve!(perm, blocks, p, f, 1, N, kind)
        for j in 1:nrhs
            _serial_solve!(out, f, rhs, u, perm, blocks, 1, (j-1)*N, N, kind, upper, transposed)
        end
    else
        fill!(out, T(NaN))
    end
    return typeof(rhs)(Tuple(out))
end

@inline function tile_lu_solve(f::StaticArrays.SMatrix, p::StaticArrays.StaticVector,
    b::_LocalTileRHS; transposed::Bool=false)
    return _local_tile_solve(f, p, b, Val(:lu), false, transposed)
end
@inline function tile_ldlt_solve(f::StaticArrays.SMatrix, p::StaticArrays.StaticVector,
    b::_LocalTileRHS; fill_mode=:lower)
    return _local_tile_solve(f, p, b, Val(:ldlt), _factor_upper(fill_mode))
end
@inline function tile_cholesky_solve(f::StaticArrays.SMatrix, b::_LocalTileRHS; fill_mode=:lower)
    return _local_tile_solve(f, nothing, b, Val(:cholesky), _factor_upper(fill_mode))
end
@inline tile_lower_solve(f::StaticArrays.SMatrix, b::_LocalTileRHS) =
    _local_tile_solve(f, nothing, b, Val(:lower), false)
@inline tile_upper_solve(f::StaticArrays.SMatrix, b::_LocalTileRHS) =
    _local_tile_solve(f, nothing, b, Val(:upper), false)

"""Add a static vector to the diagonal of an immutable matrix inside a kernel."""
@inline function tile_diag_add(a::StaticArrays.SMatrix{N,N,T}, d::StaticArrays.StaticVector) where {N,T}
    length(d) == N || throw(DimensionMismatch("incorrect diagonal dimensions"))
    eltype(d) === T || throw(ArgumentError("tile diagonal types differ"))
    return StaticArrays.SMatrix{N,N,T}(ntuple(Val(N*N)) do k
        @inbounds rem(k-1, N+1) == 0 ? a[k]+d[mod1(k, N)] : a[k]
    end)
end
