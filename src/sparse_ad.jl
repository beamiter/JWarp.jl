struct _RecordedMV{Y,V,X,M,S,T} <: _TapeEntry
    dest::Y
    values::V
    src::X
    a::M
    x::S
    alpha::T
    beta::T
end
_saved_bytes(e::_RecordedMV) = _payload_bytes(e.x) + sum(sizeof, _buffers(e.a))

@inline _block_outer(::Type{T}, u, v) where {T<:Real} = u * v
@inline function _block_outer(::Type{B}, u, v) where {M,N,T,B<:StaticArrays.StaticMatrix{M,N,T}}
    x = M == 1 ? StaticArrays.SVector{1,T}(u) : u
    y = N == 1 ? StaticArrays.SVector{1,T}(v) : v
    return B(x * transpose(y))
end

@kernel function _bsr_mv_reverse!(dy, dv, dx, a, x, alpha, beta)
    i = @index(Global, Linear)
    @inbounds begin
        if !iszero(alpha)
            g = alpha*dy[i]
            for k in a.offsets[i]:(a.offsets[i+1]-1)
                j = a.columns[k]
                dv[k] += _block_outer(eltype(dv), g, x[j])
                _scatter_add!(dx, j, _block_mul(transpose(a.values[k]), g))
            end
        end
        dy[i] = iszero(beta) ? zero(eltype(dy)) : beta*dy[i]
    end
end

function _reverse_launch!(entry::_RecordedMV, adjoints)
    dx = adjoints[entry.src]
    flat = _scatter_storage(typeof(entry.alpha), dx)
    launch!(_bsr_mv_reverse!, adjoints[entry.dest], adjoints[entry.values], flat,
        entry.a, entry.x, entry.alpha, entry.beta; tape=nothing)
    return nothing
end

function _forward_launch!(entry::_RecordedMV, tangents)
    dy, a = tangents[entry.dest], entry.a
    da = BSRMatrix(a.nrow, a.ncol, a.offsets, a.columns, tangents[entry.values])
    bsr_mv!(dy, a, tangents[entry.src]; alpha=entry.alpha, beta=entry.beta, tape=nothing)
    bsr_mv!(dy, da, entry.x; alpha=entry.alpha, beta=1, tape=nothing)
    return nothing
end

_with_values(a, values) = BSRMatrix(a.nrow, a.ncol, a.offsets, a.columns, values)
_sparse_args(out, a, b) =
    a.values === b.values ? (out.values, a.values) :
    (out.values, a.values, b.values)

struct _RecordedDiagonal{D,A} <: _TapeEntry
    dest::D
    a::A
end
_saved_bytes(::_RecordedDiagonal) = 0

@kernel function _diag_reverse!(dy, da, a)
    i = @index(Global, Linear)
    @inbounds begin
        k = bsr_block_index(a, i, i)
        if k != 0
            da[k] += dy[i]
        end
        dy[i] = zero(eltype(dy))
    end
end

function _reverse_launch!(entry::_RecordedDiagonal, adjoints)
    launch!(_diag_reverse!, adjoints[entry.dest], adjoints[entry.a.values], entry.a; tape=nothing)
    return nothing
end
function _forward_launch!(entry::_RecordedDiagonal, tangents)
    launch!(_extract_diag!, tangents[entry.dest],
        _with_values(entry.a, tangents[entry.a.values]); tape=nothing)
    return nothing
end

struct _RecordedSparseSum{C,A,B,T} <: _TapeEntry
    out::C
    a::A
    b::B
    alpha::T
    beta::T
end
_saved_bytes(::_RecordedSparseSum) = 0

@kernel function _masked_adjoint!(da, a, dy, scale)
    k = @index(Global, Linear)
    @inbounds begin
        i, j = bsr_row_index(a, k), a.columns[k]
        da[k] += scale*dy[i, j]
    end
end

function _reverse_launch!(entry::_RecordedSparseSum, adjoints)
    dy = _with_values(entry.out, adjoints[entry.out.values])
    for (a, scale) in ((entry.a, entry.alpha), (entry.b, entry.beta))
        iszero(scale) && continue
        launch!(_masked_adjoint!, adjoints[a.values], a, dy, scale; tape=nothing)
    end
    fill!(dy.values, zero(eltype(dy)))
    return nothing
end

function _forward_launch!(entry::_RecordedSparseSum, tangents)
    dy, da, db = map(a -> _with_values(a, tangents[a.values]), (entry.out, entry.a, entry.b))
    bsr_axpy!(dy, da, db; alpha=entry.alpha, beta=entry.beta, tape=nothing)
    return nothing
end

struct _RecordedSparseProduct{C,A,B,X,Y,T} <: _TapeEntry
    out::C
    a::A
    b::B
    lhs::X
    rhs::Y
    alpha::T
    beta::T
end
_saved_bytes(e::_RecordedSparseProduct) =
    sizeof(e.lhs) + (e.rhs === e.lhs ? 0 : sizeof(e.rhs))

function _record_sparse_product!(tape, out, a, b, alpha, beta, sync)
    args = _sparse_args(out, a, b)
    _validate_tape_args(tape, args)
    lhs = copy(a.values)
    rhs = b.values === a.values ? lhs : copy(b.values)
    entry = _RecordedSparseProduct(out, a, b, lhs, rhs, alpha, beta)
    launch!(_bsr_mm!, out.values, out, a, b, alpha, beta; sync, tape=nothing)
    _commit!(tape, entry, args)
    return nothing
end

function _forward_launch!(e::_RecordedSparseProduct, tangents)
    dy, da, db = map(a -> _with_values(a, tangents[a.values]), (e.out, e.a, e.b))
    bsr_mm!(dy, da, _with_values(e.b, e.rhs); alpha=e.alpha, beta=e.beta, tape=nothing)
    bsr_mm!(dy, _with_values(e.a, e.lhs), db; alpha=e.alpha, beta=1, tape=nothing)
    return nothing
end

@inline function _scatter_add!(storage, i, block::StaticArrays.StaticMatrix{M,N}) where {M,N}
    offset = M*N*(Int(i)-1)
    @inbounds for k in 1:(M*N)
        atomic_add!(storage, offset+k, block[k])
    end
    return nothing
end

# If a width-one operand is stored as a scalar, its derivative is the
# Frobenius product of the other operand with the output adjoint.
@inline _left_product(::Type{<:Real}, dy, b) = dot(dy, b)
@inline _right_product(::Type{<:Real}, a, dy) = dot(a, dy)
@inline _left_product(::Type{<:StaticArrays.StaticMatrix}, dy, b) = dy*transpose(b)
@inline _right_product(::Type{<:StaticArrays.StaticMatrix}, a, dy) = transpose(a)*dy

@kernel function _bsr_product_reverse!(dy, da, db, out, a, b, alpha, beta)
    k = @index(Global, Linear)
    @inbounds begin
        if !iszero(alpha)
            i, j = bsr_row_index(out, k), out.columns[k]
            g = alpha*dy[k]
            for p in a.offsets[i]:(a.offsets[i+1]-1)
                q = bsr_block_index(b, a.columns[p], j)
                if q != 0
                    _scatter_add!(da, p, _left_product(eltype(a), g, b.values[q]))
                    _scatter_add!(db, q, _right_product(eltype(b), a.values[p], g))
                end
            end
        end
        dy[k] = iszero(beta) ? zero(eltype(dy)) : beta*dy[k]
    end
end

function _reverse_launch!(e::_RecordedSparseProduct, adjoints)
    da, db = adjoints[e.a.values], adjoints[e.b.values]
    T = typeof(e.alpha)
    left = eltype(da) <: Real ? da : reinterpret(T, da)
    right = eltype(db) <: Real ? db : reinterpret(T, db)
    launch!(_bsr_product_reverse!, adjoints[e.out.values], left, right, e.out,
        _with_values(e.a, e.lhs), _with_values(e.b, e.rhs), e.alpha, e.beta; tape=nothing)
    return nothing
end
