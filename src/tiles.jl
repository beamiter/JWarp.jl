# A workgroup owns a full square of the output. Pad the launch, not the
# arrays, so every thread reaches both barriers even at partial boundaries.
@kernel function _tile_matmul!(out, a, b, alpha, beta, ::Val{N}) where {N}
    row, col, batch = @index(Global, NTuple)
    u, v, _ = @index(Local, NTuple)
    lhs = @localmem eltype(out) (N, N)
    rhs = @localmem eltype(out) (N, N)
    acc = @private eltype(out) 1
    @inbounds acc[1] = zero(eltype(out))
    for k0 in 0:N:(size(a, 2)-1)
        @inbounds begin
            lhs[u, v] = row <= size(a, 1) && k0+v <= size(a, 2) ?
                        a[row, k0+v, batch] : zero(eltype(out))
            rhs[u, v] = col <= size(b, 2) && k0+u <= size(b, 1) ?
                        b[k0+u, col, batch] : zero(eltype(out))
        end
        @synchronize
        @inbounds for k in 1:N
            acc[1] = muladd(lhs[u, k], rhs[k, v], acc[1])
        end
        @synchronize
    end
    if row <= size(out, 1) && col <= size(out, 2)
        @inbounds begin
            scaled = alpha * acc[1]
            out[row, col, batch] = iszero(beta) ? scaled : scaled + beta*out[row, col, batch]
        end
    end
end

struct _RecordedMatmul{C,A,B,X,Y,T} <: _TapeEntry
    out::C
    a::A
    b::B
    lhs::X
    rhs::Y
    alpha::T
    beta::T
    tile_size::Int
end
_saved_bytes(e::_RecordedMatmul) = sizeof(e.lhs) + (e.rhs === e.lhs ? 0 : sizeof(e.rhs))

"""
    tile_matmul!(out, a, b; tile_size=16, alpha=1, beta=0, sync=false, tape=...)

Compute `alpha*a*b + beta*out` using cooperative workgroup memory. Supports
matrices and batches with shape (rows, columns, batch). The last tiles are
zero-padded in local memory. All operands must share precision and backend.
A tape records copies of the input matrices for forward or reverse derivatives
with respect to both inputs and the initial output. Recording supports Float32
and Float64 and requires dense arrays. The two inputs can be the same
matrix. The output must be disjoint.
"""
function tile_matmul!(out::AbstractArray{T,N}, a::AbstractArray{T,N}, b::AbstractArray{T,N};
    tile_size::Integer=16, alpha::Real=1, beta::Real=0,
    sync=false, stream=nothing, tape::Union{Nothing,Tape}=_current_tape(),
) where {T<:Union{Float16,Float32,Float64},N}
    N in (2, 3) || throw(DimensionMismatch("expected matrices or three-dimensional batches"))
    Base.require_one_based_indexing(out, a, b)
    size(a, 2) == size(b, 1) && size(out, 1) == size(a, 1) && size(out, 2) == size(b, 2) &&
    size(a, 3) == size(b, 3) == size(out, 3) || throw(DimensionMismatch("matrix shapes do not match"))
    1 <= tile_size <= 32 || throw(ArgumentError("tile_size must be between 1 and 32"))
    _check_writable(out)
    return _with_stream(get_backend(out), stream) do
        _check_noalias(out, a, b)
        n = Int(tile_size)
        dims = (cld(size(out, 1), n)*n, cld(size(out, 2), n)*n, size(out, 3))
        if tape === nothing
            return launch!(_tile_matmul!, out, a, b, T(alpha), T(beta), Val(n);
                ndrange=dims, workgroupsize=(n, n, 1), sync, tape=nothing)
        end
        _check_backend(get_backend(out), out, a, b)
        args = a === b ? (out, a) : (out, a, b)
        _validate_tape_args(tape, args)
        lhs = copy(a)
        rhs = b === a ? lhs : copy(b)
        entry = _RecordedMatmul(out, a, b, lhs, rhs, T(alpha), T(beta), n)
        launch!(_tile_matmul!, out, a, b, entry.alpha, entry.beta, Val(n);
            ndrange=dims, workgroupsize=(n, n, 1), sync, tape=nothing)
        _commit!(tape, entry, args)
        return out
    end
end

_batch_transpose(x::AbstractMatrix) = PermutedDimsArray(x, (2, 1))
_batch_transpose(x::AbstractArray{T,3}) where {T} = PermutedDimsArray(x, (2, 1, 3))

function _reverse_launch!(e::_RecordedMatmul, adjoints)
    dc = adjoints[e.out]
    tile_matmul!(adjoints[e.a], dc, _batch_transpose(e.rhs);
        tile_size=e.tile_size, alpha=e.alpha, beta=1, tape=nothing)
    tile_matmul!(adjoints[e.b], _batch_transpose(e.lhs), dc;
        tile_size=e.tile_size, alpha=e.alpha, beta=1, tape=nothing)
    dc .*= e.beta
    return nothing
end

function _forward_launch!(e::_RecordedMatmul, tangents)
    dc = tangents[e.out]
    tile_matmul!(
        dc,
        tangents[e.a],
        e.rhs;
        tile_size=e.tile_size,
        alpha=e.alpha,
        beta=e.beta,
        tape=nothing,
    )
    tile_matmul!(dc, e.lhs, tangents[e.b]; tile_size=e.tile_size, alpha=e.alpha, beta=1, tape=nothing)
    return nothing
end
