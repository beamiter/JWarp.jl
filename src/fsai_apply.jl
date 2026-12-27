# Read the scalar index of a packed load directly, including SoA vectors
# and strided columns. The product always accumulates in load precision.
@inline _fsai_read(x::AbstractArray{<:AbstractFloat}, offset, k) = @inbounds x[offset+k]
@inline function _fsai_read(x::AbstractArray{<:AbstractVec{N}}, offset, k) where {N}
    row, component = divrem(k-1, N)
    @inbounds return x[offset+row+1][component+1]
end

@inline function _fsai_row(g, x, offset, i, ::Type{T}) where {T}
    acc = zero(T)
    @inbounds for k in g.offsets[i]:(g.offsets[i+1]-1)
        acc += T(g.values[k])*_fsai_read(x, offset, g.columns[k])
    end
    return acc
end

@inline _fsai_product(::Type{T}, gt, tmp, i) where {T<:AbstractFloat} =
    _bsr_row(gt, tmp, i, 0, T)
@inline function _fsai_product(::Type{E}, gt, tmp, i) where {N,T,E<:AbstractVec{N,T}}
    return E(ntuple(k -> _bsr_row(gt, tmp, (i-1)*N+k, 0, T), Val(N)))
end

@kernel function _fsai_left!(tmp, g, x, offset)
    i = @index(Global, Linear)
    @inbounds tmp[i] = _fsai_row(g, x, offset, i, eltype(tmp))
end

@kernel function _fsai_right!(out, gt, tmp, y, alpha, beta, offset)
    i = @index(Global, Linear)
    v = iszero(alpha) ? zero(eltype(out)) : alpha*_fsai_product(eltype(out), gt, tmp, i)
    j = offset+i
    @inbounds out[j] = iszero(beta) ? v : v + beta*y[j]
end

"""
    fsai_apply!(out, M, x; y=out, alpha=1, beta=0, sync=false, stream=nothing)

Write `alpha*transpose(M.G)*M.G*x + beta*y`. Scalar loads or packed block
loads may be vectors or matrices with one load per column. Exact in-place
operation is supported. A zero multiplier skips the corresponding input.
The same call with defaults is available as `M(out, x)` or `mul!(out, M, x)`.
"""
function fsai_apply!(out::AbstractVecOrMat, m::FSAI, x::AbstractVecOrMat;
    y::AbstractVecOrMat=out, alpha::Real=1, beta::Real=0, sync=false, stream=nothing)
    _current_tape() === nothing || throw(ArgumentError("FSAI cannot be recorded on a tape"))
    Base.require_one_based_indexing(out, x, y)
    _check_writable(out)
    T, E = eltype(m.scratch), eltype(out)
    E == eltype(x) == eltype(y) && (E == T || E == first(_mv_types(eltype(m.source)))) ||
        throw(ArgumentError("FSAI vector element types must match the source matrix"))
    n = E == T ? m.G.nrow : m.source.nrow
    n == size(out, 1) && size(out) == size(x) == size(y) ||
        throw(DimensionMismatch("FSAI vector or batch dimensions do not match"))
    backend = get_backend(m)
    _check_backend(backend, m, out, x, y)
    return _with_stream(backend, stream) do
        _check_noalias(out, m)
        _check_noalias(m.scratch, x, y)
        out === x || _check_noalias(out, x)
        out === y || _check_noalias(out, y)
        scale, add = T(alpha), T(beta)
        for j in axes(out, 2)
            offset = (j-1)*n
            if !iszero(scale)
                launch!(_fsai_left!, m.scratch, m.G, x, offset; tape=nothing)
            end
            launch!(_fsai_right!, out, m.GT, m.scratch, y, scale, add, offset;
                ndrange=n, tape=nothing)
        end
        sync && synchronize(backend)
        return out
    end
end

(m::FSAI)(out, x) = fsai_apply!(out, m, x)
LinearAlgebra.mul!(out::AbstractVecOrMat, m::FSAI, x::AbstractVecOrMat) = fsai_apply!(out, m, x)
LinearAlgebra.mul!(out::AbstractVecOrMat, m::FSAI, x::AbstractVecOrMat, a::Real, b::Real) =
    fsai_apply!(out, m, x; alpha=a, beta=b)

# A prepared solve embeds only the two sparse factors and one independent
# scalar scratch column per system. Refit writes into the same two factors.
struct _GramInverse{G,S}
    g::G
    gt::G
    scratch::S
end
Adapt.@adapt_structure _GramInverse
_buffers(m::_GramInverse) = (_buffers(m.g)..., _buffers(m.gt)..., m.scratch)
_solve_private(m::Union{FSAI,_GramInverse}) = (m.scratch,)

function _prepare_inverse(m::FSAI, n, nrhs, E)
    size(m, 1) == n || throw(DimensionMismatch("FSAI block row count must match A"))
    first(_mv_types(eltype(m.source))) == E ||
        throw(ArgumentError("FSAI must match the working block type"))
    tmp = similar(m.scratch, m.G.nrow, nrhs)
    return _GramInverse(m.G, m.GT, tmp)
end

@inline _solve_operator(m::_GramInverse, batch) =
    _GramInverse(m.g, m.gt, _solve_slice(m.scratch, batch))

function _solve_apply!(group, out, m::_GramInverse, x)
    tmp = m.scratch
    _solve_sync(group)
    @inbounds for i in _solve_rows(group, length(tmp))
        tmp[i] = _fsai_row(m.g, x, 0, i, eltype(tmp))
    end
    _solve_sync(group)
    @inbounds for i in _solve_rows(group, length(out))
        out[i] = _fsai_product(eltype(out), m.gt, tmp, i)
    end
    _solve_sync(group)
    return nothing
end
