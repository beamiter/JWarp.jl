"""Block sparse row matrix with one-based offsets and column indices. See [`bsr_from_triplets`](@ref)."""
struct BSRMatrix{B,I<:AbstractVector{Int32},V<:AbstractVector{B}}
    nrow::Int
    ncol::Int
    offsets::I
    columns::I
    values::V
end

Adapt.@adapt_structure BSRMatrix
_buffers(a::BSRMatrix) = (a.offsets, a.columns, a.values)
get_backend(a::BSRMatrix) = get_backend(a.values)
Base.size(a::BSRMatrix) = (a.nrow, a.ncol)
Base.size(a::BSRMatrix, d::Integer) = d == 1 ? a.nrow : d == 2 ? a.ncol : 1
Base.eltype(::Type{<:BSRMatrix{B}}) where {B} = B
"""Count stored blocks, including explicit zeros."""
bsr_nnz(a::BSRMatrix) = length(a.values)

_scalar_type(::Type{T}) where {T<:AbstractFloat} = T
_scalar_type(::Type{<:AbstractVec{N,T}}) where {N,T} = T
_scalar_type(::Type{<:StaticArrays.StaticMatrix{M,N,T}}) where {M,N,T} = T
_block_shape(::Type{<:AbstractFloat}) = (1, 1)
_block_shape(::Type{<:StaticArrays.StaticMatrix{M,N}}) where {M,N} = (M, N)

"""Build a square block-diagonal sparse matrix."""
function bsr_diag(values::AbstractVector; kwargs...)
    n = length(values)
    return bsr_from_triplets(n, n, 1:n, 1:n, values; kwargs...)
end

@kernel function _extract_diag!(diag, a)
    i = @index(Global, Linear)
    @inbounds begin
        v = zero(eltype(diag))
        for j in a.offsets[i]:(a.offsets[i+1]-1)
            if a.columns[j] == i
                v = a.values[j]
                break
            end
        end
        diag[i] = v
    end
end

"""Extract diagonal blocks. Missing entries have zero value and zero derivative."""
function bsr_get_diag(a::BSRMatrix; sync=false, stream=nothing,
    tape::Union{Nothing,Tape}=_current_tape())
    return _with_stream(get_backend(a), stream) do
        dest = similar(a.values, min(size(a)...))
        args = (dest, a.values)
        tape === nothing || _validate_tape_args(tape, args)
        launch!(_extract_diag!, dest, a; sync, tape=nothing)
        tape === nothing || _commit!(tape, _RecordedDiagonal(dest, a), args)
        return dest
    end
end

@kernel function _bsr_mv!(y, a, x, alpha, beta)
    i = @index(Global, Linear)
    @inbounds begin
        accum = zero(eltype(y))
        if !iszero(alpha)
            for j in a.offsets[i]:(a.offsets[i+1]-1)
                accum += _block_mul(a.values[j], x[a.columns[j]])
            end
        end
        # A freshly allocated y may contain NaNs. Do not read it if beta=0.
        y[i] = iszero(beta) ? alpha * accum : alpha * accum + beta * y[i]
    end
end

_block_vector_type(::Type{T}, ::Val{1}) where {T} = T
_block_vector_type(::Type{T}, ::Val{2}) where {T} = Vec2{T}
_block_vector_type(::Type{T}, ::Val{3}) where {T} = Vec3{T}
_block_vector_type(::Type{T}, ::Val{4}) where {T} = Vec4{T}
_block_vector_type(::Type{T}, ::Val{6}) where {T} = SpatialVector{T}
_block_vector_type(::Type, ::Val) =
    throw(ArgumentError("supported block dimensions are 1, 2, 3, 4 and 6"))

@inline _block_mul(a::Real, x::Real) = a * x
@inline function _block_mul(a::StaticArrays.StaticMatrix{M,N,T}, x) where {M,N,T}
    # A row or column block has a scalar on its width-one side. Preserve
    # the output vector type even for rectangular blocks.
    y = a * (N == 1 ? StaticArrays.SVector{1,T}(x) : x)
    return M == 1 ? y[1] : _block_vector_type(T, Val(M))(y)
end

function _mv_types(::Type{B}) where {B}
    rows, cols = _block_shape(B)
    T = _scalar_type(B)
    return _block_vector_type(T, Val(rows)), _block_vector_type(T, Val(cols))
end

"""
    bsr_mv!(y, A, x; alpha=1, beta=0, sync=false, tape=...)

Compute y = alpha*A*x + beta*y with one worker per block row. Scalar CSR
uses scalar vectors. Matrix blocks use an array of matching packed vectors.
Tape derivatives cover x, the initial y and A.values, holding the sparsity
pattern fixed. Reverse replay uses atomic additions for shared columns.
"""
function bsr_mv!(y::AbstractVector, a::BSRMatrix{B}, x::AbstractVector;
    alpha::Real=1, beta::Real=0, workgroupsize=256, sync=false, stream=nothing,
    tape::Union{Nothing,Tape}=_current_tape()) where {B}
    _check_lengths(a.nrow, y)
    _check_lengths(a.ncol, x)
    _check_writable(y)
    return _with_stream(get_backend(y), stream) do
        _check_noalias(y, a, x)
        (eltype(y), eltype(x)) == _mv_types(B) ||
            throw(ArgumentError("vector element types do not match matrix blocks"))
        T = _scalar_type(B)
        if tape === nothing
            return launch!(_bsr_mv!, y, a, x, T(alpha), T(beta); workgroupsize, sync, tape=nothing)
        end
        _check_backend(get_backend(y), y, a, x)
        _validate_tape_args(tape, (y, a.values, x))
        entry = _RecordedMV(y, a.values, x, copy(a), copy(x), T(alpha), T(beta))
        launch!(_bsr_mv!, y, a, x, entry.alpha, entry.beta; workgroupsize, sync, tape=nothing)
        _commit!(tape, entry, (y, a.values, x))
        return y
    end
end

LinearAlgebra.mul!(y::AbstractVector, a::BSRMatrix, x::AbstractVector) = bsr_mv!(y, a, x)
LinearAlgebra.mul!(y::AbstractVector, a::BSRMatrix, x::AbstractVector, alpha::Real, beta::Real) =
    bsr_mv!(y, a, x; alpha, beta)
function Base.:*(a::BSRMatrix{B}, x::AbstractVector) where {B}
    Y, _ = _mv_types(B)
    return bsr_mv!(similar(x, Y, a.nrow), a, x)
end
