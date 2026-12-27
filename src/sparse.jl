abstract type _BlockRows{B} end

"""Block sparse row matrix with one-based offsets and column indices. See [`bsr_from_triplets`](@ref)."""
struct BSRMatrix{B,I<:AbstractVector{Int32},V<:AbstractVector{B}} <: _BlockRows{B}
    nrow::Int
    ncol::Int
    offsets::I
    columns::I
    values::V
end

"""
    BSRBuffer(nrow, ncol, storage)

Reserve capacity for `length(storage)` blocks using the supplied vector for
the values. Initially the matrix is empty. The active blocks form a compact
prefix ending at `offsets[end]-1`. The remainder is spare capacity. Use a
[`BSRTripletWorkspace`](@ref) to assemble changing sparsity patterns in place
or [`bsr_compress`](@ref) to obtain an ordinary, exactly sized `BSRMatrix`.
"""
struct BSRBuffer{B,I<:AbstractVector{Int32},V<:AbstractVector{B}} <: _BlockRows{B}
    nrow::Int
    ncol::Int
    offsets::I
    columns::I
    values::V
end

function BSRBuffer(nrow::Integer, ncol::Integer, storage::AbstractVector)
    _check_block_type(eltype(storage))
    Base.require_one_based_indexing(storage)
    _check_device(storage)
    _check_writable(storage)
    0 <= nrow < typemax(Int32) && 0 <= ncol < typemax(Int32) &&
        length(storage) < typemax(Int32) || throw(ArgumentError("BSR dimensions must fit Int32"))
    offsets = fill!(similar(storage, Int32, Int(nrow)+1), Int32(1))
    columns = similar(storage, Int32, length(storage))
    return BSRBuffer(Int(nrow), Int(ncol), offsets, columns, storage)
end

Adapt.@adapt_structure BSRMatrix
Adapt.@adapt_structure BSRBuffer
_buffers(a::_BlockRows) = (a.offsets, a.columns, a.values)
get_backend(a::_BlockRows) = get_backend(a.values)
Base.size(a::_BlockRows) = (a.nrow, a.ncol)
Base.size(a::_BlockRows, d::Integer) = d == 1 ? a.nrow : d == 2 ? a.ncol : 1
Base.eltype(::Type{<:_BlockRows{B}}) where {B} = B
"""Count active blocks, including explicit zeros. Reading a buffer count synchronizes."""
bsr_nnz(a::BSRMatrix) = length(a.values)
bsr_nnz(a::BSRBuffer) = Int(_last_scalar(a.offsets))-1
"""Number of blocks that fit in the reserved storage without reallocation."""
bsr_capacity(a::_BlockRows) = length(a.values)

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
function bsr_get_diag(a::_BlockRows; sync=false, stream=nothing,
    tape::Union{Nothing,Tape}=_current_tape())
    return _with_stream(get_backend(a), stream) do
        dest = similar(a.values, min(size(a)...))
        args = (dest, a.values)
        tape === nothing || _validate_tape_args(tape, args)
        launch!(_extract_diag!, dest, a; sync, tape=nothing)
        if tape !== nothing
            saved = _save_pattern(a)
            _commit!(tape, _RecordedDiagonal(dest, saved), args)
        end
        return dest
    end
end

@inline function _bsr_row(a, x, i, offset, ::Type{Y}) where {Y}
    accum = zero(Y)
    @inbounds for j in a.offsets[i]:(a.offsets[i+1]-1)
        accum += _block_mul(a.values[j], x[offset+a.columns[j]])
    end
    return accum
end

@inline function _write_mv!(y, i, v, alpha, beta)
    # A freshly allocated y may contain NaNs. Do not read it if beta=0.
    @inbounds y[i] = iszero(beta) ? alpha*v : alpha*v + beta*y[i]
end

@kernel function _bsr_mv!(y, a, x, alpha, beta, first_rhs)
    t = @index(Global, Linear)
    batch, row = ndims(y) == 1 ? (0, t-1) : divrem(t-1, a.nrow)
    col, i = batch+first_rhs, row+1
    v = iszero(alpha) ? zero(eltype(y)) : _bsr_row(a, x, i, col*a.ncol, eltype(y))
    _write_mv!(y, i+col*a.nrow, v, alpha, beta)
end

@inline function _mv_group(accum, block, x, j, start)
    return ntuple(Val(4)) do q
        @inbounds start+q <= size(x, 2) ?
            accum[q] + _block_mul(block, x[j, start+q]) : accum[q]
    end
end

# Read each sparse block once for four adjacent right-hand sides. Keep the
# last group masked, so the batch never needs padding or transpose buffers.
@kernel function _bsr_mv_columns!(y, a, x, alpha, beta)
    t = @index(Global, Linear)
    group, row = divrem(t-1, a.nrow)
    i, start = row+1, 4group
    accum = ntuple(_ -> zero(eltype(y)), Val(4))
    @inbounds begin
        if !iszero(alpha)
            for k in a.offsets[i]:(a.offsets[i+1]-1)
                block, j = a.values[k], a.columns[k]
                accum = _mv_group(accum, block, x, j, start)
            end
        end
        for q in 1:4
            start+q <= size(y, 2) && _write_mv!(y, i+(start+q-1)*a.nrow, accum[q], alpha, beta)
        end
    end
end

function _run_mv!(y, a, x, alpha, beta, algorithm, workgroupsize)
    if algorithm == :loop
        for k in 1:size(x, 2)
            launch!(_bsr_mv!, y, a, x, alpha, beta, k-1;
                ndrange=a.nrow, workgroupsize, tape=nothing)
        end
    elseif algorithm == :columns && ndims(x) == 2
        launch!(_bsr_mv_columns!, y, a, x, alpha, beta;
            ndrange=a.nrow*cld(size(x, 2), 4), workgroupsize, tape=nothing)
    else
        launch!(_bsr_mv!, y, a, x, alpha, beta, 0; workgroupsize, tape=nothing)
    end
    return y
end

@kernel function _mv_scale!(y, beta)
    i = @index(Global, Linear)
    @inbounds y[i] = iszero(beta) ? zero(eltype(y)) : beta*y[i]
end

function _scale_mv!(y, beta, workgroupsize=256)
    isone(beta) || launch!(_mv_scale!, y, beta; workgroupsize, tape=nothing)
    return y
end

# Accumulate directly from the original rows. Unlike forming a reusable
# transpose, this needs no auxiliary sparse storage. Different workers
# can reach the same destination, so additions are atomic per component.
@kernel function _tmv_scatter!(flat, a, x, alpha, first, lanes::Val{N}) where {N}
    t = @index(Global, Linear)
    group, row = divrem(t-1, a.nrow)
    i, start = row+1, first+group*N
    @inbounds for k in a.offsets[i]:(a.offsets[i+1]-1)
        j, block = a.columns[k], transpose(a.values[k])
        for q in 0:(N-1)
            col = start+q
            if col < size(x, 2)
                value = _block_mul(block, x[i+col*a.nrow])
                _scatter_add!(flat, j+col*a.ncol, alpha*value)
            end
        end
    end
end

function _run_tmv!(y, a, x, alpha, beta, algorithm, workgroupsize)
    _scale_mv!(y, beta, workgroupsize)
    (iszero(alpha) || isempty(y)) && return y
    flat = _scatter_storage(typeof(alpha), y)
    if algorithm == :loop
        for j in 1:size(x, 2)
            launch!(_tmv_scatter!, flat, a, x, alpha, j-1, Val(1);
                ndrange=a.nrow, workgroupsize, tape=nothing)
        end
    elseif algorithm == :columns && ndims(x) == 2
        launch!(_tmv_scatter!, flat, a, x, alpha, 0, Val(4);
            ndrange=a.nrow*cld(size(x, 2), 4), workgroupsize, tape=nothing)
    else
        launch!(_tmv_scatter!, flat, a, x, alpha, 0, Val(1);
            ndrange=length(x), workgroupsize, tape=nothing)
    end
    return y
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
    bsr_mv!(y, A, x; alpha=1, beta=0, transpose=false, work_buffer=nothing,
            algorithm=:auto, sync=false, tape=...)

Compute y = alpha*A*x + beta*y for a vector or for a matrix with one
right-hand side per column. Matrix blocks use matching packed vectors.
Set `transpose=true` to multiply by the transpose with atomic additions.
For exact in-place multiplication supply a disjoint `work_buffer` with
the same shape and element type as x. Other overlaps are rejected.
The default `:rows` strategy uses one
worker per output element. Select `:columns` to share each block across
up to four columns or `:loop` for one launch per right-hand side.
Tape derivatives cover x, the initial y and A.values, holding the sparsity
pattern fixed. Reverse replay uses atomic additions for shared columns.
"""
function bsr_mv!(y::AbstractVecOrMat, a::_BlockRows{B}, x::AbstractVecOrMat;
    alpha::Real=1, beta::Real=0, transpose::Bool=false, work_buffer::Union{Nothing,AbstractVecOrMat}=nothing,
    algorithm::Symbol=:auto, workgroupsize=256, sync=false, stream=nothing,
    tape::Union{Nothing,Tape}=_current_tape()) where {B}
    Base.require_one_based_indexing(x, y)
    rows, cols = transpose ? (a.ncol, a.nrow) : size(a)
    size(x, 1) == cols && size(y, 1) == rows &&
        ndims(x) == ndims(y) && size(x, 2) == size(y, 2) ||
        throw(DimensionMismatch("incompatible sparse product or batch dimensions"))
    algorithm in (:auto, :loop, :rows, :columns) ||
        throw(ArgumentError("algorithm must be :auto, :loop, :rows or :columns"))
    _check_writable(y)
    return _with_stream(get_backend(y), stream) do
        _check_backend(get_backend(y), y, a, x, work_buffer)
        (eltype(y), eltype(x)) == (transpose ? reverse(_mv_types(B)) : _mv_types(B)) ||
            throw(ArgumentError("vector element types do not match matrix blocks"))
        if y === x && work_buffer !== nothing
            Base.require_one_based_indexing(work_buffer)
            size(work_buffer) == size(x) || throw(DimensionMismatch("work buffer shape must match x"))
            eltype(work_buffer) == eltype(x) || throw(ArgumentError("work buffer type must match x"))
            _check_writable(work_buffer)
            _check_two_outputs(y, work_buffer, a)
            if tape !== nothing
                for other in keys(tape.buffers)
                    _check_noalias(work_buffer, other)
                end
            end
        else
            _check_noalias(y, a, x)
        end
        T = _scalar_type(B)
        if tape !== nothing
            args = y === x ? (y, a.values) : (y, a.values, x)
            _validate_tape_args(tape, args)
            entry = _RecordedMV(y, a.values, x, copy(a), copy(x), T(alpha), T(beta), transpose)
        end
        input = x
        if y === x && work_buffer !== nothing && !iszero(T(alpha))
            _copy_seed!(work_buffer, x)
            input = work_buffer
        end
        run = transpose ? _run_tmv! : _run_mv!
        run(y, a, input, T(alpha), T(beta), algorithm, workgroupsize)
        sync && synchronize(get_backend(y))
        tape === nothing || _commit!(tape, entry, args)
        return y
    end
end

LinearAlgebra.mul!(y::AbstractVecOrMat, a::_BlockRows, x::AbstractVecOrMat) = bsr_mv!(y, a, x)
LinearAlgebra.mul!(y::AbstractVecOrMat, a::_BlockRows, x::AbstractVecOrMat, alpha::Real, beta::Real) =
    bsr_mv!(y, a, x; alpha, beta)
function Base.:*(a::_BlockRows{B}, x::AbstractVecOrMat) where {B}
    Y, _ = _mv_types(B)
    return bsr_mv!(similar(x, Y, (a.nrow, Base.tail(size(x))...)), a, x)
end

function _scale_values!(values, alpha)
    if iszero(alpha)
        fill!(values, zero(eltype(values)))
    elseif !isone(alpha)
        values .*= alpha
    end
    return values
end

"""Scale the stored blocks of A in place without modifying its sparsity pattern."""
function bsr_scale!(a::_BlockRows{B}, alpha::Real; sync=false, stream=nothing,
    tape::Union{Nothing,Tape}=_current_tape()) where {B}
    backend = get_backend(a)
    _check_backend(backend, a)
    _check_writable(a.values)
    scale = _scalar_type(B)(alpha)
    return _with_stream(backend, stream) do
        tape === nothing || _validate_tape_args(tape, (a.values,))
        _scale_values!(a.values, scale)
        sync && synchronize(backend)
        tape === nothing || _commit!(tape, _RecordedScale(a.values, scale), (a.values,))
        return a
    end
end
