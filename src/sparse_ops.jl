"""Return a one-based storage position, or zero for an absent block."""
@inline function bsr_block_index(a::_BlockRows, row::Integer, col::Integer)
    (1 <= row <= a.nrow && 1 <= col <= a.ncol) || return 0
    @inbounds begin
        lo, hi = Int(a.offsets[row]), Int(a.offsets[row+1])-1
        while lo <= hi
            mid = lo + ((hi-lo) >> 1)
            c = a.columns[mid]
            if c == col
                return mid
            elseif c < col
                lo = mid + 1
            else
                hi = mid - 1
            end
        end
    end
    return 0
end

"""Map a one-based stored block index to its block row. Invalid positions return zero."""
@inline function bsr_row_index(a::_BlockRows, index::Integer)
    1 <= index <= bsr_capacity(a) || return 0
    a isa BSRBuffer && index >= (@inbounds a.offsets[end]) && return 0
    lo, hi = 1, a.nrow
    @inbounds while lo < hi
        mid = lo + ((hi-lo) >> 1)
        if a.offsets[mid+1] <= index
            lo = mid + 1
        else
            hi = mid
        end
    end
    return lo
end

Base.@propagate_inbounds function Base.getindex(a::_BlockRows{B}, row::Integer, col::Integer) where {B}
    @boundscheck (1 <= row <= a.nrow && 1 <= col <= a.ncol) || throw(BoundsError(a, (row, col)))
    i = bsr_block_index(a, row, col)
    return i == 0 ? zero(B) : (@inbounds a.values[i])
end

Base.copy(a::BSRMatrix) = BSRMatrix(a.nrow, a.ncol, copy(a.offsets), copy(a.columns), copy(a.values))
Base.copy(a::BSRBuffer) = BSRBuffer(a.nrow, a.ncol, copy(a.offsets), copy(a.columns), copy(a.values))

# A sorted merge for the sum. A first pass counts the needed columns. The
# second writes exactly that many entries after an exclusive prefix sum.
@inline function _enumerate_columns!(columns, start, a, b, i, ::Val{false})
    @inbounds begin
        p, pa = a.offsets[i], a.offsets[i+1]
        q, qb = b.offsets[i], b.offsets[i+1]
        k = 0
        while p < pa || q < qb
            x = p < pa ? a.columns[p] : typemax(Int32)
            y = q < qb ? b.columns[q] : typemax(Int32)
            if columns !== nothing
                columns[start+k] = min(x, y)
            end
            p += Int32(x <= y)
            q += Int32(y <= x)
            k += 1
        end
        return k
    end
end

# Merge all rows of b selected by the current row of a. Repeated searches
# trade work for a bounded workspace, even with large symbolic fill-in.
@inline function _enumerate_columns!(columns, start, a, b, i, ::Val{true})
    k, previous = 0, Int32(0)
    @inbounds while true
        next = typemax(Int32)
        for p in a.offsets[i]:(a.offsets[i+1]-1)
            row = a.columns[p]
            stop = b.offsets[row+1]
            q = lower_bound(b.columns, previous+Int32(1), b.offsets[row], stop)
            if q < stop
                next = min(next, b.columns[q])
            end
        end
        next == typemax(Int32) && break
        if columns !== nothing
            columns[start+k] = next
        end
        previous = next
        k += 1
    end
    return k
end

@kernel function _symbolic_rows!(offsets, columns, a, b, operation)
    i = @index(Global, Linear)
    @inbounds begin
        start = columns === nothing ? 1 : Int(offsets[i])
        count = _enumerate_columns!(columns, start, a, b, i, operation)
        if columns === nothing
            offsets[i+1] = count
        end
    end
end

function _symbolic_pattern(prototype, rows, a, b, operation)
    sizes = fill!(similar(prototype, Int64, rows+1), 1)
    launch!(_symbolic_rows!, sizes, nothing, a, b, operation; ndrange=rows, tape=nothing)
    array_scan!(sizes, sizes; tape=nothing)
    nnz = Int(_last_scalar(sizes))-1
    nnz < typemax(Int32) || throw(ArgumentError("too many blocks for Int32 offsets"))
    offsets, columns = Int32.(sizes), similar(prototype, Int32, nnz)
    launch!(_symbolic_rows!, offsets, columns, a, b, operation; ndrange=rows, tape=nothing)
    return offsets, columns
end

function _device_pattern(a, b, ::Type{B}, multiply) where {B}
    offsets, columns = _symbolic_pattern(a.offsets, a.nrow, a, b, Val(multiply))
    return BSRMatrix(a.nrow, b.ncol, offsets, columns, similar(a.values, B, length(columns)))
end

function _bsr_pattern(a, b, ::Type{B}, multiply) where {B}
    _check_backend(get_backend(a), a, b)
    get_backend(a) isa CPU || return _device_pattern(a, b, B, multiply)
    oa, ca = _host_vector(a.offsets), _host_vector(a.columns)
    ob, cb = _host_vector(b.offsets), _host_vector(b.columns)
    offsets = Vector{Int32}(undef, a.nrow+1)
    columns = Int32[]
    row = Set{Int32}()
    offsets[1] = 1
    for i in 1:a.nrow
        empty!(row)
        if multiply
            for k in oa[i]:(oa[i+1]-1)
                j = ca[k]
                union!(row, view(cb, ob[j]:(ob[j+1]-1)))
            end
        else
            union!(row, view(ca, oa[i]:(oa[i+1]-1)))
            union!(row, view(cb, ob[i]:(ob[i+1]-1)))
        end
        append!(columns, row)
        length(columns) < typemax(Int32) || throw(ArgumentError("too many blocks for Int32 offsets"))
        sort!(view(columns, offsets[i]:length(columns)))
        offsets[i+1] = length(columns)+1
    end
    return BSRMatrix(a.nrow, b.ncol, _copy_like(a.offsets, offsets), _copy_like(a.columns, columns),
        similar(a.values, B, length(columns)))
end

function _check_pattern_output(out, a, b, T)
    _check_backend(get_backend(out), out, a, b)
    _check_noalias(out.values, a, b)
    _check_writable(out.values)
    size(out) == (a.nrow, b.ncol) || throw(DimensionMismatch("incompatible sparse output dimensions"))
    eltype(out) == T || throw(ArgumentError("incompatible sparse output block type"))
end

function _sum_block_type(a, b)
    size(a) == size(b) || throw(DimensionMismatch("incompatible sparse sum dimensions"))
    eltype(a) == eltype(b) || throw(ArgumentError("sparse sum requires identical block types"))
    return eltype(a)
end

function _product_block_type(a::_BlockRows{A}, b::_BlockRows{B}) where {A,B}
    a.ncol == b.nrow && _block_shape(A)[2] == _block_shape(B)[1] ||
        throw(DimensionMismatch("incompatible sparse product dimensions"))
    _scalar_type(A) == _scalar_type(B) || throw(ArgumentError("sparse matrix precisions differ"))
    return typeof(zero(A)*zero(B))
end

@kernel function _bsr_axpy!(values, out, a, b, alpha, beta, status)
    k = @index(Global, Linear)
    @inbounds if _pattern_ready(status)
        i = bsr_row_index(out, k)
        if i != 0
            j = out.columns[k]
            x = iszero(alpha) ? zero(eltype(values)) : alpha*a[i, j]
            y = iszero(beta) ? zero(eltype(values)) : beta*b[i, j]
            values[k] = x+y
        else
            values[k] = zero(eltype(values))
        end
    end
end

"""
    bsr_axpy(a, b; alpha=1, beta=1, sync=false)

Return a new matrix for alpha*a + beta*b with the union of both sparsity
patterns. On devices the host reads back a single output block count.
"""
function bsr_axpy(a::_BlockRows, b::_BlockRows; stream=nothing, kwargs...)
    return _with_stream(get_backend(a), stream) do
        out = _bsr_pattern(a, b, _sum_block_type(a, b), false)
        bsr_axpy!(out, a, b; kwargs...)
    end
end

"""
    bsr_axpy!(out, a, b; alpha=1, beta=1)
    bsr_axpy!(out::BSRBuffer, workspace, a, b; alpha=1, beta=1, check=true)

Write alpha*a + beta*b at the blocks present in out. With a
[`BSRPatternWorkspace`](@ref), replace the output pattern with the union
of the input patterns first. Use `check=false` for CUDA graph capture.
Tape replay uses the patterns in effect during recording.
"""
bsr_axpy!(out::_BlockRows, a::_BlockRows, b::_BlockRows; kwargs...) =
    _sparse_sum!(out, nothing, a, b; kwargs...)

function _sparse_sum!(out, w, a, b; alpha::Real=1, beta::Real=1, check::Bool=true,
    sync=false, stream=nothing, tape::Union{Nothing,Tape}=_current_tape())
    B = _sum_block_type(a, b)
    return _with_stream(get_backend(out), stream) do
        _check_pattern_output(out, a, b, B)
        T = _scalar_type(B)
        x, y = T(alpha), T(beta)
        args = _sparse_args(out, a, b)
        tape === nothing || _validate_tape_args(tape, args)
        status = _pattern_update!(out, w, a, b, Val(false), check, tape)
        launch!(_bsr_axpy!, out.values, out, a, b, x, y, status; sync, tape=nothing)
        if tape !== nothing
            c, left, right = _save_patterns(out, a, b)
            _commit!(tape, _RecordedSparseSum(c, left, right, x, y), args)
        end
        return out
    end
end

@kernel function _bsr_mm!(values, out, a, b, alpha, beta, status)
    k = @index(Global, Linear)
    @inbounds if _pattern_ready(status)
        i = bsr_row_index(out, k)
        value = zero(eltype(values))
        if i != 0 && !iszero(alpha)
            j = out.columns[k]
            for p in a.offsets[i]:(a.offsets[i+1]-1)
                q = bsr_block_index(b, a.columns[p], j)
                if q != 0
                    value += a.values[p]*b.values[q]
                end
            end
            value *= alpha
        end
        values[k] = i == 0 || iszero(beta) ? value : value + beta*values[k]
    end
end

"""Return a new sparse matrix for alpha*a*b, retaining structural zeros."""
function bsr_mm(a::_BlockRows, b::_BlockRows; alpha::Real=1, sync=false, stream=nothing,
    tape::Union{Nothing,Tape}=_current_tape())
    return _with_stream(get_backend(a), stream) do
        out = _bsr_pattern(a, b, _product_block_type(a, b), true)
        bsr_mm!(out, a, b; alpha, sync, tape)
    end
end

"""
    bsr_mm!(out, a, b; alpha=1, beta=0)
    bsr_mm!(out::BSRBuffer, workspace, a, b; alpha=1, check=true)

Evaluate alpha*a*b + beta*out only at the stored blocks of out. Obtain the
full product pattern with `bsr_mm` before reusing it for changing values.
Tape derivatives cover both input value arrays and the initial output.
With a [`BSRPatternWorkspace`](@ref) compute the full product pattern
in the existing storage on every call. This form requires `beta=0`.
For CUDA graph capture use `check=false` and inspect the workspace status.
"""
bsr_mm!(out::_BlockRows, a::_BlockRows, b::_BlockRows; kwargs...) =
    _sparse_product!(out, nothing, a, b; kwargs...)

function _sparse_product!(out, w, a, b; alpha::Real=1, beta::Real=0, check::Bool=true,
    sync=false, stream=nothing, tape::Union{Nothing,Tape}=_current_tape())
    w === nothing || iszero(beta) || throw(ArgumentError("a changing product pattern requires beta=0"))
    B = _product_block_type(a, b)
    return _with_stream(get_backend(out), stream) do
        _check_pattern_output(out, a, b, B)
        T = _scalar_type(B)
        x, y = T(alpha), T(beta)
        args = _sparse_args(out, a, b)
        tape === nothing || _validate_tape_args(tape, args)
        status = _pattern_update!(out, w, a, b, Val(true), check, tape)
        launch!(_bsr_mm!, out.values, out, a, b, x, y, status; sync, tape=nothing)
        if tape !== nothing
            _record_sparse_product!(tape, out, a, b, x, y, args)
        end
        return out
    end
end

Base.:+(a::_BlockRows, b::_BlockRows) = bsr_axpy(a, b)
Base.:-(a::_BlockRows, b::_BlockRows) = bsr_axpy(a, b; beta=-1)
Base.:*(a::_BlockRows, b::_BlockRows) = bsr_mm(a, b)
