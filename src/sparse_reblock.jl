# Reblocking keeps a destination block whenever it overlaps a stored
# source block, even if the overlap consists entirely of numerical zeros.
struct _Reblock{R,C} end

function _reblock_size(a, rows, cols)
    r, c = _block_shape(eltype(a))
    for (old, new) in ((r, rows), (c, cols))
        (old % new == 0 || new % old == 0) ||
            throw(DimensionMismatch("source and destination block dimensions must divide one another"))
    end
    m, rm = divrem(a.nrow*r, rows)
    n, rn = divrem(a.ncol*c, cols)
    iszero(rm) && iszero(rn) || throw(DimensionMismatch("block shape must divide the scalar matrix size"))
    max(m,n) < typemax(Int32) || throw(ArgumentError("too many destination rows or columns"))
    return m, n
end

function _copy_type(shape, T)
    T in (Float32, Float64) || throw(ArgumentError("scalar_type must be Float32 or Float64"))
    shape isa Tuple{Integer,Integer} || throw(ArgumentError("block_shape must be a pair of integers"))
    all(x -> x in (1,2,3,4,6), shape) || throw(ArgumentError("supported block dimensions are 1, 2, 3, 4 and 6"))
    r, c = Int.(shape)
    return (r,c) == (1,1) ? T : StaticArrays.SMatrix{r,c,T,r*c}
end

# Merge the ordered source rows that overlap one destination row. At
# most six cursors are live, and each source entry advances one cursor.
@inline function _advance_reblock(cursors, ends, columns, last, ::Val{N}) where {N}
    return ntuple(Val(N)) do q
        k = cursors[q]
        @inbounds while k < ends[q] && columns[k] <= last
            k += Int32(1)
        end
        k
    end
end

@inline function _enumerate_columns!(columns, start, a, b, i, ::_Reblock{R,C}) where {R,C}
    p, q = _block_shape(eltype(a))
    rows, merge_cols, split_cols = cld(R,p), cld(C,q), cld(q,C)
    r = ((i-1)*R)÷p
    cursors = ntuple(s -> (@inbounds a.offsets[r+s]), Val(rows))
    ends = ntuple(s -> (@inbounds a.offsets[r+s+1]), Val(rows))
    count = 0
    @inbounds while true
        next = typemax(Int32)
        for k in 1:rows
            if cursors[k] < ends[k]
                next = min(next, a.columns[cursors[k]])
            end
        end
        next == typemax(Int32) && break
        group = (Int(next)-1)÷merge_cols
        if columns !== nothing
            for j in 1:split_cols
                columns[start+count+j-1] = Int32(group*split_cols+j)
            end
        end
        count += split_cols
        cursors = _advance_reblock(cursors, ends, a.columns, (group+1)*merge_cols, Val(rows))
    end
    return count
end

@inline _block_component(v::AbstractFloat, i, j) = v
@inline _block_component(v::StaticArrays.StaticMatrix, i, j) = @inbounds v[i,j]

# Gather each intersecting source block once. Missing blocks contribute
# zeros. Both the block layout and the scalar indices are column-major.
@inline function _reblocked_value(::Type{B}, a, row, col) where {B}
    p, q = _block_shape(eltype(a))
    r, c = _block_shape(B)
    T = _scalar_type(B)
    first_row, u = divrem((row-1)*r, p)
    first_col, v = divrem((Int(col)-1)*c, q)
    nr, nc = cld(r,p), cld(c,q)
    blocks = ntuple(Val(nr*nc)) do k
        j, i = divrem(k-1, nr)
        @inbounds a[first_row+i+1,first_col+j+1]
    end
    if B <: AbstractFloat
        return T(_block_component(first(blocks), u+1, v+1))
    end
    return B(ntuple(Val(r*c)) do k
        j, i = divrem(k-1, r)
        bi, ii = divrem(i+u, p)
        bj, jj = divrem(j+v, q)
        block = @inbounds blocks[bi+nr*bj+1]
        T(_block_component(block, ii+1, jj+1))
    end)
end

@kernel function _assign_blocks!(values, out, a, status, structure_only, accumulate)
    k = @index(Global, Linear)
    @inbounds if _pattern_ready(status)
        i = bsr_row_index(out, k)
        if i != 0 && !structure_only
            x = _reblocked_value(eltype(values), a, i, out.columns[k])
            values[k] = accumulate ? values[k]+x : x
        elseif !accumulate
            values[k] = zero(eltype(values))
        end
    end
end

struct _RecordedAssignment{C,A} <: _TapeEntry
    dest::C
    src::A
    structure_only::Bool
end
_saved_bytes(e::_RecordedAssignment) = _pattern_bytes(e.dest) + _pattern_bytes(e.src)

function _reverse_launch!(entry::_RecordedAssignment, adjoints)
    dy = _with_values(entry.dest, adjoints[entry.dest.values])
    if !entry.structure_only
        launch!(_assign_blocks!, adjoints[entry.src.values], entry.src, dy, nothing, false, true;
            tape=nothing)
    end
    fill!(dy.values, zero(eltype(dy)))
    return nothing
end
function _forward_launch!(entry::_RecordedAssignment, tangents)
    dx = _with_values(entry.src, tangents[entry.src.values])
    launch!(_assign_blocks!, tangents[entry.dest.values], entry.dest, dx, nothing,
        entry.structure_only, false; tape=nothing)
    return nothing
end

"""
    bsr_assign!(out, A; structure_only=false, stream=nothing, sync=false, tape=...)
    bsr_assign!(out::BSRBuffer, workspace, A; structure_only=false, check=true, ...)

Copy A into the current mask of out, converting block shape and precision.
Missing source coefficients become zeros. Pass a [`BSRPatternWorkspace`](@ref)
to replace the pattern with all destination blocks overlapping stored source
blocks. Insufficient capacity leaves the output unchanged. Use `check=false`
for graph capture. The scalar dimensions of both matrices must agree.

`structure_only=true` writes zeros to the output values. For a fixed mask
it therefore only clears values. Recording holds both patterns fixed.
"""
bsr_assign!(out::_BlockRows, a::_BlockRows; kwargs...) = _assign_sparse!(out, nothing, a; kwargs...)
bsr_assign!(out::BSRBuffer, w::BSRPatternWorkspace, a::_BlockRows; kwargs...) =
    _assign_sparse!(out, w, a; kwargs...)

function _assign_sparse!(out, w, a; structure_only::Bool=false, check::Bool=true,
    stream=nothing, sync=false, tape::Union{Nothing,Tape}=_current_tape())
    _check_block_type(eltype(out))
    r, c = _block_shape(eltype(out))
    size(out) == _reblock_size(a, r, c) || throw(DimensionMismatch("incompatible destination size"))
    backend = get_backend(out)
    _check_backend(backend, out, a)
    _check_writable(out.values)
    if w === nothing && out === a
        return bsr_scale!(out, structure_only ? 0 : 1; stream, sync, tape)
    end
    return _with_stream(backend, stream) do
        _check_noalias(out.values, a)
        args = out.values, a.values
        tape === nothing || _validate_tape_args(tape, args)
        status = _pattern_update!(out, w, a, nothing, _Reblock{r,c}(), check, tape)
        saved = tape === nothing ? nothing :
            _RecordedAssignment(_save_pattern(out), _save_pattern(a), structure_only)
        launch!(_assign_blocks!, out.values, out, a, status, structure_only, false; sync, tape=nothing)
        tape === nothing || _commit!(tape, saved, args)
        return out
    end
end

"""
    bsr_copy(A; scalar_type, block_shape, structure_only=false, stream=nothing, sync=false, tape=...)

Return a compact copy with optional Float32/Float64 conversion and new
block shape. Each new block dimension must divide the old dimension or
be a multiple of it, and divide the corresponding scalar dimension.
Each destination block overlapping a stored source block is retained.
Use `block_shape=(1,1)` to expand to scalar CSR. Use `structure_only=true`
to allocate zero values with the same structural pattern.
"""
function bsr_copy(a::_BlockRows; scalar_type=_scalar_type(eltype(a)),
    block_shape=_block_shape(eltype(a)), structure_only::Bool=false, stream=nothing,
    sync=false, tape::Union{Nothing,Tape}=_current_tape())
    B = _copy_type(block_shape, scalar_type)
    r, c = _block_shape(B)
    m, n = _reblock_size(a, r, c)
    backend = get_backend(a)
    _check_backend(backend, a)
    return _with_stream(backend, stream) do
        offsets, columns = if a isa BSRMatrix && (r,c) == _block_shape(eltype(a))
            copy(a.offsets), copy(a.columns)
        else
            _symbolic_pattern(a.offsets, m, a, nothing, _Reblock{r,c}())
        end
        out = BSRMatrix(m, n, offsets, columns, similar(a.values, B, length(columns)))
        return bsr_assign!(out, a; structure_only, sync, tape)
    end
end
