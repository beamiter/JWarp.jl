"""
    BSRTripletWorkspace(out::BSRBuffer, capacity::Integer)

Reserve space for up to `capacity` input triplets. The workspace holds row
counts, sort keys, prefix sums and a two-element `status` on the backend
of `out`. A call to [`bsr_set_from_triplets!`](@ref) can change all indices
and values while keeping every storage address fixed. Serialize operations
sharing this workspace.
"""
struct BSRTripletWorkspace{I,K,S}
    nrow::Int
    starts::I
    compact::I
    keys::K
    scan::S
    status::I
end

function BSRTripletWorkspace(out::BSRBuffer, capacity::Integer)
    0 <= capacity < typemax(Int32) || throw(ArgumentError("triplet capacity must fit Int32"))
    _check_backend(get_backend(out), out)
    starts = similar(out.offsets)
    keys = similar(starts, UInt64, Int(capacity))
    status = fill!(similar(starts, 2), 0)
    return BSRTripletWorkspace(out.nrow, starts, similar(starts), keys, _ScanWorkspace(starts), status)
end
get_backend(w::BSRTripletWorkspace) = get_backend(w.keys)
_buffers(w::BSRTripletWorkspace) = (w.starts, w.compact, w.keys, w.status, _buffers(w.scan)...)

# Keys store the column in the high word and the original triplet number
# in the low word. Sorting each bucket thus restores input order within a
# duplicate run regardless of the ordering of the integer atomic scatters.
@inline _triplet_count(n::Integer) = Int(n)
@inline _triplet_count(n::AbstractVector) = @inbounds Int(n[1])

@kernel function _bucket_sizes!(starts, status, rows, cols, count, m, n, base)
    t = @index(Global, Linear)
    len = _triplet_count(count)
    @inbounds begin
        t == 1 && (starts[1] = 1)
        if !(0 <= len <= length(rows))
            t == 1 && (status[1] = -1)
        elseif t <= len
            i, j = rows[t], cols[t]
            if base <= i < base+m && base <= j < base+n
                atomic_add!(starts, Int(i)-base+2, Int32(1))
            else
                atomic_add!(status, 1, Int32(1))
            end
        end
    end
end

@kernel function _bucket_scatter!(keys, cursor, status, rows, cols, count, base)
    t = @index(Global, Linear)
    @inbounds if status[1] == 0 && t <= _triplet_count(count)
        row = Int(rows[t])-base+1
        col = Int(cols[t])-base+1
        pos = atomic_add!(cursor, row, Int32(1))
        keys[pos] = (UInt64(col) << 32) | UInt64(t)
    end
end

# Short rows use insertion sort. On a skewed input, a heap gives a bound
# of O(k log k) for a bucket of k entries, with no additional scratch.
@inline function _bucket_sift!(keys, offset, root, n)
    @inbounds begin
        key = keys[offset+root]
        while 2root <= n
            child = 2root
            if child < n && keys[offset+child+1] > keys[offset+child]
                child += 1
            end
            keys[offset+child] <= key && break
            keys[offset+root] = keys[offset+child]
            root = child
        end
        keys[offset+root] = key
    end
    return nothing
end

function _bucket_sort!(keys, start, stop)
    n = stop-start
    if n <= 16
        @inbounds for k in (start+1):(stop-1)
            key = keys[k]
            pos = k
            while pos > start && keys[pos-1] > key
                keys[pos] = keys[pos-1]
                pos -= 1
            end
            keys[pos] = key
        end
    else
        for root in (n÷2):-1:1
            _bucket_sift!(keys, start-1, root, n)
        end
        @inbounds for tail in n:-1:2
            keys[start], keys[start+tail-1] = keys[start+tail-1], keys[start]
            _bucket_sift!(keys, start-1, 1, tail-1)
        end
    end
    return nothing
end

@inline function _bucket_sum(keys, values, start, stop)
    @inbounds begin
        col = _key_high(keys[start])
        total = values[_key_low(keys[start])]
        k = start+1
        while k < stop && _key_high(keys[k]) == col
            total += values[_key_low(keys[k])]
            k += 1
        end
        return k, total
    end
end

@kernel function _bucket_unique!(compact, keys, starts, values, status, prune)
    i = @index(Global, Linear)
    @inbounds begin
        i == 1 && (compact[1] = 1)
        if i < length(compact)
            entries = 0
            if status[1] == 0
                k, stop = Int(starts[i]), Int(starts[i+1])
                _bucket_sort!(keys, k, stop)
                if prune
                    while k < stop
                        k, total = _bucket_sum(keys, values, k, stop)
                        entries += !iszero(total)
                    end
                else
                    prev = Int32(0)
                    while k < stop
                        col = _key_high(keys[k])
                        entries += col != prev
                        prev = col
                        k += 1
                    end
                end
            end
            compact[i+1] = entries
        end
    end
end

@kernel function _bucket_publish!(dest, columns, offsets, starts, compact, keys, values,
    status, prune, saved)
    i = @index(Global, Linear)
    @inbounds begin
        needed = compact[end]-1
        i == 1 && (status[2] = needed)
        if status[1] == 0 && needed <= length(dest)
            if i <= length(offsets)
                offsets[i] = compact[i]
            end
            if i < length(offsets)
                k, stop, pos = Int(starts[i]), Int(starts[i+1]), Int(compact[i])
                while k < stop
                    first = k
                    k, total = _bucket_sum(keys, values, k, stop)
                    if !prune || !iszero(total)
                        columns[pos] = _key_high(keys[first])
                        dest[pos] = total
                        if saved !== nothing
                            for q in first:(k-1)
                                saved.permutation[q] = _key_low(keys[q])
                            end
                            saved.groups[pos] = Int32(first):Int32(k-1)
                        end
                        pos += 1
                    end
                end
            end
            # Clear inactive entries as well. A reused value buffer must not
            # propagate stale contributions through a later tape replay.
            if needed < i <= length(dest)
                columns[i] = 0
                dest[i] = zero(eltype(dest))
                if saved !== nothing
                    saved.groups[i] = Int32(1):Int32(0)
                end
            end
        end
    end
end

function _check_bucket_capacity(out, w, n)
    n <= length(w.keys) || throw(DimensionMismatch("input exceeds triplet workspace capacity"))
    w.nrow == out.nrow && length(w.starts) == length(w.compact) == length(out.offsets) == out.nrow+1 &&
        length(out.columns) == length(out.values) && length(w.status) == 2 ||
        throw(DimensionMismatch("incompatible BSR buffer or workspace"))
    return nothing
end

function _check_bucket_input(out, w, rows, cols, values, count, base)
    base in (0, 1) || throw(ArgumentError("index_base must be zero or one"))
    n = length(rows)
    _check_lengths(n, rows, cols, values)
    _check_bucket_capacity(out, w, n)
    if count isa Integer
        !(count isa Bool) && 0 <= count <= n ||
            throw(ArgumentError("count must be an integer within the input arrays"))
    else
        count isa AbstractVector{<:Union{Int32,Int64}} ||
            throw(ArgumentError("count must be an integer or a one-element integer vector"))
        _check_lengths(1, count)
    end
    _check_backend(get_backend(out), out, w, rows, cols, values, count)
    _check_two_outputs(out, w, rows, cols, values, count)
    return nothing
end

function _bucket_record(tape, args, w, n, check)
    tape === nothing && return nothing
    check || throw(ArgumentError("recording a sparse buffer update requires check=true"))
    _validate_tape_args(tape, args)
    return (; permutation=similar(w.starts, n),
        groups=similar(w.starts, UnitRange{Int32}, length(first(args))))
end

function _check_bucket_status(out, w)
    invalid, needed = Array(w.status)
    invalid == 0 || throw(ArgumentError("invalid active count or triplet indices"))
    needed <= bsr_capacity(out) ||
        throw(DimensionMismatch("insufficient output capacity for $needed stored blocks"))
    return nothing
end

"""
    bsr_set_from_triplets!(out, workspace, rows, cols, values;
        count=length(rows), index_base=1, drop_zeros=false, check=true,
        stream=nothing, sync=false, tape=...)

Replace the active rows of a [`BSRBuffer`](@ref). `count` may be a host
integer or a one-element Int32 or Int64 vector on the same backend. Only
this prefix of the triplets is consumed. Equal coordinates are added in
input order. `drop_zeros=true` removes exactly zero sums.

Invalid indices, a bad device count or insufficient output capacity leave
the previous matrix intact. By default this reads back the two-element
`workspace.status` and throws on failure. For graph capture use `check=false`
and inspect the status after replay. Its first entry counts invalid indices
(-1 for an invalid count), and its second entry gives the required output
capacity for a valid input. Recording requires a checked call. Derivatives
use the groups selected in that call, even if a later call reuses the buffer.
"""
function bsr_set_from_triplets!(out::BSRBuffer{B}, w::BSRTripletWorkspace,
    rows::AbstractVector{<:Integer}, cols::AbstractVector{<:Integer}, values::AbstractVector{B};
    count=length(rows), index_base::Integer=1, drop_zeros::Bool=false, check::Bool=true,
    stream=nothing, sync=false, tape::Union{Nothing,Tape}=_current_tape()) where {B}
    return _with_stream(get_backend(out), stream) do
        _check_bucket_input(out, w, rows, cols, values, count, index_base)
        args = (out.values, values)
        saved = _bucket_record(tape, args, w, length(rows), check)
        base = Int(index_base)
        len = count isa Integer ? Int(count) : count
        fill!(w.status, 0)
        fill!(w.starts, 0)
        launch!(_bucket_sizes!, w.starts, w.status, rows, cols, len, out.nrow, out.ncol, base;
            ndrange=max(1, length(rows)), tape=nothing)
        _scan_inclusive!(w.starts, w.scan)
        copyto!(w.compact, w.starts)
        launch!(_bucket_scatter!, w.keys, w.compact, w.status, rows, cols, len, base;
            ndrange=length(rows), tape=nothing)
        launch!(_bucket_unique!, w.compact, w.keys, w.starts, values, w.status, drop_zeros;
            ndrange=max(1, out.nrow), tape=nothing)
        _scan_inclusive!(w.compact, w.scan)
        launch!(_bucket_publish!, out.values, out.columns, out.offsets, w.starts, w.compact,
            w.keys, values, w.status, drop_zeros, saved;
            ndrange=max(out.nrow+1, bsr_capacity(out)), sync, tape=nothing)
        check && _check_bucket_status(out, w)
        tape === nothing || _commit!(tape, _RecordedTriplets(out.values, values, saved, Val(false)), args)
        return out
    end
end

@kernel function _bsr_keep!(ids, a, prune)
    k = @index(Global, Linear)
    @inbounds ids[k] = k < a.offsets[end] && (!prune || !iszero(a.values[k]))
end

@kernel function _bsr_select_columns!(columns, map, order, a, ids)
    k = @index(Global, Linear)
    @inbounds if ids[k] != (k == 1 ? 0 : ids[k-1])
        pos = ids[k]
        columns[pos] = a.columns[k]
        map[pos] = k
        order[pos] = pos
    end
end

"""
    bsr_compress(A; prune_numerical_zeros=true, sync=false, stream=nothing, tape=...)

Return a compact `BSRMatrix` with new storage, optionally omitting exactly
zero blocks. A device count is read to size the output. This also converts
a [`BSRBuffer`](@ref) into an input for operations requiring fixed topology.
Gradients pass through retained blocks only.
"""
function bsr_compress(a::_BlockRows; prune_numerical_zeros::Bool=true,
    sync=false, stream=nothing, tape::Union{Nothing,Tape}=_current_tape())
    backend = get_backend(a)
    _check_backend(backend, a)
    return _with_stream(backend, stream) do
        ids = similar(a.columns)
        launch!(_bsr_keep!, ids, a, prune_numerical_zeros; tape=nothing)
        array_scan!(ids, ids; tape=nothing)
        nnz = isempty(ids) ? 0 : Int(_last_scalar(ids))
        offsets = similar(a.offsets)
        launch!(_compact_offsets!, offsets, a.offsets, ids; tape=nothing)
        columns = similar(a.columns, nnz)
        map, order = similar(columns), similar(columns)
        launch!(_bsr_select_columns!, columns, map, order, a, ids;
            ndrange=length(ids), tape=nothing)
        # Filtering preserves input order, so the permutation is the identity.
        plan = IndexPlan(bsr_capacity(a), map, order)
        values = similar(a.values, nnz)
        array_gather!(values, a.values, plan; sync, tape)
        return BSRMatrix(a.nrow, a.ncol, offsets, columns, values)
    end
end
