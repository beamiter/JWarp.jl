# Reuse the same row buckets for a transpose. Canonical source rows contain
# no duplicates, so the first prefix sum already gives the final offsets.
# A device flag allows a deferred inverse to build this topology exactly once.
@inline _bucket_active(::Nothing) = true
@inline _bucket_active(flag) = @inbounds !iszero(flag[1])

@kernel function _transpose_sizes!(starts, a, active)
    i = @index(Global, Linear)
    @inbounds if _bucket_active(active)
        i == 1 && (starts[1] = 1)
        if i <= a.nrow
            for k in a.offsets[i]:(a.offsets[i+1]-1)
                atomic_add!(starts, a.columns[k]+1, Int32(1))
            end
        end
    end
end

@kernel function _transpose_keys!(keys, cursor, a, active)
    i = @index(Global, Linear)
    @inbounds if _bucket_active(active)
        for k in a.offsets[i]:(a.offsets[i+1]-1)
            pos = atomic_add!(cursor, a.columns[k], Int32(1))
            keys[pos] = (UInt64(i) << 32) | UInt64(k)
        end
    end
end

@kernel function _transpose_publish!(values, columns, offsets, starts, keys, status,
    a, mapping, saved, active)
    i = @index(Global, Linear)
    @inbounds if _bucket_active(active)
        needed = starts[end]-1
        i == 1 && (status[2] = needed)
        if needed <= length(values)
            if i <= length(offsets)
                offsets[i] = starts[i]
            end
            if i < length(offsets)
                first, stop = Int(starts[i]), Int(starts[i+1])
                _bucket_sort!(keys, first, stop)
                for k in first:(stop-1)
                    p = _key_low(keys[k])
                    columns[k] = _key_high(keys[k])
                    values[k] = transpose(a.values[p])
                    if mapping !== nothing
                        mapping[p] = k
                    end
                    if saved !== nothing
                        saved.permutation[k] = p
                        saved.groups[k] = Int32(k):Int32(k)
                    end
                end
            end
            if needed < i <= length(values)
                columns[i] = 0
                values[i] = zero(eltype(values))
                if saved !== nothing
                    saved.groups[i] = Int32(1):Int32(0)
                end
            end
        end
    end
end

function _transpose_buckets!(out, w, a, mapping, saved, active)
    fill!(w.status, 0)
    fill!(w.starts, 0)
    launch!(_transpose_sizes!, w.starts, a, active; ndrange=max(1, a.nrow), tape=nothing)
    _scan_inclusive!(w.starts, w.scan)
    copyto!(w.compact, w.starts)
    launch!(_transpose_keys!, w.keys, w.compact, a, active; ndrange=a.nrow, tape=nothing)
    launch!(_transpose_publish!, out.values, out.columns, out.offsets, w.starts, w.keys,
        w.status, a, mapping, saved, active;
        ndrange=max(out.nrow+1, bsr_capacity(out)), tape=nothing)
    return out
end

"""
    bsr_set_transpose!(out::BSRBuffer, workspace, A;
                       check=true, sync=false, stream=nothing, tape=...)

Transpose active blocks and their positions into reusable storage.
`workspace` is a [`BSRTripletWorkspace`](@ref) for `out` with space for
`bsr_capacity(A)` input entries. The source and destination must be
disjoint. Insufficient output capacity preserves the previous matrix.
Use `check=false` for CUDA graph capture and compare `workspace.status[2]`
with `bsr_capacity(out)` after replay. A checked call supports recording.
"""
function bsr_set_transpose!(out::BSRBuffer, w::BSRTripletWorkspace, a::_BlockRows;
    check::Bool=true, sync=false, stream=nothing, tape::Union{Nothing,Tape}=_current_tape())
    size(out) == reverse(size(a)) || throw(DimensionMismatch("invalid transpose shape"))
    eltype(out) == typeof(transpose(zero(eltype(a)))) ||
        throw(ArgumentError("output must use the transposed block type"))
    _check_bucket_capacity(out, w, bsr_capacity(a))
    backend = get_backend(out)
    _check_backend(backend, out, w, a)
    return _with_stream(backend, stream) do
        _check_two_outputs(out, w, a)
        args = (out.values, a.values)
        saved = _bucket_record(tape, args, w, bsr_capacity(out), check)
        _transpose_buckets!(out, w, a, nothing, saved, nothing)
        sync && synchronize(backend)
        check && _check_bucket_status(out, w)
        tape === nothing || _commit!(tape, _RecordedTriplets(out.values, a.values, saved, Val(true)), args)
        return out
    end
end
