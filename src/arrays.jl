"""
    lower_bound(values, x, first=1, stop=length(values)+1)

One-based insertion point for x in an ascending vector, searching the
half-open interval [first, stop). Equal keys return their first position.
"""
Base.@propagate_inbounds function lower_bound(v::AbstractVector, x, first::Integer=1,
    stop::Integer=length(v)+1)
    lo, hi = Int(first), Int(stop)
    @boundscheck 1 <= lo <= hi <= length(v)+1 || throw(BoundsError(v, lo:(hi-1)))
    @inbounds while lo < hi
        mid = lo + ((hi-lo) >> 1)
        if isless(v[mid], x)
            lo = mid+1
        else
            hi = mid
        end
    end
    return lo
end

struct _RecordedScan{Y,X} <: _TapeEntry
    dest::Y
    src::X
    inclusive::Bool
end
_saved_bytes(::_RecordedScan) = 0

@kernel function _exclude_last!(dest, partial)
    i = @index(Global, Linear)
    @inbounds dest[i] = i == 1 ? zero(eltype(dest)) : partial[i-1]
end

"""
    array_scan!(out, input; inclusive=true, sync=false)

Prefix sum on the array backend. The exclusive result starts at zero.
Identical input and output are supported. Other overlaps are rejected.
Tape replay supports dense floating point arrays, packed vectors and Vec3SoA.
"""
function array_scan!(out::AbstractVector{E}, input::AbstractVector{E}; inclusive::Bool=true,
    sync=false, stream=nothing, tape::Union{Nothing,Tape}=_current_tape()) where {E}
    backend = get_backend(out)
    _check_lengths(length(input), out, input)
    _check_backend(backend, out, input)
    _check_writable(out)
    _with_stream(backend, stream) do
        out === input || _check_noalias(out, input)
        args = out === input ? (input,) : (out, input)
        if tape !== nothing
            _is_active(E) || throw(ArgumentError("recorded scans require differentiable elements"))
            _validate_tape_args(tape, args)
        end
        if !isempty(input)
            partial = inclusive && !(out isa Vec3SoA) ? out : similar(out)
            accumulate!(+, partial, _reduction_input(input))
            if !inclusive
                launch!(_exclude_last!, out, partial; tape=nothing)
            elseif partial !== out
                launch!(_pack_points!, out, partial; tape=nothing)
            end
        end
        sync && synchronize(backend)
        tape === nothing || _commit!(tape, _RecordedScan(out, input, inclusive), args)
    end
    return out
end

@kernel function _reverse_copy!(dest, src, add)
    i = @index(Global, Linear)
    @inbounds begin
        v = src[length(src)-i+1]
        dest[i] = add ? dest[i]+v : v
    end
end

function _reverse_launch!(entry::_RecordedScan, adjoints)
    dy, dx = adjoints[entry.dest], adjoints[entry.src]
    tmp = similar(dy)
    launch!(_reverse_copy!, tmp, dy, false; tape=nothing)
    array_scan!(tmp, tmp; inclusive=entry.inclusive, tape=nothing)
    launch!(_reverse_copy!, dx, tmp, dx !== dy; tape=nothing)
    dx === dy || _clear_derivative!(dy)
    return nothing
end

function _forward_launch!(entry::_RecordedScan, tangents)
    array_scan!(tangents[entry.dest], tangents[entry.src]; inclusive=entry.inclusive, tape=nothing)
    return nothing
end

@kernel function _gather_pairs!(keys, values, first, second, permutation)
    i = @index(Global, Linear)
    @inbounds begin
        j = permutation[i]
        keys[i], values[i] = first[j], second[j]
    end
end

function _validate_pairs(keys, values)
    _check_lengths(length(keys), keys, values)
    _check_backend(get_backend(keys), keys, values)
    _check_writable(keys)
    _check_writable(values)
    _check_noalias(keys, values)
    _current_tape() === nothing || throw(ArgumentError("sorting has no tape rule"))
end

function _permute_pairs!(keys, values, p)
    launch!(_gather_pairs!, keys, values, copy(keys), copy(values), p; tape=nothing)
    return keys, values
end

"""Sort keys and carry their values along using the backend's sort permutation."""
function sort_pairs!(keys::AbstractVector{<:Real}, values::AbstractVector;
    rev::Bool=false, sync=false, stream=nothing)
    backend = get_backend(keys)
    _with_stream(backend, stream) do
        _validate_pairs(keys, values)
        if length(keys) > 1
            # GPU comparison sorts may treat signed zeros as equal. Convert
            # IEEE keys to their total order before sorting in either direction.
            order = eltype(keys) <: Union{Float16,Float32,Float64} ? _sort_bits.(keys) : keys
            _permute_pairs!(keys, values, sortperm(order; rev))
        end
        sync && synchronize(backend)
    end
    return keys, values
end

# Map each key to a monotonically ordered UInt32. This lets one sort handle
# all segments by placing the segment ID in the high half of a UInt64.
@inline _sort_bits(x::UInt32) = x
@inline _sort_bits(x::Int32) = xor(reinterpret(UInt32, x), UInt32(0x80000000))
@inline _sort_bits(x::Float16) = _float_key(UInt16, x)
@inline _sort_bits(x::Float32) = _float_key(UInt32, x)
@inline _sort_bits(x::Float64) = _float_key(UInt64, x)
@inline function _float_key(::Type{U}, x) where {U}
    isnan(x) && return typemax(U)
    bits = reinterpret(U, x)
    return signbit(x) ? ~bits : xor(bits, one(U) << (8sizeof(U)-1))
end

@kernel function _segment_keys!(packed, keys, offsets)
    i = @index(Global, Linear)
    @inbounds begin
        group = lower_bound(offsets, i+1)-1
        packed[i] = UInt64(group) << 32 | UInt64(_sort_bits(keys[i]))
    end
end

"""
    segmented_sort_pairs!(keys, values, offsets)

Sort each segment independently in ascending order. Supply one-based starts
and a final length(keys)+1. Equal consecutive offsets describe empty segments.
Offsets are checked on the host. Keys are Int32, UInt32 or Float32.
"""
function segmented_sort_pairs!(keys::AbstractVector{<:Union{Int32,UInt32,Float32}},
    values::AbstractVector,
    offsets::AbstractVector{<:Integer}; sync=false, stream=nothing)
    backend = get_backend(keys)
    _with_stream(backend, stream) do
        _validate_pairs(keys, values)
        _check_device(offsets)
        _check_noalias(offsets, keys, values)
        Base.require_one_based_indexing(offsets)
        starts = _host_vector(offsets)
        !isempty(starts) && first(starts)==1 && last(starts)==length(keys)+1 && issorted(starts) ||
            throw(ArgumentError("offsets must increase from one to length(keys)+1"))
        length(starts) <= typemax(UInt32) || throw(ArgumentError("too many segments"))
        if length(keys) > 1
            packed = similar(keys, UInt64)
            launch!(_segment_keys!, packed, keys, _copy_like(keys, Int.(starts)); tape=nothing)
            _permute_pairs!(keys, values, sortperm(packed))
        end
        sync && synchronize(backend)
    end
    return keys, values
end

@kernel function _run_flags!(ids, input)
    i = @index(Global, Linear)
    @inbounds ids[i] = eltype(ids)(i == 1 || input[i] != input[i-1])
end

@kernel function _run_starts!(values, counts, runs, input, ids)
    i = @index(Global, Linear)
    @inbounds begin
        id = ids[i]
        if i == 1 || id != ids[i-1]
            values[id] = input[i]
            counts[id] = i
        end
        if i == length(ids)
            runs[1] = id
        end
    end
end

@kernel function _run_counts!(counts, ids)
    i = @index(Global, Linear)
    @inbounds if i == length(ids) || ids[i] != ids[i+1]
        id = ids[i]
        counts[id] = i+1-counts[id]
    end
end

"""
    runlength_encode!(values, counts, runs, input; sync=false)

Encode consecutive equal integers. Supply output vectors as long as input
and a one-element vector runs. The first runs[1] entries of values and counts
hold the result. All output stays on the backend, including the run count.
"""
function runlength_encode!(values::AbstractVector{E}, counts::AbstractVector{I},
    runs::AbstractVector{I}, input::AbstractVector{E};
    sync=false, stream=nothing) where {E<:Integer,I<:Union{Int32,Int64}}
    _current_tape() === nothing || throw(ArgumentError("encoding has no tape rule"))
    backend = get_backend(input)
    n = length(input)
    n <= typemax(I) || throw(ArgumentError("input length exceeds the count type"))
    _check_lengths(n, values, counts, input)
    _check_lengths(1, runs)
    _check_backend(backend, values, counts, runs, input)
    foreach(_check_writable, (values, counts, runs))
    _with_stream(backend, stream) do
        _check_noalias(values, counts, runs, input)
        _check_noalias(counts, runs, input)
        _check_noalias(runs, input)
        if iszero(n)
            fill!(runs, zero(I))
        else
            ids = similar(counts)
            launch!(_run_flags!, ids, input)
            array_scan!(ids, ids)
            launch!(_run_starts!, values, counts, runs, input, ids)
            launch!(_run_counts!, counts, ids)
        end
        sync && synchronize(backend)
    end
    return runs
end
