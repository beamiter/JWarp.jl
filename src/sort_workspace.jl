# Reusable scratch for ordering integer keys. Append the original row to a
# tuple key to get a stable permutation independently of sort stability.
const _SORT_DEPTH = 8
const _SORT_WIDTH = 1 << _SORT_DEPTH
const _SortInteger = Union{Int8,UInt8,Int16,UInt16,Int32,UInt32,Int64,UInt64}

struct _SortWorkspace{T,V}
    n::Int
    scratch::V
    sentinel::T
end
_buffers(w::_SortWorkspace) = (w.scratch,)
get_backend(w::_SortWorkspace) = get_backend(w.scratch)

function _sort_sentinel(::Type{T}) where {T}
    T <: _SortInteger && isconcretetype(T) && return typemax(T)
    if T <: Tuple && isbitstype(T) && 0 < sizeof(T) <= 32 &&
        all(t -> t <: _SortInteger, fieldtypes(T))
        return map(typemax, fieldtypes(T))
    end
    throw(ArgumentError("sort keys must be integers up to 64 bits or tuples of them up to 32 bytes"))
end

function _SortWorkspace(keys::AbstractVector{T}; stream=nothing) where {T}
    Base.require_one_based_indexing(keys)
    _check_device(keys)
    backend = get_backend(keys)
    n = length(keys)
    sentinel = _sort_sentinel(T)
    return _with_stream(backend, stream) do
        size = backend isa CPU || n <= _SORT_WIDTH ? 0 : n
        _SortWorkspace(n, similar(keys, size), sentinel)
    end
end

# Pad each workgroup with a maximal key. The initial local bitonic sort is
# safe in place because no workgroup reads another workgroup's keys. Each
# compare-exchange step uses disjoint pairs, then all lanes meet a barrier.
@kernel function _sort_tiles!(out, input, sentinel)
    i = @index(Global, Linear)
    lane = @index(Local, Linear)
    tile = @localmem eltype(input) (_SORT_WIDTH,)
    @inbounds tile[lane] = i <= length(input) ? input[i] : sentinel
    @synchronize
    for level in 1:_SORT_DEPTH
        for bit in (level-1):-1:0
            if lane <= _SORT_WIDTH ÷ 2
                stride = 1 << bit
                j = lane-1
                left = j + (j & -stride)
                right = left + stride
                ascending = iszero(left & (1 << level))
                @inbounds begin
                    a, b = tile[left+1], tile[right+1]
                    if ascending ? isless(b, a) : isless(a, b)
                        tile[left+1], tile[right+1] = b, a
                    end
                end
            end
            @synchronize
        end
    end
    @inbounds i <= length(out) && (out[i] = tile[lane])
end

# Merge adjacent runs of width w in parallel. Each item determines its
# own rank by a binary search in the other run. Equal keys in the left
# run precede all equals in the right run. This gives each output index
# exactly one writer, even for an entire input of identical keys.
@kernel function _sort_merge!(out, input, w)
    i = @index(Global, Linear)
    @inbounds begin
        key = input[i]
        start = ((i-1) ÷ (2w)) * (2w)
        middle = start + w
        left = i <= middle
        other = left ? middle : start
        low, high = other, min(other+w, length(input))
        while low < high
            mid = (low+high) >> 1
            q = input[mid+1]
            if left ? isless(q, key) : !isless(key, q)
                low = mid+1
            else
                high = mid
            end
        end
        position = (left ? i : i-w) + (low-other)
        out[position] = key
    end
end

function _sort_device!(keys, w)
    n = length(keys)
    # Choose the initial destination so the last merge lands in keys.
    passes = 8sizeof(Int) - leading_zeros(n-1) - _SORT_DEPTH
    src, dst = passes > 0 && isodd(passes) ? (w.scratch, keys) : (keys, w.scratch)
    padded = cld(n, _SORT_WIDTH)*_SORT_WIDTH
    launch!(_sort_tiles!, src, keys, w.sentinel; ndrange=padded, workgroupsize=_SORT_WIDTH, tape=nothing)
    width = _SORT_WIDTH
    while width < n
        launch!(_sort_merge!, dst, src, width; tape=nothing)
        src, dst = dst, src
        width *= 2
    end
    return keys
end

function _sort_inplace!(keys::AbstractVector, w::_SortWorkspace{T};
    stream=nothing, sync::Bool=false) where {T}
    eltype(keys) === T || throw(ArgumentError("sort workspace key type mismatch"))
    _check_lengths(w.n, keys)
    _check_writable(keys)
    backend = get_backend(w)
    _check_backend(backend, keys, w)
    return _with_stream(backend, stream) do
        if w.n > 1
            if backend isa CPU
                sort!(keys; alg=Base.Sort.QuickSort)
            else
                _check_lengths(w.n > _SORT_WIDTH ? w.n : 0, w.scratch)
                _check_noalias(keys, w)
                _sort_device!(keys, w)
            end
        end
        sync && synchronize(backend)
        return keys
    end
end
