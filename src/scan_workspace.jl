# Reusable scratch for inclusive integer prefix sums. Retaining the
# partial sums between launches allows CUDA graph replay without transient
# device allocations. Input values include any initial offset at element 1.
const _SCAN_DEPTH = 8
const _SCAN_WIDTH = 1 << _SCAN_DEPTH

struct _ScanWorkspace{T,B,L}
    n::Int
    backend::B
    levels::L
end
_buffers(w::_ScanWorkspace) = w.levels
get_backend(w::_ScanWorkspace) = w.backend

function _scan_levels(values)
    n = cld(length(values), _SCAN_WIDTH)
    n <= 1 && return ()
    totals = similar(values, eltype(values), n)
    return (totals, _scan_levels(totals)...)
end

function _ScanWorkspace(values::AbstractVector{T}; stream=nothing) where {T}
    T in (Int32, UInt32, Int64, UInt64) ||
        throw(ArgumentError("scan workspaces require 32-bit or 64-bit integers"))
    Base.require_one_based_indexing(values)
    backend = get_backend(values)
    _check_device(values)
    return _with_stream(backend, stream) do
        levels = backend isa CPU ? () : _scan_levels(values)
        _ScanWorkspace{T,typeof(backend),typeof(levels)}(length(values), backend, levels)
    end
end

# Inclusive tree scan on a padded workgroup. First accumulate the totals
# of aligned power-of-two intervals. Then propagate their left prefixes
# through the remaining entries. Every lane participates in all barriers.
@kernel function _scan_tiles!(values, totals)
    i = @index(Global, Linear)
    lane = @index(Local, Linear)
    group = @index(Group, Linear)
    tile = @localmem eltype(values) (_SCAN_WIDTH,)
    @inbounds tile[lane] = i <= length(values) ? values[i] : zero(eltype(values))
    @synchronize
    for level in 0:_SCAN_DEPTH-1
        stride = 1 << level
        j = (2lane)*stride
        @inbounds if j <= _SCAN_WIDTH
            tile[j] += tile[j-stride]
        end
        @synchronize
    end
    for level in (_SCAN_DEPTH-2):-1:0
        stride = 1 << level
        j = (2lane+1)*stride
        @inbounds if j <= _SCAN_WIDTH
            tile[j] += tile[j-stride]
        end
        @synchronize
    end
    @inbounds begin
        i <= length(values) && (values[i] = tile[lane])
        if totals !== nothing && lane == _SCAN_WIDTH
            totals[group] = tile[lane]
        end
    end
end

@kernel function _scan_offsets!(values, totals)
    i = @index(Global, Linear)
    previous = (i-1) ÷ _SCAN_WIDTH
    @inbounds if previous > 0
        values[i] += totals[previous]
    end
end

function _scan_device!(values, levels)
    totals = isempty(levels) ? nothing : first(levels)
    n = cld(length(values), _SCAN_WIDTH)*_SCAN_WIDTH
    launch!(_scan_tiles!, values, totals; ndrange=n, workgroupsize=_SCAN_WIDTH, tape=nothing)
    if totals !== nothing
        _scan_device!(totals, Base.tail(levels))
        launch!(_scan_offsets!, values, totals; tape=nothing)
    end
    return values
end

function _scan_inclusive!(values::AbstractVector, w::_ScanWorkspace{T};
    stream=nothing, sync::Bool=false) where {T}
    eltype(values) == T || throw(ArgumentError("scan workspace precision mismatch"))
    _check_lengths(w.n, values)
    _check_writable(values)
    _check_backend(w.backend, values, w)
    return _with_stream(w.backend, stream) do
        if w.backend isa CPU
            array_scan!(values, values; tape=nothing)
        else
            _check_noalias(values, w)
            n = w.n
            for totals in w.levels
                n = cld(n, _SCAN_WIDTH)
                _check_lengths(n, totals)
            end
            _scan_device!(values, w.levels)
        end
        sync && synchronize(w.backend)
        return values
    end
end
