"""
    IndexPlan(n, indices; index_base=1, stream=nothing)

Copy and validate a selection from an axis of length `n`. Repeated indices
are allowed. Use `index_base=0` for zero-based input. A device construction
reads one scalar back for validation. Reuse plans across gathers and scatters.
The internal indices and sorting permutation must remain unchanged.
"""
struct IndexPlan{I<:AbstractVector{Int32}}
    n::Int
    indices::I
    order::I
end
Adapt.@adapt_structure IndexPlan
_buffers(p::IndexPlan) = (p.indices, p.order)
get_backend(p::IndexPlan) = get_backend(p.indices)
Base.length(p::IndexPlan) = length(p.indices)

@kernel function _plan_indices!(out, ids, n, base)
    i = @index(Global, Linear)
    @inbounds begin
        x = ids[i]
        out[i] = base <= x < base+n ? (x % Int32) - Int32(base) + Int32(1) : Int32(0)
    end
end

function IndexPlan(n::Integer, ids::AbstractVector{<:Integer}; index_base::Integer=1, stream=nothing)
    Base.require_one_based_indexing(ids)
    0 <= n <= typemax(Int32) && length(ids) <= typemax(Int32) ||
        throw(ArgumentError("index plan dimensions must fit nonnegative Int32"))
    index_base in (0, 1) || throw(ArgumentError("index_base must be 0 or 1"))
    eltype(ids) === Bool && throw(ArgumentError("use integer indices instead of a mask"))
    backend = _index_backend(ids)
    _check_device(ids)
    return _with_stream(backend, stream) do
        source = backend isa CPU ? _host_vector(ids) : ids
        indices = similar(source, Int32)
        launch!(_plan_indices!, indices, source, Int(n), Int(index_base); tape=nothing)
        isempty(indices) || minimum(indices) > 0 || throw(ArgumentError("index out of bounds"))
        order = isempty(indices) ? similar(indices) : Int32.(sortperm(indices))
        IndexPlan(Int(n), indices, order)
    end
end

const _Selection = Union{IndexPlan,Colon}

"""
    IndexedArray(data, rows, cols, ...)

Read-only array of selected entries for use in kernels. Supply an `IndexPlan`
or `:` for each axis. A selection retains the original data. Use
`array_gather!` for a differentiable copy and `array_scatter_add!` to
accumulate contributions from repeated indices.
"""
struct IndexedArray{T,N,A<:AbstractArray{T,N},P<:Tuple} <: AbstractArray{T,N}
    data::A
    plans::P
    function IndexedArray{T,N,A,P}(data::A, plans::P) where {T,N,A,P}
        new{T,N,A,P}(data, plans)
    end
end

@inline _indexed_array(data::A, plans::P) where {T,N,A<:AbstractArray{T,N},P} =
    IndexedArray{T,N,A,P}(data, plans)

function IndexedArray(data::AbstractArray{T,N}, plans::Vararg{_Selection,N}) where {T,N}
    Base.require_one_based_indexing(data)
    for (d, plan) in pairs(plans)
        if plan isa IndexPlan
            plan.n == size(data, d) || throw(DimensionMismatch("axis $d and index plan differ"))
        end
    end
    _check_backend(get_backend(data), data, plans)
    return _indexed_array(data, plans)
end

Adapt.adapt_structure(to, a::IndexedArray) =
    _indexed_array(Adapt.adapt(to, a.data), Adapt.adapt(to, a.plans))
_buffers(a::IndexedArray) = _buffers((a.data, a.plans))
get_backend(a::IndexedArray) = get_backend(a.data)
Base.parent(a::IndexedArray) = a.data
Base.similar(a::IndexedArray, ::Type{T}, dims::Dims) where {T} = similar(a.data, T, dims)
Base.dataids(a::IndexedArray) = Base.dataids(a.data)
Base.Array(a::IndexedArray) = Array(copy(a))
Base.copy(a::IndexedArray) = array_gather!(similar(a), a; tape=nothing)
_check_writable(::IndexedArray) = throw(ArgumentError("indexed arrays are read-only"))

@inline _axis_length(::Colon, n) = n
@inline _axis_length(p::IndexPlan, n) = length(p)
# Map over plans directly. A dynamic tuple subscript can box an IndexPlan
# on the GPU when some axes use a colon.
@inline Base.size(a::IndexedArray) = map(_axis_length, a.plans, size(a.data))

@inline _selected_index(::Colon, i) = i
@inline _selected_index(p::IndexPlan, i) = @inbounds Int(p.indices[i])
Base.@propagate_inbounds function Base.getindex(a::IndexedArray{T,N}, I::Vararg{Int,N}) where {T,N}
    @boundscheck checkbounds(a, I...)
    J = map(_selected_index, a.plans, I)
    @inbounds return a.data[J...]
end

@kernel function _gather_indexed!(dest, source, ::Val{Add}) where {Add}
    i = @index(Global, Linear)
    @inbounds begin
        v = source[i]
        dest[i] = Add ? dest[i] + v : v
    end
end

# One worker per Cartesian product of runs. A stable permutation on each
# axis makes the contributions to every destination follow input order.
@inline _run_indices(::Colon, i) = i:i
@inline _ordered_index(::Colon, i) = i
@inline _ordered_index(p::IndexPlan, i) = @inbounds Int(p.order[i])
@inline function _run_indices(p::IndexPlan, i)
    @inbounds begin
        key = p.indices[p.order[i]]
        if i > 1 && p.indices[p.order[i-1]] == key
            return i:(i-1)
        end
        stop = i
        while stop < length(p) && p.indices[p.order[stop+1]] == key
            stop += 1
        end
        return i:stop
    end
end

@inline function _scatter_run!(dest::AbstractArray{T,N}, source, plans, i) where {T,N}
    @inbounds begin
        pos = CartesianIndices(size(source))[i]
        runs = map(_run_indices, plans, Tuple(pos))
        if !any(isempty, runs)
            J = map(_selected_index, plans, map(_ordered_index, plans, Tuple(pos)))
            value = dest[J...]
            for k in CartesianIndices(runs)
                I = map(_ordered_index, plans, Tuple(k))
                value += source[I...]
            end
            dest[J...] = value
        end
    end
    return nothing
end

@kernel function _scatter_indexed!(dest, source, plans)
    i = @index(Global, Linear)
    _scatter_run!(dest, source, plans, i)
end

struct _RecordedIndexing{D,S,P} <: _TapeEntry
    dest::D
    src::S
    plans::P
    scatter::Bool
    clear::Bool
end
# Like fixed mesh topology, plans are shared and need no private snapshots.
_saved_bytes(::_RecordedIndexing) = 0

function _apply_indexing!(dest, src, plans, scatter, clear, add=false)
    if scatter
        clear && _clear_derivative!(dest)
        launch!(_scatter_indexed!, dest, src, plans; ndrange=length(src), tape=nothing)
    else
        launch!(_gather_indexed!, dest, _indexed_array(src, plans), Val(add); tape=nothing)
    end
    return dest
end

function _index_arrays!(dest, src, plans, scatter, clear, stream, sync, tape)
    backend = get_backend(dest)
    _check_backend(backend, dest, src, plans)
    _check_writable(dest)
    Base.require_one_based_indexing(dest, src)
    return _with_stream(backend, stream) do
        _check_noalias(dest, src, plans)
        if tape !== nothing
            _is_active(eltype(dest)) ||
                throw(ArgumentError("recorded indexing requires floating point elements"))
            _validate_tape_args(tape, (dest, src))
        end
        _apply_indexing!(dest, src, plans, scatter, clear)
        sync && synchronize(backend)
        tape === nothing ||
            _commit!(tape, _RecordedIndexing(dest, src, plans, scatter, clear), (dest, src))
        dest
    end
end

"""
    array_gather!(out, data, plans...; sync=false, stream=nothing, tape=...)
    array_gather!(out, selection::IndexedArray; ...)

Materialize a selection into disjoint storage. The reverse rule sums every
contribution at repeated indices without concurrent writes.
"""
function array_gather!(out::AbstractArray{T,N}, data::AbstractArray{T,N},
    plans::Vararg{_Selection,N}; kwargs...) where {T,N}
    return array_gather!(out, IndexedArray(data, plans...); kwargs...)
end
function array_gather!(out::AbstractArray{T,N}, selection::IndexedArray{T,N};
    sync::Bool=false, stream=nothing, tape::Union{Nothing,Tape}=_current_tape()) where {T,N}
    size(out) == size(selection) || throw(DimensionMismatch("gather output has incorrect shape"))
    return _index_arrays!(out, selection.data, selection.plans, false, false, stream, sync, tape)
end

"""
    array_scatter_add!(out, input, plans...; clear=false, sync=false, stream=nothing, tape=...)

Add each input to its selected output in column-major input order. Supply
one `IndexPlan` or `:` per output axis. Use `clear=true` to replace the
entire output, including zeros for unselected entries. The reverse rule
gathers the output seed and propagates it to the old output unless cleared.
"""
function array_scatter_add!(out::AbstractArray{T,N}, input::AbstractArray{T,N},
    plans::Vararg{_Selection,N}; clear::Bool=false, sync::Bool=false, stream=nothing,
    tape::Union{Nothing,Tape}=_current_tape()) where {T,N}
    size(IndexedArray(out, plans...)) == size(input) ||
        throw(DimensionMismatch("scatter input has incorrect shape"))
    return _index_arrays!(out, input, plans, true, clear, stream, sync, tape)
end

function _forward_launch!(e::_RecordedIndexing, tangents)
    _apply_indexing!(tangents[e.dest], tangents[e.src], e.plans, e.scatter, e.clear)
    return nothing
end
function _reverse_launch!(e::_RecordedIndexing, adjoints)
    dy, dx = adjoints[e.dest], adjoints[e.src]
    _apply_indexing!(dx, dy, e.plans, !e.scatter, false, true)
    (!e.scatter || e.clear) && _clear_derivative!(dy)
    return nothing
end
