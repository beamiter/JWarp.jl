# The storage behind an argument is also used to check composite inputs such as
# meshes and SoA vectors. Small immutable matrices are passed by value.
_buffers(x) = ()
_buffers(x::AbstractArray) = (x,)
_buffers(x::StaticArrays.StaticArray) = ()
_buffers(x::Tuple) = mapreduce(_buffers, (a, b) -> (a..., b...), x; init=())
_buffers(x::NamedTuple) = _buffers(values(x))

_struct_fields(a) = ntuple(i -> getfield(a, i), Val(fieldcount(typeof(a))))

"""
    @kernel_struct MyType

Register a previously defined immutable struct as a kernel argument. Its
fields are adapted for the device and inspected for backend and tape checks.
Use type parameters for arrays and a positional constructor taking all fields
in order. This constructor must infer the storage types from the arguments
and preserve their identity. Use the macro only on types that you own.

```julia
struct Particles{X,V}
    position::X
    velocity::V
end
@kernel_struct Particles
```
"""
macro kernel_struct(name)
    type = esc(name)
    return quote
        ismutabletype($type) && throw(ArgumentError("kernel structs must be immutable"))
        function $Adapt.adapt_structure(to, a::$type)
            return $type(map(x -> Adapt.adapt(to, x), _struct_fields(a))...)
        end
        $JWarp._buffers(a::$type) = _buffers(_struct_fields(a))
        $JWarp._tape_leaves(a::$type) = _tape_leaves(_struct_fields(a))
        $JWarp._map_tape(f, a::$type) = $type(_map_tape(f, _struct_fields(a))...)
        nothing
    end
end

# Ranges and small by-value index vectors have no KA storage backend.
_index_backend(v) = get_backend(v)
_index_backend(::Union{AbstractRange,StaticArrays.StaticArray}) = CPU()

# Reading a single count after a device scan sizes the next allocation
# without transferring the full set of prefix sums.
_last_scalar(a) = only(Array(view(a, length(a):length(a))))

# Packed sort keys store validated Int32 indices. Extract the halves with
# bit truncation. Checked UInt64 conversions can leave an unreachable
# InexactError path in device code on Julia 1.10.
@inline _key_high(k::UInt64) = (k >> 32) % Int32
@inline _key_low(k::UInt64) = k % Int32

# Backends can specialize this on their owning array type. Follow views and
# reinterpretations to the allocation, since get_backend alone has no device ID.
function _check_device(a::AbstractArray)
    p = parent(a)
    p === a || _check_device(p)
    return nothing
end

# Resizing a vector can invalidate an otherwise unchanged range view.
# Check its index range on the host before an inbounds kernel accesses it.
function _check_device(a::SubArray{T,N,P}) where {T,N,P<:DenseVector}
    p = parent(a)
    _check_device(p)
    indices = parentindices(a)
    if length(indices) == 1
        i = first(indices)
        if i isa Base.Slice
            i.indices == axes(p, 1) || throw(BoundsError(p, indices))
        elseif i isa Union{Integer,AbstractRange{<:Integer}}
            checkbounds(p, i)
        end
    end
    return nothing
end

# Walk heterogeneous tuples without boxing array handles or allocating
# closures for each argument of a short, frequently repeated launch.
@inline _check_storages(backend, ::Tuple{}) = nothing
@inline function _check_storages(backend, arrays::Tuple)
    a = first(arrays)
    typeof(get_backend(a)) === typeof(backend) ||
        throw(ArgumentError("array arguments must use the same backend"))
    _check_device(a)
    return _check_storages(backend, Base.tail(arrays))
end
@inline _check_backend_args(backend, ::Tuple{}) = nothing
@inline function _check_backend_args(backend, args::Tuple)
    _check_storages(backend, _buffers(first(args)))
    return _check_backend_args(backend, Base.tail(args))
end
@inline _check_backend(backend, args::Vararg{Any,N}) where {N} = _check_backend_args(backend, args)

# Device pointer access can require stream tracking. Fetch each contiguous
# memory range once per check, even for an SoA with many component pairs.
struct _MemorySpan{A}
    owner::A
    start::UInt
    stop::UInt
end
_alias_token(a) = a
_owner(a) = a
_owner(a::_MemorySpan) = a.owner
@inline _overlap(a, b) = Base.mightalias(_owner(a), _owner(b))
@inline _overlap(a::_MemorySpan, b::_MemorySpan) =
    max(a.start, b.start) < min(a.stop, b.stop)

@inline _alias_spans(a) = map(_alias_token, _buffers(a))
@inline function _check_spans(dst, src)
    for a in dst, b in src
        _overlap(a, b) &&
            throw(ArgumentError("output storage must not overlap other inputs or outputs"))
    end
    return nothing
end

function _check_noalias(dest, args::Vararg{Any,N}) where {N}
    dst = _alias_spans(dest)
    foreach(args) do arg
        _check_spans(dst, _alias_spans(arg))
    end
    return nothing
end

# Fetch input pointers once when checking two independent output arrays.
# Inputs are allowed to share storage with each other.
function _check_two_outputs(x, y, args::Vararg{Any,N}) where {N}
    first, second = _alias_spans(x), _alias_spans(y)
    _check_spans(first, second)
    foreach(args) do arg
        src = _alias_spans(arg)
        _check_spans(first, src)
        _check_spans(second, src)
    end
    return nothing
end

# Reject gather views as parallel destinations. Repeated indices can race even
# when the destination does not alias any of the other arguments.
function _check_writable(a::AbstractArray)
    p = parent(a)
    p === a || _check_writable(p)
    return nothing
end
_writable_index(i) = i isa Integer
_writable_index(r::AbstractRange) =
    length(r) <= 1 || (step(r) isa Integer && !iszero(step(r)))
function _check_writable(a::SubArray)
    all(_writable_index, parentindices(a)) ||
        throw(ArgumentError("parallel writes require a view with distinct range indices"))
    _check_writable(parent(a))
end

function _check_lengths(n, arrays...)
    Base.require_one_based_indexing(arrays...)
    all(a -> length(a) == n, arrays) ||
        throw(DimensionMismatch("all arrays must have length $n"))
end

_dims(n::Integer) = (Int(n),)
_dims(ns::Tuple{Vararg{Integer}}) = map(Int, ns)
_dims(x) = throw(ArgumentError("expected an integer or a tuple of integers"))

function _checked_dims(ndrange)
    dims = _dims(ndrange)
    !isempty(dims) && all(>=(0), dims) ||
        throw(ArgumentError("ndrange must have nonnegative dimensions"))
    foldl(Base.Checked.checked_mul, dims)
    return dims
end

function _launch_config(ndrange, workgroupsize)
    dims, group = _checked_dims(ndrange), _dims(workgroupsize)
    0 < length(group) <= length(dims) && all(>(0), group) ||
        throw(ArgumentError("workgroupsize needs positive dimensions within the launch rank"))
    foldl(Base.Checked.checked_mul, group)
    return dims, group
end

_launch_block(dims, group) = ntuple(i -> i <= length(group) ? group[i] : 1, length(dims))

_infer_backend(::Tuple{}) =
    throw(ArgumentError("at least one array argument is required to infer the backend"))
@inline function _infer_backend(args::Tuple)
    buffers = _buffers(first(args))
    return isempty(buffers) ? _infer_backend(Base.tail(args)) : get_backend(first(buffers))
end

# Include overlap checks and replay snapshots in the requested stream's
# scope. On CUDA even reading a pointer can transfer stream ownership.
_with_stream(f, backend, ::Nothing) = f()
_with_stream(f, backend, stream) =
    throw(ArgumentError("unsupported stream for $(typeof(backend))"))

"""
    launch!(kernel, output, args...; ndrange=length(output), workgroupsize=256,
            sync=false, stream=nothing, tape=nothing)
    launch!(kernel; dim, inputs=(), outputs=(), workgroupsize=256, record_cmd=false, ...)
    launch!(command::Launch; sync=false, stream=nothing, tape=nothing)

Launch a KernelAbstractions kernel on the backend of `output` and return
`output`. Use a tuple range and `@index(Global, NTuple)` for multidimensional
kernels. Julia indices start at one. Empty ranges launch no work.

The keyword-only form takes tuples, passes the inputs followed by the
outputs, and returns the output tuple. Its backend comes from the first
array argument. Either form can be recorded with a tape. With
`record_cmd=true` the keyword form returns a reusable [`Launch`](@ref)
without executing. Supply sync, stream and tape options at execution time.

All arrays must use the same backend. CUDA arrays must belong to the current
context. A CUDA stream can be scoped to this call. `sync=true` waits on the
selected backend/stream, including for an empty range. Custom kernels are
responsible for bounds and aliasing, e.g. for reductions into a smaller output.
"""
function launch!(
    kernel::F,
    output::AbstractArray,
    args::Vararg{Any,N};
    ndrange=length(output),
    kwargs...,
) where {F,N}
    _launch!(kernel, get_backend(output), (output, args...); ndrange, kwargs...)
    return output
end

function launch!(kernel; dim, inputs::Tuple=(), outputs::Tuple=(), record_cmd::Bool=false, kwargs...)
    record_cmd && return Launch(kernel; dim, inputs, outputs, kwargs...)
    args = (inputs..., outputs...)
    _launch!(kernel, _infer_backend(args), args; ndrange=dim, kwargs...)
    return outputs
end

function _launch!(
    kernel::F, backend, args::A;
    ndrange, workgroupsize=256, sync::Bool=false, stream=nothing,
    tape::Union{Nothing,Tape}=_current_tape(),
) where {F,A<:Tuple}
    dims, group = _launch_config(ndrange, workgroupsize)
    _check_backend(backend, args...)
    _with_stream(backend, stream) do
        if !any(iszero, dims)
            # KA specializes on the full workgroup tuple, including trailing ones.
            if length(dims) == 1 && group == (256,)
                # The default block has a compile-time kernel type. Avoid
                # dynamic dispatch and argument boxing in small hot launches.
                block = StaticSize{(256,)}()
                k =
                    applicable(kernel, backend, block, DynamicSize()) ?
                    kernel(backend, block, DynamicSize()) : kernel(backend, (256,))
                _run_kernel!(k, args, dims, tape)
            else
                block = _launch_block(dims, group)
                _run_kernel!(kernel(backend, block), args, dims, tape)
            end
        end
        sync && synchronize(backend)
    end
    return nothing
end

@inline _run_kernel!(k, args, dims, ::Nothing) = _execute_kernel(k, args, dims)
@inline _run_kernel!(k, args, dims, tape::Tape) = _recorded_launch!(tape, k, dims, args)

# Group sizes specialize the KA kernel type at runtime. Isolate that dynamic
# dispatch so Julia infers the full argument tuple for the keyword call.
@noinline function _execute_kernel(k::K, args::A, dims::D) where {K,A<:Tuple,D}
    return k(args...; ndrange=dims)
end

"""
    atomic_add!(a, i, value)

Atomically add to a one-based linear index and return its previous value.
The supported element types and operations depend on the target backend.
"""
Base.@propagate_inbounds atomic_add!(a, i, v) = first(Atomix.@atomic a[i] + v)
"""Atomically subtract a value at linear index i and return the previous value."""
Base.@propagate_inbounds atomic_sub!(a, i, v) = first(Atomix.@atomic a[i] - v)
"""Atomically replace a[i] by its minimum with v and return the previous value."""
Base.@propagate_inbounds atomic_min!(a, i, v) = first(Atomix.@atomic min(a[i], v))
"""Atomically replace a[i] by its maximum with v and return the previous value."""
Base.@propagate_inbounds atomic_max!(a, i, v) = first(Atomix.@atomic max(a[i], v))

# Reinterpret packed array storage on the host. This gives Atomix a scalar
# pointer for each vector component on both CPU and CUDA.
@inline function _scatter_add!(storage, i, v::AbstractVec{N}) where {N}
    offset = N * (Int(i)-1)
    @inbounds for k in 1:N
        atomic_add!(storage, offset+k, v[k])
    end
    return nothing
end

@inline function _scatter_add!(storage, i, v::Real)
    @inbounds atomic_add!(storage, i, v)
    return nothing
end
