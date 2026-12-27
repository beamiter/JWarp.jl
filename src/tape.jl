abstract type _TapeEntry end

struct _RecordedSum{Y,X} <: _TapeEntry
    dest::Y
    src::X
end

struct _RecordedLaunch{K,D,A} <: _TapeEntry
    kernel::K
    dims::D
    args::A
    saved::IdDict{Any,Any}
end

"""
    Tape(; checkpoint_interval=1)

A recording of deterministic, independent per-index kernel launches. Use
`record!(tape) do ... end` or `launch!(...; tape)`. Dense floating point
arrays and arrays of floating point JWarp vectors are differentiable.
Views created with `tape_view` share their parent's derivative buffer.
Integer arrays and scalar arguments are constants. Differentiating a user
kernel requires `import Enzyme`. A checkpoint interval of k saves each array once per k
launches and recomputes intermediate states during replay. The default saves
every launch. Operations with built-in derivative rules end a checkpoint segment.

Do not mutate recorded arrays outside the recorded kernels, change their
shapes, or share a tape between tasks. Use `reset!` to release the recording.
"""
struct Tape
    launches::Vector{_TapeEntry}
    buffers::IdDict{Any,Tuple}
    gradients::IdDict{Any,Any}
    checkpoint_interval::Int
    saved_in_segment::IdDict{Any,Nothing}
end

function Tape(; checkpoint_interval::Integer=1)
    checkpoint_interval > 0 || throw(ArgumentError("checkpoint_interval must be positive"))
    return Tape(_TapeEntry[], IdDict{Any,Tuple}(), IdDict{Any,Any}(),
        Int(checkpoint_interval), IdDict{Any,Nothing}())
end
Base.length(t::Tape) = length(t.launches)
Base.show(io::IO, t::Tape) = print(io, "Tape(", length(t), " launches, ", length(t.buffers), " arrays)")

const _TAPE_KEY = gensym(:jwarp_tape)
_current_tape() = get(task_local_storage(), _TAPE_KEY, nothing)::Union{Nothing,Tape}

"""
    record!(f, tape; stream=nothing)

Record launches in the current task for the dynamic extent of f. If given,
the CUDA stream becomes the task's current stream for the whole scope,
including intermediate allocations. The previous stream is restored on exit.
"""
function record!(f::Function, tape::Tape; stream=nothing)
    _current_tape() === nothing || throw(ArgumentError("nested tape scopes are unsupported"))
    return _with_stream(nothing, stream) do
        task_local_storage(f, _TAPE_KEY, tape)
    end
end

_is_active(::Type{T}) where {T} = T <: Union{Float32,Float64}
_is_active(::Type{<:AbstractVec{N,T}}) where {N,T} = _is_active(T)
_is_active(::Type{<:StaticArrays.StaticMatrix{M,N,T}}) where {M,N,T} = _is_active(T)

# Keep the storage identity of every leaf. A component array may also be
# used directly by another kernel in the same checkpoint segment.
_tape_leaves(a) = (a,)
_tape_leaves(a::NamedTuple) = _tape_leaves(values(a))
_tape_leaves(a::Tuple) = mapreduce(_tape_leaves, (x, y) -> (x..., y...), a; init=())
_map_tape(f, a) = f(a)
_map_tape(f, a::Union{Tuple,NamedTuple}) = map(x -> _map_tape(f, x), a)

function _validate_tape_args(t::Tape, args)
    leaves = _tape_leaves(args)
    # Built-in rules look up every participating array by storage identity.
    # A range or an immutable vector has no mutable derivative buffer.
    any(a -> a isa AbstractArray && isbits(a), leaves) &&
        throw(ArgumentError("recorded array operations require dense storage"))
    return _validate_leaves(t, leaves)
end

function _validate_leaves(t::Tape, args)
    for (i, a) in pairs(args)
        isbits(a) && continue
        a isa DenseArray && isbitstype(eltype(a)) ||
            throw(ArgumentError("recording requires dense arrays or immutable isbits arguments"))
        _is_active(eltype(a)) || eltype(a) <: Integer ||
            throw(ArgumentError("unsupported tape array element type $(eltype(a))"))
        for j in 1:(i-1)
            b = args[j]
            if b isa DenseArray && (a === b || _overlap(_alias_token(a), _alias_token(b)))
                throw(ArgumentError("pass each recorded array once per launch, without aliases"))
            end
        end
        if haskey(t.buffers, a)
            t.buffers[a] == size(a) || throw(DimensionMismatch("recorded array was resized"))
        else
            for b in keys(t.buffers)
                _overlap(_alias_token(a), _alias_token(b)) &&
                    throw(ArgumentError("recorded arrays must not overlap"))
            end
        end
    end
    return nothing
end

function _commit!(t::Tape, record, original)
    args = _tape_leaves(original)
    for a in args
        a isa DenseArray && (t.buffers[a] = size(a))
    end
    push!(t.launches, record)
    if !(record isa _RecordedLaunch) || length(t) % t.checkpoint_interval == 0
        empty!(t.saved_in_segment)
    else
        for a in args
            a isa DenseArray && (t.saved_in_segment[a] = nothing)
        end
    end
    empty!(t.gradients)
    return nothing
end

function _recorded_launch!(t::Tape, kernel, dims, args)
    leaves = _tape_leaves(args)
    _validate_leaves(t, leaves)
    saved = IdDict{Any,Any}()
    for a in leaves
        if a isa DenseArray && !haskey(t.saved_in_segment, a)
            saved[a] = copy(a)
        end
    end
    _execute_kernel(kernel, args, dims)
    _commit!(t, _RecordedLaunch(kernel, dims, args, saved), leaves)
    return nothing
end

_saved_bytes(::_RecordedSum) = 0
_saved_bytes(entry::_RecordedLaunch) = sum(sizeof, values(entry.saved); init=0)

"""Bytes saved for replay, excluding gradients, temporary buffers and compiler workspace."""
tape_bytes(t::Tape) = sum(_saved_bytes, t.launches; init=0)

function _derivative_buffer(buffers, x)
    haskey(buffers, x) || throw(ArgumentError("no derivative buffer for this array"))
    return buffers[x]
end

# Rules address arrays in their original layout. Internally each storage
# leaf has exactly one buffer, including when a later operation uses a
# single component of a structure of arrays.
struct _ReplayBuffers
    data::IdDict{Any,Any}
end
Base.getindex(b::_ReplayBuffers, x) = _derivative_buffer(b.data, x)
Base.haskey(b::_ReplayBuffers, x) = haskey(b.data, x)
Base.get(b::_ReplayBuffers, x, default) = haskey(b, x) ? b[x] : default

"""Adjoint of an array at the start of the recording, after a backward pass."""
gradient(t::Tape, x::AbstractArray) = _derivative_buffer(t.gradients, x)

# An explicitly scoped replay covers every allocation, seed and derivative
# kernel. An unscoped replay keeps each backend's ordinary current stream.
function _with_replay(f, t::Tape, output, stream, sync)
    stream === nothing && !sync && return f()
    backend = get_backend(output)
    for a in keys(t.buffers)
        _check_backend(backend, a)
    end
    return _with_stream(backend, stream) do
        result = f()
        sync && synchronize(backend)
        result
    end
end

"""Zero existing gradient buffers without clearing the recording."""
function zero_grad!(t::Tape; stream=nothing, sync::Bool=false)
    isempty(t.gradients) && return t
    _with_replay(t, first(keys(t.gradients)), stream, sync) do
        for g in values(t.gradients)
            fill!(g, zero(eltype(g)))
        end
    end
    return t
end

"""Release references held by the tape, including snapshots and gradients."""
function reset!(t::Tape)
    empty!(t.launches)
    empty!(t.buffers)
    empty!(t.saved_in_segment)
    empty!(t.gradients)
    return t
end

# Reuse private storage across checkpoint segments. Reusing the same slots
# on the current stream also keeps asynchronous copies ordered with respect
# to earlier launches. Never give the AD pass a writable tape snapshot.
mutable struct _ReplayWorkspace
    slots::Vector{Any}
    used::Int
end

function _working_copy!(work::_ReplayWorkspace, src)
    slot = work.used += 1
    if slot > length(work.slots)
        push!(work.slots, copy(src))
    else
        dst = work.slots[slot]
        if typeof(dst) === typeof(src) && size(dst) == size(src)
            copyto!(dst, src)
        else
            work.slots[slot] = copy(src)
        end
    end
    return work.slots[slot]
end

_with_state(e::_RecordedLaunch, state) = _RecordedLaunch(e.kernel, e.dims, e.args, state)

function _replay_segment!(f, entries, buffers, work, reverse)
    work.used = 0
    state = IdDict{Any,Any}()
    history = _RecordedLaunch[]
    for (i, entry) in enumerate(entries)
        # Each array's first use in this segment supplies its initial state.
        # Subsequent uses see updates from the preceding primal launches.
        for (a, initial) in entry.saved
            state[a] = _working_copy!(work, initial)
        end
        if !reverse || i == length(entries)
            # Forward differentiation itself advances the private primal.
            # In reverse the last launch can consume that state directly.
            f(_with_state(entry, state), buffers)
        else
            before = IdDict{Any,Any}()
            args = _map_tape(entry.args) do a
                a isa DenseArray || return a
                before[a] = _working_copy!(work, state[a])
                return state[a]
            end
            push!(history, _with_state(entry, before))
            _execute_kernel(entry.kernel, args, entry.dims)
        end
    end
    for entry in Iterators.reverse(history)
        f(entry, buffers)
    end
    return nothing
end

function _replay!(f, t::Tape, leaves, reverse::Bool)
    buffers = _ReplayBuffers(leaves)
    work = _ReplayWorkspace(Any[], 0)
    k = t.checkpoint_interval
    i = reverse ? length(t) : 1
    while 1 <= i <= length(t)
        entry = t.launches[i]
        if entry isa _RecordedLaunch
            # A built-in rule also ends a checkpoint segment, even when it
            # falls between two ordinary multiples of k.
            lo = hi = i
            if reverse
                while (lo-1) % k != 0 && t.launches[lo-1] isa _RecordedLaunch
                    lo -= 1
                end
            else
                while hi < length(t) && hi % k != 0 && t.launches[hi+1] isa _RecordedLaunch
                    hi += 1
                end
            end
            _replay_segment!(f, view(t.launches, lo:hi), buffers, work, reverse)
            i = reverse ? lo-1 : hi+1
        else
            f(entry, buffers)
            i += reverse ? -1 : 1
        end
    end
    return nothing
end

_fill_seed!(g, seed) = fill!(g, seed)
_copy_seed!(g, seed) = copyto!(g, seed)

function _seed_gradient!(g, seed)
    if seed === nothing
        length(g) == 1 && eltype(g) <: AbstractFloat ||
            throw(ArgumentError("a nonscalar output requires a seed"))
        fill!(g, one(eltype(g)))
    elseif seed isa eltype(g) || (seed isa Real && eltype(g) <: AbstractFloat)
        _fill_seed!(g, convert(eltype(g), seed))
    elseif seed isa AbstractArray
        size(g) == size(seed) || throw(DimensionMismatch("seed and output shapes must match"))
        eltype(g) == eltype(seed) || throw(ArgumentError("seed and output precisions must match"))
        _check_backend(get_backend(g), seed)
        _copy_seed!(g, seed)
    else
        throw(ArgumentError("seed must be an output element or matching array"))
    end
end

function _prepare_replay(t::Tape, seeds)
    if Base.get_extension(@__MODULE__, :JWarpEnzymeExt) === nothing &&
       any(e -> e isa _RecordedLaunch, t.launches)
        throw(ArgumentError("install and import Enzyme to differentiate recorded kernels"))
    end
    buffers = IdDict{Any,Any}()
    for (a, shape) in t.buffers
        _check_device(a)
        size(a) == shape || throw(DimensionMismatch("recorded array was resized"))
        if _is_active(eltype(a))
            buffers[a] = fill!(similar(a), zero(eltype(a)))
        end
    end
    seeded = IdDict{Any,Nothing}()
    for (array, seed) in seeds
        g = _derivative_buffer(buffers, array)
        for a in _tape_leaves(array)
            haskey(seeded, a) && throw(ArgumentError("duplicate seed for an array"))
            seeded[a] = nothing
        end
        _seed_gradient!(g, seed)
    end
    return buffers
end

function _reverse_launch!(entry::_RecordedSum, adjoints)
    dy = adjoints[entry.dest]
    _add_reduction_adjoint!(adjoints[entry.src], dy)
    _clear_derivative!(dy)
    return nothing
end

function _forward_launch!(entry::_RecordedSum, tangents)
    array_sum!(tangents[entry.dest], tangents[entry.src]; tape=nothing)
    return nothing
end

"""
    backward!(tape, output; seed=nothing, accumulate=false, stream=nothing, sync=false)
    backward!(tape, output1 => seed1, output2 => seed2, ...; accumulate=false, ...)

Compute a vector-Jacobian product from the final `output` to the input arrays.
A one-element scalar loss defaults to a unit seed. Otherwise supply one value
to broadcast or an array of matching shape, element type and backend.

Reverse replay operates on private copies, leaving primal and seed arrays
untouched. Gradient buffers refer to the state *before* the first launch.
The optional Enzyme extension differentiates user kernels. Built-in derivative
rules are available without Enzyme for operations such as `array_sum!`.
Use `stream` to select the CUDA stream for the whole replay and `sync=true`
to wait for completion. Explicit stream or synchronization options require
all recorded arrays to use the same backend.
"""
function backward!(t::Tape, output::AbstractArray; seed=nothing, kwargs...)
    return backward!(t, output => seed; kwargs...)
end

function backward!(t::Tape, seed::Pair, more::Pair...; accumulate::Bool=false,
    stream=nothing, sync::Bool=false)
    _with_replay(t, first(seed), stream, sync) do
        adjoints = _prepare_replay(t, (seed, more...))
        _replay!(_reverse_launch!, t, adjoints, true)
        for (a, g) in adjoints
            if accumulate && haskey(t.gradients, a)
                t.gradients[a] .+= g
            else
                t.gradients[a] = g
            end
        end
    end
    return t
end

"""
    jvp(tape, output, input => tangent, ...; stream=nothing, sync=false)

Return the directional derivative of the final output using forward replay.
Unspecified inputs have zero tangents. This leaves gradients from backward!
and the original arrays unchanged.
"""
function jvp(t::Tape, output::AbstractArray, seed::Pair, more::Pair...; stream=nothing, sync::Bool=false)
    return _with_replay(t, output, stream, sync) do
        tangents = _prepare_replay(t, (seed, more...))
        result = _derivative_buffer(tangents, output)
        _replay!(_forward_launch!, t, tangents, false)
        result
    end
end
