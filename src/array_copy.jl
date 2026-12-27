struct _RecordedCopy{Y,X} <: _TapeEntry
    dest::Y
    src::X
    dest_start::Int
    src_start::Int
    count::Int
end
_saved_bytes(::_RecordedCopy) = 0

@kernel function _copy_elements!(dest, src, d, s)
    i = @index(Global, Linear)
    @inbounds dest[d+i] = src[s+i]
end

@kernel function _copy_elements_reverse!(dy, dx, d, s)
    i = @index(Global, Linear)
    @inbounds begin
        dx[s+i] += dy[d+i]
        dy[d+i] = zero(eltype(dy))
    end
end

function _copy_window!(dest, src, d, s, count)
    iszero(count) && return nothing
    if dest isa DenseArray && src isa DenseArray
        copyto!(dest, d+1, src, s+1, count)
    else
        launch!(_copy_elements!, dest, src, d, s; ndrange=count, tape=nothing)
    end
    return nothing
end

function _copy_start(a, offset, n)
    offset isa Integer && !(offset isa Bool) && offset > 0 ||
        throw(ArgumentError("copy offsets must be positive one-based integers"))
    # Check bounds before conversion or addition, including for large unsigned
    # indices and counts. Keep internal displacements zero-based.
    offset-1 <= length(a)-n || throw(DimensionMismatch("copy window exceeds array length"))
    return Int(offset-1)
end

function _copy_roots(a)
    leaves = _tape_leaves(a)
    all(x -> x isa DenseArray, leaves) ||
        throw(ArgumentError("array_copy! requires dense storage or fixed views of it"))
    return leaves
end

"""
    array_copy!(dest, src; dest_offset=1, src_offset=1, count=0,
                stream=nothing, sync=false, tape=...)

Copy elements in Julia linear order between disjoint arrays of the same
element type on one backend. Offsets are one-based starting indices into
the logical arrays. As in Warp, a zero count means the full source length.
Use a positive count for a partial copy. Dense arrays, `tape_view` selections
and `Vec3SoA` are supported.

The reverse rule adds the destination adjoint to the source in the copied
window and clears that part of the old destination's adjoint. The remainder
of the destination passes through unchanged. No snapshots are required.
"""
function array_copy!(dest::AbstractArray, src::AbstractArray;
    dest_offset=1, src_offset=1, count=0, sync::Bool=false, stream=nothing,
    tape::Union{Nothing,Tape}=_current_tape())
    T = eltype(dest)
    T === eltype(src) && isbitstype(T) ||
        throw(ArgumentError("copy requires the same isbits element type"))
    count isa Integer && !(count isa Bool) && count >= 0 ||
        throw(ArgumentError("copy count must be a nonnegative integer"))
    count <= length(src) || throw(DimensionMismatch("copy count exceeds source length"))
    n = iszero(count) ? length(src) : Int(count)
    d, s = _copy_start(dest, dest_offset, n), _copy_start(src, src_offset, n)
    Base.require_one_based_indexing(dest, src)
    backend = get_backend(dest)
    _check_backend(backend, dest, src)
    _check_writable(dest)
    return _with_stream(backend, stream) do
        if tape === nothing
            _check_noalias(_copy_roots(dest), _copy_roots(src))
        else
            _is_active(T) ||
                throw(ArgumentError("recorded copies require differentiable elements"))
            _validate_tape_args(tape, (dest, src))
        end
        _copy_window!(dest, src, d, s, n)
        sync && synchronize(backend)
        tape === nothing || _commit!(tape, _RecordedCopy(dest, src, d, s, n), (dest, src))
        dest
    end
end

function _forward_launch!(e::_RecordedCopy, tangents)
    return _copy_window!(tangents[e.dest], tangents[e.src], e.dest_start, e.src_start, e.count)
end

function _reverse_launch!(e::_RecordedCopy, adjoints)
    launch!(_copy_elements_reverse!, adjoints[e.dest], adjoints[e.src], e.dest_start, e.src_start;
        ndrange=e.count, tape=nothing)
    return nothing
end
