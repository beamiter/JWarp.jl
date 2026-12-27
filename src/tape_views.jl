# Recorded views keep the parent's identity. Restrict their selectors to
# immutable, injective maps so both the values and the write locations can be
# reconstructed exactly during replay. General indexing has its own rules in
# array_gather! and array_scatter_add!.
_tape_index(::Any) = false
_tape_index(::Colon) = true
_tape_index(i::Integer) = isbits(i) && !(i isa Bool)
function _tape_index(i::Union{Base.Slice{<:Base.OneTo},Base.OneTo,UnitRange,StepRange})
    return isbits(i) && eltype(i) <: Integer && eltype(i) !== Bool &&
        step(i) isa Integer && !iszero(step(i))
end

function _check_tape_indices(a, indices)
    a isa DenseArray || throw(ArgumentError("a recorded view requires a dense parent"))
    length(indices) == ndims(a) && all(_tape_index, indices) ||
        throw(ArgumentError("use one integer, colon or strided integer range per parent dimension"))
    Base.require_one_based_indexing(a)
    # Base.checkbounds trusts a Slice created for a colon. An old view can
    # still carry the previous axis after a resize of its parent.
    for (d, i) in pairs(indices)
        i isa Base.Slice && i.indices != axes(a, d) && throw(BoundsError(a, indices))
    end
    checkbounds(a, indices...)
    return nothing
end

"""
    tape_view(a, indices...)

Create a `SubArray` retaining the dense parent `a` on CPU and CUDA. Use one
integer, colon or integer range per dimension. Scalar indices drop axes.
Negative strides are supported. The view and its parent share one derivative
buffer and one snapshot per kernel checkpoint segment.

An ordinary `view` is supported when it retains the parent in a `SubArray`.
On some backends contiguous views are dense arrays that lose this link.
Use `tape_view` to preserve it. Pass a parent at most once per recorded
operation and once per seed list, including via its views.
"""
function tape_view(a::AbstractArray, indices...)
    _check_tape_indices(a, indices)
    # GPUArrays can turn a contiguous view into another CuArray. Construct
    # the SubArray directly so even a contiguous selection retains its owner.
    return SubArray(a, Base.to_indices(a, indices))
end

function _tape_view_parent(v::SubArray)
    a, indices = parent(v), parentindices(v)
    _check_tape_indices(a, indices)
    # A manually constructed or stale view can have cached offsets or
    # strides inconsistent with the indices used to reconstruct it.
    SubArray(a, indices) === v ||
        throw(ArgumentError("recorded view has inconsistent layout"))
    return a
end

_tape_leaves(v::SubArray) = (_tape_view_parent(v),)
function _map_tape(f, v::SubArray)
    a = _tape_view_parent(v)
    b = f(a)
    # A view built after a resize may be valid for a and out of bounds
    # for the existing derivative buffer. SubArray itself trusts the indices.
    axes(a) == axes(b) || throw(DimensionMismatch("recorded array was resized"))
    return SubArray(b, parentindices(v))
end
_derivative_buffer(buffers, v::SubArray) = _map_tape(a -> _derivative_buffer(buffers, a), v)
Base.haskey(b::_ReplayBuffers, v::SubArray) = haskey(b, _tape_view_parent(v))
