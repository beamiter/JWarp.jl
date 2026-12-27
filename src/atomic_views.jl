# Atomix needs a scalar pointer. Linear indices in a strided view need not
# be linear displacements in its parent, and GPU atomics dispatch on the
# underlying device array. Map the index before issuing the operation.
Base.@propagate_inbounds function _atomic_parent_index(v::SubArray, i::Integer)
    @boundscheck checkbounds(v, i)
    @inbounds begin
        local_indices = Tuple(CartesianIndices(v)[i])
        indices = Base.reindex(parentindices(v), local_indices)
        return LinearIndices(parent(v))[indices...]
    end
end

Base.@propagate_inbounds atomic_add!(a::SubArray, i::Integer, v) =
    atomic_add!(parent(a), _atomic_parent_index(a, i), v)
Base.@propagate_inbounds atomic_sub!(a::SubArray, i::Integer, v) =
    atomic_sub!(parent(a), _atomic_parent_index(a, i), v)
Base.@propagate_inbounds atomic_min!(a::SubArray, i::Integer, v) =
    atomic_min!(parent(a), _atomic_parent_index(a, i), v)
Base.@propagate_inbounds atomic_max!(a::SubArray, i::Integer, v) =
    atomic_max!(parent(a), _atomic_parent_index(a, i), v)

# Reinterpreting a view directly requires unit stride along its first
# dimension. Expose the components of each packed value in the dense parent
# first, then select every component of each requested value. Keep the
# selected axes intact for the linear-to-parent mapping above.
function _scatter_storage(::Type{T}, a::SubArray{E,N,P}) where {T,E,N,P<:DenseArray}
    E <: Real && return a
    data = reinterpret(reshape, T, parent(a))
    indices = parentindices(a)
    if ndims(data) > ndims(parent(a))
        indices = (Base.Slice(axes(data, 1)), indices...)
    end
    return SubArray(data, indices)
end
