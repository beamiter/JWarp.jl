# A group is a consecutive interval of the depth-first leaf order. This
# keeps the same complete heap and refit kernels for arbitrary group sizes.
struct _GroupIndex{I<:AbstractVector{Int32}}
    labels::I
    sorted::I
    order::I
    width::Int
end
Adapt.@adapt_structure _GroupIndex
_buffers(index::_GroupIndex) = (index.labels, index.sorted, index.order)

_group_index(boxes, ::Nothing) = nothing
function _group_index(boxes, groups::AbstractVector{<:Integer})
    n = length(boxes)
    _check_lengths(n, groups)
    _check_device(groups)
    backend = get_backend(boxes)
    source = if backend isa CPU || _index_backend(groups) isa CPU
        _host_vector(groups)
    else
        _check_backend(backend, groups)
        groups
    end
    all(i -> typemin(Int32) <= i <= typemax(Int32), source) ||
        throw(ArgumentError("group labels must fit Int32"))
    labels = similar(boxes, Int32, n)
    copyto!(labels, Int32.(source))
    # This permutation is independent of geometry. Every rebuild can reuse
    # the original item order within each label.
    order = iszero(n) ? similar(labels) : Int32.(sortperm(labels))
    sorted = iszero(n) ? similar(labels) : labels[order]
    return _GroupIndex(labels, sorted, order, iszero(n) ? 1 : prevpow(2, n))
end

# A complete heap can have leaves at two consecutive levels. The deeper
# leaves come first in depth-first traversal order.
@inline function _leaf_at_rank(n, width, rank)
    deep = 2*(n-width)
    return rank <= deep ? 2width+rank-1 : n+rank-deep-1
end

# In a binary heap the bits following the leading 1 describe the path
# from the root (0 = left, 1 = right). Left-aligning all paths gives a
# nondecreasing depth-first key. A node and its leftmost leaf share a key.
# Testing the key is essential when a rejected internal node's escape link
# jumps past the last leaf of a group.
@inline _path_key(i) = UInt32(i) << leading_zeros(UInt32(i))
# Fill the bits below this path with ones to get the interval's upper
# endpoint. An aggregate may only be used when the entire subtree fits.
@inline _path_end(i) = ~(~UInt32(i) << leading_zeros(UInt32(i)))
struct _GroupWindow
    start::Int32
    last::UInt32
end
@inline _within_group(::Union{Nothing,_GroupIndex}, i) = true
@inline _within_group(window::_GroupWindow, i) = _path_key(i) <= window.last
@inline _within_subtree(::Union{Nothing,_GroupIndex}, i) = true
@inline _within_subtree(window::_GroupWindow, i) = _path_end(i) <= window.last
@inline _group_start(::Union{Nothing,_GroupIndex}) = Int32(1)
@inline _group_start(window::_GroupWindow) = window.start

"""
    bvh_get_group_root(tree, group)

Look up a group in a grouped BVH inside a kernel. The result is an opaque
positive integer for use as a final query argument. A missing group returns
-1, which selects the global tree in query functions, as in Warp. Test this
sentinel before querying when missing groups should give no hits.
"""
@inline function bvh_get_group_root(b::BVH, group::Integer)
    b.groups isa _GroupIndex || return Int32(-1)
    labels = b.groups.sorted
    i = lower_bound(labels, group)
    return @inbounds i <= length(labels) && labels[i] == group ? Int32(i) : Int32(-1)
end

@inline function _group_window(b::BVH, root::Integer)
    n = length(b)
    if root == -1 && n > 0
        return _GroupWindow(Int32(1), typemax(UInt32))
    end
    if b.groups isa _GroupIndex && 1 <= root <= n
        labels = b.groups.sorted
        group = @inbounds labels[root]
        if root == 1 || (@inbounds labels[root-1] != group)
            stop = lower_bound(labels, Int(group)+1, root, n+1)-1
            first_leaf = Int32(_leaf_at_rank(n, b.groups.width, Int(root)))
            last_leaf = _leaf_at_rank(n, b.groups.width, stop)
            # Climb to the highest ancestor with this same leftmost leaf.
            start = first_leaf >> trailing_zeros(first_leaf)
            return _GroupWindow(start, _path_end(last_leaf))
        end
    end
    return _GroupWindow(Int32(0), UInt32(0))
end

@inline _scoped_bvh(b::BVH, root) = BVH(b.nodes, _group_window(b, root))

@inline bvh_query_aabb(b::BVH, box::AABB, root::Integer) =
    bvh_query_aabb(_scoped_bvh(b, root), box)
@inline bvh_query_aabb(b::BVH, lo::Vec3, hi::Vec3, root::Integer) =
    bvh_query_aabb(_scoped_bvh(b, root), lo, hi)
@inline bvh_query_sphere(b::BVH, p::Vec3, r::Real, root::Integer) =
    bvh_query_sphere(_scoped_bvh(b, root), p, r)
@inline bvh_query_ray(b::BVH, p::Vec3, d::Vec3, max_t::Real, root::Integer) =
    bvh_query_ray(_scoped_bvh(b, root), p, d, max_t)
