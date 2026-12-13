# Linearize box centroids using a 30-bit Morton code. Item IDs in the low
# half of each key provide deterministic ordering for coincident centers.
@inline function _morton_axis(x::T, lo::T, hi::T) where {T}
    hi == lo && return UInt32(0)
    width = hi-lo
    u = isfinite(width) ? (x-lo)/width : (x/2-lo/2)/(hi/2-lo/2)
    q = floor(UInt32, clamp(T(1024)*u, zero(T), T(1023)))
    result = UInt32(0)
    for i in 0:9
        result |= ((q >> i) & UInt32(1)) << (3i)
    end
    return result
end

@kernel function _morton_keys!(keys, boxes, bounds)
    i = @index(Global, Linear)
    @inbounds begin
        p = _center(boxes[i])
        a, b = bounds.lower, bounds.upper
        x = _morton_axis(p.x, a.x, b.x)
        y = _morton_axis(p.y, a.y, b.y)
        z = _morton_axis(p.z, a.z, b.z)
        code = x | y << 1 | z << 2
        keys[i] = UInt64(code) << 32 | UInt64(i)
    end
end

# After a subtree, visit its right sibling. For a right child, first
# climb to the nearest ancestor that is a left child.
@inline function _escape_link(i)
    while i > 1 && isodd(i)
        i >>= 1
    end
    return i == 1 ? Int32(0) : Int32(i+1)
end

@kernel function _place_leaves!(nodes, boxes, keys, width)
    rank = @index(Global, Linear)
    @inbounds begin
        n = length(boxes)
        leaf = _leaf_at_rank(n, width, rank)
        id = _key_low(keys[rank])
        box = boxes[id]
        nodes[leaf] = _BVHNode(box, id, _escape_link(leaf))
        if rank < n
            nodes[rank] = _BVHNode(box, Int32(0), _escape_link(rank))
        end
    end
end

function _morton_build!(tree, boxes::AbstractVector{AABB{T}}) where {T}
    n = length(boxes)
    iszero(n) && return tree
    all(_valid, boxes) || throw(ArgumentError("bounds must be finite and ordered"))
    empty_box = AABB(Vec3{T}(Inf), Vec3{T}(-Inf))
    scene = mapreduce(identity, union, boxes; init=empty_box)
    keys = similar(boxes, UInt64)
    launch!(_morton_keys!, keys, boxes, scene; tape=nothing)
    sort!(keys)
    if tree.groups !== nothing
        # A stable secondary sort by label keeps the Morton and item order
        # within each group. All intermediate arrays remain on the device.
        ids = _key_low.(keys)
        keys = keys[sortperm(tree.groups.labels[ids])]
    end
    launch!(_place_leaves!, tree.nodes, boxes, keys, prevpow(2, n); ndrange=n, tape=nothing)
    return _update_tree!(tree)
end

"""
    rebuild!(tree, boxes; builder=:auto, sync=false, stream=nothing)
    rebuild!(tree, lowers, uppers; ...)

Reorder the leaves and recompute all bounds in the same node storage.
The number of items must remain fixed. Morton construction sorts on
the input backend and reads back validation and overall bounds.
"""
function rebuild!(tree::BVH{T}, boxes::AbstractVector{AABB{T}};
    builder=:auto, sync=false, stream=nothing) where {T}
    _check_lengths(length(tree), boxes)
    backend = get_backend(tree)
    _check_backend(backend, tree, boxes)
    _with_stream(backend, stream) do
        _check_noalias(tree.nodes, boxes)
        if _use_morton(backend, builder)
            _morton_build!(tree, boxes)
        else
            other = _build_bvh(_host_vector(boxes), boxes, tree.groups)
            copyto!(tree.nodes, other.nodes)
        end
        sync && synchronize(backend)
    end
    return tree
end

function rebuild!(tree::BVH{T}, lowers::AbstractVector{Vec3{T}}, uppers::AbstractVector{Vec3{T}};
    stream=nothing, kwargs...) where {T}
    _check_lengths(length(tree), lowers, uppers)
    backend = get_backend(tree)
    _check_backend(backend, tree, lowers, uppers)
    return _with_stream(backend, stream) do
        rebuild!(tree, _bounds(lowers, uppers, length(tree)); kwargs...)
    end
end
