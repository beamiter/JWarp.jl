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

@inline function _morton_code(box, bounds)
    p = _center(box)
    a, b = bounds.lower, bounds.upper
    x = _morton_axis(p.x, a.x, b.x)
    y = _morton_axis(p.y, a.y, b.y)
    z = _morton_axis(p.z, a.z, b.z)
    return x | y << 1 | z << 2
end

@inline _scene_box(bounds::AABB) = bounds
@inline _scene_box(bounds::AbstractVector) = @inbounds bounds[1]

@kernel function _morton_keys!(keys, boxes, bounds)
    i = @index(Global, Linear)
    @inbounds begin
        code = _morton_code(boxes[i], _scene_box(bounds))
        keys[i] = UInt64(code) << 32 | UInt64(i)
    end
end

const _MORTON_GROUP_DEPTH = 7
const _MORTON_GROUP_WIDTH = 1 << _MORTON_GROUP_DEPTH

@inline _group_key(::Type{UInt64}, key, i) = key
@inline _group_key(::Type{Tuple{UInt64,Int32}}, key, i) = (key, Int32(i))

@inline function _group_codes!(keys, boxes, order, start, stop, bounds, lane, stride)
    @inbounds for k in (start+lane-1):stride:(stop-1)
        i = order[k]
        # A stable sort of these keys uses original item IDs as tiebreakers.
        code = UInt64(start) << 32 | UInt64(_morton_code(boxes[i], bounds))
        keys[i] = _group_key(eltype(keys), code, i)
    end
    return nothing
end

@kernel function _short_group_codes!(keys, boxes, labels, order, cpu)
    i = @index(Global, Linear)
    @inbounds if i == 1 || labels[i] != labels[i-1]
        stop = lower_bound(labels, Int(labels[i])+1, i, length(labels)+1)
        if cpu || stop-i <= _MORTON_GROUP_WIDTH
            bounds = boxes[order[i]]
            for k in (i+1):(stop-1)
                bounds = union(bounds, boxes[order[k]])
            end
            _group_codes!(keys, boxes, order, i, stop, bounds, 1, 1)
        end
    end
end

# Every group longer than W contains exactly one aligned rank 1+kW
# among its first W entries. Its workgroup computes the union and codes
# cooperatively, without a separate list of large groups or host reads.
@kernel function _long_group_codes!(keys, boxes, labels, order, empty)
    block = @index(Group, Linear)
    lane = @index(Local, Linear)
    tile = @localmem eltype(boxes) (_MORTON_GROUP_WIDTH,)
    rank = (block-1)*_MORTON_GROUP_WIDTH+1
    label = @inbounds Int(labels[rank])
    start = lower_bound(labels, label, 1, rank+1)
    stop = lower_bound(labels, label+1, rank, length(labels)+1)
    active = stop-start > _MORTON_GROUP_WIDTH && rank-start < _MORTON_GROUP_WIDTH
    bounds = empty
    if active
        @inbounds for k in (start+lane-1):_MORTON_GROUP_WIDTH:(stop-1)
            bounds = union(bounds, boxes[order[k]])
        end
    end
    @inbounds tile[lane] = bounds
    @synchronize
    for level in (_MORTON_GROUP_DEPTH-1):-1:0
        stride = 1 << level
        @inbounds if lane <= stride
            tile[lane] = union(tile[lane], tile[lane+stride])
        end
        @synchronize
    end
    if active
        @inbounds _group_codes!(keys, boxes, order, start, stop, tile[1], lane, _MORTON_GROUP_WIDTH)
    end
end

function _fill_group_codes!(keys, boxes, index, empty)
    labels, order = index.sorted, index.order
    cpu = get_backend(boxes) isa CPU
    launch!(_short_group_codes!, keys, boxes, labels, order, cpu; tape=nothing)
    if !cpu && length(boxes) > _MORTON_GROUP_WIDTH
        width = _MORTON_GROUP_WIDTH
        launch!(_long_group_codes!, keys, boxes, labels, order, empty;
            ndrange=cld(length(boxes), width)*width, workgroupsize=width, tape=nothing)
    end
    return keys
end

@inline _morton_item(key::UInt64) = _key_low(key)
@inline _morton_item(key::Tuple{UInt64,Int32}) = last(key)
@inline _morton_item(item::Integer) = Int32(item)

# After a subtree, visit its right sibling. For a right child, first
# climb to the nearest ancestor that is a left child.
@inline function _escape_link(i)
    while i > 1 && isodd(i)
        i >>= 1
    end
    return i == 1 ? Int32(0) : Int32(i+1)
end

@kernel function _place_leaves!(nodes, boxes, keys, width, status)
    rank = @index(Global, Linear)
    @inbounds if _rebuild_valid(status)
        n = length(boxes)
        leaf = _leaf_at_rank(n, width, rank)
        id = _morton_item(keys[rank])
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
    keys = similar(boxes, UInt64)
    order = if tree.groups === nothing
        scene = mapreduce(identity, union, boxes; init=empty_box)
        launch!(_morton_keys!, keys, boxes, scene; tape=nothing)
        sort!(keys)
    else
        sortperm(_fill_group_codes!(keys, boxes, tree.groups, empty_box))
    end
    launch!(_place_leaves!, tree.nodes, boxes, order, prevpow(2, n), nothing; ndrange=n, tape=nothing)
    return _update_tree!(tree)
end

"""
    rebuild!(tree, boxes; builder=:auto, sync=false, stream=nothing)
    rebuild!(tree, lowers, uppers; ...)

Reorder the leaves and recompute all bounds in the same node storage.
The number of items must remain fixed. Morton construction sorts on
the input backend. Groups use independent bounding boxes and retain their
label ranges. Validation and, for an ungrouped tree, global bounds require
reductions.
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
