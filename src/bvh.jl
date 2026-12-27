# A complete binary tree in heap order. Internal nodes 1:n-1 have children
# 2i and 2i+1, leaves n:2n-1 refer to the original primitive indices. The
# escape link points past a subtree in depth-first order, zero ends traversal.
# This costs one Int32 per node and avoids per-thread stacks on the GPU.
struct _BVHNode{T<:AbstractFloat}
    bounds::AABB{T}
    item::Int32
    escape::Int32
end

"""
    BVH(boxes; builder=:auto, groups=nothing)
    BVH(lowers, uppers; builder=:auto, groups=nothing)

Build a hierarchy over closed axis-aligned boxes. The default uses centroid
partitioning on the CPU and Morton ordering on other backends. Select
`builder=:median` to partition on the host or `builder=:morton` to sort on
the input backend. Iterators yield one-based original item indices. Refit
updates bounds. Rebuild also changes the assignment of items to leaves.
Optional integer group labels are copied, one per item. Use
[`bvh_get_group_root`](@ref) to restrict a query to one label.
"""
struct BVH{T<:AbstractFloat,N<:AbstractVector{_BVHNode{T}},G}
    nodes::N
    groups::G
end

Adapt.@adapt_structure BVH
_buffers(bvh::BVH) = (bvh.nodes, _buffers(bvh.groups)...)
Base.length(bvh::BVH) = (length(bvh.nodes) + 1) ÷ 2
get_backend(bvh::BVH) = get_backend(bvh.nodes)

_host_vector(v::Vector) = v
_host_vector(v::AbstractVector) = Array(v)

function _copy_like(prototype, data::Vector{T}) where {T}
    out = similar(prototype, T, length(data))
    copyto!(out, data)
    return out
end

@inline _center(b::AABB{T}) where {T} = b.lower * T(0.5) + b.upper * T(0.5)

function _build_subtree!(nodes, boxes, ids, i, escape, groups)
    n = length(ids)
    if n == 1
        id = first(ids)
        bounds = boxes[id]
        nodes[i] = _BVHNode(bounds, id, Int32(escape))
        return bounds
    end

    # Fill the last level left to right, so a partially full level never
    # requires padding. Split the widest axis of the centroids at that rank.
    width = prevpow(2, n)
    left_count = width ÷ 2 + min(n - width, width ÷ 2)
    # Across labels, split the already group-sorted range. Within one
    # label, retain spatial partitioning without changing its extent.
    if groups === nothing || groups[first(ids)] == groups[last(ids)]
        lo = hi = _center(boxes[first(ids)])
        for id in ids
            p = _center(boxes[id])
            lo, hi = min.(lo, p), max.(hi, p)
        end
        axis = argmax(hi - lo)
        partialsort!(ids, left_count; by=id -> _center(boxes[id])[axis])
    end
    left = _build_subtree!(nodes, boxes, view(ids, 1:left_count), 2i, 2i+1, groups)
    right = _build_subtree!(nodes, boxes, view(ids, (left_count+1):n), 2i+1, escape, groups)
    bounds = union(left, right)
    nodes[i] = _BVHNode(bounds, Int32(0), Int32(escape))
    return bounds
end

function _build_bvh(boxes::Vector{AABB{T}}, prototype, groups) where {T}
    n = length(boxes)
    n <= (typemax(Int32) ÷ 2) + 1 || throw(ArgumentError("too many primitives for Int32 nodes"))
    all(_valid, boxes) || throw(ArgumentError("bounds must be finite and ordered"))
    nodes = Vector{_BVHNode{T}}(undef, max(0, 2n-1))
    if n > 0
        ids = groups === nothing ? collect(Int32(1):Int32(n)) : Array(groups.order)
        labels = groups === nothing ? nothing : _host_vector(groups.labels)
        _build_subtree!(nodes, boxes, ids, 1, 0, labels)
    end
    return BVH(_copy_like(prototype, nodes), groups)
end

function _use_morton(backend, builder)
    builder === :auto && return !(backend isa CPU)
    builder in (:median, :morton) || throw(ArgumentError("expected :auto, :median or :morton"))
    return builder === :morton
end

function BVH(boxes::AbstractVector{AABB{T}}; builder=:auto, groups=nothing) where {T}
    Base.require_one_based_indexing(boxes)
    _check_device(boxes)
    n = length(boxes)
    n <= (typemax(Int32) ÷ 2) + 1 || throw(ArgumentError("too many primitives for Int32 nodes"))
    index = _group_index(boxes, groups)
    _use_morton(get_backend(boxes), builder) || return _build_bvh(_host_vector(boxes), boxes, index)
    tree = BVH(similar(boxes, _BVHNode{T}, max(0, 2n-1)), index)
    return _morton_build!(tree, boxes)
end

@kernel function _make_bounds!(boxes, data, extra)
    i = @index(Global, Linear)
    @inbounds boxes[i] = _refit_box(data, extra, i)
end

function _bounds(data::AbstractVector{Vec3{T}}, extra, n) where {T}
    boxes = similar(data, AABB{T}, n)
    return launch!(_make_bounds!, boxes, data, extra; tape=nothing)
end

function BVH(lowers::AbstractVector{Vec3{T}}, uppers::AbstractVector{Vec3{T}};
    builder=:auto, groups=nothing) where {T}
    _check_lengths(length(lowers), lowers, uppers)
    _check_backend(get_backend(lowers), lowers, uppers)
    return BVH(_bounds(lowers, uppers, length(lowers)); builder, groups)
end

struct _RayBounds{T}
    origin::Vec3{T}
    direction::Vec3{T}
    max_t::T
end

struct _SphereBounds{T}
    center::Vec3{T}
    radius::T
end

@inline _intersects(b::AABB, q::AABB) = overlaps(b, q)
@inline _intersects(b::AABB, q::_RayBounds) = _ray_overlaps(b, q.origin, q.direction, q.max_t)
@inline _intersects(b::AABB, q::_SphereBounds) =
    q.radius >= 0 && _within_radius(q.center - clamp.(q.center, b.lower, b.upper), q.radius)

struct _BVHQuery{B<:BVH,Q}
    bvh::B
    shape::Q
end

Base.IteratorSize(::Type{<:_BVHQuery}) = Base.SizeUnknown()
Base.eltype(::Type{<:_BVHQuery}) = Int32

@inline _root(bvh::BVH) = isempty(bvh.nodes) ? Int32(0) : _group_start(bvh.groups)

# Accept an updated shape at each step so closest-hit searches can tighten
# their bounds immediately. Return a sentinel instead of allocating a stack.
@inline function _next_leaf(bvh, shape, i)
    while i != 0 && _within_group(bvh.groups, i)
        node = @inbounds bvh.nodes[i]
        if _intersects(node.bounds, shape)
            node.item != 0 && return node.item, node.escape
            i += i
        else
            i = node.escape
        end
    end
    return Int32(0), Int32(0)
end

@inline function Base.iterate(q::_BVHQuery, i=_root(q.bvh))
    item, next = _next_leaf(q.bvh, q.shape, i)
    return iszero(item) ? nothing : (item, next)
end

"""Iterate over primitive bounds overlapping a closed box."""
@inline bvh_query_aabb(bvh::BVH{T}, box::AABB{T}) where {T} = _BVHQuery(bvh, box)
@inline bvh_query_aabb(bvh::BVH, lo::Vec3, hi::Vec3) = bvh_query_aabb(bvh, AABB(lo, hi))

"""Iterate over primitive bounds intersecting a sphere, including tangencies."""
@inline function bvh_query_sphere(bvh::BVH{T}, center::Vec3{T}, radius::Real) where {T}
    return _BVHQuery(bvh, _SphereBounds(center, T(radius)))
end

"""Iterate over bounds crossed by a nonzero ray up to and including max_t."""
@inline function bvh_query_ray(bvh::BVH{T}, o::Vec3{T}, d::Vec3{T}, max_t::Real=T(Inf)) where {T}
    return _BVHQuery(bvh, _RayBounds(o, d, iszero(d) ? -one(T) : T(max_t)))
end

@inline _refit_box(boxes, ::Nothing, i) = @inbounds boxes[i]
@inline _refit_box(lowers, uppers, i) = @inbounds AABB(lowers[i], uppers[i])

@kernel function _update_leaves!(nodes, n, data, extra)
    j = @index(Global, Linear)
    i = n + j - 1
    @inbounds begin
        old = nodes[i]
        nodes[i] = _BVHNode(_refit_box(data, extra, old.item), old.item, old.escape)
    end
end

@inline _rebuild_valid(::Nothing) = true
@inline _rebuild_valid(status) = @inbounds iszero(status[1])

@kernel function _update_parents!(nodes, first, status)
    j = @index(Global, Linear)
    i = first + j - 1
    @inbounds if _rebuild_valid(status)
        old = nodes[i]
        bounds = union(nodes[2i].bounds, nodes[2i+1].bounds)
        nodes[i] = _BVHNode(bounds, old.item, old.escape)
    end
end

function _refit!(bvh::BVH, data, extra; workgroupsize=256, sync=false, stream=nothing)
    n = length(bvh)
    nodes = bvh.nodes
    launch!(
        _update_leaves!,
        nodes,
        n,
        data,
        extra;
        ndrange=n,
        workgroupsize,
        stream,
        sync=sync && n<=1,
        tape=nothing,
    )
    return _update_tree!(bvh; workgroupsize, sync, stream)
end

function _update_tree!(bvh::BVH; workgroupsize=256, sync=false, stream=nothing, status=nothing)
    # A launch per level provides a device-wide barrier without host reads.
    last = length(bvh)-1
    while last > 0
        first = prevpow(2, last)
        launch!(_update_parents!, bvh.nodes, first, status; ndrange=last-first+1,
            workgroupsize, stream, sync=sync && first==1, tape=nothing)
        last = first-1
    end
    return bvh
end

"""
    refit!(bvh, boxes; sync=false)
    refit!(bvh, lowers, uppers; sync=false)

Update bounds while preserving topology and item IDs. Supply finite ordered
bounds in the original order. They are read on the device without host copies.
"""
function refit!(bvh::BVH{T}, boxes::AbstractVector{AABB{T}}; kwargs...) where {T}
    _check_lengths(length(bvh), boxes)
    return _refit!(bvh, boxes, nothing; kwargs...)
end

function refit!(
    bvh::BVH{T},
    lowers::AbstractVector{Vec3{T}},
    uppers::AbstractVector{Vec3{T}};
    kwargs...,
) where {T}
    _check_lengths(length(bvh), lowers, uppers)
    return _refit!(bvh, lowers, uppers; kwargs...)
end
