"""
    BVHRebuildWorkspace(tree_or_mesh; stream=nothing)

Reserve scratch for Morton [`rebuild!`](@ref) on a BVH or a mesh. The
workspace can be shared sequentially across hierarchies with the same
backend, coordinate type, primitive count and choice of grouping. It does
not retain the geometry. Its one-element `status` stores the count of
invalid boxes in the latest rebuild. With `check=false`, the rebuild
requires no host readback and can be captured in a CUDA graph.
"""
struct BVHRebuildWorkspace{B,K,S,L,I}
    boxes::B
    keys::K
    sort::S
    levels::L
    status::I
end

_buffers(w::BVHRebuildWorkspace) =
    (w.boxes, w.keys, _buffers(w.sort)..., w.levels..., w.status)
get_backend(w::BVHRebuildWorkspace) = get_backend(w.boxes)

# Grouped keys carry the item ID explicitly because the sort is in place.
_rebuild_key_type(::Nothing) = UInt64
_rebuild_key_type(::_GroupIndex) = Tuple{UInt64,Int32}

function _bounds_levels(boxes)
    length(boxes) <= 1 && return ()
    level = similar(boxes, cld(length(boxes), _MORTON_GROUP_WIDTH))
    return (level, _bounds_levels(level)...)
end

function BVHRebuildWorkspace(tree::BVH{T}; stream=nothing) where {T}
    backend = get_backend(tree)
    _check_backend(backend, tree)
    return _with_stream(backend, stream) do
        boxes = similar(tree.nodes, AABB{T}, length(tree))
        keys = similar(tree.nodes, _rebuild_key_type(tree.groups), length(tree))
        levels = tree.groups === nothing && !(backend isa CPU) ? _bounds_levels(boxes) : ()
        return BVHRebuildWorkspace(boxes, keys, _SortWorkspace(keys), levels,
            fill!(similar(tree.nodes, Int32, 1), 0))
    end
end
BVHRebuildWorkspace(m::Mesh; kwargs...) = BVHRebuildWorkspace(m.bvh; kwargs...)

@inline _rebuild_box(data, extra, i) = _refit_box(data, extra, i)
@inline function _rebuild_box(points::AbstractVector{Vec3{T}}, ids::AbstractVector{Int32}, i) where {T}
    j = 3Int(i)
    u, v, w = @inbounds ids[j-2], ids[j-1], ids[j]
    n = length(points)
    if !(1 <= u <= n && 1 <= v <= n && 1 <= w <= n)
        return AABB(Vec3{T}(Inf), Vec3{T}(-Inf))
    end
    a, b, c = @inbounds points[u], points[v], points[w]
    # Device min/max can select the finite argument when its peer is NaN.
    if all(isfinite, a) && all(isfinite, b) && all(isfinite, c)
        return _triangle_bounds(a,b,c)
    end
    return AABB(Vec3{T}(Inf), Vec3{T}(-Inf))
end

@kernel function _stage_bounds!(boxes, status, data, extra)
    i = @index(Global, Linear)
    @inbounds begin
        box = _rebuild_box(data, extra, i)
        if !_valid(box)
            atomic_add!(status, 1, Int32(1))
            p = zero(box.lower)
            box = AABB(p,p)
        end
        boxes[i] = box
    end
end

# Reduce global bounds on the device. Even the last, single box remains
# in device storage so a captured rebuild observes the current geometry.
@kernel function _reduce_bounds!(dest, boxes, empty)
    i = @index(Global, Linear)
    group = @index(Group, Linear)
    lane = @index(Local, Linear)
    tile = @localmem eltype(boxes) (_MORTON_GROUP_WIDTH,)
    @inbounds tile[lane] = i <= length(boxes) ? boxes[i] : empty
    @synchronize
    for level in (_MORTON_GROUP_DEPTH-1):-1:0
        stride = 1 << level
        @inbounds if lane <= stride
            tile[lane] = union(tile[lane], tile[lane+stride])
        end
        @synchronize
    end
    @inbounds lane == 1 && (dest[group] = tile[1])
end

function _workspace_bounds(w, empty)
    get_backend(w) isa CPU && return mapreduce(identity, union, w.boxes; init=empty)
    src = w.boxes
    width = _MORTON_GROUP_WIDTH
    for level in w.levels
        _check_lengths(cld(length(src),width), level)
        launch!(_reduce_bounds!, level, src, empty;
            ndrange=length(level)*width, workgroupsize=width, tape=nothing)
        src = level
    end
    return src
end

function _workspace_rebuild!(tree::BVH{T}, w, data, extra, check) where {T}
    n = length(tree)
    _check_lengths(n, w.boxes, w.keys)
    _check_lengths(1, w.status)
    eltype(w.boxes) === AABB{T} || throw(ArgumentError("workspace coordinate type mismatch"))
    eltype(w.keys) === _rebuild_key_type(tree.groups) ||
        throw(ArgumentError("workspace and BVH must agree on grouping"))
    _check_backend(get_backend(tree), tree, w, data, extra)
    _check_two_outputs(tree.nodes, w, tree.groups, data, extra)
    fill!(w.status, Int32(0))
    n == 0 && return nothing
    launch!(_stage_bounds!, w.boxes, w.status, data, extra; tape=nothing)
    status = w.status
    if check
        invalid = only(Array(w.status))
        invalid == 0 || throw(ArgumentError("found $invalid invalid bounding boxes or mesh faces"))
        status = nothing
    end
    empty = AABB(Vec3{T}(Inf), Vec3{T}(-Inf))
    if tree.groups === nothing
        bounds = _workspace_bounds(w, empty)
        launch!(_morton_keys!, w.keys, w.boxes, bounds; tape=nothing)
    else
        _fill_group_codes!(w.keys, w.boxes, tree.groups, empty)
    end
    _sort_inplace!(w.keys, w.sort)
    launch!(_place_leaves!, tree.nodes, w.boxes, w.keys, prevpow(2,n), status;
        ndrange=n, tape=nothing)
    _update_tree!(tree; status)
    return status
end

"""
    rebuild!(tree, workspace::BVHRebuildWorkspace, boxes; check=true, stream=nothing, sync=false)
    rebuild!(tree, workspace::BVHRebuildWorkspace, lowers, uppers; ...)
    rebuild!(mesh, workspace::BVHRebuildWorkspace; ...)

Rebuild in existing storage with Morton ordering, including group-local
bounds and optional winding moments. Invalid boxes leave all nodes and
moments unchanged. By default the call reads `workspace.status` and
throws on invalid data. Use `check=false` for CUDA graph capture and
inspect `workspace.status[1]` after replay. Mesh faces with invalid vertex
indices count as invalid bounds. Vector lengths are checked on the host
even with `check=false`. Restore invalid inputs before making further queries.
"""
function rebuild!(tree::BVH{T}, w::BVHRebuildWorkspace, boxes::AbstractVector{AABB{T}};
    check::Bool=true, stream=nothing, sync=false) where {T}
    _check_lengths(length(tree), boxes)
    backend = get_backend(tree)
    return _with_stream(backend, stream) do
        _workspace_rebuild!(tree, w, boxes, nothing, check)
        sync && synchronize(backend)
        return tree
    end
end

function rebuild!(tree::BVH{T}, w::BVHRebuildWorkspace, lowers::AbstractVector{Vec3{T}},
    uppers::AbstractVector{Vec3{T}}; check::Bool=true, stream=nothing, sync=false) where {T}
    _check_lengths(length(tree), lowers, uppers)
    backend = get_backend(tree)
    return _with_stream(backend, stream) do
        _workspace_rebuild!(tree, w, lowers, uppers, check)
        sync && synchronize(backend)
        return tree
    end
end

function rebuild!(m::Mesh, w::BVHRebuildWorkspace; check::Bool=true, stream=nothing, sync=false)
    backend = get_backend(m)
    _check_backend(backend, m)
    return _with_stream(backend, stream) do
        _check_noalias(w, m.winding)
        status = _workspace_rebuild!(m.bvh, w, m.points, m.indices, check)
        _update_winding!(m; status)
        sync && synchronize(backend)
        return m
    end
end

"""
    HashGridWorkspace(grid; stream=nothing)

Allocate reusable sorting scratch for [`rebuild!`](@ref) on this grid or
another grid with the same number of points and backend.
"""
struct HashGridWorkspace{S}
    sort::S
end
HashGridWorkspace(g::HashGrid; stream=nothing) = HashGridWorkspace(_SortWorkspace(g.keys; stream))
_buffers(w::HashGridWorkspace) = _buffers(w.sort)
get_backend(w::HashGridWorkspace) = get_backend(w.sort)

"""
    rebuild!(grid, workspace::HashGridWorkspace, points; stream=nothing, sync=false)

Rebuild a hash grid using reserved sorting scratch. This form supports
CUDA graph replay. Nonfinite points are omitted from neighborhood queries.
"""
function rebuild!(g::HashGrid{T}, w::HashGridWorkspace, points::AbstractVector{Vec3{T}};
    sync=false, stream=nothing) where {T}
    _check_lengths(w.sort.n, points)
    _check_backend(get_backend(g), w)
    return _rebuild_grid!(g, points, w.sort, sync, stream)
end
