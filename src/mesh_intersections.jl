# The count and write passes use identical predicates and traversal order.
# Each row has a disjoint range, so neither pass needs atomic operations.
@kernel function _mesh_pairs!(offsets, pairs, m, n, labels, tol, ::Val{Self}) where {Self}
    i = @index(Global, Linear)
    @inbounds begin
        root = labels === nothing ? Int32(-1) : mesh_get_group_root(n, labels[i])
        hits = zero(eltype(offsets))
        start = pairs === nothing || i == 1 ? zero(eltype(offsets)) : offsets[i-1]
        a, b, c = _vertices(m.points, m.indices, i)
        if (labels === nothing || root != -1) && !_collapsed(a, b, c)
            box = _triangle_bounds(a, b, c)
            for j in mesh_query_aabb(n, box, root)
                Self && j <= i && continue
                p, q, r = _vertices(n.points, n.indices, j)
                _collapsed(p, q, r) && continue
                if Self
                    hit = intersect_tri_tri_self(
                        a,
                        b,
                        c,
                        p,
                        q,
                        r,
                        _face_indices(m, i),
                        _face_indices(n, j),
                        tol,
                    )
                else
                    hit = intersect_tri_tri(a, b, c, p, q, r, tol)
                end
                if hit
                    hits += one(hits)
                    if pairs !== nothing
                        pairs[start+hits] = (Int32(i), Int32(j))
                    end
                end
            end
        end
        if pairs === nothing
            offsets[i] = hits
        end
    end
end

function _mesh_pair_args(m, n, within_groups, tol)
    isfinite(tol) && tol >= 0 || throw(ArgumentError("tol must be finite and nonnegative"))
    if within_groups && !(m.bvh.groups isa _GroupIndex && n.bvh.groups isa _GroupIndex)
        throw(ArgumentError("within_groups requires group labels on both meshes"))
    end
    labels = within_groups ? m.bvh.groups.labels : nothing
    return (m, n, labels, tol, Val(m===n))
end

"""
    count_mesh_intersections!(counts, mesh, other=mesh; within_groups=false, tol=0, ...)

Count intersecting face pairs per face of mesh. For self-intersection only
pairs (i, j) with i < j are counted, in row i. Ordinary adjacency at a shared
vertex or edge is ignored. The sum of counts is the number of distinct pairs.
Use an Int32 or Int64 destination with one entry per face of the first mesh.
See [`mesh_intersections`](@ref) for group and tolerance conventions.
"""
function count_mesh_intersections!(counts::AbstractVector{<:Union{Int32,Int64}},
    m::Mesh{T}, n::Mesh{T}=m; within_groups::Bool=false, tol::Real=zero(T),
    workgroupsize=256, sync::Bool=false, stream=nothing) where {T}
    _check_lengths(length(m), counts)
    _check_writable(counts)
    args = _mesh_pair_args(m, n, within_groups, tol)
    return _with_stream(get_backend(counts), stream) do
        _check_noalias(counts, m, n)
        launch!(_mesh_pairs!, counts, nothing, args...; workgroupsize, sync, tape=nothing)
    end
end

"""
    mesh_intersections(mesh, other=mesh; within_groups=false, tol=0, ...)

Return a vector of one-based Int32 face pairs on the mesh backend. Each pair
has one face from each mesh. With one mesh, report only i < j and exclude
ordinary topological adjacency. Duplicate faces count as self-intersections.
Faces skipped as numerically collapsed by mesh queries are also skipped here.

With `within_groups=true`, both meshes must carry labels and only faces in the
same group are paired. The BVH first requires closed face bounds to overlap.
The plane tolerance applies only to the subsequent triangle test and does not
expand those bounds. The default here is zero. Keep the BVHs up to date using
`refit!` after moving vertices. Results are ordered by the first face and then
by traversal of the other BVH. Pair selection is discrete.

The host reads one total to allocate the output. Use
[`count_mesh_intersections!`](@ref) for a preallocated, asynchronous count.
"""
function mesh_intersections(m::Mesh{T}, n::Mesh{T}=m; within_groups::Bool=false,
    tol::Real=zero(T), workgroupsize=256, sync::Bool=false, stream=nothing) where {T}
    backend = get_backend(m)
    _check_backend(backend, m, n)
    args = _mesh_pair_args(m, n, within_groups, tol)
    return _with_stream(backend, stream) do
        offsets = similar(m.indices, Int64, length(m))
        launch!(_mesh_pairs!, offsets, nothing, args...; workgroupsize, tape=nothing)
        array_scan!(offsets, offsets; tape=nothing)
        total = isempty(offsets) ? 0 : Int(_last_scalar(offsets))
        out = similar(m.indices, NTuple{2,Int32}, total)
        if total > 0
            launch!(_mesh_pairs!, offsets, out, args...; workgroupsize, tape=nothing)
        end
        sync && synchronize(backend)
        out
    end
end
