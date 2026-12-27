@kernel function _iso_centers!(positions, cells, origin, width)
    i = @index(Global, Linear)
    T = eltype(origin)
    @inbounds begin
        center = Vec3{T}(cells[i]) + Vec3{T}(T(0.5))
        positions[i] = origin + cw_mul(width, center)
    end
end

@kernel function _iso_survivors!(prefix, values, threshold, radius, cells, bounds, status)
    i = @index(Global, Linear)
    @inbounds begin
        value = values[i]
        isfinite(value) || atomic_min!(status, 1, Int32(0))
        candidate = abs(value-threshold) <= radius
        x, y, z = cells[i]
        keep = bounds === nothing || (x < bounds[1] && y < bounds[2] && z < bounds[3])
        prefix[i] = UInt64(candidate && keep) | (UInt64(candidate && !keep) << 32)
    end
end

@kernel function _iso_subdivide!(children, cells, prefix, leaf)
    i = @index(Global, Linear)
    @inbounds begin
        rank = _key_low(prefix[i])
        previous = i == 1 ? Int32(0) : _key_low(prefix[i-1])
        if rank != previous
            if leaf
                children[rank] = cells[i]
            else
                x, y, z = cells[i]
                for c in 0:7
                    children[8*(Int(rank)-1)+c+1] = (
                        (x << 1) + Int32(c & 1),
                        (y << 1) + Int32((c >> 1) & 1),
                        (z << 1) + Int32(c >> 2),
                    )
                end
            end
        end
    end
end

@kernel function _iso_corner_positions!(positions, grid)
    i = @index(Global, Linear)
    T = eltype(grid.origin)
    @inbounds positions[i] = volume_index_to_world(grid, Vec3{T}(grid.indices[i]))
end

_iso_precision(::Type{T}) where {T<:Union{Float32,Float64}} = T
_iso_precision(::Type{Vec3{T}}) where {T<:Union{Float32,Float64}} = T
_iso_precision(::Type) = throw(ArgumentError("prototype must contain floating point scalars or Vec3 values"))

# Center evaluations drive only discrete selection. Mask any ambient
# recording for those calls and use the requested tape only at the corners.
function _iso_evaluate(evaluate, positions::AbstractVector{Vec3{T}}, tape) where {T}
    values = task_local_storage(_TAPE_KEY, tape) do
        evaluate(positions)
    end
    values isa AbstractVector{T} || throw(ArgumentError("field must return a vector of $T samples"))
    _check_lengths(length(positions), values)
    _check_backend(get_backend(positions), values)
    return values
end

function _iso_octree(evaluate, prototype, origin::Vec3{T}, spacing, depth, bounds,
    level, bound, workgroupsize) where {T}
    isfinite(level) || throw(ArgumentError("threshold must be finite"))
    isfinite(bound) && bound >= 0 || throw(ArgumentError("invalid Lipschitz bound"))
    all(isfinite, origin) && all(h -> isfinite(h) && h > 0, spacing) ||
        throw(ArgumentError("octree requires finite origin and positive finite spacing"))
    cells = fill!(similar(prototype, NTuple{3,Int32}, 1), ntuple(_ -> Int32(0), 3))
    status = fill!(similar(prototype, Int32, 3), Int32(1))
    evaluations = 0
    culled = 0
    for d in 0:depth
        n = length(cells)
        n == 0 && break
        leaf = d == depth
        width = spacing*T(1 << (depth-d))
        all(isfinite, width) || throw(ArgumentError("nonfinite octree extent"))
        half = width*T(0.5)
        radius = hypot(half.x, half.y, half.z)*bound
        positions = similar(prototype, Vec3{T}, n)
        launch!(_iso_centers!, positions, cells, origin, width; workgroupsize, tape=nothing)
        values = _iso_evaluate(evaluate, positions, nothing)
        evaluations += n
        prefix = similar(prototype, UInt64, n)
        launch!(_iso_survivors!, prefix, values, level, radius, cells, leaf ? bounds : nothing,
            status; workgroupsize, tape=nothing)
        array_scan!(prefix, prefix; tape=nothing)
        launch!(_iso_totals!, status, prefix; ndrange=1, tape=nothing)
        valid, active, outside = Array(status)
        isone(valid) || throw(ArgumentError("field returned nonfinite samples"))
        culled += Int(outside)
        next_size = Int(active)*(leaf ? 1 : 8)
        next_size <= typemax(Int32) || throw(ArgumentError("octree exceeds the Int32 index range"))
        children = similar(cells, next_size)
        launch!(_iso_subdivide!, children, cells, prefix, leaf; ndrange=n, workgroupsize, tape=nothing)
        cells = children
    end
    return cells, evaluations, culled
end

"""
    lipschitz_octree(evaluate, origin, root_width, max_depth;
                     threshold=0, lipschitz_bound=1, prototype=Float32[])

Search a cubic root for leaf cells that may contain the level set of a
Lipschitz-bounded field. A cell of width `h` survives if its center value
is within `lipschitz_bound * sqrt(3) * h / 2` of `threshold`. The bound
must be conservative for the full root domain.

The batched callable `evaluate(points)` returns one scalar per Vec3.
`prototype` selects the backend and precision. Return `(; cells, cell_width)`
with integer minimum-corner triples, ready for [`SparseCellGrid`](@ref).
Selection is discrete and records no tape operations. Each depth reads
counts on the host.
"""
function lipschitz_octree(evaluate, origin, root_width::Real, max_depth::Integer;
    threshold::Real=0, lipschitz_bound::Real=1, prototype::AbstractArray=Float32[],
    workgroupsize=256, stream=nothing, sync::Bool=false)
    0 <= max_depth <= 30 || throw(ArgumentError("max_depth must be between zero and 30"))
    T = _iso_precision(eltype(prototype))
    lo = Vec3{T}(origin)
    depth = Int(max_depth)
    cell_width = T(root_width) / T(1 << depth)
    backend = get_backend(prototype)
    _check_device(prototype)
    return _with_stream(backend, stream) do
        cells, _, _ = _iso_octree(evaluate, prototype, lo, Vec3{T}(cell_width), depth,
            nothing, T(threshold), T(lipschitz_bound), workgroupsize)
        sync && synchronize(backend)
        (; cells, cell_width)
    end
end

"""
    sparse_marching_cubes(evaluate, nx, ny, nz; lower=nothing, upper=nothing,
                          threshold=0, lipschitz_bound=1, prototype=Float32[],
                          return_stats=false, tape=...)

Extract a triangle mesh using a Lipschitz octree and batches of field
evaluations. The node counts and bounds follow [`marching_cubes`](@ref).
The prototype supplies the backend and precision. `evaluate(points)` must
return one finite scalar per Vec3 on that same backend.

The root is padded to the next power of two in cell count on every axis.
Center queries may fall outside the requested box. Only in-bounds leaves
contribute surface geometry. An underestimated bound can omit crossings.

Return `(; verts, indices)` and optionally a third field `stats` with
leaf, query, corner and culling counts. The tape records final corner
evaluation and interpolation. The octree selection and mesh topology
remain fixed during differentiation.
"""
function sparse_marching_cubes(evaluate, nx::Integer, ny::Integer, nz::Integer;
    lower=nothing, upper=nothing, threshold::Real=0, lipschitz_bound::Real=1,
    prototype::AbstractArray=Float32[], return_stats::Bool=false, workgroupsize=256,
    stream=nothing, sync::Bool=false, tape::Union{Nothing,Tape}=_current_tape())
    all(n -> 2 <= n <= (1 << 30)+1, (nx, ny, nz)) ||
        throw(ArgumentError("sparse grid axes must have 2 to 2^30+1 nodes"))
    shape = (Int(nx), Int(ny), Int(nz))
    requested_ncells = shape .- 1
    resolution = nextpow(2, maximum(requested_ncells))
    depth = trailing_zeros(resolution)
    T = _iso_precision(eltype(prototype))
    origin, spacing = _iso_box(T, shape, lower, upper)
    level = T(threshold)
    backend = get_backend(prototype)
    _check_device(prototype)
    return _with_stream(backend, stream) do
        cells, evaluations, culled_cells = _iso_octree(evaluate, prototype, origin, spacing,
            depth, requested_ncells, level, T(lipschitz_bound), workgroupsize)
        grid = SparseCellGrid(cells; precision=T, origin, cell_width=spacing, workgroupsize)
        unique_corners = volume_voxel_count(grid.corners)
        positions = similar(prototype, Vec3{T}, unique_corners)
        launch!(_iso_corner_positions!, positions, grid.corners; workgroupsize, tape=nothing)
        values = unique_corners == 0 ? similar(prototype, T, 0) : _iso_evaluate(evaluate, positions, tape)
        result = _sparse_mc_extract(grid, values, level, workgroupsize, tape)
        sync && synchronize(backend)
        if return_stats
            stats = (; leaf_cells=length(grid), unique_corners,
                field_evaluations=evaluations+unique_corners, resolution, requested_ncells, culled_cells)
            return (; result..., stats)
        end
        return result
    end
end
