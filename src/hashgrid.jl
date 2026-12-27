"""
    HashGrid(points, cell_width; dims, groups=nothing, sync=false)

Build a spatial hash grid on the points' backend. The optional three bucket
counts `dims` control memory and hash collisions, independently of cell width.
A vector of Int32 group IDs can be shared with the grid to separate batches.
Keep that vector at its original length.
Call `rebuild!` when positions change. Nonfinite points are omitted from
queries. They retain their IDs in the sorted order.
"""
struct HashGrid{T<:AbstractFloat,K,C,I,G}
    cell_width::T
    dims::NTuple{3,Int32}
    keys::K
    cells::C
    starts::I
    stops::I
    groups::G
end

Adapt.@adapt_structure HashGrid
get_backend(g::HashGrid) = get_backend(g.keys)
Base.length(g::HashGrid) = length(g.keys)
function _buffers(g::HashGrid)
    g.groups === nothing || _check_lengths(length(g), g.groups)
    return (g.keys, g.cells, g.starts, g.stops, _buffers(g.groups)...)
end

function HashGrid(points::AbstractVector{Vec3{T}}, cell_width::Real;
    dims=ntuple(_ -> max(1, ceil(Int, cbrt(length(points)))), 3),
    groups::Union{Nothing,AbstractVector{Int32}}=nothing, sync=false) where {T}
    width = T(cell_width)
    isfinite(width) && width > 0 || throw(ArgumentError("cell_width must be positive and finite"))
    n = length(points)
    n < typemax(Int32) || throw(ArgumentError("too many points for Int32 indices"))
    if !(dims isa NTuple{3,Integer} && all(x -> 0 < x <= typemax(Int32), dims))
        throw(ArgumentError("dims must contain three positive Int32-sized integers"))
    end
    buckets = prod(Int128.(dims))
    buckets <= typemax(Int32) || throw(ArgumentError("too many buckets for Int32 indices"))
    _check_backend(get_backend(points), points, groups)
    groups === nothing || _check_lengths(n, groups)
    keys = similar(points, UInt64, n)
    cells = similar(points, NTuple{3,Int32}, n)
    starts = similar(points, Int32, Int(buckets))
    grid = HashGrid(width, Int32.(dims), keys, cells, starts, similar(starts), groups)
    return rebuild!(grid, points; sync)
end

# Saturating conversion also handles unbounded query radii and float overflow
# at extreme coordinates conservatively, without wrapping cell ranges.
@inline function _cell_axis(x::T) where {T}
    x >= T(typemax(Int32)) && return typemax(Int32)
    x <= T(typemin(Int32)) && return typemin(Int32)
    return unsafe_trunc(Int32, floor(x))
end

@inline function _cell(p::Vec3{T}, width::T) where {T}
    return (_cell_axis(p.x/width), _cell_axis(p.y/width), _cell_axis(p.z/width))
end

@inline function _bucket((x, y, z), (nx, ny, nz))
    return Int32(1) + mod(x, nx) + nx * (mod(y, ny) + ny * mod(z, nz))
end

# Sorting the bucket and original point ID as one integer also gives a stable
# enumeration within each bucket on backends with an unstable parallel sort.
@inline _bucket_id(key::UInt64) = _key_high(key)
@inline _point_id(key::UInt64) = _key_low(key)

@kernel function _hash_points!(keys, cells, points, width, dims)
    i = @index(Global, Linear)
    @inbounds begin
        p = points[i]
        valid = all(isfinite, p)
        cell = valid ? _cell(p, width) : (Int32(0), Int32(0), Int32(0))
        cells[i] = cell
        bucket = valid ? _bucket(cell, dims) : Int32(0)
        keys[i] = (UInt64(bucket) << 32) | UInt64(i)
    end
end

@kernel function _bucket_ranges!(starts, stops, keys)
    i = @index(Global, Linear)
    @inbounds begin
        b = _bucket_id(keys[i])
        if b != 0 && (i == 1 || b != _bucket_id(keys[i-1]))
            starts[b] = Int32(i)
        end
        if b != 0 && (i == length(keys) || b != _bucket_id(keys[i+1]))
            stops[b] = Int32(i)
        end
    end
end

"""Rebuild a grid for the same number of points, preserving its allocated storage."""
function rebuild!(g::HashGrid{T}, points::AbstractVector{Vec3{T}}; sync=false, stream=nothing) where {T}
    return _rebuild_grid!(g, points, nothing, sync, stream)
end

function _rebuild_grid!(g, points, work, sync, stream)
    _check_spatial_points(length(g), points)
    backend = get_backend(g)
    _check_backend(backend, g, points)
    _with_stream(backend, stream) do
        work === nothing || _check_noalias(work, g, points)
        fill!(g.starts, Int32(1))
        fill!(g.stops, Int32(0))
        launch!(_hash_points!, g.keys, g.cells, points, g.cell_width, g.dims; tape=nothing)
        if work === nothing
            isempty(g.keys) || sort!(g.keys)
        else
            _sort_inplace!(g.keys, work)
        end
        launch!(_bucket_ranges!, g.starts, g.stops, g.keys; ndrange=length(g), sync, tape=nothing)
    end
    return g
end

"""Original one-based point ID at position i in the spatially sorted order."""
Base.@propagate_inbounds hash_grid_point_id(g::HashGrid, i::Integer) = _point_id(g.keys[i])

struct _GridQuery{G,F}
    grid::G
    lo::NTuple{3,Int32}
    hi::NTuple{3,Int32}
    span::NTuple{3,Int32}
    group::F
end

Base.IteratorSize(::Type{<:_GridQuery}) = Base.SizeUnknown()
Base.eltype(::Type{<:_GridQuery}) = Int32

@inline _cell_span(lo, hi, n) = Int32(min(Int64(hi) - Int64(lo) + 1, n))

"""
    hash_grid_query(grid, center, radius[, group])

Iterate over candidate IDs in cells touching the search box. Filter by actual
point distance for a spherical neighborhood. Each ID appears at most once,
even when the search spans the hash table multiple times. Omit the group
to visit all groups.
"""
@inline function hash_grid_query(g::HashGrid{T}, center::Vec3{T}, radius::Real, group=nothing) where {T}
    r = T(radius)
    if !(r >= 0 && all(isfinite, center))
        zeros = (Int32(0), Int32(0), Int32(0))
        return _GridQuery(g, zeros, zeros, zeros, group)
    end
    offset = Vec3{T}(r)
    lo, hi = _cell(center-offset, g.cell_width), _cell(center+offset, g.cell_width)
    span = map(_cell_span, lo, hi, g.dims)
    return _GridQuery(g, lo, hi, span, group)
end

@inline function _cell_in_range(c, lo, hi)
    return lo[1] <= c[1] <= hi[1] && lo[2] <= c[2] <= hi[2] && lo[3] <= c[3] <= hi[3]
end

@inline function Base.iterate(q::_GridQuery, state=(Int32(0), Int32(1), Int32(0)))
    bucket, pos, last = state
    g = q.grid
    # A host iterator can outlive a resize of its shared label vector.
    if q.group !== nothing && g.groups !== nothing && length(g.groups) != length(g)
        return nothing
    end
    nx, ny, nz = q.span
    @inbounds while true
        while pos <= last
            id = hash_grid_point_id(g, pos)
            pos += Int32(1)
            # Distinct cells may hash to the same bucket. Retain the true
            # cell coordinates to discard unrelated points after a collision.
            _cell_in_range(g.cells[id], q.lo, q.hi) || continue
            if q.group === nothing || g.groups === nothing || g.groups[id] == q.group
                return id, (bucket, pos, last)
            end
        end
        bucket >= nx*ny*nz && return nothing
        yz, x = divrem(bucket, nx)
        z, y = divrem(yz, ny)
        b = _bucket((q.lo[1]+x, q.lo[2]+y, q.lo[3]+z), g.dims)
        pos, last = g.starts[b], g.stops[b]
        bucket += Int32(1)
    end
end

@kernel function _count_neighbors!(counts, grid, points, radius, include_self)
    i = @index(Global, Linear)
    @inbounds begin
        p = points[i]
        group = grid.groups === nothing ? nothing : grid.groups[i]
        n = Int32(0)
        for id in hash_grid_query(grid, p, radius, group)
            if (include_self || id != i) && _within_radius(points[id] - p, radius)
                n += Int32(1)
            end
        end
        counts[i] = n
    end
end

"""Count same-group neighbors within a closed radius of each point, excluding itself by default."""
function count_neighbors!(counts::AbstractVector{<:Union{Int32,Int64}}, g::HashGrid{T},
    points::AbstractVector{Vec3{T}}, radius::Real; include_self=false,
    workgroupsize=256, sync=false, stream=nothing) where {T}
    _check_lengths(length(g), counts)
    _check_spatial_points(length(g), points)
    _check_writable(counts)
    return _with_stream(get_backend(counts), stream) do
        _check_noalias(counts, g, points)
        r = T(radius)
        isfinite(r) && r >= 0 || throw(ArgumentError("radius must be finite and nonnegative"))
        return launch!(_count_neighbors!, counts, g, points, r, include_self; workgroupsize, sync)
    end
end
