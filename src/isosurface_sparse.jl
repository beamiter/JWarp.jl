# Source indices address either the unique-corner vector directly, or
# the first supplying row of an N by 8 matrix of cell-local samples.
@inline _iso_source(::Nothing, i) = i % Int32
@inline _iso_source(sources, i) = @inbounds sources[i]

struct _SparseCrossing
    a::Int32
    b::Int32
    axis::UInt8
end

@inline function _iso_vertex_delta!(df, i, v::_SparseCrossing, saved, level, seed, reverse)
    a, b = _iso_sample(saved, i, 0, v.a), _iso_sample(saved, i, 1, v.b)
    t = _iso_fraction(a, b, level)
    axis = Int(v.axis)
    @inbounds dt = _iso_edge_delta!(df, v.a, v.b, a, b, t, seed[axis], reverse)
    return _iso_axis(4*(axis-1), dt)
end

# Sparse neighbors may touch at an edge without sharing a whole face.
# Mark each crossing at its lower node and direction. An atomic maximum
# combines identical endpoint IDs from all incident cells without races.
@kernel function _sparse_mc_mark_edges!(flags, endpoints, ids, values, sources, level, status)
    i = @index(Global, Linear)
    @inbounds begin
        pattern = UInt8(0)
        for c in 0:7
            col = _iso_column(c)
            node = ids[i,col]
            value = values[_iso_source(sources, node)]
            if !isfinite(value) || (sources !== nothing && !isfinite(values[i,col]))
                atomic_min!(status, 1, Int32(0))
            end
            pattern |= UInt8(value < level) << c
        end
        flags[i] = _MCNode(0x00, pattern)
        if pattern != 0x00 && pattern != 0xff
            for e in 0:11
                u, v = _iso_edge(e)
                if isodd(pattern >> u) != isodd(pattern >> v)
                    a, b = ids[i,_iso_column(u)], ids[i,_iso_column(v)]
                    index = Int(a) + (e >> 2)*size(endpoints, 1)
                    atomic_max!(endpoints, index, b)
                end
            end
        end
    end
end

# There are at least as many unique corners as cells since their minimum
# corners are all distinct. Pack the two counts into a single prefix sum.
@kernel function _sparse_mc_counts!(prefix, flags, endpoints, cases, ncell)
    i = @index(Global, Linear)
    @inbounds begin
        axes = UInt8(endpoints[i,1] != 0) |
               (UInt8(endpoints[i,2] != 0) << 1) |
               (UInt8(endpoints[i,3] != 0) << 2)
        pattern = i <= ncell ? flags[i].pattern : 0x00
        flags[i] = _MCNode(axes, pattern)
        nt = _mc_size(cases[Int(pattern)+1])
        prefix[i] = UInt64(count_ones(axes)) | (UInt64(nt) << 32)
    end
end

@inline function _mc_index(flags, counts, ids::AbstractMatrix, i, packed)
    e = (packed & 0x0f) % Int
    u, _ = _iso_edge(e)
    @inbounds node = ids[i,_iso_column(u)]
    return _mc_rank(flags, counts, node, 1 + (e >> 2))
end

@kernel function _sparse_mc_emit!(verts, indices, descriptors, samples, values, sources,
    coords, ids, endpoints, flags, prefix, cases, level, origin, basis, reflected)
    i = @index(Global, Linear)
    @inbounds begin
        axes = flags[i].axes
        if !iszero(axes)
            T = eltype(values)
            start = Vec3{T}(coords[i])
            offset = Int(_key_low(prefix[i])) - count_ones(axes)
            a = _iso_source(sources, i)
            va = values[a]
            for d in 1:3
                if isodd(axes >> (d-1))
                    b = _iso_source(sources, endpoints[i,d])
                    vb = values[b]
                    t = _iso_fraction(va, vb, level)
                    offset += 1
                    verts[offset] = origin + basis*(start + _iso_axis(4*(d-1), t))
                    if descriptors !== nothing
                        descriptors[offset] = _SparseCrossing(a, b, d % UInt8)
                        samples === nothing || (samples[offset] = (va, vb))
                    end
                end
            end
        end
        _mc_faces!(indices, flags, prefix, cases, ids, i, reflected)
    end
end

function _sparse_mc_extract(grid::SparseCellGrid{T}, values, level, workgroupsize, tape) where {T}
    m = volume_voxel_count(grid.corners)
    m <= typemax(UInt32) ÷ 3 || throw(ArgumentError("too many sparse corners"))
    sources = values isa AbstractMatrix ? grid.sources : nothing
    backend = get_backend(values)
    cases = backend isa CPU ? _MC_CASES : _copy_like(values, _MC_CASES)
    flags = similar(values, _MCNode, m)
    endpoints = fill!(similar(values, Int32, m, 3), Int32(0))
    prefix = similar(values, UInt64, m)
    points, faces = 0, 0
    if m > 0
        status = fill!(similar(values, Int32, 3), Int32(1))
        launch!(_sparse_mc_mark_edges!, flags, endpoints, grid.corner_indices, values,
            sources, level, status; ndrange=length(grid), workgroupsize, tape=nothing)
        launch!(_sparse_mc_counts!, prefix, flags, endpoints, cases, length(grid); workgroupsize, tape=nothing)
        array_scan!(prefix, prefix; tape=nothing)
        launch!(_iso_totals!, status, prefix; ndrange=1, tape=nothing)
        valid, nv, nf = Array(status)
        isone(valid) || throw(ArgumentError("corner values must be finite"))
        min(nv, nf) >= 0 || throw(ArgumentError("sparse surface exceeds the Int32 index range"))
        points, faces = Int(nv), Int(nf)
    end
    verts = similar(values, Vec3{T}, points)
    indices = similar(values, Int32, 3faces)
    args = (verts, values)
    tape === nothing || _validate_tape_args(tape, args)
    descriptors = tape === nothing ? nothing : similar(values, _SparseCrossing, points)
    samples = tape !== nothing && 2points < length(values) ? similar(values, NTuple{2,T}, points) : nothing
    (; origin, basis) = grid.corners
    if points > 0
        launch!(_sparse_mc_emit!, verts, indices, descriptors, samples, values, sources,
            grid.corners.indices, grid.corner_indices, endpoints, flags, prefix, cases,
            level, origin, basis, det(basis) < 0; ndrange=m, workgroupsize, tape=nothing)
    end
    if tape !== nothing
        saved = samples === nothing ? copy(values) : samples
        entry = _RecordedSurface(verts, values, descriptors, level, basis, saved, nothing, true)
        _commit!(tape, entry, args)
    end
    return (; verts, indices)
end

"""
    sparse_marching_cubes_from_cells(cells, corner_values; origin=nothing,
                                     cell_width=1, threshold=0, tape=...)
    sparse_marching_cubes_from_cells(grid::SparseCellGrid, values; threshold=0, tape=...)

Extract one triangle mesh from unique cells on an integer lattice. Supply
minimum-corner triples or an N by 3 matrix and an N by 8 matrix of Float32
or Float64 values. Each row visits offsets `000, 100, 110, 010` on the lower
xy square, then `001, 101, 111, 011` above. The lattice origin and cell
width map integer nodes to world space. An affine `basis` may replace
`cell_width`.

All samples at a shared corner should agree. Its value and field derivative
use the first supplying row. With a prepared [`SparseCellGrid`](@ref), pass
either the same matrix layout or a vector in `grid.corners` storage order.
Each crossing edge owns exactly one vertex across all incident cells.
The return value and winding follow [`marching_cubes`](@ref).
"""
function sparse_marching_cubes_from_cells(grid::SparseCellGrid{T},
    values::Union{AbstractMatrix,AbstractVector}; threshold::Real=0, workgroupsize=256,
    stream=nothing, sync::Bool=false, tape::Union{Nothing,Tape}=_current_tape()) where {T}
    Base.require_one_based_indexing(values)
    eltype(values) == T || throw(ArgumentError("corner value precision differs from the grid"))
    if values isa AbstractVector
        _check_lengths(volume_voxel_count(grid.corners), values)
    else
        size(values) == size(grid.corner_indices) ||
            throw(DimensionMismatch("corner values must have one row per cell and eight columns"))
    end
    level = T(threshold)
    isfinite(level) || throw(ArgumentError("threshold must be finite"))
    backend = get_backend(grid)
    _check_backend(backend, grid, values)
    return _with_stream(backend, stream) do
        result = _sparse_mc_extract(grid, values, level, workgroupsize, tape)
        sync && synchronize(backend)
        return result
    end
end

function _iso_cell_input(cells, values)
    Base.require_one_based_indexing(cells)
    backend = get_backend(values)
    if !(backend isa CPU) && get_backend(cells) isa CPU
        return copyto!(similar(values, eltype(cells), size(cells)), Array(cells))
    end
    _check_backend(backend, cells)
    return cells
end

function sparse_marching_cubes_from_cells(cells::_VoxelQueries, values::AbstractMatrix;
    threshold::Real=0, origin=nothing, cell_width=nothing, basis=nothing, workgroupsize=256,
    stream=nothing, sync::Bool=false, tape::Union{Nothing,Tape}=_current_tape())
    Base.require_one_based_indexing(cells, values)
    size(values) == (size(cells, 1), 8) ||
        throw(DimensionMismatch("corner values must have one row per cell and eight columns"))
    backend = get_backend(values)
    _check_device(values)
    return _with_stream(backend, stream) do
        input = _iso_cell_input(cells, values)
        grid = SparseCellGrid(input; precision=eltype(values), origin, cell_width, basis, workgroupsize)
        sparse_marching_cubes_from_cells(grid, values; threshold, workgroupsize, sync, tape)
    end
end
