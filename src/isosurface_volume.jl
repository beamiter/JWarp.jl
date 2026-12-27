# A sparse voxel can be any of the eight corners of a surface cell. The
# leading tag keeps a required one-voxel halo outside Int32 representable
# until _voxel_order reports the invalid coordinate.
@kernel function _iso_voxel_cells!(candidates, coords)
    i = @index(Global, Linear)
    @inbounds begin
        x, y, z = coords[1+((i-1) >> 3)]
        c = (i-1) & 7
        valid = all(t -> typemin(Int32) < t < typemax(Int32), (x,y,z))
        candidates[i] = (valid ? Int32(0) : Int32(2),
            x - Int32(c & 1), y - Int32((c >> 1) & 1), z - Int32(c >> 2))
    end
end

"""
    SparseCellGrid(volume; workgroupsize=256, stream=nothing, sync=false)

Build the distinct cells incident on the active nodes of a sparse
[`Volume`](@ref) or [`IndexVolume`](@ref). The input lattice is preserved
and must admit a one-node halo in the signed Int32 coordinate range.
The result can be reused with any field on the same lattice.
"""
function SparseCellGrid(volume::Union{Volume,IndexVolume,VolumeWorkspace};
    workgroupsize=256, stream=nothing, sync::Bool=false)
    volume.indices isa _DenseVoxels &&
        throw(ArgumentError("a dense volume needs explicit cells for a sparse grid"))
    backend = get_backend(volume)
    _check_backend(backend, volume)
    return _with_stream(backend, stream) do
        n = volume_voxel_count(volume)
        n <= typemax(Int32) ÷ 8 || throw(ArgumentError("too many incident cells"))
        coords = volume.indices isa AbstractVector ? volume.indices : volume_voxels(volume)
        candidates = similar(coords, NTuple{4,Int32}, 8n)
        launch!(_iso_voxel_cells!, candidates, coords; workgroupsize, tape=nothing)
        cells, _ = _voxel_order(candidates, coords, false)
        SparseCellGrid(cells; precision=eltype(volume.origin), origin=volume.origin,
            basis=volume.basis, workgroupsize, sync)
    end
end

function _iso_volume_level(v::Volume{T,E}, threshold) where {T,E}
    E === T || throw(ArgumentError("surface extraction requires scalar Float32 or Float64 samples"))
    level = T(threshold)
    isfinite(level) || throw(ArgumentError("threshold must be finite"))
    return level
end

"""
    sparse_marching_cubes_from_cells(cells, volume; threshold=0, tape=...)
    sparse_marching_cubes_from_cells(grid::SparseCellGrid, volume; threshold=0, tape=...)

Extract the selected cells of a scalar dense or sparse [`Volume`](@ref).
Coordinates are integer indices in the volume's own frame. For a prepared
grid the precision and affine transform must agree. Each distinct corner
reads a single value from the volume, including its background for missing
nodes. The tape differentiates the payload and a one-element background.
"""
function sparse_marching_cubes_from_cells(grid::SparseCellGrid{T}, v::Volume;
    threshold::Real=0, workgroupsize=256, stream=nothing, sync::Bool=false,
    tape::Union{Nothing,Tape}=_current_tape()) where {T}
    level = _iso_volume_level(v, threshold)
    eltype(v.origin) == T && v.origin == grid.corners.origin && v.basis == grid.corners.basis ||
        throw(ArgumentError("the grid and volume must have the same lattice and precision"))
    backend = get_backend(v)
    _check_backend(backend, grid, v)
    return _with_stream(backend, stream) do
        coords = grid.corners.indices
        samples = similar(v.data, T, length(coords))
        batch_volume_lookup!(samples, v, coords; workgroupsize, tape)
        result = _sparse_mc_extract(grid, samples, level, workgroupsize, tape)
        sync && synchronize(backend)
        return result
    end
end

function sparse_marching_cubes_from_cells(cells::_VoxelQueries, v::Volume;
    threshold::Real=0, workgroupsize=256, stream=nothing, sync::Bool=false,
    tape::Union{Nothing,Tape}=_current_tape())
    level = _iso_volume_level(v, threshold)
    backend = get_backend(v)
    _check_backend(backend, v)
    return _with_stream(backend, stream) do
        input = _iso_cell_input(cells, v.data)
        grid = SparseCellGrid(input; precision=eltype(v.origin), origin=v.origin, basis=v.basis, workgroupsize)
        sparse_marching_cubes_from_cells(grid, v; threshold=level, workgroupsize, sync, tape)
    end
end

"""
    sparse_marching_cubes(volume; threshold=0, tape=...)

Extract a scalar sparse volume against its constant background. Every
cell incident on an active node is considered once, including cells
across gaps and outside the active bounds. Storage depends on active
nodes and their neighbors, independently of the size of the bounding
box. Supply explicit cells with [`sparse_marching_cubes_from_cells`](@ref)
to restrict extraction. A dense volume uses [`marching_cubes`](@ref)
over its finite extent.
"""
function sparse_marching_cubes(v::Volume; threshold::Real=0, workgroupsize=256,
    stream=nothing, sync::Bool=false, tape::Union{Nothing,Tape}=_current_tape())
    level = _iso_volume_level(v, threshold)
    if v.indices isa _DenseVoxels
        return marching_cubes(v; threshold=level, workgroupsize, stream, sync, tape)
    end
    return _with_stream(get_backend(v), stream) do
        grid = SparseCellGrid(v; workgroupsize)
        sparse_marching_cubes_from_cells(grid, v; threshold=level, workgroupsize, sync, tape)
    end
end
