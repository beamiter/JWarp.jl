# Warp orders each xy square around its perimeter, starting at its minimum
# corner and stepping along x. Convert between binary xyz and this order
# by toggling the x bit when the y bit is set. This map is its own inverse.
@inline _iso_column(c) = 1 + xor(c, (c >> 1) & 1)

# The last component of each key identifies a corner occurrence, with
# input cell row taking precedence over local corner number. A negative
# occurrence records that a corner could not be represented in Int32.
@kernel function _iso_corner_keys!(keys, cells)
    slot = @index(Global, Linear)
    i = 1 + ((slot-1) >> 3)
    c = (slot-1) & 7
    a = _voxel_query_at(cells, i)
    valid = all(x -> typemin(Int32) <= x < typemax(Int32), a)
    x, y, z = _voxel_xyz(a)
    @inbounds keys[slot] = (
        x + Int32(c & 1),
        y + Int32((c >> 1) & 1),
        z + Int32(c >> 2),
        (valid ? slot : -slot) % Int32,
    )
end

@inline _iso_corner_xyz(k) = (k[1], k[2], k[3])

# A lattice node belongs to at most eight distinct cells, with a different
# local corner in each. Nine occurrences suffice to detect a duplicate
# even on malformed inputs with arbitrarily many repeated rows.
@kernel function _iso_corner_runs!(prefix, keys)
    i = @index(Global, Linear)
    @inbounds begin
        xyz = _iso_corner_xyz(keys[i])
        start = i == 1 || _iso_corner_xyz(keys[i-1]) != xyz
        invalid = keys[i][4] < 0
        if start && !invalid
            seen = UInt8(0)
            for j in i:min(i+8, length(keys))
                k = keys[j]
                _iso_corner_xyz(k) == xyz || break
                bit = 0x01 << ((Int(k[4])-1) & 7)
                if !iszero(seen & bit)
                    invalid = true
                    break
                end
                seen |= bit
            end
        end
        prefix[i] = UInt64(start) | (UInt64(invalid) << 32)
    end
end

@kernel function _iso_corner_map!(coords, ids, sources, keys, prefix)
    i = @index(Global, Linear)
    @inbounds begin
        key = keys[i]
        slot = Int(key[4])-1
        row = 1 + (slot >> 3)
        column = _iso_column(slot & 7)
        id = _key_low(prefix[i])
        ids[row, column] = id
        if i == 1 || prefix[i] != prefix[i-1]
            coords[id] = _iso_corner_xyz(key)
            sources[id] = (row + (column-1)*size(ids, 1)) % Int32
        end
    end
end

"""
    SparseCellGrid(cells; precision=Float32, origin=nothing, cell_width=1, basis=nothing)

Prepare a reusable lattice for [`sparse_marching_cubes_from_cells`](@ref).
Each unique integer triple in `cells` names a cell by its minimum corner.
Accepts a vector of triples or a matrix with one row per cell. Every
corner coordinate must fit Int32. Gaps and negative coordinates are valid.

The `corners` field is an [`IndexVolume`](@ref) of the distinct lattice
nodes. The N by 8 matrix `corner_indices` maps each cell's corners to
one-based storage indices in that volume, in the same column order as
the extractor. Keep the topology arrays unchanged throughout reuse.
"""
struct SparseCellGrid{T,G<:IndexVolume{T},M,V}
    corners::G
    corner_indices::M
    sources::V
end
Base.length(grid::SparseCellGrid) = size(grid.corner_indices, 1)
get_backend(grid::SparseCellGrid) = get_backend(grid.corners)
_buffers(grid::SparseCellGrid) = (grid.corners.indices, grid.corner_indices, grid.sources)

function SparseCellGrid(cells::_VoxelQueries; precision::Type=Float32, origin=nothing,
    cell_width=nothing, basis=nothing, workgroupsize=256, stream=nothing, sync::Bool=false)
    precision in (Float32, Float64) || throw(ArgumentError("use Float32 or Float64 corner coordinates"))
    n = _voxel_query_count(cells)
    n <= typemax(Int32) ÷ 8 || throw(ArgumentError("too many sparse cells"))
    transform = _volume_transform(precision; origin, voxel_size=cell_width, basis)
    backend = get_backend(cells)
    _check_device(cells)
    return _with_stream(backend, stream) do
        keys = similar(cells, NTuple{4,Int32}, 8n)
        prefix = similar(cells, UInt64, 8n)
        count = 0
        if n > 0
            launch!(_iso_corner_keys!, keys, cells; workgroupsize, tape=nothing)
            sort!(keys)
            launch!(_iso_corner_runs!, prefix, keys; workgroupsize, tape=nothing)
            array_scan!(prefix, prefix; tape=nothing)
            total = _last_scalar(prefix)
            iszero(_key_high(total)) ||
                throw(ArgumentError("cells must be unique and all corners must fit Int32"))
            count = Int(_key_low(total))
        end
        coords = similar(cells, NTuple{3,Int32}, count)
        ids = similar(cells, Int32, n, 8)
        sources = similar(cells, Int32, count)
        launch!(_iso_corner_map!, coords, ids, sources, keys, prefix;
            ndrange=length(keys), workgroupsize, tape=nothing)
        sync && synchronize(backend)
        return SparseCellGrid(IndexVolume(coords, transform...), ids, sources)
    end
end
