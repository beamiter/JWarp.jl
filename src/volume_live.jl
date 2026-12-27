"""Reserved payload length, in voxels. Static grids use their exact active count."""
@inline volume_capacity(v::_AbstractVolume) = volume_voxel_count(v)
@inline volume_capacity(w::VolumeWorkspace) = w.limits[1]
@inline volume_capacity(v::_LiveVolume) = length(v.data)
@inline volume_voxel_count(w::VolumeWorkspace) = _volume_live_count(w.indices.stats, 1)
@inline volume_voxel_count(v::_LiveVolume) = _volume_live_count(v.indices.stats, 1)
@inline volume_lookup_index(v::_VolumeGrid, i::Integer, j::Integer, k::Integer) =
    _live_voxel_index(v.indices, i, j, k)

"""Return the input kind and the maximum voxel, leaf, lower and upper node counts."""
function volume_rebuild_info(w::VolumeWorkspace)
    voxel, leaf, lower, upper = w.limits
    return (; kind=w.indices.tiled ? :tiles : :voxels, max_voxel_count=voxel,
        max_leaf_node_count=leaf, max_lower_node_count=lower, max_upper_node_count=upper)
end

"""
    volume_active_stats(volume; stream=nothing)

Read the active voxel, leaf, lower and upper node counts. Blocks have
8, 128 and 4096 voxels per axis, respectively. This host query reads
device counts outside CUDA graph capture.
"""
function volume_active_stats(v::_VolumeGrid; stream=nothing)
    return _with_stream(get_backend(v), stream) do
        voxel, leaf, lower, upper = Int.(Array(v.indices.stats))
        (; voxel_count=voxel, leaf_node_count=leaf, lower_node_count=lower, upper_node_count=upper)
    end
end

function volume_field(v::_VolumeGrid, data::AbstractVector{E}; background=zero(E)) where {E}
    _check_lengths(volume_capacity(v), data)
    _volume_type(E) == eltype(v.origin) || E === Int32 || throw(ArgumentError("field precision mismatch"))
    _check_backend(get_backend(v), v, data)
    _check_noalias(data, v isa VolumeWorkspace ? v : v.indices)
    bg = _checked_background(data, background)
    if !(bg isa E)
        _check_noalias(bg, v isa VolumeWorkspace ? v : v.indices)
    end
    return _volume_field(v, data, bg)
end

"""
    volume_field(workspace::VolumeWorkspace; background=0f0, tape=...)
    volume_field(workspace::VolumeWorkspace, data; background=zero(eltype(data)))

Attach an external payload vector with length `volume_capacity(workspace)`.
Omitting the vector allocates storage filled with the background. The
result follows the workspace's current topology. After a rebuild the same
slot can denote a different coordinate. Pass the field to `rebuild!` to
reset it on success or populate it from the new coordinates.
"""
function volume_field(w::VolumeWorkspace{T}; background=zero(T), workgroupsize=256,
    stream=nothing, sync::Bool=false, tape::Union{Nothing,Tape}=_current_tape()) where {T}
    E = background isa AbstractVector && !(background isa Vec3) ? eltype(background) : typeof(background)
    _volume_type(E)
    return _with_stream(get_backend(w), stream) do
        data = similar(w.status, E, volume_capacity(w))
        field = volume_field(w, data; background)
        _validate_volume_reset(field, tape)
        _volume_reset!(field, nothing, workgroupsize, tape)
        sync && synchronize(get_backend(w))
        return field
    end
end

# Rebuilding between recording and backward must not change the resolved
# interpolation stencil. Only the sorted records and their count are used
# by lookup. Tile enumeration and builder scratch are absent from replay.
function _volume_replay(v::_LiveVolume)
    d = v.indices
    records = copy(d.records)
    snapshot = _LiveVoxels(d.tiled, records, d.tiled ? records : d.tiles, copy(d.stats))
    return Volume(v.data, snapshot, v.origin, v.basis, v.inverse, v.background)
end
_volume_replay_bytes(v::_LiveVolume) = sizeof(v.indices.records) + sizeof(v.indices.stats)

function VolumeLookupPlan(::_LiveVolume, ::_VoxelQueries; kwargs...)
    throw(ArgumentError("a lookup plan needs a fixed topology, use raw sites or a volume snapshot"))
end

@kernel function _volume_active_coordinates!(out, layout, ::Val{Tiles}) where {Tiles}
    i = @index(Global, Linear)
    @inbounds if i <= layout.stats[Tiles ? 2 : 1]
        out[i] = Tiles ? _volume_xyz(layout.tiles[i]) : _voxel_at(layout, i)
    end
end

function _volume_coords!(out, v, tiles; workgroupsize=256, stream=nothing, sync::Bool=false)
    backend = get_backend(v)
    _check_backend(backend, out, v)
    _check_writable(out)
    return _with_stream(backend, stream) do
        _check_noalias(out, v)
        launch!(_volume_active_coordinates!, out, v.indices, tiles; workgroupsize, sync, tape=nothing)
    end
end

"""
    volume_voxels!(out, volume; stream=nothing, sync=false)

Write integer triples in storage order to a vector of NTuple{3,Int32}.
For a workspace or a live field the output length must match its voxel
capacity. Only the active prefix is written. Safe for CUDA graph replay.
"""
function volume_voxels!(out::AbstractVector{NTuple{3,Int32}}, v::_VolumeGrid; kwargs...)
    _check_lengths(volume_capacity(v), out)
    return _volume_coords!(out, v, Val(false); kwargs...)
end
function volume_voxels!(out::AbstractVector{NTuple{3,Int32}}, v::_AbstractVolume;
    workgroupsize=256, stream=nothing, sync::Bool=false)
    _check_lengths(volume_voxel_count(v), out)
    backend = get_backend(v)
    _check_backend(backend, out, v)
    _check_writable(out)
    return _with_stream(backend, stream) do
        _check_noalias(out, v)
        launch!(_voxel_coordinates!, out, v.indices; workgroupsize, sync, tape=nothing)
    end
end

"""
    volume_tiles!(out, volume; stream=nothing, sync=false)

Write integer tile origins to a vector of NTuple{3,Int32} matching the
leaf capacity of a workspace or live field. Only the active prefix is
written. Safe for CUDA graph replay.
"""
function volume_tiles!(out::AbstractVector{NTuple{3,Int32}}, v::_VolumeGrid; kwargs...)
    _check_lengths(length(v.indices.tiles), out)
    return _volume_coords!(out, v, Val(true); kwargs...)
end

function _volume_coords(v, tiles::Val{Tiles}; stream=nothing, sync::Bool=false) where {Tiles}
    return _with_stream(get_backend(v), stream) do
        n = _volume_live_count(v.indices.stats, Tiles ? 2 : 1)
        out = similar(v.indices.records, NTuple{3,Int32}, n)
        _volume_coords!(out, v, tiles; sync)
    end
end
volume_voxels(v::_VolumeGrid; kwargs...) = _volume_coords(v, Val(false); kwargs...)
"""Return a vector of the active 8³ tile origins, reading the count on the host."""
volume_tiles(v::_VolumeGrid; kwargs...) = _volume_coords(v, Val(true); kwargs...)
"""Number of active 8³ tiles in the grid."""
@inline volume_tile_count(v::_VolumeGrid) = _volume_live_count(v.indices.stats, 2)

"""
    volume_snapshot(workspace_or_field; stream=nothing, sync=false)

Copy the current active topology into an independent, lexicographically
ordered [`IndexVolume`](@ref). For a live field, return a [`Volume`](@ref)
with the active payload reordered to match, copying its background array
if present. This allocating operation reads the active count on the host.
"""
function volume_snapshot(v::_VolumeGrid; stream=nothing, sync::Bool=false)
    backend = get_backend(v)
    return _with_stream(backend, stream) do
        xyz = volume_voxels(v)
        sorted, order = _voxel_order(xyz, xyz, v isa Volume)
        grid = IndexVolume(sorted, v.origin, v.basis, v.inverse)
        if v isa VolumeWorkspace
            result = grid
        else
            data = similar(v.data, length(xyz))
            launch!(_voxel_values!, data, v.data, order; tape=nothing)
            background = _background_array(v) === nothing ? v.background : copy(v.background)
            result = volume_field(grid, data; background)
        end
        sync && synchronize(backend)
        return result
    end
end
