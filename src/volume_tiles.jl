# Matrix inputs follow the same N-by-3 layout as batch integer transfers.
@kernel function _volume_point_rows!(rows, points)
    i = @index(Global, Linear)
    @inbounds rows[i] = _volume_point(points, i)
end

function _volume_rows(points::AbstractMatrix{E}) where {E}
    n = _volume_point_count(points)
    _check_device(points)
    rows = similar(points, E <: Integer ? NTuple{3,E} : Vec3{E}, n)
    launch!(_volume_point_rows!, rows, points; tape=nothing)
    return rows
end

function IndexVolume(points::AbstractMatrix{<:Union{Integer,Float32,Float64}};
    stream=nothing, kwargs...)
    return _with_stream(get_backend(points), stream) do
        IndexVolume(_volume_rows(points); kwargs...)
    end
end

function Volume(points::AbstractMatrix{<:Integer}, values::AbstractVector;
    stream=nothing, kwargs...)
    backend = get_backend(values)
    return _with_stream(backend, stream) do
        if !(get_backend(points) isa CPU)
            _check_backend(backend, points)
        end
        Volume(_volume_rows(points), values; kwargs...)
    end
end

_volume_background_type(background::AbstractVector) = eltype(background)
_volume_background_type(background::Vec3) = typeof(background)
_volume_background_type(background) = typeof(background)

"""
    volume_by_tiles(points; background=0f0, precision, point_mask,
                    origin, voxel_size, basis, stream=nothing, sync=false)

Build a static sparse [`Volume`](@ref) containing every voxel in each
8³ tile touched by a point. The payload is filled with the background.
Use `background=nothing` for an index-only [`IndexVolume`](@ref). Accepts
the same input formats and point masks as [`VolumeWorkspace`](@ref).
Coordinates are sorted in lexicographic xyz order. For repeated builds,
reserve a workspace with `kind=:tiles` instead.
"""
function volume_by_tiles(points::_VolumePoints; background=0f0,
    precision::Type=background === nothing ? _volume_point_precision(eltype(points)) :
        _volume_type(_volume_background_type(background)),
    point_mask=nothing, origin=nothing, voxel_size=nothing, basis=nothing,
    workgroupsize=256, stream=nothing, sync::Bool=false,
    tape::Union{Nothing,Tape}=_current_tape())
    backend = get_backend(points)
    return _with_stream(backend, stream) do
        w = VolumeWorkspace(points; kind=:tiles, precision, origin, voxel_size, basis, point_mask, workgroupsize)
        iszero(_last_scalar(w.status)) || throw(ArgumentError("invalid tile input"))
        grid = volume_snapshot(w)
        if background === nothing
            result = grid
        else
            data = similar(points, _volume_background_type(background), volume_voxel_count(grid))
            result = volume_field(grid, data; background)
            _validate_volume_reset(result, tape)
            _volume_reset!(result, nothing, workgroupsize, tape)
        end
        sync && synchronize(backend)
        return result
    end
end

# Dense extents can be counted directly, without enumerating all voxels.
function _volume_block_range(d::_DenseVoxels, width)
    start = fld.(Int.(d.first), width)
    dims = ntuple(3) do k
        iszero(d.dims[k]) ? 0 : fld(Int(d.first[k])+d.dims[k]-1, width)-start[k]+1
    end
    return start, dims
end

@kernel function _volume_dense_tiles!(out, first, dims)
    i = @index(Global, Linear)
    @inbounds begin
        c = CartesianIndices(dims)[i]
        out[i] = ntuple(k -> (8*(first[k]+c[k]-1)) % Int32, Val(3))
    end
end

function volume_active_stats(v::_AbstractVolume; stream=nothing)
    if v.indices isa _DenseVoxels
        count_at(width) = prod(last(_volume_block_range(v.indices, width)))
        return (; voxel_count=volume_voxel_count(v), leaf_node_count=count_at(8),
            lower_node_count=count_at(128), upper_node_count=count_at(4096))
    end
    return _with_stream(get_backend(v), stream) do
        volume_active_stats(VolumeWorkspace(v.indices))
    end
end
volume_tile_count(v::_AbstractVolume) = volume_active_stats(v).leaf_node_count

function volume_tiles(v::_AbstractVolume; stream=nothing, sync::Bool=false)
    return _with_stream(get_backend(v), stream) do
        if v.indices isa _DenseVoxels
            first, dims = _volume_block_range(v.indices, 8)
            out = similar(v.data, NTuple{3,Int32}, prod(dims))
            return launch!(_volume_dense_tiles!, out, first, dims; sync, tape=nothing)
        end
        volume_tiles(VolumeWorkspace(v.indices); sync)
    end
end
