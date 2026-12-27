"""
    VolumeWorkspace(points; kind=:voxels, precision, origin, voxel_size, basis,
                    max_points=size(points,1), max_active_voxels, max_leaf_nodes,
                    max_tiles, max_lower_nodes, max_upper_nodes, point_mask, count,
                    stream=nothing, sync=false)

Reserve a sparse grid and build its active topology. Integer triples name
voxel centers. Vec3 points are in world space. Either kind of input can
also be an N by 3 matrix. Zero entries in an integer point mask suppress
the corresponding points. Use `kind=:tiles` to activate each entire 8³
tile touched by a point.

In voxel mode, `max_active_voxels` defaults to the point capacity and
`max_leaf_nodes` to the voxel capacity. In tile mode use `max_tiles`,
defaulting to the point capacity. Lower and upper node capacities default
to the leaf capacity. The constructor and [`rebuild!`](@ref) store a
UInt32 status in `workspace.status[1]`. Zero means success. On failure,
`workspace.required` contains the requested voxel, leaf, lower and upper
counts, and the previous topology is preserved.

Attach a payload with [`volume_field`](@ref). The storage order groups
voxels by 4096³ block, 128³ block, 8³ tile, then xyz within the tile.
Use [`volume_voxels`](@ref) to recover coordinates in that order.
"""
struct VolumeWorkspace{T,D,S,R,W} <: _AbstractVolume{T}
    indices::D
    origin::Vec3{T}
    basis::Mat33{T}
    inverse::Mat33{T}
    max_points::Int
    limits::NTuple{4,Int}
    status::S
    required::R
    scratch::W
end
get_backend(w::VolumeWorkspace) = get_backend(w.status)
_buffers(w::VolumeWorkspace) = (_buffers(w.indices)..., w.status, w.required, _buffers(w.scratch)...)

# Only the live directory is needed for kernel lookup. The entire sort
# and prefix storage can stay outside the device argument.
function Adapt.adapt_structure(to, w::VolumeWorkspace)
    return VolumeWorkspace(Adapt.adapt(to, w.indices), w.origin, w.basis, w.inverse,
        w.max_points, w.limits, Adapt.adapt(to, w.status), Adapt.adapt(to, w.required), nothing)
end

const _LiveVolume = Volume{T,E,A,D} where {T<:AbstractFloat,E,A<:AbstractArray{E},D<:_LiveVoxels}
const _VolumeGrid = Union{VolumeWorkspace,_LiveVolume}

function _volume_point_count(points)
    Base.require_one_based_indexing(points)
    points isa AbstractMatrix && size(points, 2) != 3 &&
        throw(DimensionMismatch("volume points must have three columns"))
    return size(points, 1)
end
_volume_point_precision(::Type{E}) where {E<:AbstractFloat} = E
_volume_point_precision(::Type{Vec3{T}}) where {T} = T
_volume_point_precision(::Type) = Float32

function _volume_limit(n, fallback)
    n === nothing && return fallback
    n isa Integer && 0 <= n <= typemax(Int32) ||
        throw(ArgumentError("volume capacities must be nonnegative and fit Int32"))
    return Int(n)
end

function _volume_limits(kind, n, max_active_voxels, max_tiles, max_leaf_nodes,
    max_lower_nodes, max_upper_nodes)
    if kind === :tiles
        max_active_voxels === max_leaf_nodes === nothing ||
            throw(ArgumentError("use max_tiles for tile allocation"))
        leaves = _volume_limit(max_tiles, n)
        leaves <= typemax(Int32) ÷ 512 || throw(ArgumentError("tile voxel capacity must fit Int32"))
        voxels = 512leaves
    elseif kind === :voxels
        max_tiles === nothing || throw(ArgumentError("use max_leaf_nodes for voxel allocation"))
        voxels = _volume_limit(max_active_voxels, n)
        leaves = _volume_limit(max_leaf_nodes, voxels)
    else
        throw(ArgumentError("choose kind=:voxels or kind=:tiles"))
    end
    return (voxels, leaves, _volume_limit(max_lower_nodes, leaves), _volume_limit(max_upper_nodes, leaves))
end

function VolumeWorkspace(points::_VolumePoints; kind::Symbol=:voxels,
    precision::Type=_volume_point_precision(eltype(points)), origin=nothing,
    voxel_size=nothing, basis=nothing, max_points::Integer=size(points,1),
    max_active_voxels=nothing, max_tiles=nothing, max_leaf_nodes=nothing,
    max_lower_nodes=nothing, max_upper_nodes=nothing, point_mask=nothing,
    count=size(points,1), workgroupsize=256, stream=nothing, sync::Bool=false)
    precision in (Float32, Float64) || throw(ArgumentError("use Float32 or Float64 coordinates"))
    n = _volume_limit(max_points, 0)
    _volume_point_count(points) <= n || throw(DimensionMismatch("too many points for workspace"))
    limits = _volume_limits(kind, n, max_active_voxels, max_tiles, max_leaf_nodes,
        max_lower_nodes, max_upper_nodes)
    transform = _volume_transform(precision; origin, voxel_size, basis)
    backend = get_backend(points)
    _check_device(points)
    return _with_stream(backend, stream) do
        tiled = kind === :tiles
        dest = similar(points, _VolumeKey, limits[tiled ? 2 : 1])
        tiles = tiled ? dest : similar(dest, limits[2])
        stats = fill!(similar(points, Int32, 4), Int32(0))
        directory = _LiveVoxels(tiled, dest, tiles, stats)
        status = similar(points, UInt32, 1)
        required = similar(points, Int64, 4)
        keys = similar(dest, n)
        records = similar(points, UInt64, n)
        scratch = (; keys, order=_SortWorkspace(keys), records, parents=similar(records),
            scan=_ScanWorkspace(records))
        w = VolumeWorkspace(directory, transform..., n, limits, status, required, scratch)
        rebuild!(w, points; point_mask, count, workgroupsize, sync)
    end
end

function _volume_check_capacity(w)
    d = w.indices
    _check_lengths(1, w.status)
    _check_lengths(4, w.required, d.stats)
    _check_lengths(w.max_points, w.scratch.keys, w.scratch.records, w.scratch.parents)
    _check_lengths(w.limits[d.tiled ? 2 : 1], d.records)
    _check_lengths(w.limits[2], d.tiles)
    return nothing
end

"""
    rebuild!(workspace::VolumeWorkspace, points; point_mask=nothing,
             count=size(points,1), field=nothing, stream=nothing, sync=false, tape=...)

Rebuild in fixed storage, returning the workspace. The point count may
be an integer or a one-element integer array on the same backend. A
device count outside the input length or an invalid active point sets
the invalid-input flag. Active topology and payload are preserved on
failure. On success a supplied field attached to this workspace is
refilled with its background, including unused capacity. Other external
payloads retain their storage and may need new values for the new order.

The topology is discrete. With a supplied field, the tape differentiates
the conditional reset of its floating point payload. Prepare storage before
CUDA graph capture and check the status before consuming each update.
"""
function rebuild!(w::VolumeWorkspace, points::_VolumePoints;
    point_mask::Union{Nothing,AbstractVector{<:Integer}}=nothing,
    count::Union{Integer,AbstractVector{<:Integer}}=size(points,1),
    field::Union{Nothing,Volume}=nothing, workgroupsize=256, stream=nothing, sync::Bool=false,
    tape::Union{Nothing,Tape}=_current_tape())
    n = _volume_point_count(points)
    n <= w.max_points || throw(DimensionMismatch("too many points for workspace"))
    _volume_check_capacity(w)
    point_mask === nothing || _check_lengths(n, point_mask)
    if count isa Integer
        !(count isa Bool) && 0 <= count <= n ||
            throw(ArgumentError("count must be an integer within the input points"))
        count = Int(count)
    else
        eltype(count) == Bool && throw(ArgumentError("expected an integer count, not a mask"))
        _check_lengths(1, count)
    end
    backend = get_backend(w)
    _check_backend(backend, w, points, point_mask, count, field)
    return _with_stream(backend, stream) do
        if field !== nothing
            field.indices === w.indices ||
                throw(ArgumentError("the field must be attached to this workspace"))
            _check_lengths(w.limits[1], field.data)
            _check_writable(field.data)
            _check_two_outputs(w, field.data, points, point_mask, count, _background_array(field))
            _validate_volume_reset(field, tape)
        else
            _check_noalias(w, points, point_mask, count)
        end
        _volume_rebuild!(w, points, point_mask, count, n, workgroupsize)
        field === nothing || _volume_reset!(field, w.status, workgroupsize, tape)
        sync && synchronize(backend)
        return w
    end
end
