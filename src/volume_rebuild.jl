# The first five status bits match Warp's rebuild flags. Report every
# exceeded capacity, even if a single flag already invalidates the update.
"""The requested topology fit and the volume was updated successfully."""
const VOLUME_REBUILD_SUCCESS = UInt32(0)
"""Rebuild status bit indicating more occupied 8³ tiles than reserved."""
const VOLUME_REBUILD_LEAF_CAPACITY_EXCEEDED = UInt32(1)
"""Rebuild status bit indicating more occupied 128³ lower blocks than reserved."""
const VOLUME_REBUILD_LOWER_CAPACITY_EXCEEDED = UInt32(2)
"""Rebuild status bit indicating more occupied 4096³ upper blocks than reserved."""
const VOLUME_REBUILD_UPPER_CAPACITY_EXCEEDED = UInt32(4)
"""Rebuild status bit indicating more active voxels than the payload capacity."""
const VOLUME_REBUILD_VOXEL_CAPACITY_EXCEEDED = UInt32(8)
"""Rebuild status bit for an invalid active coordinate or an out-of-range device count."""
const VOLUME_REBUILD_INVALID_INPUT = UInt32(16)

const _VolumePoints = Union{_VoxelQueries,AbstractVector{<:Vec3},
    AbstractMatrix{<:Union{Float32,Float64}}}

@inline _volume_point(points, i) = _voxel_query_at(points, i)
@inline _volume_point(points::AbstractMatrix{T}, i) where {T<:AbstractFloat} = Vec3{T}(_voxel_query_at(points, i))
@inline _volume_input_length(n::Integer) = n
@inline _volume_input_length(n::AbstractVector) = @inbounds n[1]

@kernel function _volume_keys!(keys, points, point_mask, count, n, origin, inverse, tiled)
    i = @index(Global, Linear)
    @inbounds begin
        active = _volume_input_length(count)
        if active > n || i > n || i > active || (point_mask !== nothing && iszero(point_mask[i]))
            keys[i] = _VOLUME_SKIPPED
        else
            tag, x, y, z = _tagged_voxel(_volume_point(points, i), origin, inverse)
            key = _volume_key(x, y, z)
            keys[i] = tag == 0 ? (tiled ? _tile_key(key) : key) : _VOLUME_INVALID
        end
    end
end

# Prefix sums count records, leaf tiles, lower blocks and upper blocks.
# Each count occupies a separate 32-bit lane, without carry because the
# input capacity is bounded by typemax(Int32).
@kernel function _volume_runs!(records, parents, keys)
    i = @index(Global, Linear)
    @inbounds begin
        key = keys[i]
        prev = i == 1 ? _VOLUME_SKIPPED : keys[i-1]
        first = key != prev && key[1] < _VOLUME_SKIPPED[1]
        leaf = first && _tile_key(key) != _tile_key(prev)
        upper = first && key[1] != prev[1]
        lower = upper || (first && (key[2] >> 21) != (prev[2] >> 21))
        records[i] = UInt64(first) | (UInt64(leaf) << 32)
        parents[i] = UInt64(lower) | (UInt64(upper) << 32)
    end
end

@kernel function _volume_capacity_check!(status, required, stats, keys, records, parents,
    count, n, tiled, limits)
    @inbounds begin
        nr = isempty(keys) ? UInt64(0) : records[end]
        np = isempty(keys) ? UInt64(0) : parents[end]
        valid = 0 <= _volume_input_length(count) <= n &&
            (isempty(keys) || keys[end] != _VOLUME_INVALID)
        voxels = Int(_key_low(nr)) * (tiled ? 512 : 1)
        leaves = Int(_key_high(nr))
        lower, upper = Int(_key_low(np)), Int(_key_high(np))
        required[1], required[2], required[3], required[4] = voxels, leaves, lower, upper
        flags = valid ? VOLUME_REBUILD_SUCCESS : VOLUME_REBUILD_INVALID_INPUT
        voxels > limits[1] && (flags |= VOLUME_REBUILD_VOXEL_CAPACITY_EXCEEDED)
        leaves > limits[2] && (flags |= VOLUME_REBUILD_LEAF_CAPACITY_EXCEEDED)
        lower > limits[3] && (flags |= VOLUME_REBUILD_LOWER_CAPACITY_EXCEEDED)
        upper > limits[4] && (flags |= VOLUME_REBUILD_UPPER_CAPACITY_EXCEEDED)
        status[1] = flags
        if iszero(flags)
            stats[1], stats[2] = voxels % Int32, leaves % Int32
            stats[3], stats[4] = lower % Int32, upper % Int32
        end
    end
end

@kernel function _volume_publish!(dest, tiles, keys, prefix, status, tiled)
    i = @index(Global, Linear)
    @inbounds if iszero(status[1])
        ids = prefix[i]
        prev = i == 1 ? UInt64(0) : prefix[i-1]
        if ids != prev
            key = keys[i]
            dest[_key_low(ids)] = key
            if !tiled && _key_high(ids) != _key_high(prev)
                tiles[_key_high(ids)] = _tile_key(key)
            end
        end
    end
end

@kernel function _volume_reset_field!(data, field, status)
    i = @index(Global, Linear)
    @inbounds if status === nothing || iszero(status[1])
        data[i] = _background_value(field)
    end
end

function _volume_rebuild!(w, points, point_mask, count, n, workgroupsize)
    (; keys, order, records, parents, scan) = w.scratch
    d = w.indices
    launch!(_volume_keys!, keys, points, point_mask, count, n, w.origin, w.inverse, d.tiled;
        workgroupsize, tape=nothing)
    _sort_inplace!(keys, order)
    launch!(_volume_runs!, records, parents, keys; workgroupsize, tape=nothing)
    _scan_inclusive!(records, scan)
    _scan_inclusive!(parents, scan)
    launch!(_volume_capacity_check!, w.status, w.required, d.stats, keys, records, parents,
        count, n, d.tiled, w.limits; ndrange=1, workgroupsize=1, tape=nothing)
    launch!(_volume_publish!, d.records, d.tiles, keys, records, w.status, d.tiled;
        ndrange=length(keys), workgroupsize, tape=nothing)
    return w
end
