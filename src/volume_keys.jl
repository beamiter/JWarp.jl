# A hierarchical key uses exactly 96 coordinate bits. Bias signed indices
# before packing xyz at each level. The high word identifies a 4096³ block,
# leaving four bits for validation tags. The low word selects a 128³ block,
# an 8³ tile and one voxel within that tile, in that order. Sorting makes
# siblings contiguous at every level, including across negative coordinates.
const _VolumeKey = NTuple{2,UInt64}
const _VOLUME_TILE_MASK = ~UInt64(511)
const _VOLUME_SKIPPED = (UInt64(1) << 60, UInt64(0))
const _VOLUME_INVALID = (UInt64(2) << 60, UInt64(0))

@inline _biased_voxel(x) = UInt64((x % UInt32) ⊻ 0x80000000)
@inline function _pack_voxel_bits(x, y, z, offset, bits)
    mask = (UInt64(1) << bits)-UInt64(1)
    return (((x >> offset) & mask) << (2bits)) |
           (((y >> offset) & mask) << bits) |
           ((z >> offset) & mask)
end
@inline function _volume_key(x, y, z)
    a, b, c = _biased_voxel(x), _biased_voxel(y), _biased_voxel(z)
    high = _pack_voxel_bits(a, b, c, 12, 20)
    low = (_pack_voxel_bits(a, b, c, 7, 5) << 21) |
          (_pack_voxel_bits(a, b, c, 3, 4) << 9) |
          _pack_voxel_bits(a, b, c, 0, 3)
    return (high, low)
end
@inline _tile_key(key) = (key[1], key[2] & _VOLUME_TILE_MASK)

@inline function _volume_axis(key, k)
    high, low = key
    coord = (((high >> (20k)) & 0x000fffff) << 12) |
            (((low >> (21+5k)) & 0x1f) << 7) |
            (((low >> (9+4k)) & 0x0f) << 3) |
            ((low >> (3k)) & 0x07)
    return (coord ⊻ 0x80000000) % Int32
end
@inline _volume_xyz(key) = (_volume_axis(key, 2), _volume_axis(key, 1), _volume_axis(key, 0))

struct _LiveVoxels{K,S}
    tiled::Bool
    records::K
    tiles::K
    stats::S
end
Adapt.@adapt_structure _LiveVoxels
_buffers(d::_LiveVoxels) = d.tiled ? (d.records, d.stats) : (d.records, d.tiles, d.stats)

# Device kernel arguments are isbits handles. A host query on device
# storage explicitly reads a scalar. CPU arrays permit direct indexing.
@inline function _volume_live_count(stats, i)
    if stats isa Array || isbitstype(typeof(stats))
        return @inbounds Int(stats[i])
    end
    return Int(only(Array(view(stats, i:i))))
end

@inline function _live_voxel_index(d::_LiveVoxels, x, y, z)
    _fits_voxel(x) && _fits_voxel(y) && _fits_voxel(z) || return 0
    key = _volume_key(x, y, z)
    target = d.tiled ? _tile_key(key) : key
    left = 1
    right = @inbounds Int(d.stats[d.tiled ? 2 : 1])
    while left <= right
        mid = left + ((right-left) >> 1)
        found = @inbounds d.records[mid]
        if found == target
            return d.tiled ? 1 + 512*(mid-1) + Int(key[2] & 0x01ff) : mid
        elseif isless(found, target)
            left = mid+1
        else
            right = mid-1
        end
    end
    return 0
end

@inline function _voxel_at(d::_LiveVoxels, i)
    @inbounds begin
        if d.tiled
            hi, lo = d.records[1+((i-1) >> 9)]
            return _volume_xyz((hi, lo | ((i-1) % UInt64 & 0x01ff)))
        end
        return _volume_xyz(d.records[i])
    end
end
