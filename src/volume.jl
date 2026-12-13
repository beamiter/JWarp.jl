"""Sampling modes for dense and sparse voxel grids."""
@enum VolumeInterpolation::UInt8 VOLUME_CLOSEST VOLUME_LINEAR
@doc "Nearest voxel, with exact ties rounded away from zero." VOLUME_CLOSEST
@doc "Trilinear interpolation at the eight corners of the containing cell." VOLUME_LINEAR

abstract type _AbstractVolume{T} end

struct _DenseVoxels
    first::NTuple{3,Int32}
    dims::NTuple{3,Int}
end

"""
    Volume(data; index_origin=(0,0,0), origin, voxel_size, basis, background)
    Volume(coordinates, values; origin, voxel_size, basis, background)

A dense 3D array or a sparse set of voxels with an affine index-to-world
transform. Integer coordinates denote voxel centers. By default voxel
(0,0,0) is at the world origin, and dense storage starts at data[1,1,1].
Use a positive scalar or Vec3 voxel size, or supply an invertible Mat33
basis whose columns are world-space voxel steps.

Dense storage is shared. Sparse construction copies unique integer
triples and corresponding values in lexicographic order. Device inputs
are sorted on the device. Missing voxels read as background (zero by
default). Use a one-element array to differentiate the background.
"""
struct Volume{T<:AbstractFloat,E,A<:AbstractArray{E},I,B} <: _AbstractVolume{T}
    data::A
    indices::I
    origin::Vec3{T}
    basis::Mat33{T}
    inverse::Mat33{T}
    background::B
end

Adapt.@adapt_structure Volume
get_backend(v::Volume) = get_backend(v.data)
_buffers(v::Volume) = _buffers((v.data, v.indices, v.background))
"""Number of stored voxels, including entries equal to the background value."""
volume_voxel_count(v::Volume) = length(v.data)

_volume_type(::Type{Int32}) = Float32
_volume_type(::Type{T}) where {T<:Union{Float32,Float64}} = T
_volume_type(::Type{Vec3{T}}) where {T<:Union{Float32,Float64}} = T
_volume_type(::Type) =
    throw(ArgumentError("volume values must be Int32, Float32, Float64, Vec3f or Vec3d"))

function _volume_transform(::Type{T}; origin=nothing, voxel_size=nothing, basis=nothing) where {T}
    o = origin === nothing ? zero(Vec3{T}) : Vec3{T}(origin)
    all(isfinite, o) || throw(ArgumentError("volume origin must be finite"))
    if basis === nothing
        s = voxel_size === nothing ? Vec3{T}(1) : Vec3{T}(voxel_size)
        all(x -> isfinite(x) && x > 0, s) ||
            throw(ArgumentError("voxel size must be positive and finite"))
        b = Mat33{T}(s.x, 0, 0, 0, s.y, 0, 0, 0, s.z)
    else
        voxel_size === nothing || throw(ArgumentError("specify either basis or voxel_size"))
        b = Mat33{T}(basis)
    end
    inv_b = inv(b)
    all(isfinite, b) && all(isfinite, inv_b) || throw(ArgumentError("invalid or singular volume basis"))
    return o, b, inv_b
end

function _checked_background(data::AbstractArray{E}, background) where {E}
    if background isa AbstractVector{E} && !(background isa E)
        _check_lengths(1, background)
        _check_backend(get_backend(data), background)
        _check_noalias(data, background)
        return background
    end
    return convert(E, background)
end

function _volume(data::AbstractArray{E}, indices; background=zero(E), kwargs...) where {E}
    transform = _volume_transform(_volume_type(E); kwargs...)
    return Volume(data, indices, transform..., _checked_background(data, background))
end

@inline function _background_value(v::Volume{T,E}) where {T,E}
    return v.background isa E ? v.background : (@inbounds v.background[1])
end

@inline function _background_array(v::Volume{T,E}) where {T,E}
    return v.background isa E ? nothing : v.background
end

function Volume(data::AbstractArray{E,3}; index_origin::NTuple{3,Integer}=(0, 0, 0), kwargs...) where {E}
    Base.require_one_based_indexing(data)
    _check_device(data)
    offset = Int32.(index_origin)
    all(i -> Int(offset[i])+size(data, i)-1 <= typemax(Int32), 1:3) ||
        throw(ArgumentError("dense coordinates exceed the range of Int32"))
    return _volume(data, _DenseVoxels(offset, size(data)); kwargs...)
end

"""Map a direction from index to world coordinates, ignoring the origin."""
@inline volume_index_to_world_dir(v::_AbstractVolume{T}, d::Vec3{T}) where {T} = v.basis * d
"""Map a direction from world to index coordinates, ignoring the origin."""
@inline volume_world_to_index_dir(v::_AbstractVolume{T}, d::Vec3{T}) where {T} = v.inverse * d
"""Map a voxel-space position to world space."""
@inline volume_index_to_world(v::_AbstractVolume, p::Vec3) = v.origin + volume_index_to_world_dir(v, p)
"""Map a world-space position to voxel space."""
@inline volume_world_to_index(v::_AbstractVolume, p::Vec3) = volume_world_to_index_dir(v, p-v.origin)

"""Return a one-based storage index, or zero for an inactive voxel."""
@inline function volume_lookup_index(
    v::Volume{T,E,A,_DenseVoxels},
    i::Integer,
    j::Integer,
    k::Integer,
) where {T,E,A}
    offset = v.indices.first
    x, y, z = Int(i)-offset[1], Int(j)-offset[2], Int(k)-offset[3]
    nx, ny, nz = v.indices.dims
    if 0 <= x < nx && 0 <= y < ny && 0 <= z < nz
        return 1 + x + nx * (y + ny*z)
    end
    return 0
end

@inline function volume_lookup_index(
    v::_AbstractVolume, i::Integer, j::Integer, k::Integer,
)
    left, right = 1, length(v.indices)
    while left <= right
        mid = left + ((right-left) >> 1)
        x, y, z = @inbounds v.indices[mid]
        if x == i && y == j && z == k
            return mid
        elseif x < i || (x == i && (y < j || (y == j && z < k)))
            left = mid+1
        else
            right = mid-1
        end
    end
    return 0
end

"""Read a voxel by integer coordinates. Missing voxels return the background value."""
@inline function volume_lookup(v::Volume, i::Integer, j::Integer, k::Integer)
    idx = volume_lookup_index(v, i, j, k)
    return idx == 0 ? _background_value(v) : (@inbounds v.data[idx])
end

"""Store in an existing voxel and return true, or return false if inactive."""
@inline function volume_store!(v::Volume{T,E}, i::Integer, j::Integer, k::Integer, value::E) where {T,E}
    idx = volume_lookup_index(v, i, j, k)
    idx == 0 && return false
    @inbounds v.data[idx] = value
    return true
end

@inline _volume_gradient(dx::Real, dy::Real, dz::Real) = Vec3(dx, dy, dz)
@inline _volume_gradient(dx::Vec3, dy::Vec3, dz::Vec3) = matrix_from_cols(dx, dy, dz)
@inline _zero_gradient(::Type{T}, ::Type{<:Real}) where {T} = zero(Vec3{T})
@inline _zero_gradient(::Type{T}, ::Type{<:Vec3}) where {T} = zero(Mat33{T})

@inline function _trilinear(v::Volume{T}, p::Vec3{T}, ::Val{Second}) where {T,Second}
    i, j, k = floor(Int, p.x), floor(Int, p.y), floor(Int, p.z)
    u, w, t = p.x-T(i), p.y-T(j), p.z-T(k)
    a, b = volume_lookup(v, i, j, k), volume_lookup(v, i+1, j, k)
    c, d = volume_lookup(v, i, j+1, k), volume_lookup(v, i+1, j+1, k)
    e, f = volume_lookup(v, i, j, k+1), volume_lookup(v, i+1, j, k+1)
    g, h = volume_lookup(v, i, j+1, k+1), volume_lookup(v, i+1, j+1, k+1)
    x00, x10 = lerp(a, b, u), lerp(c, d, u)
    x01, x11 = lerp(e, f, u), lerp(g, h, u)
    y0, y1 = lerp(x00, x10, w), lerp(x01, x11, w)
    value = lerp(y0, y1, t)
    dx = lerp(lerp(b-a, d-c, w), lerp(f-e, h-g, w), t)
    dy = lerp(x10-x00, x11-x01, t)
    grad = _volume_gradient(dx, dy, y1-y0)
    if Second
        # Inside a cell all three diagonal entries of the Hessian vanish.
        xy = lerp((d-c)-(b-a), (h-g)-(f-e), t)
        xz = lerp((f-e)-(b-a), (h-g)-(d-c), w)
        yz = (x11-x01)-(x10-x00)
        return value, grad, (xy, xz, yz)
    end
    return value, grad
end

@inline _interpolation(::Volume{T,E}) where {T,E} = E <: Integer ? VOLUME_CLOSEST : VOLUME_LINEAR
@inline _sampleable(p::Vec3{T}) where {T} =
    all(isfinite, p) && maximum(abs, p) <= T(typemax(Int32)) + T(2)
@inline _nearest_voxel(x) = round(Int, x, RoundNearestTiesAway)

"""
    volume_sample_grad(volume, p, mode=VOLUME_LINEAR)

Return the value and index-space derivative at p. The derivative is a Vec3
for scalar values and a Mat33 with columns ∂value/∂x, ∂value/∂y, ∂value/∂z
for vector values. Nearest sampling has zero derivative. Int32 volumes only
support nearest sampling, which is also their default.
"""
@inline function volume_sample_grad(v::Volume{T,E}, p::Vec3{T},
    mode::VolumeInterpolation=_interpolation(v)) where {T,E}
    return _volume_differentials(v, p, mode, Val(false))
end

@inline function _volume_differentials(v::Volume{T,E}, p, mode, second::Val{Second}) where {T,E,Second}
    if !_sampleable(p)
        value = _background_value(v)
    elseif mode == VOLUME_CLOSEST
        x, y, z = _nearest_voxel.(p)
        value = volume_lookup(v, x, y, z)
    else
        E <: Integer && throw(ArgumentError("integer volumes require nearest sampling"))
        return _trilinear(v, p, second)
    end
    grad = _zero_gradient(T, E)
    return Second ? (value, grad, (zero(E), zero(E), zero(E))) : (value, grad)
end

"""Interpolate a volume at an index-space position."""
@inline volume_sample(v::Volume, p::Vec3, mode::VolumeInterpolation=_interpolation(v)) =
    first(volume_sample_grad(v, p, mode))

@inline _world_gradient(g::Vec3, inverse) = transpose(inverse) * g
@inline _world_gradient(g::Mat33, inverse) = g * inverse

"""Sample in world coordinates and transform the derivative by the chain rule."""
@inline function volume_sample_world_grad(v::Volume, p::Vec3, mode::VolumeInterpolation=_interpolation(v))
    value, g = volume_sample_grad(v, volume_world_to_index(v, p), mode)
    return value, _world_gradient(g, v.inverse)
end

"""Interpolate at a world-space position with the volume's affine transform."""
@inline volume_sample_world(v::Volume, p::Vec3, mode::VolumeInterpolation=_interpolation(v)) =
    volume_sample(v, volume_world_to_index(v, p), mode)
