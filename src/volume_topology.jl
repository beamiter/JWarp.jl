"""
    IndexVolume(coordinates; precision, origin, voxel_size, basis, point_mask, stream=nothing)

A sparse volume topology with no payload. Supply integer triples in index
space or Vec3 points in world space. World points activate the closest
voxel, with half ties toward the greater coordinate. Precision defaults to
Float32 for integer input or the world point precision otherwise. A zero
value in an optional integer point_mask skips that input.
Repeated coordinates activate one voxel. The order of the stored
voxels is lexicographic in (x,y,z). Use `volume_voxels` to obtain the
coordinates in this order and `volume_field` to attach a field by reference.
A device build sorts on that backend and reads back one scalar to validate
and size the output. Keep the topology unchanged during replay.
"""
struct IndexVolume{T<:AbstractFloat,I<:AbstractVector{NTuple{3,Int32}}} <: _AbstractVolume{T}
    indices::I
    origin::Vec3{T}
    basis::Mat33{T}
    inverse::Mat33{T}
end
Adapt.@adapt_structure IndexVolume
get_backend(g::IndexVolume) = get_backend(g.indices)
_buffers(g::IndexVolume) = (g.indices,)
volume_voxel_count(g::IndexVolume) = length(g.indices)

@inline _fits_voxel(x) = typemin(Int32) <= x <= typemax(Int32)
@inline _to_voxel(x) = x % Int32
@inline _voxel_tag(x::NTuple{3}) = all(_fits_voxel, x) ? Int32(0) : Int32(2)
@inline _voxel_tag(x::NTuple{4}) = x[1]
@inline _voxel_xyz(x::NTuple{3}) = map(_to_voxel, x)
@inline _voxel_xyz(x::NTuple{4}) = Base.tail(x)

# The leading tag sorts active voxels before ignored and invalid points.
# It avoids reserving a sentinel coordinate in the signed Int32 range.
@inline function _tagged_voxel(x::NTuple{3}, origin, inverse)
    return (_voxel_tag(x), _voxel_xyz(x)...)
end
@inline function _tagged_voxel(x::Vec3, origin::Vec3{T}, inverse) where {T}
    p = inverse*(Vec3{T}(x)-origin)
    _sampleable(p) || return (Int32(2), Int32(0), Int32(0), Int32(0))
    # Warp's point activation uses different half ties from nearest sampling.
    xyz = map(t -> floor(Int, t+T(0.5)), Tuple(p))
    return (_voxel_tag(xyz), _voxel_xyz(xyz)...)
end

@kernel function _tag_voxels!(out, points, mask, origin, inverse)
    i = @index(Global, Linear)
    @inbounds begin
        if mask !== nothing && iszero(mask[i])
            out[i] = (Int32(1), Int32(0), Int32(0), Int32(0))
        else
            out[i] = _tagged_voxel(points[i], origin, inverse)
        end
    end
end

# Count runs in the low word. Use the high word to count invalid triples.
# Both counts fit since the length of the input is bounded by typemax(Int32).
@kernel function _voxel_runs!(marks, coords, order)
    i = @index(Global, Linear)
    @inbounds begin
        xyz = coords[order[i]]
        tag = _voxel_tag(xyz)
        first = tag == 0 && (i == 1 || xyz != coords[order[i-1]])
        marks[i] = UInt64(first) + (UInt64(tag==2) << 32)
    end
end

@kernel function _voxel_compact!(out, coords, order, counts)
    i = @index(Global, Linear)
    @inbounds if !iszero(counts[i]) && (i == 1 || counts[i] != counts[i-1])
        out[_key_low(counts[i])] = _voxel_xyz(coords[order[i]])
    end
end

@kernel function _voxel_values!(dest, values, order)
    i = @index(Global, Linear)
    @inbounds dest[i] = values[order[i]]
end

function _voxel_order(coords, prototype, unique_required)
    Base.require_one_based_indexing(coords)
    _check_device(coords)
    n = length(coords)
    n <= typemax(Int32) || throw(ArgumentError("too many voxel coordinates"))
    backend = _index_backend(prototype)
    if backend isa CPU || _index_backend(coords) isa CPU || iszero(n)
        input = _host_vector(coords)
        all(xyz -> _voxel_tag(xyz) != 2, input) ||
            throw(ArgumentError("voxel coordinates must fit Int32"))
        xyz = NTuple{3,Int32}[_voxel_xyz(p) for p in input if _voxel_tag(p)==0]
        order = sortperm(xyz)
        sorted = unique!(xyz[order])
        unique_required && length(sorted) != n &&
            throw(ArgumentError("sparse voxel coordinates must be unique"))
        backend isa CPU && return sorted, order
        return _copy_like(prototype, sorted),
        unique_required ? _copy_like(prototype, Int32.(order)) : nothing
    end
    _check_backend(backend, coords)
    order = sortperm(coords)
    counts = similar(prototype, UInt64, n)
    launch!(_voxel_runs!, counts, coords, order; tape=nothing)
    array_scan!(counts, counts; tape=nothing)
    total = _last_scalar(counts)
    iszero(_key_high(total)) || throw(ArgumentError("voxel coordinates must fit Int32"))
    count = Int(_key_low(total))
    unique_required && count != n && throw(ArgumentError("sparse voxel coordinates must be unique"))
    sorted = similar(prototype, NTuple{3,Int32}, count)
    launch!(_voxel_compact!, sorted, coords, order, counts; ndrange=n, tape=nothing)
    return sorted, order
end

_voxel_precision(::Type{Vec3{T}}) where {T} = T
_voxel_precision(::Type{<:Tuple}) = Float32

function IndexVolume(coords::AbstractVector{<:Union{NTuple{3,<:Integer},Vec3}};
    precision::Type=_voxel_precision(eltype(coords)), stream=nothing,
    point_mask::Union{Nothing,AbstractVector{<:Integer}}=nothing, kwargs...)
    precision in (Float32, Float64) || throw(ArgumentError("use Float32 or Float64 coordinates"))
    Base.require_one_based_indexing(coords)
    backend = _index_backend(coords)
    if point_mask !== nothing
        _check_lengths(length(coords), point_mask)
        _check_backend(backend, point_mask)
    end
    transform = _volume_transform(precision; kwargs...)
    return _with_stream(backend, stream) do
        if point_mask !== nothing || eltype(coords) <: Vec3
            input = similar(coords, NTuple{4,Int32})
            launch!(_tag_voxels!, input, coords, point_mask, transform[1], transform[3]; tape=nothing)
        else
            input = coords
        end
        sorted, _ = _voxel_order(input, coords, false)
        IndexVolume(sorted, transform...)
    end
end

function Volume(coords::AbstractVector{<:NTuple{3,<:Integer}}, values::AbstractVector;
    stream=nothing, kwargs...)
    _check_lengths(length(values), coords, values)
    backend = get_backend(values)
    _check_backend(backend, values)
    _volume_type(eltype(values))
    return _with_stream(backend, stream) do
        sorted, order = _voxel_order(coords, values, true)
        data = similar(values)
        launch!(_voxel_values!, data, values, order; tape=nothing)
        _volume(data, sorted; kwargs...)
    end
end

@inline function _voxel_at(layout::_DenseVoxels, i)
    ijk = @inbounds CartesianIndices(layout.dims)[i]
    return ntuple(d -> (Int(layout.first[d])+ijk[d]-1) % Int32, Val(3))
end
@inline _voxel_at(indices::AbstractVector, i) = @inbounds indices[i]

@kernel function _voxel_coordinates!(dest, layout)
    i = @index(Global, Linear)
    @inbounds dest[i] = _voxel_at(layout, i)
end

"""
    volume_voxels(volume; stream=nothing, sync=false)

Copy the integer voxel coordinates in storage order to a vector on the
same backend. Entry i maps to storage index i under `volume_lookup_index`.
"""
function volume_voxels(v::_AbstractVolume; stream=nothing, sync=false)
    return _with_stream(get_backend(v), stream) do
        prototype = v isa IndexVolume ? v.indices : v.data
        dest = similar(prototype, NTuple{3,Int32}, volume_voxel_count(v))
        launch!(_voxel_coordinates!, dest, v.indices; sync, tape=nothing)
    end
end

@inline _volume_field(v, data, bg) = Volume(data, v.indices, v.origin, v.basis, v.inverse, bg)

"""
    volume_field(volume, data; background=zero(eltype(data)))

Attach an external vector in storage order to a dense or sparse topology.
The returned volume shares the topology and the vector, including for tape
derivatives. A one-element background vector is also differentiable.
"""
function volume_field(v::_AbstractVolume{T}, data::AbstractVector{E};
    background=zero(E)) where {T,E}
    _check_lengths(volume_voxel_count(v), data)
    _volume_type(E) == T || E === Int32 || throw(ArgumentError("field precision mismatch"))
    _check_backend(get_backend(v), v, data)
    _check_noalias(data, v.indices)
    return _volume_field(v, data, _checked_background(data, background))
end

"""
    volume_sample_grad_index(volume, p, mode, data, background)

Kernel form of external-field sampling. Return value and index-space
gradient. Supply a vector of length `volume_voxel_count(volume)` with
matching precision and a background value of its element type.
"""
Base.@propagate_inbounds function volume_sample_grad_index(v::_AbstractVolume{T}, p::Vec3{T},
    mode::VolumeInterpolation, data::AbstractVector{E}, background::E) where {T,E}
    @boundscheck begin
        Base.require_one_based_indexing(data)
        length(data) == volume_voxel_count(v) ||
            throw(DimensionMismatch("field length must match the voxel count"))
        _volume_type(E) == T || E === Int32 || throw(ArgumentError("field precision mismatch"))
    end
    return volume_sample_grad(_volume_field(v, data, background), p, mode)
end

"""Sample an external vector in voxel storage order at a fractional index coordinate."""
Base.@propagate_inbounds function volume_sample_index(v::_AbstractVolume, p::Vec3,
    mode::VolumeInterpolation,
    data::AbstractVector, background)
    return first(volume_sample_grad_index(v, p, mode, data, background))
end
