struct _RecordedVoxelTransfer{Q,D,B,I,L} <: _TapeEntry
    query::Q
    data::D
    background::B
    indices::I
    last::L
    operation::Symbol
    owns_mapping::Bool
end
function _saved_bytes(e::_RecordedVoxelTransfer)
    e.owns_mapping || return 0
    return sizeof(e.indices) + (e.last === nothing ? 0 : sizeof(e.last))
end

@kernel function _voxel_read_delta!(query, data, bg, indices, ::Val{Add}) where {Add}
    i = @index(Global, Linear)
    @inbounds begin
        id = indices[i]
        value = id != 0 ? data[id] : bg === nothing ? zero(eltype(query)) : bg[1]
        query[i] = Add ? query[i]+value : value
    end
end

# A lookup's transpose is additive scatter. Assignment is its own forward
# linearization, with the reverse pass clearing only overwritten slots.
function _voxel_transfer_delta!(e::_RecordedVoxelTransfer, buffers, reverse::Val{Reverse}) where {Reverse}
    query, data = buffers[e.query], buffers[e.data]
    bg = e.background === nothing ? nothing : buffers[e.background]
    if e.operation === :store
        launch!(_voxel_assign!, data, query, e.indices, e.last, reverse; ndrange=length(query), tape=nothing)
    elseif Reverse == (e.operation === :lookup)
        T = _volume_type(eltype(data))
        flat = _scatter_storage(T, data)
        inactive = bg === nothing ? nothing : _scatter_storage(T, bg)
        launch!(_voxel_accumulate!, flat, inactive, query, nothing, e.indices, nothing, reverse;
            ndrange=length(query), tape=nothing)
    else
        launch!(_voxel_read_delta!, query, data, bg, e.indices, reverse; tape=nothing)
    end
    return nothing
end
_reverse_launch!(e::_RecordedVoxelTransfer, adjoints) = _voxel_transfer_delta!(e, adjoints, Val(true))
_forward_launch!(e::_RecordedVoxelTransfer, tangents) = _voxel_transfer_delta!(e, tangents, Val(false))

# A successful field initialization or rebuild replaces every payload
# slot by a single background value. A failed rebuild is the identity.
struct _RecordedVolumeReset{D,B,S} <: _TapeEntry
    data::D
    background::B
    status::S
end
_saved_bytes(e::_RecordedVolumeReset) = e.status === nothing ? 0 : sizeof(e.status)

function _validate_volume_reset(field, tape)
    if tape !== nothing
        _is_active(eltype(field.data)) ||
            throw(ArgumentError("integer volume resets do not have a tape rule"))
        _validate_tape_args(tape, (field.data, _background_array(field)))
    end
    return nothing
end

function _volume_reset!(field, status, workgroupsize, tape)
    launch!(_volume_reset_field!, field.data, field, status; workgroupsize, tape=nothing)
    if tape !== nothing
        background = _background_array(field)
        saved = status === nothing ? nothing : copy(status)
        entry = _RecordedVolumeReset(field.data, background, saved)
        _commit!(tape, entry, (field.data, background))
    end
    return field
end

@kernel function _volume_reset_delta!(data, bg, status, ::Val{Reverse}) where {Reverse}
    i = @index(Global, Linear)
    @inbounds if status === nothing || iszero(status[1])
        if Reverse
            bg === nothing || _scatter_add!(bg, 1, data[i])
            data[i] = zero(eltype(data))
        else
            data[i] = bg === nothing ? zero(eltype(data)) : bg[1]
        end
    end
end

function _reverse_launch!(e::_RecordedVolumeReset, adjoints)
    data = adjoints[e.data]
    bg = e.background === nothing ? nothing : _scatter_storage(_volume_type(eltype(data)), adjoints[e.background])
    launch!(_volume_reset_delta!, data, bg, e.status, Val(true); tape=nothing)
    return nothing
end
function _forward_launch!(e::_RecordedVolumeReset, tangents)
    bg = e.background === nothing ? nothing : tangents[e.background]
    launch!(_volume_reset_delta!, tangents[e.data], bg, e.status, Val(false); tape=nothing)
    return nothing
end
