@inline _texture_point_type(::Val{1}) = Float32
@inline _texture_point_type(::Val{2}) = Vec2f
@inline _texture_point_type(::Val{3}) = Vec3f
@inline _lod_at(level::Real, i) = level
@inline _lod_at(level::AbstractVector, i) = @inbounds level[i]

@kernel function _sample_texture!(out, texture, coords, level, saved)
    i = @index(Global, Linear)
    @inbounds begin
        lod = _lod_at(level, i)
        value, slopes, dlevel =
            _texture_eval(texture, coords[i], lod, eltype(out), Val(saved !== nothing))
        out[i] = value
        if saved !== nothing
            saved[i] = (slopes, dlevel)
        end
    end
end

struct _RecordedTexture{A,S} <: _TapeEntry
    args::A
    saved::S
end
_saved_bytes(e::_RecordedTexture) = sizeof(e.saved)

"""
    batch_texture_sample!(out, texture, coords; lod=0, sync=false, stream=nothing, tape=...)

Sample a vector of Float32, Vec2f or Vec3f coordinates. The output element
type chooses the number of channels. Level of detail is a scalar or a
matching vector of Float32 values. A tape differentiates coordinates and
per-query levels. Image values and scalar levels are constant.
"""
function batch_texture_sample!(out::AbstractVector{R}, t::Texture{N}, coords::AbstractVector{P};
    lod::Union{Real,AbstractVector{Float32}}=0.0f0, sync::Bool=false, stream=nothing,
    tape::Union{Nothing,Tape}=_current_tape()) where {N,R,P}
    R in (Float32, Vec2f, Vec3f, Vec4f) || throw(ArgumentError("invalid texture output type"))
    P == _texture_point_type(Val(N)) || throw(ArgumentError("invalid texture coordinate type"))
    _check_lengths(length(out), out, coords)
    lod isa AbstractVector && _check_lengths(length(out), lod)
    level = lod isa Real ? Float32(lod) : lod
    backend = get_backend(out)
    _check_backend(backend, out, t, coords, level)
    _check_writable(out)
    return _with_stream(get_backend(out), stream) do
        _check_noalias(out, t, coords, level)
        args = (out, coords, level)
        active = coords === level ? (out, coords) : args
        tape === nothing || _validate_tape_args(tape, active)
        saved = tape === nothing ? nothing : similar(out, Tuple{NTuple{N,R},R})
        launch!(_sample_texture!, out, t, coords, level, saved; sync, tape=nothing)
        tape === nothing || _commit!(tape, _RecordedTexture(args, saved), active)
        return out
    end
end

@inline function _texture_adjoint(slopes::NTuple{N}, dy, ::Type{P}) where {N,P}
    if N == 1
        return dot(first(slopes), dy)
    end
    return P(ntuple(d -> dot(slopes[d], dy), Val(N)))
end

@kernel function _texture_replay!(out, coords, level, saved, ::Val{Reverse}) where {Reverse}
    i = @index(Global, Linear)
    @inbounds begin
        slopes, dlevel = saved[i]
        if Reverse
            dy = out[i]
            coords[i] += _texture_adjoint(slopes, dy, eltype(coords))
            if level !== nothing
                level[i] += dot(dlevel, dy)
            end
            out[i] = zero(dy)
        else
            dy = level === nothing ? zero(eltype(out)) : level[i]*dlevel
            dx = _texture_coords(Val(length(slopes)), coords[i])
            for d in 1:length(slopes)
                dy += dx[d]*slopes[d]
            end
            out[i] = dy
        end
    end
end

function _replay_texture!(entry, buffers, reverse)
    out, coords, level = entry.args
    dlevel = level isa Real ? nothing : buffers[level]
    launch!(_texture_replay!, buffers[out], buffers[coords], dlevel, entry.saved, reverse; tape=nothing)
    return nothing
end
_forward_launch!(e::_RecordedTexture, tangents) = _replay_texture!(e, tangents, Val(false))
_reverse_launch!(e::_RecordedTexture, adjoints) = _replay_texture!(e, adjoints, Val(true))
