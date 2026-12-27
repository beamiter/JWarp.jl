struct _RecordedVolume{D,G,V,P,S} <: _TapeEntry
    dest::D
    gradients::G
    volume::V
    points::P
    mode::VolumeInterpolation
    world::Bool
    saved::S
end
_volume_replay(v::Volume) = v
_volume_replay_bytes(::Volume) = 0
_saved_bytes(e::_RecordedVolume) = sizeof(e.saved) + _volume_replay_bytes(e.volume)

@kernel function _sample_volume!(out, gradients, volume, points, mode, world, saved)
    i = @index(Global, Linear)
    @inbounds begin
        x = points[i]
        p = world ? volume_world_to_index(volume, x) : x
        second = saved !== nothing && gradients !== nothing
        result = _volume_differentials(volume, p, mode, Val(second))
        out[i] = result[1]
        g = world ? _world_gradient(result[2], volume.inverse) : result[2]
        if gradients !== nothing
            gradients[i] = g
        end
        if saved !== nothing
            saved[i] = second ? (p, g, result[3]) : (p, g)
        end
    end
end

"""
    batch_volume_sample!(out, volume, points; gradients=nothing, world=false, mode, tape=...)

Sample at index coordinates, or at world coordinates with world=true. If
requested, write a Vec3 spatial derivative for a scalar field or a Mat33
Jacobian for a vector field. Derivatives use the same frame as the points.

The tape differentiates both outputs with respect to floating point voxel
values, query positions and a one-element background array. The topology,
by-value background and coordinate transform are constants. At integer
knots trilinear sampling uses the derivative from the positive side.
"""
function batch_volume_sample!(out::AbstractVector{E}, v::Volume{T,E}, points::AbstractVector{Vec3{T}};
    gradients::Union{Nothing,AbstractVector}=nothing, world::Bool=false,
    mode::VolumeInterpolation=_interpolation(v), sync=false, stream=nothing,
    tape::Union{Nothing,Tape}=_current_tape()) where {T,E}
    _check_lengths(length(out), out, points)
    _check_backend(get_backend(out), out, v, points, gradients)
    _check_writable(out)
    G = typeof(_zero_gradient(T, E))
    if gradients !== nothing
        eltype(gradients) === G || throw(ArgumentError("volume gradients require $G elements"))
        _check_lengths(length(out), gradients)
        _check_writable(gradients)
    end
    return _with_stream(get_backend(out), stream) do
        _check_two_outputs(out, gradients, v, points)
        E <: Integer && mode != VOLUME_CLOSEST &&
            throw(ArgumentError("integer volumes require nearest sampling"))
        args = (out, gradients, v.data, points, _background_array(v))
        if tape === nothing
            saved = nothing
        else
            _is_active(E) || throw(ArgumentError("integer volumes do not have a tape rule"))
            _validate_tape_args(tape, args)
            S = gradients === nothing ? Tuple{Vec3{T},G} : Tuple{Vec3{T},G,NTuple{3,E}}
            saved = similar(out, S)
        end
        launch!(_sample_volume!, out, gradients, v, points, mode, world, saved; sync, tape=nothing)
        if tape !== nothing
            entry = _RecordedVolume(out, gradients, _volume_replay(v), points, mode, world, saved)
            _commit!(tape, entry, args)
        end
        return out
    end
end

# Adjoint interpolation scatters each output contribution to the active
# members of its own eight-voxel stencil. A trainable background has one
# shared slot for all missing voxels.
@inline function _voxel_add!(flat, bg, idx, g)
    if idx != 0
        _scatter_add!(flat, idx, g)
    elseif bg !== nothing
        _scatter_add!(bg, 1, g)
    end
    return nothing
end
@inline function _volume_scatter!(flat, bg, v, p::Vec3{T}, mode, g, dg) where {T}
    _sampleable(p) || return _voxel_add!(flat, bg, 0, g)
    if mode == VOLUME_CLOSEST
        x, y, z = _nearest_voxel.(p)
        idx = volume_lookup_index(v, x, y, z)
        _voxel_add!(flat, bg, idx, g)
    else
        i, j, k = floor(Int, p.x), floor(Int, p.y), floor(Int, p.z)
        u, w, t = p.x-T(i), p.y-T(j), p.z-T(k)
        for z in 0:1, y in 0:1, x in 0:1
            idx = volume_lookup_index(v, i+x, j+y, k+z)
            if idx != 0 || bg !== nothing
                wx, wy, wz = x==0 ? one(T)-u : u, y==0 ? one(T)-w : w, z==0 ? one(T)-t : t
                value = (wx*wy*wz)*g
                if dg !== nothing
                    dw = Vec3{T}((x==0 ? -wy : wy)*wz, (y==0 ? -wx : wx)*wz, (z==0 ? -wx : wx)*wy)
                    value += _position_tangent(dg, dw)
                end
                _voxel_add!(flat, bg, idx, value)
            end
        end
    end
    return nothing
end

@inline _position_adjoint(grad::Vec3, dy) = dy*grad
@inline _position_adjoint(jac::Mat33, dy) = transpose(jac)*dy
@inline _position_tangent(grad::Vec3, dp) = dot(grad, dp)
@inline _position_tangent(jac::Mat33, dp) = jac*dp

# The mixed partials are stored in index space. For vectors each partial
# is a vector, so the adjoint contracts over the field components as well.
@inline function _gradient_tangent(h, dp)
    xy, xz, yz = h
    return _volume_gradient(xy*dp.y+xz*dp.z, xy*dp.x+yz*dp.z, xz*dp.x+yz*dp.y)
end
@inline _grad_column(g::Vec3, j) = @inbounds g[j]
@inline _grad_column(g::Mat33, j) = @inbounds Vec3(g[1, j], g[2, j], g[3, j])
@inline function _gradient_adjoint(h, dg)
    xy, xz, yz = h
    a, b, c = _grad_column(dg, 1), _grad_column(dg, 2), _grad_column(dg, 3)
    return Vec3(dot(xy, b)+dot(xz, c), dot(xy, a)+dot(yz, c), dot(xz, a)+dot(yz, b))
end

@kernel function _volume_reverse!(dy, dgrad, dp, flat, bg, volume, saved, mode, world)
    i = @index(Global, Linear)
    @inbounds begin
        record = saved[i]
        p, g = record[1], record[2]
        dx = _position_adjoint(g, dy[i])
        if dgrad === nothing
            dg = nothing
        else
            dg = world ? _world_gradient(dgrad[i], transpose(volume.inverse)) : dgrad[i]
            dq = _gradient_adjoint(record[3], dg)
            dx += world ? _world_gradient(dq, volume.inverse) : dq
            dgrad[i] = zero(eltype(dgrad))
        end
        dp[i] += dx
        _volume_scatter!(flat, bg, volume, p, mode, dy[i], dg)
        dy[i] = zero(eltype(dy))
    end
end

@kernel function _volume_forward!(dy, dgrad, dp, delta, saved, mode, world)
    i = @index(Global, Linear)
    @inbounds begin
        record = saved[i]
        p, g = record[1], record[2]
        dv, dg = volume_sample_grad(delta, p, mode)
        dy[i] = _position_tangent(g, dp[i]) + dv
        if dgrad !== nothing
            dq = world ? volume_world_to_index_dir(delta, dp[i]) : dp[i]
            value = dg + _gradient_tangent(record[3], dq)
            dgrad[i] = world ? _world_gradient(value, delta.inverse) : value
        end
    end
end

function _reverse_launch!(entry::_RecordedVolume, adjoints)
    volume = entry.volume
    data = adjoints[volume.data]
    flat = _scatter_storage(eltype(volume.origin), data)
    a = _background_array(volume)
    bg = a === nothing ? nothing : _scatter_storage(eltype(volume.origin), adjoints[a])
    dg = entry.gradients === nothing ? nothing : adjoints[entry.gradients]
    launch!(_volume_reverse!, adjoints[entry.dest], dg, adjoints[entry.points], flat, bg, volume,
        entry.saved, entry.mode, entry.world; tape=nothing)
    return nothing
end

function _forward_launch!(entry::_RecordedVolume, tangents)
    v = entry.volume
    a = _background_array(v)
    bg = a === nothing ? zero(v.background) : tangents[a]
    delta = _volume_field(v, tangents[v.data], bg)
    dg = entry.gradients === nothing ? nothing : tangents[entry.gradients]
    launch!(_volume_forward!, tangents[entry.dest], dg, tangents[entry.points], delta,
        entry.saved, entry.mode, entry.world; tape=nothing)
    return nothing
end
