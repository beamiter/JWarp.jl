# The semi-implicit update is linear in all three arrays for a fixed time
# step. Its Jacobian needs no access to the forward trajectory.
struct _RecordedStep{A,T} <: _TapeEntry
    args::A
    dt::T
end
_saved_bytes(::_RecordedStep) = 0

function _record_step!(tape::Tape, x, v, a, dt, workgroupsize, sync)
    _is_active(typeof(dt)) || throw(ArgumentError("recorded steps require Float32 or Float64"))
    args = (x, v, a)
    _check_backend(get_backend(x), args...)
    _validate_tape_args(tape, args)
    launch!(_integrate_particles_kernel!, x, v, a, dt; workgroupsize, sync, tape=nothing)
    _commit!(tape, _RecordedStep(args, dt), args)
end

@kernel function _step_reverse!(dx, dv, da, dt)
    i = @index(Global, Linear)
    @inbounds begin
        v = dv[i] + dx[i]*dt
        dv[i] = v
        da[i] += v*dt
    end
end

function _forward_launch!(e::_RecordedStep, tangents)
    dx, dv, da = map(a -> tangents[a], e.args)
    launch!(_integrate_particles_kernel!, dx, dv, da, e.dt; tape=nothing)
    return nothing
end
function _reverse_launch!(e::_RecordedStep, adjoints)
    dx, dv, da = map(a -> adjoints[a], e.args)
    launch!(_step_reverse!, dx, dv, da, e.dt; tape=nothing)
    return nothing
end

struct _RecordedContacts{A,S} <: _TapeEntry
    args::A
    saved::S
end
_saved_bytes(e::_RecordedContacts) = sizeof(e.saved)

function _record_contacts!(tape::Tape, d, n, inputs, workgroupsize, sync)
    _is_active(eltype(d)) || throw(ArgumentError("recorded contacts require Float32 or Float64"))
    ca, ra, cb, rb = inputs
    args = (d, n, ca, ra, cb, rb)
    _check_backend(get_backend(d), args...)
    # Shared centers or radii within each pair refer to the same variable.
    active = (d, n, ca, ra, ca === cb ? nothing : cb, ra === rb ? nothing : rb)
    _validate_tape_args(tape, active)
    saved = similar(d, eltype(n))
    launch!(_batch_sphere_contacts_kernel!, args..., saved; workgroupsize, sync, tape=nothing)
    _commit!(tape, _RecordedContacts(args, saved), active)
end

# The derivative of q / ||q|| is the symmetric tangent-plane projector
# divided by ||q||. At coincidence use a zero derivative for both outputs.
@inline function _normal_direction(u, v, r)
    iszero(r) && return zero(v)
    return (v - u*dot(u, v))/r
end

@kernel function _contact_derivatives!(d, n, ca, ra, cb, rb, saved, ::Val{Reverse}) where {Reverse}
    i = @index(Global, Linear)
    @inbounds begin
        q = saved[i]
        r = norm(q)
        u = _normalize(q, zero(q), r)
        if Reverse
            gd = d[i]
            if cb !== nothing
                gq = u*gd + _normal_direction(u, n[i], r)
                ca[i] -= gq
                cb[i] += gq
            end
            if rb === nothing
                ra[i] -= 2gd
            else
                ra[i] -= gd
                rb[i] -= gd
            end
            d[i] = zero(gd)
            n[i] = zero(q)
        else
            dq = cb === nothing ? zero(q) : cb[i] - ca[i]
            d[i] = dot(u, dq) - ra[i] - (rb === nothing ? ra[i] : rb[i])
            n[i] = _normal_direction(u, dq, r)
        end
    end
end

function _replay_contacts!(e, buffers, reverse)
    d, n, ca, ra, cb, rb = e.args
    launch!(_contact_derivatives!, buffers[d], buffers[n], buffers[ca], buffers[ra],
        ca === cb ? nothing : buffers[cb], ra === rb ? nothing : buffers[rb],
        e.saved, reverse; tape=nothing)
    return nothing
end
_forward_launch!(e::_RecordedContacts, tangents) = _replay_contacts!(e, tangents, Val(false))
_reverse_launch!(e::_RecordedContacts, adjoints) = _replay_contacts!(e, adjoints, Val(true))
