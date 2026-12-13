# Symplectic (semi-implicit) Euler: v[t+dt]=v[t]+a*dt; x[t+dt]=x[t]+v[t+dt]*dt.
@kernel function _integrate_particles_kernel!(positions, velocities, accelerations, dt)
    i = @index(Global, Linear)
    @inbounds begin
        v_next = velocities[i] + accelerations[i] * dt
        velocities[i] = v_next
        positions[i] = positions[i] + v_next * dt
    end
end

"""
    integrate_particles!(positions, velocities, accelerations, dt; ...)

Apply one semi-implicit Euler step to matching arrays of `Vec3{T}`.
Updates and returns both positions and velocities in place. The tape
differentiates all three arrays without saving a copy of the state.
"""
function integrate_particles!(
    positions::AbstractVector{Vec3{T}},
    velocities::AbstractVector{Vec3{T}},
    accelerations::AbstractVector{Vec3{T}},
    dt::Real; workgroupsize::Integer=256, sync::Bool=false, stream=nothing, tape=_current_tape(),
) where {T<:AbstractFloat}
    n = length(positions)
    _check_lengths(n, positions, velocities, accelerations)
    step = T(dt)
    isfinite(step) || throw(ArgumentError("dt must be finite in the particle precision"))
    return _with_stream(get_backend(positions), stream) do
        if n > 0
            _check_writable(positions)
            _check_writable(velocities)
            _check_two_outputs(positions, velocities, accelerations)
        end

        if tape === nothing
            launch!(_integrate_particles_kernel!, positions, velocities, accelerations, step;
                ndrange=n, workgroupsize, sync, tape=nothing)
        else
            _record_step!(tape, positions, velocities, accelerations, step, workgroupsize, sync)
        end
        return positions, velocities
    end
end

@kernel function _batch_sphere_contacts_kernel!(
    signed_distances, normals, centers_a, radii_a, centers_b, radii_b, saved,
)
    i = @index(Global, Linear)
    @inbounds begin
        contact = sphere_sphere_contact(
            centers_a[i], radii_a[i], centers_b[i], radii_b[i],
        )
        signed_distances[i] = contact.signed_distance
        normals[i] = contact.normal
        if saved !== nothing
            saved[i] = centers_b[i] - centers_a[i]
        end
    end
end

"""
    batch_sphere_contacts!(signed_distances, normals,
                           centers_a, radii_a, centers_b, radii_b; ...)

Compute batched sphere-pair separations and normals in one parallel kernel.
A negative separation means overlapping spheres. The tape differentiates
both outputs with respect to centers and radii. At coincident centers it
chooses zero position derivatives and preserves the radius derivatives.
"""
function batch_sphere_contacts!(
    signed_distances::AbstractVector{T},
    normals::AbstractVector{Vec3{T}},
    centers_a::AbstractVector{Vec3{T}},
    radii_a::AbstractVector{T},
    centers_b::AbstractVector{Vec3{T}},
    radii_b::AbstractVector{T};
    workgroupsize::Integer=256, sync::Bool=false, stream=nothing, tape=_current_tape(),
) where {T<:AbstractFloat}
    n = length(signed_distances)
    inputs = (centers_a, radii_a, centers_b, radii_b)
    _check_lengths(n, signed_distances, normals, inputs...)
    return _with_stream(get_backend(signed_distances), stream) do
        if n > 0
            _check_writable(signed_distances)
            _check_writable(normals)
            _check_two_outputs(signed_distances, normals, inputs...)
        end

        if tape === nothing
            launch!(_batch_sphere_contacts_kernel!, signed_distances,
                normals, centers_a, radii_a, centers_b, radii_b, nothing;
                ndrange=n, workgroupsize, sync, tape=nothing)
        else
            _record_contacts!(tape, signed_distances, normals, inputs, workgroupsize, sync)
        end
        return signed_distances, normals
    end
end
