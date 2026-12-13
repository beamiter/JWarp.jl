# Differentiate the winning triangle, keeping the visibility decision fixed.
# With A = a-c and B = b-c the hit satisfies o + t*d = c + u*A + v*B.
# The two tangent-plane covectors map a displacement into (du,dv). Depth
# alone needs no tangent basis, so a recorded depth map can omit that storage.
struct _RayDifferential{T,G}
    surface::_MeshDifferential{T}
    t::T
    direction::Vec3{T}
    basis::G
end

struct _RecordedMeshRays{Y,U,N,O,D,V,S} <: _TapeEntry
    depth::Y
    uv::U
    normals::N
    origins::O
    directions::D
    vertices::V
    saved::S
end
_saved_bytes(e::_RecordedMeshRays) = sizeof(e.saved)

@inline function _ray_differential(::Type{_RayDifferential{T,G}}, m, h, dir) where {T,G}
    n = h.normal
    if !h.result || iszero(dot(n, dir))
        ids = (Int32(0), Int32(0), Int32(0))
        basis = G === Nothing ? nothing : (zero(n), zero(n))
    else
        ids = _face_indices(m, h.face)
        if G === Nothing
            basis = nothing
        else
            a, b, c = @inbounds _vertices(m.points, m.indices, h.face)
            x, y, scale = _scaled_edges(a-c, b-c)
            area = norm(cross(x, y))
            basis = (cross(y, n)/area/scale, cross(n, x)/area/scale)
        end
    end
    surface = _MeshDifferential(ids, h.u, h.v, n)
    return _RayDifferential(surface, h.t, dir, basis)
end

@kernel function _ray_values!(depth, uv, normals, mesh, origins, dirs, max_t, groups, saved)
    i = @index(Global, Linear)
    @inbounds begin
        h = mesh_query_ray(_query_mesh(mesh, groups, i), origins[i], dirs[i], max_t)
        depth[i] = h.result ? h.t : max_t
        if uv !== nothing
            uv[i] = Vec2(h.u, h.v)
        end
        if normals !== nothing
            normals[i] = h.normal
        end
        if saved !== nothing
            saved[i] = _ray_differential(eltype(saved), mesh, h, dirs[i])
        end
    end
end

"""
    batch_mesh_rays!(depth, mesh, origins, directions; uv=nothing, normals=nothing,
                     max_t=Inf, groups=nothing, tape=...)

Write the nearest ray parameter to a floating point vector. Optionally write
the first two barycentric weights to a Vec2 array and unit face normals to
a Vec3 array. A miss writes max_t and zeros for the other outputs. The
returned parameter is a distance only for a unit direction.

The tape differentiates all three outputs with respect to origins, directions
and vertex positions, holding the selected face fixed. Misses have zero
derivatives. Visibility changes, grazing rays and edge hits are nonsmooth.
Supply groups as one label or a vector of labels. A missing label gives a miss.
For discrete face IDs and hit flags use the MeshQueryRay output overload.
"""
function batch_mesh_rays!(depth::AbstractVector{T}, m::Mesh{T},
    origins::AbstractVector{Vec3{T}}, dirs::AbstractVector{Vec3{T}};
    uv::Union{Nothing,AbstractVector{Vec2{T}}}=nothing,
    normals::Union{Nothing,AbstractVector{Vec3{T}}}=nothing,
    max_t::Real=T(Inf), groups=nothing, workgroupsize=256, sync=false, stream=nothing,
    tape::Union{Nothing,Tape}=_current_tape()) where {T<:AbstractFloat}
    limit = T(max_t)
    limit >= 0 || throw(ArgumentError("max_t must be nonnegative"))
    _check_lengths(length(depth), depth, origins, dirs)
    _check_query_groups(m, length(depth), groups)
    return _with_stream(get_backend(depth), stream) do
        for dest in (depth, uv, normals)
            dest === nothing && continue
            _check_lengths(length(depth), dest)
            _check_writable(dest)
            _check_noalias(dest, m, origins, dirs, groups)
        end
        _check_noalias(depth, uv, normals)
        _check_noalias(uv, normals)
        args = (depth, uv, normals, origins, dirs, m.points)
        if tape === nothing
            saved = nothing
        else
            _validate_tape_args(tape, args)
            G = uv === nothing && normals === nothing ? Nothing : NTuple{2,Vec3{T}}
            saved = similar(depth, _RayDifferential{T,G})
        end
        launch!(_ray_values!, depth, uv, normals, m, origins, dirs, limit, groups, saved;
            workgroupsize, sync, tape=nothing)
        if tape !== nothing
            _commit!(tape, _RecordedMeshRays(args..., saved), args)
        end
        return depth
    end
end

@kernel function _ray_forward!(dt, duv, dn, origins, dirs, vertices, saved)
    i = @index(Global, Linear)
    @inbounds begin
        hit = saved[i]
        s = hit.surface
        a, b, c = s.vertices
        n = s.normal
        if a != 0
            da, db, dc = vertices[a], vertices[b], vertices[c]
            offset = origins[i] + hit.t*dirs[i] - _barycentric(da, db, dc, s.u, s.v)
            depth = -dot(n, offset)/dot(n, hit.direction)
            dt[i] = depth
            if duv !== nothing
                u, v = hit.basis
                tangent = offset + depth*hit.direction
                duv[i] = Vec2(dot(u, tangent), dot(v, tangent))
            end
            if dn !== nothing
                gu, gv = hit.basis
                # Differentiate the orthogonality of the unit normal to A,B.
                dn[i] = -dot(n, da-dc)*gu - dot(n, db-dc)*gv
            end
        else
            dt[i] = zero(eltype(dt))
            if duv !== nothing
                duv[i] = zero(eltype(duv))
            end
            if dn !== nothing
                dn[i] = zero(n)
            end
        end
    end
end

@kernel function _ray_reverse!(dt, duv, dn, origins, dirs, vertices, saved)
    i = @index(Global, Linear)
    @inbounds begin
        hit = saved[i]
        s = hit.surface
        a, b, c = s.vertices
        n = s.normal
        if a != 0
            tangent = zero(n)
            if duv !== nothing
                u, v = hit.basis
                tangent = duv[i].x*u + duv[i].y*v
            end
            g = tangent - n*((dt[i]+dot(tangent, hit.direction))/dot(n, hit.direction))
            origins[i] += g
            dirs[i] += hit.t*g
            ga, gb = zero(n), zero(n)
            if dn !== nothing
                gu, gv = hit.basis
                ga = -dot(gu, dn[i])*n
                gb = -dot(gv, dn[i])*n
            end
            _scatter_add!(vertices, a, ga-s.u*g)
            _scatter_add!(vertices, b, gb-s.v*g)
            _scatter_add!(vertices, c, (s.u+s.v-one(s.u))*g-ga-gb)
        end
        dt[i] = zero(eltype(dt))
        if duv !== nothing
            duv[i] = zero(eltype(duv))
        end
        if dn !== nothing
            dn[i] = zero(n)
        end
    end
end

function _reverse_launch!(entry::_RecordedMeshRays, adjoints)
    dv = _scatter_storage(eltype(entry.depth), adjoints[entry.vertices])
    launch!(_ray_reverse!, adjoints[entry.depth], get(adjoints, entry.uv, nothing),
        get(adjoints, entry.normals, nothing), adjoints[entry.origins],
        adjoints[entry.directions], dv, entry.saved; tape=nothing)
    return nothing
end

function _forward_launch!(entry::_RecordedMeshRays, tangents)
    launch!(_ray_forward!, tangents[entry.depth], get(tangents, entry.uv, nothing),
        get(tangents, entry.normals, nothing), tangents[entry.origins],
        tangents[entry.directions], tangents[entry.vertices], entry.saved; tape=nothing)
    return nothing
end
