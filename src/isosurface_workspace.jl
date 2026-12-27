# Int64 preserves both unsigned halves of the scan, including any result
# too large for Int32 indices. Report actual faces, counting two triangles
# for each Surface Nets quad when triangle output was requested.
@kernel function _iso_capacity!(counts, prefix, capacity, multiplier)
    @inbounds if isone(counts[1])
        packed = prefix[end]
        points = (packed & 0xffffffff) % Int64
        faces = ((packed >> 32) % Int64)*multiplier
        counts[2] = points
        counts[3] = faces
        if points > capacity[1] || faces > capacity[2]
            counts[1] = -1
        end
    else
        counts[2] = 0
        counts[3] = 0
    end
end

"""
    IsoSurfaceWorkspace(method, field; max_vertices, max_faces, threshold=0,
                        topology=:triangle, lower=nothing, upper=nothing)

Reserve storage for repeated extraction with changing node classifications.
Use `IsoSurfaceNets` or `IsoSurfaceMarchingCubes` as `method`. The prototype
`field` supplies the grid shape, transform, precision and backend. Capacity
counts actual triangles or quads, independent of the number of flat indices.

Call [`surface_nets!`](@ref) or [`marching_cubes!`](@ref) with this workspace
and a field to recompute the entire surface. Its device-side `counts`
contains three Int64 values `[status, vertices, faces]`. Success has status
one. Insufficient capacity produces minus one with the required counts.
A nonfinite sample or device threshold produces zero. Failure preserves
the previous `verts` and `indices`. Keep all buffers and their sizes intact.

Use [`surface_result`](@ref) for checked views of the active prefixes, or
read `counts` in a kernel. Unused vertex positions are zero after success.
The unused suffix of `indices` is unspecified.
"""
struct IsoSurfaceWorkspace{P,T,V,I,C,W}
    method::Type{P}
    verts::V
    indices::I
    counts::C
    work::W
    capacity::NTuple{2,Int}
    threshold::T
    origin::Vec3{T}
    basis::Mat33{T}
    reflected::Bool
    topology::Symbol
end

get_backend(w::IsoSurfaceWorkspace) = get_backend(w.verts)
_buffers(w::IsoSurfaceWorkspace) = (w.verts, w.indices, w.counts, _buffers(w.work)...)
_iso_signs(w::IsoSurfaceWorkspace) = w.work.signs
_iso_vertices(w::IsoSurfaceWorkspace) = w.work.vertices
_iso_stencil_width(w::IsoSurfaceWorkspace) = w.method === IsoSurfaceNets ? 8 : 2
_iso_face_width(topology) = topology == :quad ? 4 : 3

function IsoSurfaceWorkspace(P::Type{<:_IsoSurfacePlan}, field::Union{AbstractArray,Volume};
    max_vertices::Integer, max_faces::Integer, threshold::Real=0, topology::Symbol=:triangle,
    lower=nothing, upper=nothing, stream=nothing, sync::Bool=false)
    0 <= max_vertices <= typemax(Int32) && 0 <= max_faces <= typemax(Int32) ||
        throw(ArgumentError("surface capacities must be nonnegative and fit Int32"))
    capacity = (Int(max_vertices), Int(max_faces))
    (; data, level, origin, basis, reflected, layout) =
        _iso_setup(P, field, threshold, topology, lower, upper)
    backend = get_backend(data)
    return _with_stream(backend, stream) do
        T = eltype(data)
        scratch = _iso_scratch(data, layout)
        scan = _ScanWorkspace(scratch.prefix)
        vertices = similar(data, _IsoVertex, capacity[1])
        work = (; scratch..., scan, vertices)
        verts = fill!(similar(data, Vec3{T}, capacity[1]), zero(Vec3{T}))
        n = Base.Checked.checked_mul(capacity[2], _iso_face_width(topology))
        indices = fill!(similar(data, Int32, n), Int32(0))
        counts = fill!(similar(data, Int64, 3), Int64(-2))
        sync && synchronize(backend)
        return IsoSurfaceWorkspace(P, verts, indices, counts, work, capacity,
            level, origin, basis, reflected, topology)
    end
end

function _iso_workspace_level(::Type{T}, threshold::Real) where {T}
    level = T(threshold)
    isfinite(level) || throw(ArgumentError("threshold must be finite"))
    return level
end

function _iso_workspace_level(::Type{T}, threshold::AbstractVector) where {T}
    _check_lengths(1, threshold)
    eltype(threshold) == T || throw(ArgumentError("threshold precision differs from the field"))
    return threshold
end

function _iso_refresh!(w::IsoSurfaceWorkspace, field; threshold=w.threshold, workgroupsize=256,
    stream=nothing, sync::Bool=false, tape::Union{Nothing,Tape}=_current_tape())
    data = _iso_input(w, field)
    level = _iso_workspace_level(eltype(data), threshold)
    layout = _iso_layout(w.method, size(data), w.topology)
    width = _iso_face_width(w.topology)
    (; verts, indices, counts, work, capacity) = w
    _check_lengths(capacity[1], verts, work.vertices)
    _check_lengths(capacity[2]*width, indices)
    _check_lengths(3, counts)
    _check_lengths(prod(layout.dims), work.flags, work.prefix)
    _check_lengths(256, work.cases)
    backend = get_backend(w)
    _check_backend(backend, w, data, level)
    return _with_stream(backend, stream) do
        _check_noalias(w, data, level)
        tape === nothing || _validate_tape_args(tape, (verts, data, counts))
        _iso_classify!(work, data, level, counts, layout, workgroupsize)
        _scan_inclusive!(work.prefix, work.scan)
        launch!(_iso_capacity!, counts, work.prefix, capacity, layout.width ÷ width;
            ndrange=1, tape=nothing)
        _iso_build!(work.vertices, indices, work, layout, w.topology, w.reflected, counts, workgroupsize)
        _iso_write!(verts, w, data, level, counts, tape, workgroupsize; dynamic=true)
        sync && synchronize(backend)
        return w
    end
end

"""
    surface_nets!(workspace, field; threshold=workspace.threshold, tape=...)

Rebuild Surface Nets topology and positions in an [`IsoSurfaceWorkspace`](@ref)
and return the workspace. The threshold may also be a one-element vector
matching the field's backend and precision. This permits updates to the
level during CUDA graph replay. The threshold and topology are constants
for differentiation. A tape records the full padded output `workspace.verts`.
"""
surface_nets!(w::IsoSurfaceWorkspace{IsoSurfaceNets}, field; kwargs...) =
    _iso_refresh!(w, field; kwargs...)

"""
    marching_cubes!(workspace, field; threshold=workspace.threshold, tape=...)

Rebuild Marching Cubes topology and positions in an [`IsoSurfaceWorkspace`](@ref)
and return the workspace. A one-element vector matching the field's backend
and precision may supply a changing level during CUDA graph replay. A tape
differentiates `workspace.verts` at fixed topology and threshold.
"""
marching_cubes!(w::IsoSurfaceWorkspace{IsoSurfaceMarchingCubes}, field; kwargs...) =
    _iso_refresh!(w, field; kwargs...)

"""
    surface_result(workspace; stream=nothing)

Read the latest counts on the host and return `(; verts, indices)` views of
the active output. Raises an error if extraction failed or the workspace
has never been used. The next successful extraction overwrites the views.
"""
function surface_result(w::IsoSurfaceWorkspace; stream=nothing)
    backend = get_backend(w)
    _check_backend(backend, w)
    return _with_stream(backend, stream) do
        status, points, faces = Array(w.counts)
        status == -2 && throw(ArgumentError("surface workspace has not been used"))
        status == -1 && throw(ArgumentError("surface requires $points vertices and $faces faces"))
        isone(status) || throw(ArgumentError("nonfinite surface sample or threshold"))
        verts = view(w.verts, 1:Int(points))
        indices = view(w.indices, 1:Int(faces)*_iso_face_width(w.topology))
        return (; verts, indices)
    end
end
