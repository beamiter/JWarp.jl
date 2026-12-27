abstract type _IsoSurfacePlan{T} end

"""
    IsoSurfaceNets(field; threshold=0, topology=:triangle, lower=nothing, upper=nothing)

Prepare Surface Nets connectivity for a dense 3D scalar field. A node is
inside when its value is strictly less than `threshold`. Each connected
sheet through a cell that contributes to a face owns one output vertex.
The plan stores the node classifications, the edges contributing to each
vertex and flat one-based Int32 `indices`. Keep those arrays unchanged.

Use [`surface_nets!`](@ref) to recompute the `length(plan)` positions after
changing values without changing any node classification. For one-shot
extraction and coordinate conventions, see [`surface_nets`](@ref).
"""
struct IsoSurfaceNets{T,S,V,I} <: _IsoSurfacePlan{T}
    signs::S
    vertices::V
    indices::I
    threshold::T
    origin::Vec3{T}
    basis::Mat33{T}
    topology::Symbol
end

"""
    IsoSurfaceMarchingCubes(field; threshold=0, lower=nothing, upper=nothing)

Prepare Marching Cubes connectivity for a dense 3D scalar field. A node is
inside when its value is strictly less than `threshold`. Each crossing edge
owns one output vertex, including edges on the grid boundary.

Keep the plan's classifications, edge descriptors and one-based triangle
`indices` unchanged. Use [`marching_cubes!`](@ref) to update the
`length(plan)` positions if all node classifications remain unchanged.
For one-shot extraction, see [`marching_cubes`](@ref).
"""
struct IsoSurfaceMarchingCubes{T,S,V,I} <: _IsoSurfacePlan{T}
    signs::S
    vertices::V
    indices::I
    threshold::T
    origin::Vec3{T}
    basis::Mat33{T}
    topology::Symbol
end

Base.length(p::_IsoSurfacePlan) = length(p.vertices)
get_backend(p::_IsoSurfacePlan) = get_backend(p.vertices)
_buffers(p::_IsoSurfacePlan) = (p.signs, p.vertices, p.indices)
_iso_signs(p::_IsoSurfacePlan) = p.signs
_iso_vertices(p::_IsoSurfacePlan) = p.vertices
_iso_stencil_width(::IsoSurfaceNets) = 8
_iso_stencil_width(::IsoSurfaceMarchingCubes) = 2

function _iso_field(field::AbstractArray)
    Base.require_one_based_indexing(field)
    ndims(field) == 3 && all(>=(2), size(field)) ||
        throw(DimensionMismatch("surface extraction requires at least two nodes on each of three axes"))
    eltype(field) in (Float32, Float64) ||
        throw(ArgumentError("surface extraction requires scalar Float32 or Float64 samples"))
    return field
end
function _iso_field(v::Volume)
    v.indices isa _DenseVoxels || throw(ArgumentError("surface extraction requires a dense volume"))
    return _iso_field(v.data)
end

function _iso_box(::Type{T}, shape, lower, upper) where {T}
    dims = Vec3{T}(shape .- 1)
    lo = lower === nothing ? zero(dims) : Vec3{T}(lower)
    hi = upper === nothing ? dims : Vec3{T}(upper)
    spacing = cw_div(hi-lo, dims)
    all(d -> isfinite(d) && d > 0, spacing) ||
        throw(ArgumentError("grid bounds must yield positive, finite spacing"))
    return lo, spacing
end

function _iso_transform(field, lower, upper)
    lo, spacing = _iso_box(eltype(field), size(field), lower, upper)
    return lo, diag(spacing), false
end

function _iso_transform(v::Volume{T}, lower, upper) where {T}
    lower === upper === nothing || throw(ArgumentError("a Volume supplies its own coordinate transform"))
    lo = volume_index_to_world(v, Vec3{T}(v.indices.first))
    all(isfinite, lo) || throw(ArgumentError("nonfinite first voxel position"))
    return lo, v.basis, det(v.basis) < 0
end

function _iso_layout(::Type{IsoSurfaceNets}, shape, topology)
    topology in (:triangle, :quad) || throw(ArgumentError("topology must be :triangle or :quad"))
    # A cell can contribute four vertices and owns at most three quads.
    dims = shape .- 1
    prod(dims) <= typemax(UInt32) ÷ 4 ||
        throw(ArgumentError("grid exceeds the Surface Nets index range"))
    return (; dims, flag=_NetCell, cases=_NET_CASES, count! = _net_counts!,
        build! = _net_build!, width=topology == :quad ? 4 : 6)
end

function _iso_layout(::Type{IsoSurfaceMarchingCubes}, shape, topology)
    topology == :triangle || throw(ArgumentError("Marching Cubes requires :triangle topology"))
    # Each node owns at most three vertices. A cell has at most five triangles.
    prod(shape) <= typemax(UInt32) ÷ 3 && prod(shape .- 1) <= typemax(UInt32) ÷ 5 ||
        throw(ArgumentError("grid exceeds the Marching Cubes index range"))
    return (; dims=shape, flag=_MCNode, cases=_MC_CASES, count! = _mc_counts!,
        build! = _mc_build!, width=3)
end

function _iso_setup(P, field, threshold, topology, lower, upper)
    data = _iso_field(field)
    level = eltype(data)(threshold)
    isfinite(level) || throw(ArgumentError("threshold must be finite"))
    origin, basis, reflected = _iso_transform(field, lower, upper)
    length(data) <= typemax(Int32) || throw(ArgumentError("grid exceeds the Int32 index range"))
    layout = _iso_layout(P, size(data), topology)
    _check_device(data)
    return (; data, level, origin, basis, reflected, layout)
end

function _iso_scratch(data, layout)
    n = prod(layout.dims)
    signs = similar(data, UInt8)
    flags = similar(data, layout.flag, n)
    prefix = similar(data, UInt64, n)
    cases = get_backend(data) isa CPU ? layout.cases : _copy_like(data, layout.cases)
    return (; signs, flags, prefix, cases)
end

function _iso_classify!(work, data, level, status, layout, workgroupsize)
    (; signs, flags, prefix, cases) = work
    fill!(status, one(eltype(status)))
    launch!(_iso_signs!, signs, data, level, status; workgroupsize, tape=nothing)
    launch!(layout.count!, prefix, flags, signs, cases, layout.dims; workgroupsize, tape=nothing)
end

function _iso_build!(vertices, indices, work, layout, topology, reflected, status, workgroupsize)
    (; flags, prefix, cases) = work
    launch!(layout.build!, vertices, indices, flags, prefix, cases, layout.dims,
        Val(topology == :quad), reflected, status; ndrange=length(prefix), workgroupsize, tape=nothing)
end

function _iso_plan(P::Type{<:_IsoSurfacePlan}, field; threshold::Real=0,
    topology::Symbol=:triangle, lower=nothing, upper=nothing,
    workgroupsize=256, stream=nothing, sync::Bool=false)
    (; data, level, origin, basis, reflected, layout) =
        _iso_setup(P, field, threshold, topology, lower, upper)
    backend = get_backend(data)
    return _with_stream(backend, stream) do
        work = _iso_scratch(data, layout)
        status = similar(data, Int32, 3)
        _iso_classify!(work, data, level, status, layout, workgroupsize)
        array_scan!(work.prefix, work.prefix; tape=nothing)
        launch!(_iso_totals!, status, work.prefix; ndrange=1, tape=nothing)
        valid, points, faces = Array(status)
        isone(valid) || throw(ArgumentError("surface samples must be finite"))
        min(points, faces) >= 0 || throw(ArgumentError("surface exceeds the Int32 index range"))
        vertices = similar(data, _IsoVertex, Int(points))
        indices = similar(data, Int32, Int(faces)*layout.width)
        if points > 0
            _iso_build!(vertices, indices, work, layout, topology, reflected, nothing, workgroupsize)
        end
        sync && synchronize(backend)
        return P(work.signs, vertices, indices, level, origin, basis, topology)
    end
end

IsoSurfaceNets(field::Union{AbstractArray,Volume}; kwargs...) =
    _iso_plan(IsoSurfaceNets, field; kwargs...)
IsoSurfaceMarchingCubes(field::Union{AbstractArray,Volume}; kwargs...) =
    _iso_plan(IsoSurfaceMarchingCubes, field; kwargs...)

@kernel function _iso_validate!(valid, signs, field, threshold)
    i = @index(Global, Linear)
    @inbounds begin
        v = field[i]
        if !isfinite(v) || (v < threshold) != signs[i]
            atomic_min!(valid, 1, Int32(0))
        end
    end
end

# Divide both differences by two if the span between finite endpoints
# overflows. Apply the same scaling to directional and reverse derivatives.
@inline function _iso_fraction(a::T, b::T, threshold::T) where {T}
    span = b-a
    if !isfinite(span)
        half = T(0.5)
        return (half*threshold - half*a)/(half*b - half*a)
    end
    return (threshold-a)/span
end

@inline function _iso_offset(c, sy, sz)
    return (c & 1) + sy*((c >> 1) & 1) + sz*(c >> 2)
end
@inline function _iso_origin(node, sy, sz, ::Type{T}) where {T}
    z, xy = divrem(node-1, sz)
    y, x = divrem(xy, sy)
    return Vec3{T}(x, y, z)
end
@inline _iso_axis(e, value::T) where {T} =
    e < 4 ? Vec3{T}(value, 0, 0) : e < 8 ? Vec3{T}(0, value, 0) : Vec3{T}(0, 0, value)

@inline function _iso_position(vertex, field, threshold::T) where {T}
    sy, sz = size(field, 1), size(field, 1)*size(field, 2)
    node = Int(vertex.node)
    edges = vertex.edges
    point = zero(Vec3{T})
    @inbounds while !iszero(edges)
        e = trailing_zeros(edges)
        u, v = _iso_edge(e)
        a = field[node+_iso_offset(u, sy, sz)]
        b = field[node+_iso_offset(v, sy, sz)]
        start = Vec3{T}(u & 1, (u >> 1) & 1, u >> 2)
        point += start + _iso_axis(e, _iso_fraction(a, b, threshold))
        edges &= edges-UInt16(1)
    end
    return _iso_origin(node, sy, sz, T) + point/T(count_ones(vertex.edges))
end

@inline function _iso_stencil(::Type{NTuple{8,T}}, vertex, field) where {T}
    sy, sz = size(field, 1), size(field, 1)*size(field, 2)
    return ntuple(Val(8)) do k
        @inbounds field[Int(vertex.node)+_iso_offset(k-1, sy, sz)]
    end
end

# A Marching Cubes vertex can lie on a boundary plane without a cell
# above it. Only the two endpoints of its own edge are available.
@inline function _iso_stencil(::Type{NTuple{2,T}}, vertex, field) where {T}
    sy, sz = size(field, 1), size(field, 1)*size(field, 2)
    _, v = _iso_edge(trailing_zeros(vertex.edges))
    node = Int(vertex.node)
    @inbounds return (field[node], field[node+_iso_offset(v, sy, sz)])
end

@kernel function _iso_positions!(out, vertices, field, threshold, origin, basis, valid, samples)
    i = @index(Global, Linear)
    ready = _iso_ready(valid)
    @inbounds if ready && _iso_active(valid, i)
        vertex = vertices[i]
        out[i] = origin + basis*_iso_position(vertex, field, _iso_level(threshold))
        if samples !== nothing
            samples[i] = _iso_stencil(eltype(samples), vertex, field)
        end
    elseif ready
        # The unused suffix of a variable-size workspace is constant zero.
        out[i] = zero(eltype(out))
    end
end

function _iso_input(plan, field)
    data = _iso_field(field)
    size(data) == size(_iso_signs(plan)) || throw(DimensionMismatch("field size differs from the plan"))
    eltype(data) == typeof(plan.threshold) || throw(ArgumentError("field precision differs from the plan"))
    if field isa Volume
        origin, basis, _ = _iso_transform(field, nothing, nothing)
        origin == plan.origin && basis == plan.basis ||
            throw(ArgumentError("volume transform differs from the plan"))
    end
    return data
end

function _iso_write!(verts, plan, data, level, status, tape, workgroupsize; dynamic=false)
    # Snapshot just the active stencils for sparse surfaces. A dense
    # snapshot is cheaper if many vertices share the same grid nodes.
    T = eltype(data)
    vertices = _iso_vertices(plan)
    width = _iso_stencil_width(plan)
    samples = tape !== nothing && width*length(verts) < length(data) ?
              similar(verts, NTuple{width,T}) : nothing
    launch!(_iso_positions!, verts, vertices, data, level, plan.origin, plan.basis,
        status, samples; workgroupsize, tape=nothing)
    if tape !== nothing
        saved = samples === nothing ? copy(data) : samples
        gate = status === nothing ? nothing : copy(status)
        # Workspaces overwrite their descriptors on every extraction.
        descriptors = dynamic ? copy(vertices) : vertices
        threshold = level isa AbstractVector ? copy(level) : level
        entry = _RecordedSurface(verts, data, descriptors, threshold, plan.basis, saved, gate, dynamic)
        _commit!(tape, entry, (verts, data, status))
    end
    return verts
end

"""
    surface_nets!(verts, plan, field; threshold=plan.threshold, check=true, tape=...)

Update positions for an [`IsoSurfaceNets`](@ref) plan. Provide a disjoint
vector of `length(plan)` packed Vec3 elements. The default checks all node
signs before writing and throws on a nonfinite value or changed sign.

For asynchronous validation, pass a one-element Int32 vector as `check`.
It receives one on success or zero on failure. Failure leaves `verts`
unchanged. Set `check=false` only if all samples are finite and the sign of
every node relative to the threshold is known to be unchanged. These two
paths support CUDA graph replay after warm-up with no host readbacks.
"""
surface_nets!(verts::AbstractVector, plan::IsoSurfaceNets, field; kwargs...) =
    _iso_update!(verts, plan, field; kwargs...)

"""
    marching_cubes!(verts, plan, field; threshold=plan.threshold, check=true, tape=...)

Update a disjoint Vec3 vector of `length(plan)` positions for an
[`IsoSurfaceMarchingCubes`](@ref) plan. The default checks that values
remain finite and all node classifications agree before writing. Pass a
one-element Int32 vector as `check` to receive one on success or zero on
failure asynchronously. Failure preserves the previous positions. Set
`check=false` only if all samples are finite and classifications unchanged.
"""
marching_cubes!(verts::AbstractVector, plan::IsoSurfaceMarchingCubes, field; kwargs...) =
    _iso_update!(verts, plan, field; kwargs...)

function _iso_update!(verts, plan::_IsoSurfacePlan{T}, field;
    threshold::Real=plan.threshold, check::Union{Bool,AbstractVector{Int32}}=true,
    workgroupsize=256, sync::Bool=false, stream=nothing, tape::Union{Nothing,Tape}=_current_tape()) where {T}
    data = _iso_input(plan, field)
    level = T(threshold)
    isfinite(level) || throw(ArgumentError("threshold must be finite"))
    eltype(verts) == Vec3{T} || throw(ArgumentError("vertex precision differs from the plan"))
    _check_lengths(length(plan), verts)
    _check_writable(verts)
    backend = get_backend(verts)
    status = check isa Bool ? nothing : check
    if status !== nothing
        _check_lengths(1, status)
        _check_writable(status)
    end
    _check_backend(backend, verts, plan, data, status)
    return _with_stream(backend, stream) do
        _check_two_outputs(verts, status, plan, data)
        args = (verts, data, status)
        tape === nothing || _validate_tape_args(tape, args)
        if check !== false
            valid = check === true ? similar(data, Int32, 1) : status
            fill!(valid, Int32(1))
            launch!(_iso_validate!, valid, plan.signs, data, level;
                ndrange=length(data), workgroupsize, tape=nothing)
            check === true && !isone(_last_scalar(valid)) &&
                throw(ArgumentError("nonfinite sample or changed node classification, rebuild the plan"))
        end
        _iso_write!(verts, plan, data, level, status, tape, workgroupsize)
        sync && synchronize(backend)
        return verts
    end
end

"""
    surface_nets(field; threshold=0, topology=:triangle, lower=nothing, upper=nothing, tape=...)
    surface_nets(plan, field; threshold=plan.threshold, check=true, tape=...)

Extract `(; verts, indices)` on the field backend. Supply a finite 3D array
of Float32 or Float64 samples with at least two nodes per axis, or a dense
scalar [`Volume`](@ref). By default the first sample is at (0,0,0) and
the last at `size(field) .- 1`. Set `lower` and `upper` to change those
coordinates. A Volume supplies its own transform.

Faces wind toward increasing field values. Choose `:triangle` for flat
one-based Int32 indices ready for [`Mesh`](@ref), or `:quad` for four
indices per face. Boundary edges with fewer than four cells produce no
face. Empty surfaces return empty arrays. A tape differentiates vertex
positions with respect to the samples at fixed topology and threshold.

Building the plan reads output counts on the host. Pass an existing plan to
reuse connectivity. The returned indices then share storage with the plan.
"""
surface_nets(field::Union{AbstractArray,Volume}; kwargs...) =
    _iso_extract(IsoSurfaceNets, field; kwargs...)
surface_nets(plan::IsoSurfaceNets, field; kwargs...) = _iso_extract(plan, field; kwargs...)

"""
    marching_cubes(field; threshold=0, lower=nothing, upper=nothing, tape=...)
    marching_cubes(plan, field; threshold=plan.threshold, check=true, tape=...)

Extract `(; verts, indices)` on the field backend. Coordinates, input
requirements and gradients follow [`surface_nets`](@ref). Each crossing
grid edge contributes a linearly interpolated vertex, including boundary
edges. The flat one-based Int32 triangles wind toward higher values.

Each cell's oriented contours are triangulated independently. Diagonals
can differ from Warp, affecting the interior of a nonplanar polygon.
Building the plan reads output counts on the host. Pass a prepared
[`IsoSurfaceMarchingCubes`](@ref) plan to reuse connectivity and share
its index vector.
"""
marching_cubes(field::Union{AbstractArray,Volume}; kwargs...) =
    _iso_extract(IsoSurfaceMarchingCubes, field; kwargs...)
marching_cubes(plan::IsoSurfaceMarchingCubes, field; kwargs...) = _iso_extract(plan, field; kwargs...)

function _iso_extract(P::Type{<:_IsoSurfacePlan}, field; threshold::Real=0,
    topology::Symbol=:triangle, lower=nothing, upper=nothing, workgroupsize=256,
    sync::Bool=false, stream=nothing, tape::Union{Nothing,Tape}=_current_tape())
    return _with_stream(get_backend(field), stream) do
        plan = P(field; threshold, topology, lower, upper, workgroupsize)
        _iso_extract(plan, field; check=false, workgroupsize, sync, tape)
    end
end

function _iso_extract(plan::_IsoSurfacePlan{T}, field; threshold::Real=plan.threshold, check::Bool=true,
    workgroupsize=256, stream=nothing, sync::Bool=false, tape::Union{Nothing,Tape}=_current_tape()) where {T}
    return _with_stream(get_backend(plan), stream) do
        verts = similar(plan.vertices, Vec3{T})
        _iso_update!(verts, plan, field; threshold, check, workgroupsize, sync, tape)
        (; verts, indices=plan.indices)
    end
end
