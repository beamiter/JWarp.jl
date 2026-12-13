"""
    SpatialJacobianPlan(parents, dofs=1; index_base=1)

Construct the sparse link-to-joint pattern of a forest. Each link has one
parent index (0 for a root) and a nonnegative number of velocity degrees
of freedom. Pass `index_base=0` for zero-based parents with −1 as the root
sentinel. Fixed links use zero degrees of freedom. Links may be in any
order. Number the velocity columns consecutively in link order.

This one-time topology pass runs on the host. The pattern is stored on the
backend of parents. Reuse it for changing joint axes and reference points.
"""
struct SpatialJacobianPlan{I<:AbstractVector{Int32}}
    nrow::Int
    ncol::Int
    offsets::I
    columns::I
end
Adapt.@adapt_structure SpatialJacobianPlan
_buffers(p::SpatialJacobianPlan) = (p.offsets, p.columns)
get_backend(p::SpatialJacobianPlan) = get_backend(p.offsets)
Base.size(p::SpatialJacobianPlan) = (p.nrow, p.ncol)

# Visit each parent before its children, without recursing down long chains.
# Accumulate row lengths before allocating any potentially quadratic pattern.
function _ancestor_order(parents, widths)
    n = length(parents)
    order, stack = Int[], Int[]
    counts = zeros(Int, n)
    state = zeros(UInt8, n)
    total = 0
    for i in 1:n
        j = i
        while j != 0 && state[j] == 0
            push!(stack, j)
            state[j] = 1
            j = parents[j]
        end
        j != 0 && state[j] == 1 && throw(ArgumentError("cycle in link parents"))
        while !isempty(stack)
            link = pop!(stack)
            state[link] = 2
            push!(order, link)
            parent = parents[link]
            counts[link] = widths[link] + (parent == 0 ? 0 : counts[parent])
            total += counts[link]
            total < typemax(Int32) || throw(ArgumentError("too many Jacobian blocks"))
        end
    end
    return order, counts, total
end

function SpatialJacobianPlan(parents::AbstractVector{<:Integer},
    dofs::Union{Integer,AbstractVector{<:Integer}}=1; index_base::Integer=1)
    n = length(parents)
    n < typemax(Int32) || throw(ArgumentError("too many links"))
    index_base in (0, 1) || throw(ArgumentError("index_base must be 0 or 1"))
    Base.require_one_based_indexing(parents)
    _check_device(parents)
    if dofs isa AbstractVector
        _check_lengths(n, dofs)
        _check_device(dofs)
    end
    raw = _host_vector(parents)
    base = Int(index_base)
    all(p -> base-1 <= p < n+base, raw) || throw(ArgumentError("parent index out of bounds"))
    links = Int.(raw) .+ (1-base)
    counts = dofs isa Integer ? fill(dofs, n) : _host_vector(dofs)
    all(k -> 0 <= k < typemax(Int32), counts) || throw(ArgumentError("invalid joint width"))
    widths = Int.(counts)
    ncols = sum(widths)
    ncols < typemax(Int32) || throw(ArgumentError("too many velocity coordinates"))
    order, sizes, nnz = _ancestor_order(links, widths)
    offsets = Int32.(cumsum([1; sizes]))
    columns = Vector{Int32}(undef, nnz)
    ends = cumsum(widths)
    for i in order
        parent = links[i]
        start = Int(offsets[i])
        last = Int(offsets[i+1])-1
        if parent != 0
            copyto!(columns, start, columns, Int(offsets[parent]), sizes[parent])
        end
        # The common parent-before-child case is already in column order.
        for k in 1:widths[i]
            columns[last-widths[i]+k] = ends[i]-widths[i]+k
        end
        if parent != 0 && widths[i]>0 && sizes[parent]>0 &&
           columns[last-widths[i]] > ends[i]
            sort!(view(columns, start:last))
        end
    end
    return SpatialJacobianPlan(n, ncols, _copy_like(parents, offsets), _copy_like(parents, columns))
end

const _MotionColumn{T} = StaticArrays.SMatrix{6,1,T,6}
@inline _motion_column(s::SpatialVector{T}) where {T} = _MotionColumn{T}(Tuple(s))
@inline _motion_vector(c::_MotionColumn{T}) where {T} = SpatialVector{T}(Tuple(c))

@kernel function _jacobian_values!(values, plan, motions, points, base, dpoints)
    i = @index(Global, Linear)
    @inbounds begin
        for k in plan.offsets[i]:(plan.offsets[i+1]-1)
            j = plan.columns[k]
            s = motions[j]
            if points !== nothing
                v = velocity_at_point(s, points[i])
                if dpoints !== nothing
                    v += cross(spatial_top(base[j]), dpoints[i])
                end
                s = SpatialVector(spatial_top(s), v)
            end
            values[k] = _motion_column(s)
        end
    end
end

"""
    spatial_jacobian(plan, motions; points=nothing, stream=nothing, sync=false, tape=...)

Return a block sparse Jacobian with one 6×1 block for each contributing
velocity coordinate of a link. Supply one angular-first `SpatialVector`
per coordinate, all in a common frame and measured at its origin.
Optionally supply one reference point per link in that frame. The linear
component of each twist is then evaluated at the corresponding point.

`J * qdot` gives link twists. `bsr_transposed(J) * wrenches` gives generalized
forces for wrenches measured at the same points. A tape differentiates the
motion vectors and the supplied reference points.
"""
function spatial_jacobian(plan::SpatialJacobianPlan, motions::AbstractVector{SpatialVector{T}};
    stream=nothing, kwargs...) where {T}
    return _with_stream(get_backend(plan), stream) do
        values = similar(plan.columns, _MotionColumn{T})
        J = BSRMatrix(plan.nrow, plan.ncol, plan.offsets, plan.columns, values)
        spatial_jacobian!(J, plan, motions; kwargs...)
    end
end

"""Reassemble a spatial Jacobian into storage previously created with the same plan."""
function spatial_jacobian!(J::BSRMatrix{_MotionColumn{T}}, plan::SpatialJacobianPlan,
    motions::AbstractVector{SpatialVector{T}}; points::Union{Nothing,AbstractVector{Vec3{T}}}=nothing,
    stream=nothing, sync=false, tape::Union{Nothing,Tape}=_current_tape()) where {T}
    T in (Float32, Float64) || throw(ArgumentError("use Float32 or Float64 motion vectors"))
    J.offsets === plan.offsets && J.columns === plan.columns && size(J) == size(plan) ||
        throw(ArgumentError("Jacobian must have been created with this plan"))
    _check_lengths(length(plan.columns), J.values)
    _check_lengths(plan.ncol, motions)
    points === nothing || _check_lengths(plan.nrow, points)
    backend = get_backend(J)
    _check_backend(backend, J, plan, motions, points)
    _check_writable(J.values)
    return _with_stream(backend, stream) do
        _check_noalias(J.values, plan, motions, points)
        args = (J.values, motions, points)
        if tape !== nothing
            _validate_tape_args(tape, args)
            saved = points === nothing ? nothing : (copy(motions), copy(points))
        end
        launch!(_jacobian_values!, J.values, plan, motions, points, nothing, nothing;
            ndrange=plan.nrow, sync, tape=nothing)
        tape === nothing || _commit!(tape, _RecordedJacobian(plan, args, saved), args)
        J
    end
end

struct _RecordedJacobian{P,A,S} <: _TapeEntry
    plan::P
    args::A
    saved::S
end
_saved_bytes(e::_RecordedJacobian) = e.saved === nothing ? 0 : sum(_payload_bytes, e.saved)

function _forward_launch!(e::_RecordedJacobian, tangents)
    dest, motions, points = e.args
    base, p = e.saved === nothing ? (nothing, nothing) : e.saved
    dp = points === nothing ? nothing : tangents[points]
    launch!(_jacobian_values!, tangents[dest], e.plan, tangents[motions], p, base, dp;
        ndrange=e.plan.nrow, tape=nothing)
    return nothing
end

@kernel function _jacobian_reverse!(dy, plan, ds, dp, motions, points)
    i = @index(Global, Linear)
    @inbounds begin
        if dp !== nothing
            g = zero(eltype(dp))
        end
        for k in plan.offsets[i]:(plan.offsets[i+1]-1)
            j = plan.columns[k]
            s = _motion_vector(dy[k])
            if dp !== nothing
                f = spatial_bottom(s)
                g += cross(f, spatial_top(motions[j]))
                s = SpatialVector(spatial_top(s)+cross(points[i], f), f)
            end
            _scatter_add!(ds, j, s)
            dy[k] = zero(eltype(dy))
        end
        if dp !== nothing
            dp[i] += g
        end
    end
end

function _reverse_launch!(e::_RecordedJacobian, adjoints)
    dest, motions, points = e.args
    base, p = e.saved === nothing ? (nothing, nothing) : e.saved
    dp = points === nothing ? nothing : adjoints[points]
    ds = _scatter_storage(_scalar_type(eltype(motions)), adjoints[motions])
    launch!(_jacobian_reverse!, adjoints[dest], e.plan, ds, dp, base, p;
        ndrange=e.plan.nrow, tape=nothing)
    return nothing
end

"""
    spatial_inertia(mass, center, inertia)

Spatial inertia mapping an angular-first twist to momentum about a reference
point. Supply the displacement from that point to the center of mass and the
3×3 rotational inertia about the center. All quantities use the same axes.
"""
@inline function spatial_inertia(mass::Real, center::Vec3{T}, inertia::Mat33{T}) where {T}
    m = T(mass)
    c = skew(center)
    h = m*c
    return vcat(hcat(inertia+h*transpose(c), h), hcat(transpose(h), m*one(Mat33{T})))
end

"""
    spatial_mass(J, inertias; stream=nothing, sync=false, tape=...)

Project one spatial inertia per link to generalized coordinates as
`transpose(J) * blockdiag(inertias) * J`. Each inertia must be measured
about the corresponding Jacobian reference point. The result is a BSR
matrix of 1×1 blocks acting on a scalar velocity vector. A tape records
the sparse products and differentiates both inputs.
"""
function spatial_mass(J::BSRMatrix{_MotionColumn{T}},
    inertias::AbstractVector{SpatialMatrix{T}}; stream=nothing, sync=false,
    tape::Union{Nothing,Tape}=_current_tape()) where {T}
    _check_lengths(J.nrow, inertias)
    _check_backend(get_backend(J), J, inertias)
    return _with_stream(get_backend(J), stream) do
        weighted = bsr_mm(bsr_diag(inertias; tape), J; tape)
        bsr_mm(bsr_transposed(J; tape), weighted; tape, sync)
    end
end
