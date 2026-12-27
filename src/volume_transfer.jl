const _VoxelQueries = Union{AbstractVector{<:NTuple{3,<:Integer}},AbstractMatrix{<:Integer}}

@inline _voxel_query_at(coords::AbstractVector, i) = @inbounds coords[i]
@inline _voxel_query_at(coords::AbstractMatrix, i) = @inbounds (coords[i,1], coords[i,2], coords[i,3])

function _voxel_query_count(coords::_VoxelQueries)
    Base.require_one_based_indexing(coords)
    coords isa AbstractMatrix && size(coords, 2) != 3 &&
        throw(DimensionMismatch("voxel queries must have three columns"))
    return size(coords, 1)
end

@inline function _voxel_address(v, coords, i)
    xyz = _voxel_query_at(coords, i)
    _voxel_tag(xyz) == 0 || return 0
    return volume_lookup_index(v, _voxel_xyz(xyz)...)
end
@inline _voxel_address(v, ids::AbstractVector{Int}, i) = @inbounds ids[i]

@kernel function _voxel_addresses!(ids, keys, v, coords)
    i = @index(Global, Linear)
    id = _voxel_address(v, coords, i)
    @inbounds begin
        ids[i] = id
        keys[i] = (id, Int(i))
    end
end

# Sorting by slot and then input position makes the final write independent
# of the backend's sort stability. Scratch scales with queries, including
# when the target volume is much larger than the query list.
@kernel function _voxel_last_writes!(last, keys)
    i = @index(Global, Linear)
    @inbounds begin
        slot, row = keys[i]
        last[row] = slot != 0 && (i == length(keys) || slot != keys[i+1][1])
    end
end

"""
    VolumeLookupPlan(volume, coords; workgroupsize=256, stream=nothing, sync=false)

Resolve integer voxel coordinates once for repeated batched transfers.
Supply a vector of integer triples or a matrix with three columns on the
same backend as the Volume or IndexVolume. `indices` are one-based slots,
with zero for a missing voxel. `last` marks the final query for each active
slot, used to make overlapping stores deterministic.

The original queries can be changed after construction. Keep the plan and
volume topology unchanged. Dense fields can share a plan for identical
index origins and dimensions. Sparse fields must share the same index
storage, as when created by [`volume_field`](@ref). The physical transform
does not participate in an integer lookup.
"""
struct VolumeLookupPlan{S,I,L}
    topology::S
    indices::I
    last::L
end
Base.length(p::VolumeLookupPlan) = length(p.indices)
get_backend(p::VolumeLookupPlan) = get_backend(p.indices)
_buffers(p::VolumeLookupPlan) = (p.indices, p.last, _buffers(p.topology)...)

"""
    VolumeStoreWorkspace(coords; stream=nothing)

Reserve scratch for deterministic [`batch_volume_store!`](@ref) at
changing integer query sites. The coordinates specify only the number
of sites and backend. Keep the workspace private to one concurrent
store. It supports CUDA graph replay and live volume topologies.
"""
struct VolumeStoreWorkspace{I,L,K,S}
    indices::I
    last::L
    keys::K
    order::S
end
Base.length(w::VolumeStoreWorkspace) = length(w.indices)
get_backend(w::VolumeStoreWorkspace) = get_backend(w.indices)
_buffers(w::VolumeStoreWorkspace) = (w.indices, w.last, w.keys, _buffers(w.order)...)

function VolumeStoreWorkspace(coords::_VoxelQueries; stream=nothing)
    n = _voxel_query_count(coords)
    _check_device(coords)
    return _with_stream(get_backend(coords), stream) do
        ids = similar(coords, Int, n)
        last = similar(coords, Bool, n)
        keys = similar(coords, NTuple{2,Int}, n)
        VolumeStoreWorkspace(ids, last, keys, _SortWorkspace(keys))
    end
end

VolumeLookupPlan(v::Union{Volume,IndexVolume}, coords::_VoxelQueries;
    workgroupsize=256, stream=nothing, sync::Bool=false) =
    _volume_lookup_plan(v, coords; workgroupsize, stream, sync)

function _volume_lookup_plan(v, coords, workspace=nothing;
    workgroupsize=256, stream=nothing, sync::Bool=false)
    n = _voxel_query_count(coords)
    backend = get_backend(v)
    _check_backend(backend, v, coords)
    return _with_stream(backend, stream) do
        ids = workspace === nothing ? similar(coords, Int, n) : workspace.indices
        last = workspace === nothing ? similar(coords, Bool, n) : workspace.last
        if n > 0
            keys = workspace === nothing ? similar(coords, NTuple{2,Int}, n) : workspace.keys
            launch!(_voxel_addresses!, ids, keys, v, coords; workgroupsize, tape=nothing)
            workspace === nothing ? sort!(keys) : _sort_inplace!(keys, workspace.order)
            launch!(_voxel_last_writes!, last, keys; workgroupsize, tape=nothing)
        end
        sync && synchronize(backend)
        return VolumeLookupPlan(v.indices, ids, last)
    end
end

@kernel function _voxel_gather!(out, v, sites, saved)
    i = @index(Global, Linear)
    @inbounds begin
        id = _voxel_address(v, sites, i)
        out[i] = id == 0 ? _background_value(v) : v.data[id]
        saved === nothing || (saved[i] = id)
    end
end

@kernel function _voxel_accumulate!(flat, bg, values, v, sites, saved, ::Val{Clear}) where {Clear}
    i = @index(Global, Linear)
    @inbounds begin
        id = _voxel_address(v, sites, i)
        _voxel_add!(flat, bg, id, values[i])
        saved === nothing || (saved[i] = id)
        if Clear
            values[i] = zero(eltype(values))
        end
    end
end

@kernel function _voxel_assign!(data, values, indices, last, ::Val{Reverse}) where {Reverse}
    i = @index(Global, Linear)
    @inbounds if last[i]
        id = indices[i]
        if Reverse
            values[i] += data[id]
            data[id] = zero(eltype(data))
        else
            data[id] = values[i]
        end
    end
end

function _voxel_transfer!(::Val{Op}, query::AbstractVector, v::Volume{T,E}, sites;
    accumulate_background::Bool=false, workspace::Union{Nothing,VolumeStoreWorkspace}=nothing,
    workgroupsize=256, stream=nothing,
    sync::Bool=false, tape::Union{Nothing,Tape}=_current_tape()) where {Op,T,E}
    eltype(query) === E || throw(ArgumentError("transfer values must have element type $E"))
    if sites isa VolumeLookupPlan
        sites.topology === v.indices || throw(ArgumentError("volume topology differs from the lookup plan"))
        n = length(sites)
        _check_lengths(n, sites.indices, sites.last)
    else
        n = _voxel_query_count(sites)
    end
    _check_lengths(n, query)
    backend = get_backend(v)
    _check_backend(backend, v, query, sites, workspace)
    background = _background_array(v)
    if accumulate_background && (Op !== :add || background === nothing)
        throw(ArgumentError("background accumulation requires an add and a one-element background array"))
    end
    bg = Op === :lookup || accumulate_background ? background : nothing
    args = (query, v.data, bg)
    return _with_stream(backend, stream) do
        if workspace !== nothing
            Op === :store && !(sites isa VolumeLookupPlan) ||
                throw(ArgumentError("store scratch requires a store at raw sites"))
            _check_lengths(n, workspace.indices, workspace.last, workspace.keys)
            _check_noalias(workspace, query, v, sites)
        end
        if Op === :lookup
            _check_writable(query)
            _check_noalias(query, v, sites)
        else
            _check_writable(v.data)
            if bg === nothing
                _check_noalias(v.data, query, sites, v.indices, background)
            else
                _check_writable(bg)
                _check_two_outputs(v.data, bg, query, sites, v.indices)
            end
        end
        if tape !== nothing
            _is_active(E) || throw(ArgumentError("integer volume transfers do not have a tape rule"))
            _validate_tape_args(tape, args)
        end

        # Raw reads and adds can resolve a fresh set of coordinates in the
        # operation itself. A tape needs only the resolved storage indices.
        owns = !(sites isa VolumeLookupPlan)
        plan = owns && Op === :store ? _volume_lookup_plan(v, sites, workspace; workgroupsize) : sites
        mapped = plan isa VolumeLookupPlan
        mapping = mapped ? plan.indices : sites
        saved = !mapped && tape !== nothing ? similar(query, Int) : nothing
        last = Op === :store ? plan.last : nothing
        if Op === :lookup
            launch!(_voxel_gather!, query, v, mapping, saved; workgroupsize, tape=nothing)
        elseif Op === :add
            flat = _scatter_storage(T, v.data)
            inactive = bg === nothing ? nothing : _scatter_storage(T, bg)
            launch!(_voxel_accumulate!, flat, inactive, query, v, mapping, saved, Val(false);
                ndrange=n, workgroupsize, tape=nothing)
        else
            launch!(_voxel_assign!, v.data, query, mapping, last, Val(false);
                ndrange=n, workgroupsize, tape=nothing)
        end
        if tape !== nothing
            ids = mapped ? mapping : saved
            if workspace !== nothing
                ids, last = copy(ids), copy(last)
            end
            entry = _RecordedVoxelTransfer(query, v.data, bg, ids, last, Op, owns)
            _commit!(tape, entry, args)
        end
        sync && synchronize(backend)
        return Op === :lookup ? query : v
    end
end

"""
    batch_volume_lookup!(out, volume, sites; tape=...)

Read values at integer coordinates or a [`VolumeLookupPlan`](@ref).
Coordinates are index-space triples with no rounding. Missing voxels use
the background. `out` must be a disjoint vector of the field element type.
A tape differentiates floating point scalar and vector data, including
a one-element background array.
"""
batch_volume_lookup!(out::AbstractVector, v::Volume, sites::Union{_VoxelQueries,VolumeLookupPlan}; kwargs...) =
    _voxel_transfer!(Val(:lookup), out, v, sites; kwargs...)

"""
    batch_volume_store!(volume, sites, values; workspace=nothing, tape=...)

Overwrite active voxels at integer coordinates or a [`VolumeLookupPlan`](@ref).
For repeated coordinates only the last input row writes the voxel and
receives its derivative. Missing voxels are ignored. Supply a disjoint
value vector. Use a prepared plan or pass a [`VolumeStoreWorkspace`](@ref)
with raw sites for CUDA graph replay.
"""
batch_volume_store!(v::Volume, sites::Union{_VoxelQueries,VolumeLookupPlan}, values::AbstractVector; kwargs...) =
    _voxel_transfer!(Val(:store), values, v, sites; kwargs...)

"""
    batch_volume_add!(volume, sites, values; accumulate_background=false, tape=...)

Atomically add every contribution to its active voxel. Repeated coordinates
sum, up to floating point summation order. Missing voxels are ignored unless
`accumulate_background=true` routes their sum to a mutable one-element
background. Use disjoint buffers and supply integer triples or a
[`VolumeLookupPlan`](@ref).
"""
batch_volume_add!(v::Volume, sites::Union{_VoxelQueries,VolumeLookupPlan}, values::AbstractVector; kwargs...) =
    _voxel_transfer!(Val(:add), values, v, sites; kwargs...)
