# Each slot identifies both a cell and its local vertex. Sort the slots by
# vertex ID on the device, preserving the original order within every row.
@kernel function _p1_ids!(ids, rows, cells, base, n, ::Val{N}) where {N}
    i = @index(Global, Linear)
    @inbounds begin
        ids[i] = map(cells[i]) do v
            base <= v < base+n ? Int32(Int(v)-base+1) : Int32(0)
        end
        for j in 1:N
            rows[N*(i-1)+j] = ids[i][j]
        end
    end
end

function _device_p1(points, cells, base, ::Val{N}) where {N}
    _check_backend(get_backend(points), points, cells)
    n = length(points)
    ids = similar(points, NTuple{N,Int32}, length(cells))
    starts = similar(points, Int32, n+1)
    rows = similar(starts, N*length(cells))
    if isempty(rows)
        fill!(starts, 1)
        incident = rows
    else
        launch!(_p1_ids!, ids, rows, cells, base, n, Val(N); tape=nothing)
        all(>(Int32(0)), rows) || throw(ArgumentError("vertex ID out of range"))
        p = sortperm(rows)
        incident = Int32.(p .- 1)
        launch!(_row_offsets!, starts, rows[p]; tape=nothing)
    end
    offsets, columns = _symbolic_pattern(starts, n, (ids, starts, incident), Val(N), Val(:p1))
    return P1Space(points, ids, starts, incident, offsets, columns)
end

# Reuse the count/scan/fill passes of a symbolic sparse product. Each row
# visits only incident cells, without building N*N triplets for every cell.
@inline function _enumerate_columns!(columns, start, topology, ::Val{N}, i, ::Val{:p1}) where {N}
    ids, starts, incident = topology
    previous, count = Int32(0), 0
    @inbounds while true
        next = i > previous ? Int32(i) : typemax(Int32)
        for k in starts[i]:(starts[i+1]-1)
            cell = ids[Int(incident[k])÷N+1]
            for j in 1:N
                if previous < cell[j] < next
                    next = cell[j]
                end
            end
        end
        next == typemax(Int32) && break
        if columns !== nothing
            columns[start+count] = next
        end
        previous = next
        count += 1
    end
    return count
end

# The oriented boundary of a simplex omits local node i and reverses the
# orientation when i is even. For positive tetrahedra these faces point out.
@inline function _facet(ids::NTuple{N,Int32}, i) where {N}
    return ntuple(Val(N-1)) do k
        j = iseven(i) && k <= 2 ? 3-k : k
        ids[j+(j>=i)]
    end
end

@inline function _has_distinct_vertices(ids)
    for i in 1:length(ids), j in 1:(i-1)
        ids[i] == ids[j] && return false
    end
    return true
end

@inline function _exterior_facet(space, side, cell, ::Val{N}) where {N}
    # Any cell sharing this facet is in the first vertex's incidence list.
    row = side[1]
    @inbounds for k in space.starts[row]:(space.starts[row+1]-1)
        other = Int(space.incident[k])÷N+1
        if other != cell
            candidate = space.cells[other]
            shared = true
            for v in side
                shared &= v in candidate
            end
            shared && return false
        end
    end
    return true
end

@kernel function _flag_exterior!(flags, space, ::Val{N}) where {N}
    slot = @index(Global, Linear)
    cell, i = (slot-1)÷N+1, (slot-1)%N+1
    @inbounds begin
        side = _facet(space.cells[cell], i)
        flags[slot] = Int32(_exterior_facet(space, side, cell, Val(N)))
    end
end

function _boundary_flags(space::P1Space{N}) where {N}
    N in (3, 4) || throw(ArgumentError("a boundary space requires triangles or tetrahedra"))
    _check_backend(get_backend(space), space)
    all(_has_distinct_vertices, space.cells) ||
        throw(ArgumentError("boundary extraction requires distinct vertex IDs in each cell"))
    flags = similar(space.incident)
    launch!(_flag_exterior!, flags, space, Val(N); tape=nothing)
    return flags
end

@kernel function _gather_exterior!(sides, offsets, cells, ::Val{N}) where {N}
    slot = @index(Global, Linear)
    @inbounds if offsets[slot] != (slot == 1 ? 0 : offsets[slot-1])
        sides[offsets[slot]] = _facet(cells[(slot-1)÷N+1], (slot-1)%N+1)
    end
end

"""
    fem_boundary(space)

Extract the facets incident to exactly one cell, in cell and local facet
order. Returns a P1Space of segments for triangles or triangles for
tetrahedra. It shares the original points and global numbering, including
isolated interior vertices. Each input cell must have distinct vertex IDs.
The orientation is induced by the parent cells. With positive tetrahedra
the normals point outwards. Connectivity is held fixed during differentiation.
"""
function fem_boundary(space::P1Space{N}) where {N}
    offsets = _boundary_flags(space)
    array_scan!(offsets, offsets; tape=nothing)
    count = isempty(offsets) ? 0 : Int(_last_scalar(offsets))
    sides = similar(space.cells, NTuple{N-1,Int32}, count)
    launch!(_gather_exterior!, sides, offsets, space.cells, Val(N); ndrange=length(offsets), tape=nothing)
    return P1Space(space.points, sides)
end

@inline _fem_endpoints(::P1Space, i) = (i, i)

@kernel function _boundary_nodes!(mask, flags, space, ::Val{N}) where {N}
    i = @index(Global, Linear)
    M = fieldcount(eltype(space.cells))
    @inbounds begin
        found = false
        for k in space.starts[i]:(space.starts[i+1]-1)
            cell, slot = divrem(Int(space.incident[k]), M)
            a, b = _fem_endpoints(space, slot+1)
            for j in 1:N
                # Facet j contains all vertices except j. A midpoint is
                # on the facet exactly when both its endpoints are.
                found |= (a != j && b != j) & !iszero(flags[cell*N+j])
            end
            found && break
        end
        mask[i] = found
    end
end

"""Mark the nodes on exterior facets of a triangular or tetrahedral space."""
function fem_boundary_mask(space::_SimplexSpace{N}) where {N}
    flags = _boundary_flags(_fem_geometry(space))
    mask = similar(space.starts, Bool, fem_dof_count(space))
    launch!(_boundary_nodes!, mask, flags, space, Val(N); tape=nothing)
    return mask
end
