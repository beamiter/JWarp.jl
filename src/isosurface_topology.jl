# The eight corners have coordinates encoded by the low three bits (x,y,z).
# Each group of four edges spans one axis. The low two bits within that
# group give offsets along the two transverse directions, in face order.
const _ISO_TRANSVERSE = ((2, 3), (3, 1), (2, 1))

@inline function _iso_edge(e)
    axis = 1 + (e >> 2)
    u, v = @inbounds _ISO_TRANSVERSE[axis]
    lo = ((e & 1) << (u-1)) | (((e >> 1) & 1) << (v-1))
    return lo, lo | (1 << (axis-1))
end

# Construct the cases from cube connectivity once on the host. Traverse the
# corners of each face counterclockwise when looking at it from outside.
const _ISO_RINGS = ntuple(6) do f
    d = (f+1) ÷ 2
    u, v = mod1(d+1, 3), mod1(d+2, 3)
    if isodd(f)
        u, v = v, u
    end
    a = isodd(f) ? 0 : (1 << (d-1))
    b, c = a | (1 << (u-1)), a | (1 << (v-1))
    corners = (a, b, b | c, c)
    ntuple(4) do i
        src, dst = corners[i], corners[mod1(i+1, 4)]
        e = only(e for e in 0:11 if _iso_edge(e) == minmax(src, dst))
        (src, dst, e)
    end
end

const _ISO_FACES = map(_ISO_RINGS) do ring
    mask = UInt16(0)
    for (_, _, e) in ring
        mask |= UInt16(1) << e
    end
    mask
end

# Assemble directed contours from arcs across the cube faces. An arc starts
# where the traversal enters the inside region and ends at the preceding
# crossing. On a checkerboard this pairs edges around each outside corner.
function _iso_contours(pattern)
    inside(c) = isodd(pattern >> c)
    successor = fill(-1, 12)
    ambiguous, neighbor = 0, 0
    for (f, ring) in pairs(_ISO_RINGS)
        cuts = [(e, inside(b)) for (a, b, e) in ring if inside(a) != inside(b)]
        if length(cuts) == 4
            ambiguous += 1
            neighbor = iseven(f) ? f ÷ 2 : -(f+1) ÷ 2
        end
        for (i, (e, entering)) in pairs(cuts)
            entering && (successor[e+1] = cuts[mod1(i-1, length(cuts))][1])
        end
    end
    loops = Vector{Int}[]
    for start in 0:11
        successor[start+1] < 0 && continue
        loop = Int[]
        e = start
        while successor[e+1] >= 0
            push!(loop, e)
            next = successor[e+1]
            successor[e+1] = -1
            e = next
        end
        @assert e == start && length(loop) >= 3
        push!(loops, loop)
    end
    return loops, ambiguous == 1 ? neighbor : 0
end

# Each Surface Nets connected component uses one twelve-bit edge mask.
struct _NetCase
    sheets::NTuple{4,UInt16}
    neighbor::Int8
end

function _net_case(pattern)
    loops, neighbor = _iso_contours(pattern)
    @assert length(loops) <= 4
    sheets = ntuple(4) do i
        mask = UInt16(0)
        if i <= length(loops)
            for e in loops[i]
                mask |= UInt16(1) << e
            end
        end
        mask
    end
    # When a single checkerboard separates two otherwise sparse cells,
    # both cells must choose the other pairing to avoid a four-face edge.
    return _NetCase(sheets, Int8(count_ones(pattern) < 4 ? neighbor : 0))
end

const _NET_CASES = [_net_case(i) for i in 0:255]

struct _NetCell
    pattern::UInt8
    groups::UInt8
    axes::UInt8
    inside::Bool
end

struct _IsoVertex
    node::Int32
    edges::UInt16
end

# Traverse cells lexicographically in x,y,z as in Warp. Grid nodes keep
# Julia's column-major order, shared with the caller's scalar field.
@inline function _iso_node(id, dims, shape)
    _, ny, nz = dims
    xy, z = divrem(id-1, nz)
    x, y = divrem(xy, ny)
    node = 1 + x + shape[1]*(y + shape[2]*z)
    return (x, y, z), node
end

@inline function _iso_pattern(signs, node, strides)
    _, sy, sz = strides
    @inbounds begin
        low = signs[node] | (signs[node+1] << 1) |
              (signs[node+sy] << 2) | (signs[node+sy+1] << 3)
        high = signs[node+sz] | (signs[node+sz+1] << 1) |
               (signs[node+sy+sz] << 2) | (signs[node+sy+sz+1] << 3)
        return low | (high << 4)
    end
end

@inline function _net_classify(signs, cases, dims, id)
    cell, node = _iso_node(id, dims, size(signs))
    strides = (1, dims[1]+1, (dims[1]+1)*(dims[2]+1))
    pattern = _iso_pattern(signs, node, strides)
    if pattern == 0x00 || pattern == 0xff
        return _NetCell(pattern, 0x00, 0x00, false)
    end
    inside = isodd(pattern)
    @inbounds begin
        direction = cases[Int(pattern)+1].neighbor
        if !iszero(direction)
            d, step = abs(Int(direction)), sign(Int(direction))
            if 0 <= cell[d]+step < dims[d]
                other = _iso_pattern(signs, node+step*strides[d], strides)
                if cases[Int(other)+1].neighbor == -direction
                    pattern = ~pattern
                end
            end
        end
        # Boundary edges have fewer than four cells. Keep an entire
        # sheet for interpolation if at least one of its edges has a quad.
        interior = UInt16(0x0fff)
        for d in 1:3
            cell[d] == 0 && (interior &= ~_ISO_FACES[2d-1])
            cell[d]+1 == dims[d] && (interior &= ~_ISO_FACES[2d])
        end
        groups, crossed = UInt8(0), UInt16(0)
        sheets = cases[Int(pattern)+1].sheets
        for g in 1:4
            kept = sheets[g] & interior
            !iszero(kept) && (groups |= 0x01 << (g-1))
            crossed |= kept
        end
        # This cell owns only the three edges leaving its lowest corner.
        axes = UInt8((crossed & 1) | ((crossed >> 3) & 2) | ((crossed >> 6) & 4))
        return _NetCell(pattern, groups, axes, inside)
    end
end

@inline _iso_ready(::Nothing) = true
@inline _iso_ready(status) = @inbounds isone(status[1])
@inline _iso_active(::Nothing, i) = true
@inline _iso_active(status, i) = @inbounds length(status) == 1 || i <= status[2]
@inline _iso_level(level::Real) = level
@inline _iso_level(level::AbstractVector) = @inbounds level[1]

@kernel function _iso_signs!(signs, field, threshold, status)
    i = @index(Global, Linear)
    @inbounds begin
        v = field[i]
        level = _iso_level(threshold)
        signs[i] = UInt8(v < level)
        if !isfinite(v) || (i == 1 && !isfinite(level))
            atomic_min!(status, 1, zero(eltype(status)))
        end
    end
end

@kernel function _net_counts!(counts, flags, signs, cases, dims)
    i = @index(Global, Linear)
    @inbounds begin
        f = _net_classify(signs, cases, dims, i)
        flags[i] = f
        # Scan the point and quad counts together. The maximum possible
        # count in either half is checked before launching the kernel.
        counts[i] = UInt64(count_ones(f.groups)) | (UInt64(count_ones(f.axes)) << 32)
    end
end

@kernel function _iso_totals!(status, counts)
    @inbounds begin
        status[2] = _key_low(counts[end])
        status[3] = _key_high(counts[end])
    end
end

@inline function _net_index(flags, counts, cases, id, e)
    @inbounds begin
        cell = flags[id]
        index = _key_low(counts[id]) - Int32(count_ones(cell.groups))
        masks = cases[Int(cell.pattern)+1].sheets
        for g in 1:4
            index += Int32(isodd(cell.groups >> (g-1)))
            !iszero(masks[g] & (UInt16(1) << e)) && break
        end
        return index
    end
end

@inline function _net_face!(indices, ::Val{Quad}, q, a, b, c, d) where {Quad}
    @inbounds if Quad
        p = 4q
        indices[p+1], indices[p+2], indices[p+3], indices[p+4] = a, b, c, d
    else
        p = 6q
        indices[p+1], indices[p+2], indices[p+3] = a, b, c
        indices[p+4], indices[p+5], indices[p+6] = a, c, d
    end
end

@kernel function _net_build!(vertices, indices, flags, counts, cases, dims, quad, reflected, status)
    i = @index(Global, Linear)
    @inbounds if _iso_ready(status)
        cell = flags[i]
        if !iszero(cell.groups)
            _, node = _iso_node(i, dims, dims .+ 1)
            base = counts[i]
            offset = Int(_key_low(base)) - count_ones(cell.groups)
            for g in 1:4
                if isodd(cell.groups >> (g-1))
                    offset += 1
                    mask = cases[Int(cell.pattern)+1].sheets[g]
                    vertices[offset] = _IsoVertex(node % Int32, mask)
                end
            end
            strides = (dims[2]*dims[3], dims[3], 1)
            q = Int(_key_high(base)) - count_ones(cell.axes)
            for axis in 1:3
                if isodd(cell.axes >> (axis-1))
                    u, v = _ISO_TRANSVERSE[axis]
                    s, t = strides[u], strides[v]
                    e = 4*(axis-1)
                    a = _net_index(flags, counts, cases, i, e)
                    b = _net_index(flags, counts, cases, i-s, e+1)
                    c = _net_index(flags, counts, cases, i-s-t, e+3)
                    d = _net_index(flags, counts, cases, i-t, e+2)
                    # Wind from the low side of the field to the high side.
                    # Reflections flip winding but keep the same diagonal.
                    if cell.inside == (axis == 3)
                        a, b, c, d = d, c, b, a
                    end
                    if reflected
                        b, d = d, b
                    end
                    _net_face!(indices, quad, q, a, b, c, d)
                    q += 1
                end
            end
        end
    end
end
