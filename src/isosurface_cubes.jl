# Triangulate each directed contour independently. For a fixed sign pattern
# the vertices are represented by their cube-edge midpoints in a unit cube.
# Coordinates doubled here make all diagonal costs exact integers.
function _mc_midpoint(e)
    a, b = _iso_edge(e)
    return ntuple(d -> ((a >> (d-1)) & 1) + ((b >> (d-1)) & 1), 3)
end

function _mc_triangulate!(out, loop)
    # Minimum sum of squared interior diagonal lengths. A chord on a cube
    # face could overlap a neighboring cell's triangles, so exclude it.
    n = length(loop)
    costs = fill(typemax(Int), n, n)
    split = zeros(Int, n, n)
    for i in 1:n-1
        costs[i,i+1] = 0
    end
    for span in 2:n-1, i in 1:n-span
        j = i + span
        a, b = loop[i], loop[j]
        diagonal = 0
        if span < n-1
            pair = (UInt16(1) << a) | (UInt16(1) << b)
            any(f -> (f & pair) == pair, _ISO_FACES) && continue
            diagonal = sum(abs2, _mc_midpoint(a) .- _mc_midpoint(b))
        end
        for k in i+1:j-1
            max(costs[i,k], costs[k,j]) == typemax(Int) && continue
            score = diagonal + costs[i,k] + costs[k,j]
            if score < costs[i,j]
                costs[i,j] = score
                split[i,j] = k
            end
        end
    end
    stack = [(1, n)]
    while !isempty(stack)
        i, j = pop!(stack)
        k = split[i,j]
        @assert i < k < j
        append!(out, (loop[i], loop[k], loop[j]))
        k+1 < j && push!(stack, (k, j))
        i+1 < k && push!(stack, (i, k))
    end
end

# At most five triangles. Pack the triangle count above the fifteen four-bit
# local edge indices so a single device load decodes the whole case.
function _mc_case(pattern)
    loops, _ = _iso_contours(pattern)
    edges = Int[]
    for loop in loops
        _mc_triangulate!(edges, loop)
    end
    @assert length(edges) <= 15
    packed = UInt64(length(edges) ÷ 3) << 60
    for (i, e) in pairs(edges)
        packed |= UInt64(e) << (4*(i-1))
    end
    return packed
end

const _MC_CASES = [_mc_case(pattern) for pattern in 0:255]
@inline _mc_size(packed) = (packed >> 60) % Int

struct _MCNode
    axes::UInt8
    pattern::UInt8
end

# A node owns its three outgoing edges and its positive-octant cell. On
# boundary planes keep all in-bounds edges even when the cell is missing.
@kernel function _mc_counts!(counts, flags, signs, cases, dims)
    i = @index(Global, Linear)
    @inbounds begin
        xyz, node = _iso_node(i, dims, dims)
        strides = (1, dims[1], dims[1]*dims[2])
        axes = UInt8(0)
        has_cell = true
        for d in 1:3
            if xyz[d]+1 == dims[d]
                has_cell = false
            elseif signs[node] != signs[node+strides[d]]
                axes |= 0x01 << (d-1)
            end
        end
        pattern = has_cell ? _iso_pattern(signs, node, strides) : 0x00
        flags[i] = _MCNode(axes, pattern)
        faces = _mc_size(cases[Int(pattern)+1])
        counts[i] = UInt64(count_ones(axes)) | (UInt64(faces) << 32)
    end
end

# Find the owning grid node of a local edge. The inclusive sum already
# includes all that node's vertices, so subtract the axes emitted later.
@inline function _mc_rank(flags, counts, j, axis)
    @inbounds return _key_low(counts[j]) - Int32(count_ones(flags[j].axes >> axis))
end

@inline function _mc_index(flags, counts, strides::Tuple, i, packed)
    e = (packed & 0x0f) % Int
    axis = 1 + (e >> 2)
    @inbounds begin
        u, v = _ISO_TRANSVERSE[axis]
        j = i + (e & 1)*strides[u] + ((e >> 1) & 1)*strides[v]
        return _mc_rank(flags, counts, j, axis)
    end
end

@inline function _mc_faces!(indices, flags, counts, cases, mapping, i, reflected)
    @inbounds begin
        packed = cases[Int(flags[i].pattern)+1]
        nt = _mc_size(packed)
        p = 3*(Int(_key_high(counts[i])) - nt)
        for t in 1:nt
            a = _mc_index(flags, counts, mapping, i, packed)
            b = _mc_index(flags, counts, mapping, i, packed >> 4)
            c = _mc_index(flags, counts, mapping, i, packed >> 8)
            if reflected
                b, c = c, b
            end
            indices[p+1], indices[p+2], indices[p+3] = a, b, c
            p += 3
            packed >>= 12
        end
    end
end

@kernel function _mc_build!(vertices, indices, flags, counts, cases, dims, _quad, reflected, status)
    i = @index(Global, Linear)
    @inbounds if _iso_ready(status)
        f = flags[i]
        base = counts[i]
        if !iszero(f.axes)
            _, node = _iso_node(i, dims, dims)
            offset = Int(_key_low(base)) - count_ones(f.axes)
            for axis in 1:3
                if isodd(f.axes >> (axis-1))
                    offset += 1
                    edge = UInt16(1) << (4*(axis-1))
                    vertices[offset] = _IsoVertex(node % Int32, edge)
                end
            end
        end
        strides = (dims[2]*dims[3], dims[3], 1)
        _mc_faces!(indices, flags, counts, cases, strides, i, reflected)
    end
end
