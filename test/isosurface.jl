import Random

# Count undirected edges and verify that each interior edge is traversed
# exactly once in each direction. Also detect unwelded vertices and holes.
function iso_incidence(verts, ids, width)
    faces = reshape(ids, width, :)
    @test sort(unique(ids)) == 1:length(verts)
    edges = Dict{Tuple{Int32,Int32},Int}()
    balance = Dict{Tuple{Int32,Int32},Int}()
    for face in eachcol(faces)
        for k in 1:width
            a, b = face[k], face[mod1(k+1, width)]
            key = minmax(a, b)
            edges[key] = get(edges, key, 0) + 1
            balance[key] = get(balance, key, 0) + (a < b ? 1 : -1)
        end
    end
    @test all(face -> allunique(face), eachcol(faces))
    @test all(n -> n <= 2, values(edges))
    @test all(k -> edges[k] == 1 || balance[k] == 0, keys(edges))
    return edges
end

# Independently enumerate crossings in grid coordinates. Each edge shared
# by several cells must have exactly one Marching Cubes vertex.
function mc_crossings(data::AbstractArray{T,3}) where {T}
    points = Vec3{T}[]
    for i in axes(data, 1), j in axes(data, 2), k in axes(data, 3), d in 1:3
        I = CartesianIndex(i, j, k)
        I[d] == size(data, d) && continue
        step = CartesianIndex(d == 1, d == 2, d == 3)
        a, b = data[I], data[I+step]
        (a < 0) == (b < 0) && continue
        p = Vec3{T}(i-1, j-1, k-1)
        v = Vec3{T}(Tuple(step))
        push!(points, p + v*(a/(a-b)))
    end
    return points
end

function test_iso_sphere(to, ::Type{T}, extract) where {T}
    V = Vec3{T}
    center = V(8, 9, 7)
    r = T(5.5)
    data = [norm(V(i, j, k)-center)-r for i in 0:16, j in 0:18, k in 0:15]
    field = to(data)
    nets = extract === surface_nets
    topology, width = nets ? (:quad, 4) : (:triangle, 3)
    points, indices = extract(field; topology, sync=true)
    verts, ids = Array(points), Array(indices)
    @test eltype(points) == V && eltype(indices) == Int32
    @test maximum(p -> abs(norm(p-center)-r), verts) < T(0.1)
    incidences = iso_incidence(verts, ids, width)
    @test all(==(2), values(incidences))
    @test length(verts) - length(incidences) + length(ids)÷width == 2

    if nets
        tri, triangles = surface_nets(field)
        @test Array(tri) == verts
        faces = reshape(Array(triangles), 3, :)
        @test reshape(faces, 6, :) == reshape(ids, 4, :)[[1, 2, 3, 1, 3, 4], :]
    else
        @test verts ≈ mc_crossings(data)
        faces = reshape(ids, 3, :)
    end
    volume = zero(T)
    outward = true
    for (i, j, k) in eachcol(faces)
        a, b, c = verts[i]-center, verts[j]-center, verts[k]-center
        d = dot(a, cross(b-a, c-a))
        volume += d/6
        outward &= d > 0
    end
    @test outward
    @test volume ≈ 4π*r^3/3 rtol=0.05

    # A shared checkerboard face joins the two negatives in Marching Cubes.
    # Surface Nets corrects that pairing. A body diagonal separates both.
    for q in ((3, 3, 2), (3, 3, 3))
        pair = ones(T, 4, 4, 4)
        pair[2, 2, 2] = pair[q...] = -one(T)
        points, indices = extract(to(pair); topology)
        euler = nets || q[3] == 3 ? 4 : 2
        @test length(points) == (nets ? 16 : 12)
        counts = iso_incidence(Array(points), Array(indices), width)
        @test all(==(2), values(counts))
        @test length(points)-length(counts)+length(indices)÷width == euler
    end
end

function test_iso_planes(to, ::Type{T}, prepare, extract, update!) where {T}
    V = Vec3{T}
    nets = extract === surface_nets
    topology, width = nets ? (:quad, 4) : (:triangle, 3)
    dims = (4, 5, 6)
    lower, spacing = V(-1, 2, -3), V(0.5, 2, 4)
    upper = lower+cw_mul(spacing, V(dims .- 1))
    for axis in 1:3, direction in (-1, 1)
        input = T[direction*(I[axis]-1) for I in CartesianIndices(dims)]
        level = T(1.25)*direction
        points, indices = extract(to(input); topology, threshold=level,
            lower, upper, workgroupsize=17)
        verts, ids = Array(points), Array(indices)
        grid = nets ? dims .- 1 : dims
        @test length(verts) == prod(grid) ÷ grid[axis]
        @test length(ids) == (nets ? 4 : 6)*prod(grid .- 1) ÷ (grid[axis]-1)
        @test all(p -> p[axis] == lower[axis]+T(1.25)*spacing[axis], verts)
        @test all(eachcol(reshape(ids, width, :))) do face
            a, b, c = verts[face[1]], verts[face[2]], verts[face[3]]
            direction*cross(b-a, c-a)[axis] > 0
        end
        edges = iso_incidence(verts, ids, width)
        @test any(==(1), values(edges))
    end

    # An exact threshold at the middle x node. A tie is outside.
    field = to(T[i-2 for i in 1:3, j in 1:3, k in 1:3])
    tape = Tape()
    points, ids = extract(field; tape)
    @test (length(points), length(ids)) == (nets ? (4, 6) : (9, 24))
    @test all(v -> v.x == 1, Array(points))
    backward!(tape, points; seed=V(1, 0, 0))
    expected = zeros(T, 3, 3, 3)
    expected[2, :, :] = nets ? -T[1 2 1; 2 4 2; 1 2 1]/4 : -ones(T, 3, 3)
    @test Array(gradient(tape, field)) == expected
    @test Array(jvp(tape, points, field=>one(T))) == fill(V(-1, 0, 0), length(points))

    # A reflected sheared transform reverses the winding in index space.
    basis = matrix_from_cols(V(-2, 0, 0.5), V(-1, 2, 0), V(0, 1, 3))
    volume = Volume(field; origin=V(1, 2, 3), basis, index_origin=(-3, 1, 0))
    plan = prepare(volume)
    world, reflected = extract(plan, volume)
    @test Array(world) ≈ [volume_index_to_world(volume, p+V(-3, 1, 0)) for p in Array(points)]
    # Reversing a quad also swaps its two triangles.
    order = nets ? [2, 1] : Colon()
    @test reshape(Array(reflected), 3, :) == reshape(Array(ids), 3, :)[[1, 3, 2], order]
    tape = Tape()
    update!(world, plan, volume.data; tape)
    expected_motion = volume_index_to_world_dir(volume, V(-1, 0, 0))
    @test Array(jvp(tape, world, field=>one(T))) == fill(expected_motion, length(points))
    backward!(tape, world; seed=V(1, 0, 0))
    @test Array(gradient(tape, field)) == -2expected
    @test_throws ArgumentError extract(volume; lower=V(0))
    @test_throws ArgumentError extract(plan, Volume(field))

    # The span of these finite endpoints overflows. Their midpoint does not.
    large = to(T[(i == 1 ? -1 : 1)*floatmax(T) for i in 1:2, j in 1:3, k in 1:3])
    extreme, _ = extract(large)
    @test all(p -> p.x == T(0.5), Array(extreme))
end

function test_mc_boundary(to, ::Type{T}) where {T}
    V = Vec3{T}
    for xyz in ((1, 1, 1), (2, 2, 2), (2, 1, 2))
        data = ones(T, 2, 2, 2)
        data[xyz...] = -1
        field = to(data)
        tape = Tape()
        verts, indices = marching_cubes(field; tape)
        @test Array(verts) == mc_crossings(data)
        @test sort(Array(indices)) == 1:3
        @test tape_bytes(tape) == 6sizeof(T)
        backward!(tape, verts; seed=V(1))
        grad = Array(gradient(tape, field))
        @test count(!iszero, grad) == 4
        velocity = Array(jvp(tape, verts, field=>one(T)))
        @test norm.(velocity) == fill(T(0.5), 3)
    end
    # Three distinct grid edges can intersect at the same outside endpoint.
    data = fill(-one(T), 2, 2, 2)
    data[end] = zero(T)
    field = to(data)
    tape = Tape()
    verts, indices = marching_cubes(field; tape)
    @test Array(verts) == fill(V(1), 3)
    @test sort(Array(indices)) == 1:3
    backward!(tape, verts; seed=V(1))
    expected = zeros(T, size(data))
    expected[end] = -3
    @test Array(gradient(tape, field)) == expected
    @test_throws ArgumentError marching_cubes(field; topology=:quad)
end

function test_iso_differentials(to, ::Type{T}, prepare, extract, update!) where {T}
    V = Vec3{T}
    topology, width = extract === surface_nets ? (:quad, 8) : (:triangle, 2)
    rng = Random.Xoshiro(201)
    for dense in (true, false)
        # Compare recomputed topology and both ways of replaying edge
        # interpolation. No endpoint can change sign under perturbation.
        x = rand(rng, T, 7, 9, 6).-T(0.5)
        x .+= copysign.(T(0.25), x)
        if !dense
            x .= abs.(x)
            x[4, 5, 3] *= -1
        end
        input = to(x)
        plan = prepare(input; lower=(-2, -1, 1), upper=(1, 7, 3), topology)
        y = similar(input, V, length(plan))
        data = to(rand(rng, T, size(x)).-T(0.5))
        seed = to([V(rand(rng, T, 3)) for _ in 1:length(plan)])
        initial = Array(seed)
        tape = Tape()
        @test update!(y, plan, input; tape) === y
        @test tape_bytes(tape) == min(sizeof(input), width*sizeof(T)*length(y))
        @test dense == (width*length(y) > length(input))
        @test all(isfinite, Iterators.flatten(Array(y)))
        h = T === Float32 ? T(2^-8) : T(2^-16)
        plus = extract(input .+ h .* data; lower=(-2, -1, 1), upper=(1, 7, 3), topology)
        minus = extract(input .- h .* data; lower=(-2, -1, 1), upper=(1, 7, 3), topology)
        @test Array(plus.indices) == Array(minus.indices) == Array(plan.indices)
        diff = (Array(plus.verts) - Array(minus.verts))/(2h)
        tol = T === Float32 ? 7e-4 : 3e-9
        for _ in 1:2
            dy = jvp(tape, y, input=>data)
            backward!(tape, y; seed)
            @test Array(dy) ≈ diff rtol=tol
            @test array_inner(gradient(tape, input), data) ≈ array_inner(seed, dy) rtol=tol
            @test all(iszero, Array(gradient(tape, y)))
            @test Array(seed) == initial
            @test Array(input) == x
        end
    end
end

function test_iso_reuse(to, ::Type{T}, prepare, extract, update!) where {T}
    V = Vec3{T}
    data = ones(T, 4, 4, 4)
    data[2, 2, 2] = -1
    x = to(data)
    p = prepare(x)
    out, indices = extract(p, x)
    @test indices === p.indices
    original = Array(out)
    changed = to(data .+ T(0.25))
    update!(out, p, changed; threshold=0.25, check=false)
    @test Array(out) == original
    invalid = to(-data)
    @test_throws ArgumentError update!(out, p, invalid)
    @test Array(out) == original
    status = similar(x, Int32, 1)
    tape = Tape()
    record!(tape) do
        update!(out, p, x; check=status)
        @test only(Array(status)) == 1
        update!(out, p, invalid; check=status)
        @test only(Array(status)) == 0
    end
    @test Array(out) == original
    backward!(tape, out; seed=V(1, 2, 3))
    @test !all(iszero, Array(gradient(tape, x)))
    @test all(iszero, Array(gradient(tape, invalid)))
    @test all(iszero, Array(jvp(tape, out, invalid=>one(T))))
    @test !all(iszero, Array(jvp(tape, out, x=>one(T))))

    for shape in ((2, 2, 2), (3, 5, 6))
        field = ones(T, shape)
        extract === surface_nets && (field[1, 1, 1] = -one(T))
        input = to(field)
        reset!(tape)
        v, f = extract(input; tape)
        @test isempty(v) && isempty(f)
        backward!(tape, v; seed=V(1))
        @test all(iszero, Array(gradient(tape, input)))
        @test isempty(jvp(tape, v, input=>one(T)))
    end
    @test_throws ArgumentError extract(x; topology=:line)
    @test_throws ArgumentError extract(x; threshold=Inf)
    @test_throws ArgumentError extract(x; upper=(0, 1, 2))
    @test_throws ArgumentError extract(to(fill(T(NaN), 2, 2, 2)))
    @test_throws ArgumentError extract(to(zeros(Int32, 3, 3, 3)))
    @test_throws DimensionMismatch extract(to(zeros(T, 3, 3)))
    @test_throws DimensionMismatch extract(to(zeros(T, 2, 1, 3)))
    @test_throws DimensionMismatch update!(out, p, to(zeros(T, 4, 4, 3)))
    @test_throws DimensionMismatch update!(similar(out, length(out)-1), p, x)
    @test_throws DimensionMismatch update!(out, p, x; check=similar(status, 2))
    @test_throws ArgumentError update!(out, p, x; check=view(p.indices, 1:1))
    @test_throws ArgumentError update!(similar(x, length(p)), p, x)
    @test_throws ArgumentError update!(out, p, x; threshold=NaN)
end

function test_iso_workspace(to, ::Type{T}, prepare, extract, update!) where {T}
    V = Vec3{T}
    initial = ones(T, 8, 9, 10)
    initial[2, 2, 2] = -1
    initial[5, 6, 8] = -T(0.5)
    field = to(copy(initial))
    level = to(T[0])
    dense = to(T[isodd(sum(Tuple(i))) ? 1 : -1 for i in CartesianIndices(initial)])
    topologies = extract === surface_nets ? (:triangle, :quad) : (:triangle,)
    for topology in topologies
        width = topology == :quad ? 4 : 3
        options = (; lower=(-1, 0, 3), upper=(2, 8, 4), topology)
        w = IsoSurfaceWorkspace(prepare, field; options..., max_vertices=32, max_faces=48)
        @test_throws ArgumentError surface_result(w)
        vertices, ids = w.verts, w.indices
        for threshold in T[-2, -0.75, 0.25, 0]
            fill!(level, threshold)
            @test update!(w, field; threshold=level) === w
            @test vertices === w.verts && ids === w.indices
            expected = extract(field; options..., threshold)
            @test Array(w.counts) == [1, length(expected.verts), length(expected.indices)÷width]
            result = surface_result(w)
            @test Array(result.verts) == Array(expected.verts)
            @test Array(result.indices) == Array(expected.indices)
            @test all(iszero, Array(w.verts)[length(result.verts)+1:end])
        end

        # A failed second update is the identity on the previous output.
        # Subsequent reclassification must not change either taped entry.
        baseline, tape = Tape(), Tape()
        expected = extract(field; options..., tape=baseline)
        update!(w, field; threshold=level, tape)
        old_points, old_ids = Array(w.verts), Array(w.indices)
        update!(w, dense; tape)
        large = extract(dense; options...)
        @test Array(w.counts) == [-1, length(large.verts), length(large.indices)÷width]
        @test_throws ArgumentError surface_result(w)
        @test Array(w.verts) == old_points && Array(w.indices) == old_ids
        fill!(level, T(NaN))
        update!(w, field; threshold=level)
        @test Array(w.counts) == [0, 0, 0]
        @test_throws ArgumentError surface_result(w)
        fill!(field, T(Inf))
        update!(w, field)
        @test Array(w.counts) == [0, 0, 0]
        @test Array(w.verts) == old_points && Array(w.indices) == old_ids
        copyto!(field, initial)
        fill!(level, -T(0.75))
        update!(w, field; threshold=level)
        @test length(surface_result(w).verts) < length(expected.verts)

        seed = V(1, -2, 3)
        backward!(tape, w.verts; seed)
        backward!(baseline, expected.verts; seed)
        @test Array(gradient(tape, field)) ≈ Array(gradient(baseline, field))
        @test all(iszero, Array(gradient(tape, dense)))
        velocity = Array(jvp(tape, w.verts, field=>one(T)))
        n = length(expected.verts)
        @test velocity[1:n] ≈ Array(jvp(baseline, expected.verts, field=>one(T)))
        @test all(iszero, velocity[n+1:end])
        @test all(iszero, Array(jvp(tape, w.verts, dense=>one(T))))

        # Check each capacity independently, including an exact fit.
        m = length(expected.indices) ÷ width
        for (nv, nf) in ((n-1, m), (n, m-1), (n, m))
            bounded = IsoSurfaceWorkspace(prepare, field; options..., max_vertices=nv, max_faces=nf)
            update!(bounded, field)
            @test Array(bounded.counts) == [nv == n && nf == m ? 1 : -1, n, m]
        end
        empty = IsoSurfaceWorkspace(prepare, field; options..., max_vertices=0, max_faces=0)
        update!(empty, field; threshold=-2)
        @test Array(empty.counts) == [1, 0, 0]
        @test all(isempty, surface_result(empty))
        update!(empty, field)
        @test Array(empty.counts) == [-1, n, m]

        @test_throws DimensionMismatch update!(w, dense; threshold=to(T[0, 1]))
        @test_throws DimensionMismatch update!(w, to(ones(T, 8, 9, 9)))
        @test_throws ArgumentError update!(w, field; threshold=NaN)
        @test_throws ArgumentError update!(w, field; threshold=to(Int32[0]))
        @test_throws ArgumentError update!(w, field; threshold=view(reinterpret(T, w.verts), 1:1))
        @test_throws ArgumentError IsoSurfaceWorkspace(prepare, field; max_vertices=-1, max_faces=0)
    end
end

function test_isosurface(to)
    for (name, prepare, extract, update!) in (
        ("Surface Nets", IsoSurfaceNets, surface_nets, surface_nets!),
        ("Marching Cubes", IsoSurfaceMarchingCubes, marching_cubes, marching_cubes!),
    )
        @testset "$name ($T)" for T in (Float32, Float64)
            test_iso_sphere(to, T, extract)
            test_iso_planes(to, T, prepare, extract, update!)
            test_iso_differentials(to, T, prepare, extract, update!)
            test_iso_reuse(to, T, prepare, extract, update!)
            test_iso_workspace(to, T, prepare, extract, update!)
            extract === marching_cubes && test_mc_boundary(to, T)
        end
    end
end
