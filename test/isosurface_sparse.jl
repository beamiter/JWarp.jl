const SPARSE_CELL_OFFSETS = (
    (0,0,0), (1,0,0), (1,1,0), (0,1,0), (0,0,1), (1,0,1), (1,1,1), (0,1,1),
)

function test_corner_ownership(to, ::Type{T}) where {T}
    V = Vec3{T}
    cells = [(1, 0, 0), (0, 0, 0)]
    as_matrix = Int32[1 0 0; 0 0 0]
    grid = SparseCellGrid(to(cells); precision=T)
    matrix_grid = SparseCellGrid(to(as_matrix); precision=T)
    @test length(grid) == 2 && volume_voxel_count(grid.corners) == 12
    xyz = Array(volume_voxels(grid.corners))
    @test xyz == [(i,j,k) for i in 0:2 for j in 0:1 for k in 0:1]
    ids = Array(grid.corner_indices)
    @test Array(matrix_grid.corner_indices) == ids
    @test xyz[ids] == [cell .+ d for cell in cells, d in SPARSE_CELL_OFFSETS]

    values = to(T[p[2]-0.25 for p in xyz[ids]])
    tape = Tape()
    verts, indices = sparse_marching_cubes_from_cells(grid, values; tape)
    @test Array(verts) == [V(x, 0.25, z) for x in 0:2 for z in 0:1]
    @test length(indices) == 12
    @test Array(sparse_marching_cubes_from_cells(to(as_matrix), values).indices) == Array(indices)
    @test Array(sparse_marching_cubes_from_cells(cells, values).verts) == Array(verts)
    backward!(tape, verts; seed=V(0, 1, 0))
    expected = -T[3 3 1 1 3 3 1 1; 3 0 0 1 3 0 0 1]/4
    @test Array(gradient(tape, values)) == expected
    @test Array(jvp(tape, verts, values=>one(T))) == fill(V(0, -1, 0), 6)

    # Signed extremes must not collide in a compact key or cause a dense
    # allocation proportional to their separation.
    lo, hi = Int(typemin(Int32)), Int(typemax(Int32))
    far = SparseCellGrid(to([(lo, -1, 0), (hi-1, 0, 0)]); precision=T)
    coords = Array(volume_voxels(far.corners))
    @test length(coords) == 16 && first(coords)[1] == lo && last(coords)[1] == hi
    for invalid in ([(lo-1, 0, 0)], [(hi, 0, 0)], [cells; cells], fill(cells[1], 10))
        @test_throws ArgumentError SparseCellGrid(to(invalid))
    end
    @test_throws DimensionMismatch SparseCellGrid(to(zeros(Int32, 4, 2)))
    @test_throws ArgumentError SparseCellGrid(to(cells); cell_width=0)
    @test_throws DimensionMismatch sparse_marching_cubes_from_cells(grid, similar(values, 11))
    @test_throws DimensionMismatch sparse_marching_cubes_from_cells(grid, similar(values, 2, 7))
    @test_throws ArgumentError sparse_marching_cubes_from_cells(grid, values; threshold=Inf)
    @test_throws ArgumentError sparse_marching_cubes_from_cells(grid, to(fill(T(NaN), 2, 8)))

    empty_cells = to(NTuple{3,Int32}[])
    data = to(zeros(T, 0, 8))
    reset!(tape)
    vertices, faces = sparse_marching_cubes_from_cells(empty_cells, data; tape)
    @test isempty(vertices) && isempty(faces)
    backward!(tape, vertices; seed=V(1))
    @test isempty(gradient(tape, data))
    @test isempty(jvp(tape, vertices, data=>one(T)))
end

function test_sparse_mc_differentials(to, ::Type{T}) where {T}
    V = Vec3{T}
    rng = Random.Xoshiro(59)
    x = rand(rng, T, 5, 6, 7) .- T(0.5)
    x .+= copysign.(T(0.25), x)
    cells = [(i,j,k) for i in -2:1 for j in 1:5 for k in -3:2]
    origin = V(1, 2, 3)
    basis = matrix_from_cols(V(-1, 0, 0), V(0.5, 2, 0), V(0, 0.5, 3))
    grid = SparseCellGrid(to(cells); precision=T, origin, basis)
    coords = Array(volume_voxels(grid.corners))
    rows = Array(grid.corner_indices)
    sample(data) = [data[i+3,j,k+4] for (i,j,k) in coords]
    unique_values = sample(x)
    packed = to(unique_values)
    repeated = to(unique_values[rows])
    dense = to(x)
    volume = Volume(dense; index_origin=(-2, 1, -3), origin, basis)
    t0, t1, t2 = Tape(), Tape(), Tape()
    ref = marching_cubes(volume; tape=t0)
    sparse = sparse_marching_cubes_from_cells(grid, packed; tape=t1)
    local_values = sparse_marching_cubes_from_cells(grid, repeated; tape=t2)
    @test Array(sparse.verts) ≈ Array(ref.verts)
    @test Array(sparse.verts) == Array(local_values.verts)
    @test Array(sparse.indices) == Array(ref.indices) == Array(local_values.indices)

    seed = to([V(rand(rng, T, 3)) for _ in 1:length(ref.verts)])
    backward!(t0, ref.verts; seed)
    backward!(t1, sparse.verts; seed)
    backward!(t2, local_values.verts; seed)
    adjoint = Array(gradient(t1, packed))
    @test adjoint ≈ sample(Array(gradient(t0, dense)))
    grad2 = Array(gradient(t2, repeated))
    combined = zeros(T, length(coords))
    for k in eachindex(rows)
        combined[rows[k]] += grad2[k]
    end
    @test combined ≈ adjoint
    @test count(!iszero, grad2) == count(!iszero, adjoint)

    direction = rand(rng, T, length(coords)) .- T(0.5)
    velocity = Array(jvp(t1, sparse.verts, packed=>to(direction)))
    @test velocity ≈ Array(jvp(t2, local_values.verts, repeated=>to(direction[rows])))
    h = T === Float32 ? T(2^-8) : T(2^-16)
    plus = sparse_marching_cubes_from_cells(grid, to(unique_values .+ h .* direction))
    minus = sparse_marching_cubes_from_cells(grid, to(unique_values .- h .* direction))
    tol = T === Float32 ? 7e-4 : 3e-9
    @test velocity ≈ (Array(plus.verts) - Array(minus.verts))/(2h) rtol=tol
    @test array_inner(velocity, Array(seed)) ≈ array_inner(adjoint, direction) rtol=tol
end

function test_lipschitz_octree(to, ::Type{T}) where {T}
    V = Vec3{T}
    prototype = to(T[])
    zeros_at(points) = fill!(similar(points, T), zero(T))
    ones_at(points) = fill!(similar(points, T), one(T))
    bad(points) = fill!(similar(points, T), T(Inf))
    root = lipschitz_octree(zeros_at, V(-1), 2, 0; prototype)
    @test root.cell_width == 2 && Array(root.cells) == [(0, 0, 0)]
    leaves, width = lipschitz_octree(zeros_at, V(-1), 2, 2; prototype)
    @test width == T(0.5)
    @test sort(Array(leaves)) == [(i,j,k) for i in 0:3 for j in 0:3 for k in 0:3]
    empty = lipschitz_octree(ones_at, V(-1), 2, 2; prototype, lipschitz_bound=0)
    @test isempty(empty.cells)
    @test_throws ArgumentError lipschitz_octree(zeros_at, V(-1), 2, -1; prototype)
    @test_throws ArgumentError lipschitz_octree(zeros_at, V(-1), 0, 2; prototype)
    @test_throws ArgumentError lipschitz_octree(zeros_at, V(-1), 2, 2; prototype, lipschitz_bound=-1)
    @test_throws ArgumentError lipschitz_octree(bad, V(-1), 2, 2; prototype)
    @test_throws ArgumentError lipschitz_octree(identity, V(-1), 2, 2; prototype)
    @test_throws ArgumentError sparse_marching_cubes(zeros_at, 2, 1, 2; prototype)
    @test_throws ArgumentError sparse_marching_cubes(zeros_at, 2, 3, 4; prototype, upper=V(1, 0, 1))
    result = sparse_marching_cubes(zeros_at, 4, 7, 3; prototype, return_stats=true)
    @test isempty(result.verts) && isempty(result.indices)
    @test result.stats == (; leaf_cells=36, unique_corners=84, field_evaluations=669,
        resolution=8, requested_ncells=(3, 6, 2), culled_cells=476)
    missed = sparse_marching_cubes(ones_at, 17, 15, 11; prototype, lipschitz_bound=0, return_stats=true)
    @test isempty(missed.verts) && isempty(missed.indices)
    @test missed.stats.field_evaluations == 1

    # Compare against a densely sampled sphere. Octree traversal changes
    # the order of cells. Preserve the order of vertices within each face.
    center, radius = V(0.125, -0.0625, 0.1875), T(0.59375)
    sphere(points) = norm.(points .- Ref(center)) .- radius
    axis = range(-one(T), one(T); length=33)
    input = to([norm(V(x,y,z)-center)-radius for x in axis, y in axis, z in axis])
    lower, upper = V(-1), V(1)
    dense = marching_cubes(input; lower, upper)
    sparse = sparse_marching_cubes(sphere, size(input)...; prototype, lower, upper, return_stats=true)
    @test sparse.stats.field_evaluations < length(input)
    @test Array(sparse.verts) ≈ Array(dense.verts)
    sorted(ids) = sort!(collect(reinterpret(NTuple{3,Int32}, Array(ids))))
    @test sorted(sparse.indices) == sorted(dense.indices)
    edges = iso_incidence(Array(sparse.verts), Array(sparse.indices), 3)
    @test all(==(2), values(edges))
    @test length(sparse.verts)-length(edges)+length(sparse.indices)÷3 == 2
end

function test_octree_tape(to, ::Type{T}) where {T}
    V = Vec3{T}
    input = to(T[j-4.25 for i in 1:9, j in 1:9, k in 1:9])
    volume = Volume(input)
    evaluate(points) = batch_volume_sample!(similar(points, T), volume, points)
    tape = Tape()
    sparse = record!(tape) do
        sparse_marching_cubes(evaluate, 9, 9, 9; prototype=input)
    end
    # Only the final sample batch and the interpolation carry derivatives.
    @test length(tape) == 2
    baseline = Tape()
    dense = marching_cubes(input; tape=baseline)
    @test Array(sparse.verts) == Array(dense.verts)
    backward!(tape, sparse.verts; seed=V(0, 1, 0))
    backward!(baseline, dense.verts; seed=V(0, 1, 0))
    @test Array(gradient(tape, input)) == Array(gradient(baseline, input))
    @test Array(jvp(tape, sparse.verts, input=>one(T))) == fill(V(0, -1, 0), length(dense.verts))
end

function test_isosurface_sparse(to)
    @testset "Sparse Marching Cubes ($T)" for T in (Float32, Float64)
        test_corner_ownership(to, T)
        test_sparse_mc_differentials(to, T)
        test_lipschitz_octree(to, T)
        test_octree_tape(to, T)
    end
end
