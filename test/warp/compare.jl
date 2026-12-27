# Optional live cross-language tests. No Python dependencies are loaded by
# JWarp itself. Use PYTHON=/path/to/python and optionally pass --cuda, --ad.
using Test, JWarp
import Random
include("textures.jl")
include("kinematics.jl")
include("winding.jl")
include("sparse_batches.jl")
include("linear_operator.jl")
include("sparse_buffers.jl")
include("sparse_reblock.jl")
include("fsai.jl")
include("isosurface.jl")
include("volume_transfer.jl")
include("volume_workspace.jl")
include("array_copy.jl")
include("jets.jl")
include("newton.jl")
include("tile_factors.jl")
include("fem_quadratic.jl")

@kernel function pose_table!(out, a, b, angles)
    i = @index(Global, Linear)
    @inbounds begin
        u, v = a[i], b[i]
        q = quat_from_axis_angle(normalize(v), angles[i])
        r = quat_rpy(u.x, u.y, u.z)
        t = Transform(v, q)
        rotated = quat_rotate(q, u)
        twist = spatial_cross(SpatialVector(u, v), SpatialVector(v, rotated))
        vectors = (rotated, quat_rotate_inv(q, u), transform_point(t, u), transform_point(inv(t), u),
            quat_rotate(quat_slerp(r, q, 0.4f0), v), quat_to_matrix(q)*u,
            spatial_top(twist), spatial_bottom(twist))
        for j in 1:8, k in 1:3
            out[3*(j-1)+k, i] = vectors[j][k]
        end
        out[25, i] = dot(u, v)
        out[26, i] = norm(u)
        m = quat_to_matrix(q)*diag(Vec3f(2.5, 1.25, -0.75))*quat_to_matrix(r)
        _, sigma, _ = svd3(m)
        orthogonal, upper = qr3(m)
        reconstructed = orthogonal*upper*u
        for k in 1:3
            out[26+k, i] = sigma[k]
            out[29+k, i] = reconstructed[k]
        end
        motion = SpatialVector(u, v)
        force = SpatialVector(v, rotated)
        mapped_motion = transform_twist(t, motion)
        mapped_force = transform_wrench(t, force)
        dual = spatial_cross_dual(motion, force)
        for k in 1:6
            out[32+k, i] = mapped_motion[k]
            out[38+k, i] = mapped_force[k]
            out[44+k, i] = dual[k]
        end
        velocity = velocity_at_point(motion, rotated)
        aligned = quat_rotate(quat_between_vectors(u, v), u)
        euler = quat_to_euler(quat_from_euler(u, 2, 0, 1), 2, 0, 1)
        for k in 1:3
            out[50+k, i] = velocity[k]
            out[53+k, i] = aligned[k]
            out[56+k, i] = euler[k]
        end
        out[60, i] = spatial_dot(motion, force)
        out[61, i] = quat_twist_angle_signed(normalize(u), q)
    end
end

@kernel function sample_table!(words, samples, cdf)
    i = @index(Global, Linear)
    rng = rand_init(123, i-1)
    @inbounds begin
        words[1, i] = randu(rng)
        words[2, i] = reinterpret(UInt32, randi(rng))
        words[3, i] = UInt32(7+randi(rng, -7, 9))
        samples[1, i] = randf(rng)
        samples[2, i] = randf(rng, -0.75f0, 4.25f0)
        samples[3, i] = randn(rng)
        tri = sample_triangle(rng)
        disk = sample_unit_disk(rng)
        surf = sample_unit_sphere_surface(rng)
        ball = sample_unit_sphere(rng)
        hemi = sample_unit_hemisphere(rng)
        cube = sample_unit_cube(rng)
        square = sample_unit_square(rng)
        ring = sample_unit_ring(rng)
        cap = sample_unit_hemisphere_surface(rng)
        words[4, i] = UInt32(sample_cdf(rng, cdf))
        words[5, i] = randu(rng, 5, 91)
        for k in 1:2
            samples[3+k, i] = tri[k]
            samples[5+k, i] = disk[k]
            samples[19+k, i] = square[k]
            samples[21+k, i] = ring[k]
        end
        for k in 1:3
            samples[7+k, i] = surf[k]
            samples[10+k, i] = ball[k]
            samples[13+k, i] = hemi[k]
            samples[16+k, i] = cube[k]
            samples[23+k, i] = cap[k]
        end
    end
end

@kernel function query_table!(out, mesh, grid, points)
    i = @index(Global, Linear)
    @inbounds begin
        p = points[i]
        near = mesh_query_point(mesh, p, 10.0f0)
        if near.result
            closest = mesh_eval_position(mesh, near.face, near.u, near.v)
            out[1, i] = near.sign
            for k in 1:3
                out[1+k, i] = closest[k]
            end
        end
        ray = mesh_query_ray(mesh, Vec3f(p.x, p.y, 2), Vec3f(0, 0, -1.5), 10.0f0)
        if ray.result
            out[5, i] = ray.face
            out[6, i] = ray.t
            out[7, i] = ray.u
            out[8, i] = ray.v
            out[9, i] = ray.sign
            for k in 1:3
                out[9+k, i] = ray.normal[k]
            end
        end
        count = 0
        for j in hash_grid_query(grid, p, 0.25f0)
            if j != i && norm(points[j]-p) <= 0.25f0
                count += 1
            end
        end
        out[13, i] = count
        out[14, i] = mesh_query_point_sign_parity(mesh, p, 10.0f0, 5).sign
        out[15, i] = mesh_query_point_sign_normal(mesh, p, 10.0f0).sign
        out[16, i] = mesh_query_point_sign_winding_number(mesh, p, 10.0f0).sign
        far = mesh_query_furthest_point_no_sign(mesh, p, 0.0f0)
        vertex = mesh_eval_position(mesh, far.face, far.u, far.v)
        for k in 1:3
            out[16+k, i] = vertex[k]
        end
        out[20, i] = mesh_query_ray_count_intersections(mesh, p, Vec3f(0.13, 0.2, 0.7))
    end
end

@kernel function field_table!(out, volume, v)
    i = @index(Global, Linear)
    @inbounds begin
        p = v[i] * 5.0f0 + Vec3f(3.5)
        i == 1 && (p = Vec3f(-0.5, 2, 3))
        i == 2 && (p = Vec3f(0.5, 2, 3))
        value, grad = volume_sample_grad(volume, p, VOLUME_LINEAR)
        world = volume_index_to_world(volume, p)
        index = volume_world_to_index(volume, world)
        direction = volume_index_to_world_dir(volume, p)
        out[1, i] = value
        out[2, i] = volume_sample(volume, p, VOLUME_CLOSEST)
        out[3, i] = volume_lookup(volume, (i-1)%8, ((i-1)÷8)%8, 2)
        for k in 1:3
            out[3+k, i] = grad[k]
            out[6+k, i] = world[k]
            out[9+k, i] = index[k]
            out[12+k, i] = direction[k]
        end
    end
end

@kernel function grouped_queries!(out, depth, mesh, tree, points)
    i = @index(Global, Linear)
    @inbounds begin
        group = (i-1)%3
        root = mesh_get_group_root(mesh, group)
        p = points[i]
        out[1, i] = root != -1
        if root != -1
            o, d = Vec3f(p.x, p.y, 3), Vec3f(0, 0, -1)
            hit = mesh_query_ray(mesh, o, d, 10.0f0, root)
            if hit.result
                out[2, i] = hit.face
                depth[i] = hit.t
            end
            out[3, i] = mesh_query_ray_count_intersections(mesh, o, d, root)
            out[4, i] = mesh_query_ray_anyhit(mesh, o, d, 2.25f0, root)
        end
        boxroot = bvh_get_group_root(tree, group)
        out[5, i] = boxroot != -1
        if boxroot != -1
            mask = Int32(0)
            for id in bvh_query_aabb(tree, p-Vec3f(0.8), p+Vec3f(0.8), boxroot)
                mask |= Int32(1) << (id-1)
            end
            out[6, i] = mask
        end
    end
end

function group_results(to, points, vertices, indices)
    # Interleave two overlapping tetrahedra and include queries for an
    # absent label. Root numbers depend on the implementation.
    p = to([vertices; 2.0f0 .* vertices])
    ids = to(Int32[q+offset for f in eachcol(reshape(indices, 3, 4)) for offset in (0, 4) for q in f])
    groups = to(repeat(Int32[0, 1], 4))
    mesh = Mesh(p, ids; index_base=0, groups)
    tree = BVH(p, p; groups)
    grouped = to(zeros(Int32, 6, length(points)))
    group_depth = to(zeros(Float32, length(points)))
    launch!(grouped_queries!, grouped, group_depth, mesh, tree, points; ndrange=length(points))
    return (; grouped, group_depth)
end

@kernel function intersection_table!(out, x, v, accel)
    i = @index(Global, Linear)
    @inbounds begin
        a, b, c = Vec3f(0), Vec3f(1, 0, 0), Vec3f(0, 1, 0)
        lo, hi = Vec3f(-0.25, 0, -0.125), Vec3f(0.25, 0.25, 0.5)
        p, q, r = x[i], v[i], accel[i]
        if (i-1)%5==0
            p, q, r = Vec3f(p.x, p.y, 0), Vec3f(q.x, q.y, 0), Vec3f(r.x, r.y, 0)
        end
        out[1, i] = intersect_aabb_aabb(min.(p, q), max.(p, q), lo, hi)
        out[2, i] = intersect_seg_aabb(p, q, lo, hi)
        out[3, i] = intersect_tri_aabb(p, q, r, lo, hi)
        out[4, i] = intersect_seg_tri(p, q, a, b, c)
        out[5, i] = intersect_tri_tri(a, b, c, p, q, r)
        out[6, i] = intersect_tri_tri_self(a, b, c, a, p, q, (1, 2, 3), (1, 4, 5))
        out[7, i] = intersect_tri_tri_self(a, b, c, a, b, p, (1, 2, 3), (1, 2, 4))
        w = Vec3f(0.25, 0.25, Float32((i-1)%7-3)*1.0f-6)
        out[8, i] = intersect_seg_tri(w, w, a, b, c)
        out[9, i] = intersect_seg_tri(w, w, a, b, c, 1.0f-6)
    end
end

@kernel function squared_energy!(e, x)
    i = @index(Global, Linear)
    @inbounds e[i] = 0.5f0*dot(x[i], x[i])
end

function make_inputs(folder, n)
    rng = Random.Xoshiro(12345)
    vectors() = [Vec3f(rand(rng, Float32), rand(rng, Float32), rand(rng, Float32)) for _ in 1:n]
    x = [v*1.6f0-Vec3f(0.35) for v in vectors()]
    v = [v*2.0f0-Vec3f(1) for v in vectors()]
    a = [v*3.0f0-Vec3f(1.5) for v in vectors()]
    angles = 5.0f0 .* rand(rng, Float32, n) .- 2.5f0
    vertices = [Vec3f(0), Vec3f(1, 0, 0), Vec3f(0, 1, 0), Vec3f(0, 0, 1)]
    indices = Int32[0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3]
    nodes = [Vec3f(0), Vec3f(1.5, 0, 0), Vec3f(0.2, 0.9, 0), Vec3f(0.1, -0.1, 1.1),
        Vec3f(0.1, 0.25, -0.75)]
    triangles = NTuple{3,Int32}[(0, 1, 3), (1, 2, 3), (0, 2, 4), (0, 4, 1)]
    tetrahedra = NTuple{4,Int32}[(0, 1, 2, 3), (0, 2, 1, 4)]
    # Dyadic fractions keep interpolation weights representable with CUDA
    # texture hardware's limited fractional precision.
    texcoords = [Vec3f(rand(rng, -23:83, 3))/64 for _ in 1:n]
    levels = Float32.(rand(rng, -2:10, n)) ./ 4
    fixtures = (; x, v, a, angles, vertices, indices, nodes, triangles, tetrahedra, texcoords, levels)
    for (name, data) in pairs(fixtures)
        write(joinpath(folder, String(name)), data)
    end
    return values(fixtures)
end

function reference(folder, name, T, dims...)
    open(joinpath(folder, name)) do io
        values = read!(io, Array{T}(undef, dims))
        eof(io) || error("unexpected shape for reference array $name")
        return values
    end
end

function array_results(to::F, angles) where {F}
    n = length(angles)
    ids = Int32.(1:n)
    keys = Int32[mod(47i + 13, 19) - 9 for i in ids]
    data = to(keys)
    prefix = similar(data)
    array_ops = Int32[]
    for inclusive in (true, false)
        array_scan!(prefix, data; inclusive)
        append!(array_ops, Array(prefix))
    end
    k, v = copy(data), to(copy(ids))
    segmented_sort_pairs!(k, v, Int32[1, 32, 115, n+1])
    append!(array_ops, Array(k), Array(v))
    k, v = copy(data), to(copy(ids))
    sort_pairs!(k, v)
    append!(array_ops, Array(k), Array(v))
    values, counts, runs = similar(k), similar(k), similar(k, 1)
    runlength_encode!(values, counts, runs, k)
    len = only(Array(runs))
    append!(array_ops, Array(values)[1:len], Array(counts)[1:len], Int32[len])
    reductions = Float32[array_sum(angles), array_inner(angles, angles)]
    return array_ops, reductions
end

function index_results(to, angles)
    n = length(angles)
    first = IndexPlan(n, to(Int32[mod(13i + 1, 83) for i in 1:n]); index_base=0)
    second = IndexPlan(31, to(Int32[mod(5i + 2, 31) for i in 1:n]); index_base=0)
    selected, scattered = similar(angles), to(zeros(Float32, 31))
    tape = Tape()
    array_gather!(selected, angles, first; tape)
    array_scatter_add!(scattered, selected, second; tape)
    backward!(tape, scattered; seed=to(Float32[mod(3i, 7)-3 for i in 1:31]))
    return (; selected, scattered, dindexed=gradient(tape, angles))
end

function sparse_volume_results(to, positions)
    ties = [Vec3f(i-3.5, 4i, 0) for i in 0:7]
    points = vcat(Array(positions), ties)
    origin, voxel_size = Vec3f(0.5, -1, 0), Vec3f(0.5, 1, 2)
    world = to([cw_mul(x, voxel_size)+origin for x in points])
    mask = to(Int32[mod(i-1, 4) for i in eachindex(points)])
    active = IndexVolume(world; origin, voxel_size, point_mask=mask)
    active_voxels = reshape(reinterpret(Int32, Array(volume_voxels(active))), 3, :)
    coords = [(x, y, z) for x in -2:2 for y in -2:2 for z in -2:2 if !iszero(mod(x+y+z, 3))]
    topology = IndexVolume(to(vcat(reverse(coords), coords[1:19])))
    @assert Array(volume_voxels(topology)) == coords
    data = to(Float32[(x*y*z+4x-2y+z)/8 for (x, y, z) in coords])
    bg = to(Float32[0.125])
    field = volume_field(topology, data; background=bg)
    points = positions .* 1.75f0
    fields = similar(points, Float32)
    field_gradients = similar(points)
    tape = Tape()
    batch_volume_sample!(fields, field, points; gradients=field_gradients, tape)
    backward!(tape, fields=>0.25f0, field_gradients=>Vec3f(0.25, -0.375, 0.5))
    return (; active_voxels, fields, field_gradients, dfield_points=gradient(tape, points),
        dfield=gradient(tape, data), dbackground=gradient(tape, bg))
end

function projection_results(mesh, points, v)
    origins = map(x -> Vec3f(x.x, x.y, 2), points)
    directions = map(d -> Vec3f(d.x*0.125f0, d.y*0.125f0, -1.5f0), v)
    distances, depth = similar(points, Float32), similar(points, Float32)
    uv, normals = similar(points, Vec2f), similar(points)
    trace = Tape()
    record!(trace) do
        batch_mesh_distances!(distances, mesh, points; max_dist=10)
        batch_mesh_rays!(depth, mesh, origins, directions; uv, normals, max_t=10)
    end
    backward!(trace, distances=>1.0f0, depth=>0.75f0, uv=>Vec2f(0.125, -0.5))
    return (; distances, depth, uv, normals, dpoints=gradient(trace, points),
        dorigins=gradient(trace, origins), ddirs=gradient(trace, directions))
end

function fem_results(to, nodes, cells)
    space = P1Space(nodes, cells; index_base=0)
    volume = fem_assemble(space; diffusion=1.25, mass=0.75)
    surface = fem_assemble(fem_boundary(space); diffusion=0, mass=1)
    tensor = matrix_from_rows(Vec3f(2, 0.25, -0.5), Vec3f(0.5, 1, 0), Vec3f(0, -0.25, 3))
    anisotropic = fem_assemble(space; diffusion=tensor)
    # Compare every matrix entry in global node order, independent of
    # implementation-specific sparsity and ordering of stored zeros.
    n = length(nodes)
    basis = [to(Float32[i == j for i in 1:n]) for j in 1:n]
    return map((volume, surface, anisotropic)) do matrix
        hcat((Array(matrix*e) for e in basis)...)
    end
end

function run_cases(to::F, inputs::I; ad=false) where {F,I<:Tuple}
    x, v, a, angles, vertices, indices, nodes, triangles, tetrahedra, texcoords, levels = map(to, inputs)
    n = length(x)
    poses = to(zeros(Float32, 61, n))
    launch!(pose_table!, poses, x, v, angles; ndrange=n)
    words = to(zeros(UInt32, 5, n))
    samples = to(zeros(Float32, 26, n))
    launch!(sample_table!, words, samples, to(Float32[0.1, 0.3, 0.9, 1]); ndrange=n)
    intersections = to(zeros(Int32, 9, n))
    launch!(intersection_table!, intersections, x, v, a; ndrange=n)
    geometry = to(zeros(Float32, 20, n))
    mesh = Mesh(vertices, indices; index_base=0)
    grid = HashGrid(x, 0.25f0; dims=(8, 8, 8))
    launch!(query_table!, geometry, mesh, grid, x; ndrange=n)
    groups = group_results(to, x, inputs[5], inputs[6])
    winding = winding_results(to, v)
    data = Float32[(8i+4j-16k+2i*j-j*k)/32 for i in 0:7, j in 0:7, k in 0:7]
    field = Volume(to(data); origin=Vec3f(1, -0.75, 2), voxel_size=Vec3f(0.5, 0.75, 1.25),
        background=-2.0f0)
    volume = to(zeros(Float32, 15, n))
    launch!(field_table!, volume, field, v; ndrange=n)
    sparse_fields = sparse_volume_results(to, a)
    nets = isosurface_results(to)
    transfers = volume_transfer_results(to)
    rebuilds = volume_workspace_results(to)
    copies = copy_view_results(to, n)
    motion = articulation_results(to, x, v, a, angles)
    jet_stats = jet_results(to, x, v, angles)
    newton_stats = newton_results(to, x, v, angles)
    tiles = tile_factor_results(to)
    projections = projection_results(mesh, x, v)
    array_ops, reductions = array_results(to, angles)
    indexed = index_results(to, angles)
    rows, cols = [1:n; 2:n; 1:(n-1)], [1:n; 1:(n-1); 2:n]
    matrix = bsr_from_triplets(
        n, n, to(Int32.(rows)), to(Int32.(cols)), to([fill(4.0f0, n); fill(-1.0f0, 2n-2)]),
    )
    sparse_mv, sparse_mm_mv = matrix*angles, (matrix*matrix)*angles
    batches = sparse_batch_results(to, matrix, angles)
    buffers = sparse_buffer_results(to)
    reblocked = sparse_reblock_results(to)
    inverse = fsai_results(to)
    triangle_form, edge_mass, triangle_tensor = fem_results(to, nodes, triangles)
    tetrahedron_form, face_mass, tetrahedron_tensor = fem_results(to, nodes, tetrahedra)
    sampled = texture_results(to, texcoords, levels)
    adam, sgd = copy(angles), copy(angles)
    alternate = samples[1, :]
    for solver in (Adam(adam; lr=0.01), SGD(sgd; lr=0.01, momentum=0.8, weight_decay=0.05, nesterov=true))
        for i in 1:7
            step!(solver, isodd(i) ? angles : alternate)
        end
    end
    loss, energy = to(zeros(Float32, 1)), to(zeros(Float32, n))
    tape = ad ? Tape(checkpoint_interval=2) : nothing
    for _ in 1:5
        integrate_particles!(x, v, a, 0.125f0; tape)
    end
    launch!(squared_energy!, energy, x; tape)
    array_sum!(loss, energy; tape, sync=true)
    result = (;
        poses,
        words,
        samples,
        geometry,
        intersections,
        groups...,
        winding...,
        motion...,
        jet_stats...,
        newton_stats...,
        tiles...,
        volume,
        sparse_fields...,
        nets...,
        transfers...,
        rebuilds...,
        copies...,
        projections...,
        array_ops,
        reductions,
        indexed...,
        sparse_mv,
        sparse_mm_mv,
        batches...,
        operator_results(to, angles)...,
        buffers...,
        reblocked...,
        inverse...,
        triangle_form,
        edge_mass,
        tetrahedron_form,
        face_mass,
        triangle_tensor,
        tetrahedron_tensor,
        fem_quadratic_results(to)...,
        sampled...,
        adam,
        sgd,
        x_final=x,
        v_final=v,
        loss,
    )
    if ad
        backward!(tape, loss)
        return merge(result, (; dx=gradient(tape, x), dv=gradient(tape, v), da=gradient(tape, a)))
    end
    return result
end

function compare(folder, result)
    @testset "NVIDIA Warp parity" begin
        for (name, device_array) in pairs(result)
            @testset "$name" begin
                data = Array(device_array)
                ref = reference(folder, String(name), eltype(data), size(data)...)
                if eltype(data) <: Integer
                    @test data == ref
                elseif name in (:solve_relative, :operator_relative)
                    periodic = name == :operator_relative
                    key = periodic ? :operator_solve : :solve_batch
                    x = result[key]
                    other = reference(folder, String(key), eltype(x), size(x)...)
                    angles = reference(folder, "angles", Float32, size(x, 1))
                    @testset "JWarp" begin
                        check_relative_residuals(angles, x, data; periodic)
                    end
                    @testset "Warp" begin
                        check_relative_residuals(angles, other, ref; periodic)
                    end
                else
                    if name == :geometry
                        # Inside/outside, one-based ray face and neighbor/ray counts.
                        exact = [1, 5, 13, 14, 15, 16, 20]
                        @test data[exact, :] == ref[exact, :]
                        # Warp's floating-point ray orientation can differ from
                        # +/-1 by a few ulps. Check both class and value.
                        @test sign.(data[9, :]) == sign.(ref[9, :])
                    elseif name == :samples
                        @test data[1, :] == ref[1, :]
                    elseif name == :volume
                        @test data[2:3, :] == ref[2:3, :]
                    end
                    diff = maximum(norm, data .- ref)
                    println(rpad(String(name), 23), " max absolute error = ", diff)
                    if name == :textures && isfile(joinpath(folder, "textures_cpu"))
                        cpu = reference(folder, "textures_cpu", eltype(data), size(data)...)
                        # CUDA texture hardware can differ from Warp's own
                        # software interpolator, even for dyadic coordinates.
                        # Require per-component agreement within the measured
                        # hardware gap and the usual tolerance to software.
                        gap = abs.(reinterpret(Float32, ref) .- reinterpret(Float32, cpu))
                        println("Warp texture CPU/CUDA gap = ", maximum(gap))
                        @test all(
                            abs.(reinterpret(Float32, data) .- reinterpret(Float32, ref)) .<=
                            gap .+ 2.0f-5,
                        )
                        @test maximum(gap) <= 1.0f0/128
                        ref = cpu
                        println("Texture error versus Warp CPU = ", maximum(norm, data .- ref))
                    end
                    @test all(isapprox.(data, ref; atol=2.0f-5, rtol=2.0f-5))
                end
            end
        end
    end
end

# Keep both the array constructor and the result shape concrete in the
# temporary-directory closure, including on Julia 1.12.
to_cuda(a) = CUDA.CuArray(a)
function run_comparison(to::F, device::String, ::Val{AD}) where {F,AD}
    mktempdir() do folder
        inputs = make_inputs(folder, 257)
        python = get(ENV, "PYTHON", "python3")
        script = joinpath(@__DIR__, "reference.py")
        run(`$python -B $script $folder $device`)
        compare(folder, run_cases(to, inputs; ad=AD))
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    if "--ad" in ARGS
        import Enzyme
    end
    if "--cuda" in ARGS
        import CUDA
        CUDA.functional() || error("No CUDA device available")
        CUDA.allowscalar(false)
        run_comparison(to_cuda, "cuda:0", Val("--ad" in ARGS))
    else
        run_comparison(identity, "cpu", Val("--ad" in ARGS))
    end
end
