function test_iso_cuda(prepare, update!)
    initial = Float32[i-2.25 for i in 1:4, j in 1:5, k in 1:6]
    field = CUDA.CuArray(initial)
    plan = prepare(field)
    points = similar(field, Vec3f, length(plan))
    valid = similar(field, Int32, 1)
    checked!() = update!(points, plan, field; check=valid)
    checked!()
    @test all(p -> p.x == 1.25f0, Array(points))
    exec = CUDA.instantiate(CUDA.capture(checked!))
    for shift in (0.125f0, -0.5f0)
        copyto!(field, initial .+ shift)
        CUDA.launch(exec)
        @test only(Array(valid)) == 1
        @test all(p -> p.x == 1.25f0-shift, Array(points))
    end
    before = Array(points)
    fill!(field, 1.0f0)
    CUDA.launch(exec)
    @test only(Array(valid)) == 0
    @test Array(points) == before
    copyto!(field, initial)
    update!(points, plan, field; stream=CUDA.CuStream(), sync=true)
    @test all(p -> p.x == 1.25f0, Array(points))
    unchecked!() = update!(points, plan, field; check=false)
    unchecked!()
    exec = CUDA.instantiate(CUDA.capture(unchecked!))
    copyto!(field, initial .- 0.25f0)
    CUDA.launch(exec)
    @test all(p -> p.x == 1.5f0, Array(points))
    @test_throws ArgumentError update!(points, plan, initial)
    @test_throws ArgumentError update!(points, plan, field; check=Int32[0])
end

function test_iso_cuda_workspace(prepare, extract, update!, topology)
    # Both the node and cell scans cross the 256^2 threshold and therefore
    # require three levels of partial sums, including a partial final tile.
    dims = (41, 43, 47)
    initial = Float32[i-20.25 for i in 1:dims[1], j in 1:dims[2], k in 1:dims[3]]
    field = CUDA.CuArray(initial)
    level = CUDA.CuArray(Float32[0])
    w = IsoSurfaceWorkspace(prepare, field; max_vertices=3000, max_faces=5000, topology)
    refresh!() = update!(w, field; threshold=level)
    refresh!()
    exec = CUDA.instantiate(CUDA.capture(refresh!))
    width = topology == :quad ? 4 : 3
    sphere = Float32[norm(Vec3f(i-20, j-22, k-24))-8.25f0
                     for i in 1:dims[1], j in 1:dims[2], k in 1:dims[3]]
    for (input, threshold) in ((initial, 0.125f0), (initial, 64.0f0), (sphere, 0.0f0))
        copyto!(field, input)
        fill!(level, threshold)
        CUDA.launch(exec)
        expected = extract(field; threshold, topology)
        @test Array(w.counts) == [1, length(expected.verts), length(expected.indices)÷width]
        result = surface_result(w)
        @test Array(result.verts) == Array(expected.verts)
        @test Array(result.indices) == Array(expected.indices)
    end
    before, ids = Array(w.verts), Array(w.indices)
    copyto!(field, Float32[isodd(sum(Tuple(i))) ? 1 : -1 for i in CartesianIndices(dims)])
    CUDA.launch(exec)
    status, points, faces = Array(w.counts)
    @test status == -1 && points > 3000 && faces > 5000
    @test Array(w.verts) == before && Array(w.indices) == ids
    fill!(level, NaN32)
    CUDA.launch(exec)
    @test Array(w.counts) == [0, 0, 0]
    @test Array(w.verts) == before && Array(w.indices) == ids
    copyto!(field, initial)
    fill!(level, 0.0f0)
    CUDA.launch(exec)
    @test all(p -> p.x == 19.25f0, Array(surface_result(w).verts))
    stream = CUDA.CuStream()
    update!(w, field; threshold=0.25f0, stream)
    @test all(p -> p.x == 19.5f0, Array(surface_result(w; stream).verts))
    @test_throws ArgumentError update!(w, initial)
    @test_throws ArgumentError update!(w, field; threshold=Float32[0])
end

@testset "CUDA isosurface graph replay" begin
    test_iso_cuda(IsoSurfaceNets, surface_nets!)
    test_iso_cuda(IsoSurfaceMarchingCubes, marching_cubes!)
    test_iso_cuda_workspace(IsoSurfaceNets, surface_nets, surface_nets!, :triangle)
    test_iso_cuda_workspace(IsoSurfaceNets, surface_nets, surface_nets!, :quad)
    test_iso_cuda_workspace(IsoSurfaceMarchingCubes, marching_cubes, marching_cubes!, :triangle)
end
