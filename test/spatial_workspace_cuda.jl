function _graph_spatial_rebuild(n, grouped)
    # Force multiple reduction levels and partial runs in the device sort.
    positions = CUDA.CuArray([Vec3f(i,0,0) for i in 1:n])
    labels = grouped ? Int32[i%5 == 0 ? -8 : i%2 for i in 1:n] : nothing
    tree = BVH(positions,positions; groups=labels, builder=:morton)
    grid = HashGrid(positions,1; dims=(n,1,1))
    w, scratch = BVHRebuildWorkspace(tree), HashGridWorkspace(grid)
    counts = similar(positions,Int32)
    function update!()
        rebuild!(tree,w,positions,positions; check=false)
        rebuild!(grid,scratch,positions)
        count_neighbors!(counts,grid,positions,1)
    end
    update!()
    CUDA.synchronize()
    exec = CUDA.instantiate(CUDA.capture(update!))
    for k in (3,51,190)
        points = [Vec3f(mod(i+k,n)-k,0,0) for i in 1:n]
        copyto!(positions,points)
        CUDA.launch(exec)
        @test Array(w.status) == [0]
        expected = BVH(points,points; builder=:morton, groups=labels)
        @test Array(tree.nodes) == expected.nodes
        @test Array(counts) == [mod(i+k,n) in (0,n-1) ? 1 : 2 for i in 1:n]
        # An invalid frame must leave the complete BVH untouched while
        # a nonfinite hash-grid point is excluded from all neighborhoods.
        points[k] = Vec3f(NaN)
        copyto!(positions,points)
        CUDA.launch(exec)
        @test Array(w.status) == [1]
        @test Array(tree.nodes) == expected.nodes
        @test Array(counts)[k] == 0
    end
end

@testset "Device spatial rebuild in a CUDA graph" begin
    _graph_spatial_rebuild(16513,false)
    _graph_spatial_rebuild(1025,true)
    vertices, faces = _winding_sheet(Float32, 13)
    m = Mesh(CUDA.CuArray(vertices), faces; builder=:morton, support_winding_number=true)
    w = BVHRebuildWorkspace(m)
    rebuild!(m,w; stream=CUDA.CuStream(), sync=true)
    update!() = rebuild!(m,w; check=false)
    update!()
    CUDA.synchronize()
    exec = CUDA.instantiate(CUDA.capture(update!))
    for scale in (2.0f0, -0.5f0, 1.0f0)
        points = [Vec3f(scale*v.x,v.y,0) for v in vertices]
        copyto!(m.points,points)
        CUDA.launch(exec)
        @test Array(w.status) == [0]
        nodes, moments = Array(m.bvh.nodes), Array(m.winding)
        ref = Mesh(CUDA.CuArray(points), faces; builder=:morton, support_winding_number=true)
        @test Array(ref.bvh.nodes) == nodes
        @test Array(ref.winding) == moments
        points[1] = Vec3f(NaN)
        copyto!(m.points,points)
        CUDA.launch(exec)
        @test Array(w.status) == [2]
        @test Array(m.bvh.nodes) == nodes && Array(m.winding) == moments
    end
end
