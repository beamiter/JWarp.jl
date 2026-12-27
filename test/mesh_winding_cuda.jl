@testset "Refit winding moments inside a CUDA graph" begin
    vertices, faces = _winding_sheet(Float32, 9)
    m = Mesh(CUDA.CuArray(vertices), faces; support_winding_number=true)
    storage = m.winding
    probes = CUDA.CuArray([Vec3f(0,0,z) for z in (-8, -4, 4, 8)])
    thresholds = CUDA.zeros(Float32, length(probes))
    out = similar(probes, NTuple{5,Float32})
    function sample_sheet!()
        refit!(m; workgroupsize=64)
        launch!(_sample_winding!, out, m, probes, nothing, thresholds)
    end
    refit!(m; stream=CUDA.CuStream(), sync=true)
    sample_sheet!()
    CUDA.synchronize()
    exec = CUDA.instantiate(CUDA.capture(sample_sheet!))
    for scale in (0.25f0, 0.75f0, -0.5f0, 1.0f0)
        copyto!(m.points, [Vec3f(scale*p.x, abs(scale)*p.y, p.z) for p in vertices])
        CUDA.launch(exec)
        results = Array(out)
        @test m.winding === storage
        for (z, (w, error, exact, tighter, s)) in zip((-8, -4, 4, 8), results)
            expected = -sign(scale)*atan(scale^2/(z*sqrt(z^2+2scale^2)))/pi
            @test exact ≈ expected atol=8eps(Float32)
            @test abs(w-expected) <= error + 16eps(Float32)
            @test tighter ≈ expected atol=5e-6
            @test s == -sign(expected)
        end
    end
end
