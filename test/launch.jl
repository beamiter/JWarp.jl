@kernel function prepared_affine!(x, scale, shift, y)
    i = @index(Global, Linear)
    @inbounds y[i] = scale*x[i]+shift
end

@kernel function prepared_indices!(x)
    i, j = @index(Global, NTuple)
    @inbounds x[i, j] = i+10j
end

function test_launch(to)
    @testset "Prepared launch on $to" begin
        x = to(Float32[1, 2, 3])
        y = to(zeros(Float32, 3))
        cmd = launch!(prepared_affine!; dim=3, inputs=(x, 2.0f0, 0.5f0), outputs=(y,), record_cmd=true)
        @test cmd isa Launch
        @test Array(y) == [0, 0, 0]
        @test launch!(cmd; sync=true) === (y,)
        @test Array(y) == [2.5, 4.5, 6.5]
        @test set_param!(cmd, 2, -1.0f0) === cmd
        z = to(zeros(Float32, 3))
        @test set_param!(cmd, 4, z) === cmd
        @test set_params!(cmd; dim=2) === cmd
        @test launch!(cmd) === (z,)
        @test Array(z) == [-0.5, -1.5, 0]
        @test Array(y) == [2.5, 4.5, 6.5]
        fill!(x, 1.0f0)
        launch!(cmd)
        @test Array(z) == [-0.5, -0.5, 0]
        @test_throws BoundsError set_param!(cmd, 0, x)
        @test_throws BoundsError set_param!(cmd, 5, y)
        @test_throws ArgumentError set_param!(cmd, 1, to(Int32[1, 2, 3]))
        @test_throws ArgumentError set_param!(cmd, 2, Float64(3))
        @test_throws ArgumentError set_params!(cmd; dim=1, inputs=(x,), outputs=())
        @test_throws ArgumentError set_params!(cmd; dim=-1)
        @test_throws DimensionMismatch set_params!(cmd; dim=(3, 1))
        @test cmd.dim == (2,) && cmd.inputs == (x, -1.0f0, 0.5f0) && cmd.outputs == (z,)
        set_params!(cmd; dim=3, inputs=(y, 2.0f0, 0.0f0))
        launch!(cmd)
        @test Array(z) == [5, 9, 13]
        set_params!(cmd; dim=0)
        fill!(z, 1.0f0)
        t = Tape()
        launch!(cmd; tape=t, sync=true)
        @test length(t) == 0
        @test Array(z) == [1, 1, 1]
        @test occursin("dim=(0,)", sprint(show, cmd))
        @test_throws ArgumentError Launch(prepared_affine!; dim=3, inputs=(1, 2, 3))
        m = to(zeros(Int32, 17, 5))
        grid = Launch(prepared_indices!; dim=(0, 5), outputs=(m,), workgroupsize=(4, 4))
        @test_throws OverflowError set_params!(grid; dim=(typemax(Int), 2))
        set_params!(grid; dim=size(m))
        launch!(grid)
        @test Array(m) == [i+10j for i in 1:17, j in 1:5]
    end
end
