# Recorded SubArray arguments retain a single parent across a checkpoint
# segment, including operations on overlapping views and the whole array.
@kernel function _square_view!(x, scale)
    i = @index(Global, Linear)
    @inbounds x[i] = scale*x[i]*x[i]
end

function _test_enzyme_view_segment(to)
    input = Float32.(range(0.5, 1, length=137))
    x = to(copy(input))
    ia, ib = 1:2:137, 137:-3:1
    a = view(x, ia)
    b = tape_view(x, ib)
    t = Tape(checkpoint_interval=3)
    record!(t) do
        launch!(_square_view!, a, 0.75f0; workgroupsize=32)
        launch!(_square_view!, b, 1.25f0; workgroupsize=32)
        launch!(_square_view!, x, 0.5f0; workgroupsize=32)
    end
    @test tape_bytes(t) == sizeof(x)
    y = copy(input)
    derivative = ones(Float32, length(input))
    for (indices, scale) in ((ia, 0.75f0), (ib, 1.25f0), (eachindex(y), 0.5f0))
        derivative[indices] .*= 2scale .* y[indices]
        y[indices] .= scale .* y[indices].^2
    end
    @test Array(x) ≈ y
    backward!(t, x; seed=to(input))
    @test Array(gradient(t, x)) ≈ input .* derivative
    @test parent(gradient(t, a)) === gradient(t, x)
    direction = zeros(Float32, length(input))
    direction[ia] .= input[ia]
    @test Array(jvp(t, x, a => to(input[ia]))) ≈ direction .* derivative
    @test Array(jvp(t, b, x => 1)) ≈ derivative[ib]
    backward!(t, b; seed=1)
    expected = zeros(Float32, length(input))
    expected[ib] .= derivative[ib]
    @test Array(gradient(t, x)) ≈ expected
    @test_throws ArgumentError backward!(t, b => 1, a => 1)
    @test_throws ArgumentError jvp(t, x, x => 1, a => 1)
    @test Array(x) ≈ y
end

struct _ViewPacket{X,Y}
    points::X
    dest::Y
end
@kernel_struct _ViewPacket

@kernel function _view_energy!(packet)
    i = @index(Global, Linear)
    @inbounds begin
        x = packet.points[i]
        packet.dest[i] = dot(x, x)
    end
end

function _test_enzyme_view_packet(to)
    parents = map(i -> to(Float32.(i:i+9)), (1, 2, 3))
    v = Vec3SoA(map(x -> tape_view(x, 2:2:10), parents)...)
    out = to(zeros(Float32, 5, 3))
    y = tape_view(out, :, 2)
    t = Tape()
    packet = _ViewPacket(v, y)
    launch!(_view_energy!; dim=5, inputs=(packet,), tape=t)
    @test tape_bytes(t) == sum(sizeof, parents) + sizeof(out)
    @test Array(y) == map(length_sq, Array(v))
    backward!(t, y; seed=1)
    @test Array(gradient(t, v)) == 2Array(v)
    @test Array(gradient(t, parents[1])) == [0, 4, 0, 8, 0, 12, 0, 16, 0, 20]
    tangent = jvp(t, out, parents[1] => 1)
    @test Array(tangent) == hcat(zeros(5), 4:4:20, zeros(5))
end

function test_enzyme_views(to)
    @testset "View kernels on $to" begin
        _test_enzyme_view_segment(to)
        _test_enzyme_view_packet(to)
    end
end

test_enzyme_views(identity)
"--cuda" in ARGS && test_enzyme_views(CUDA.CuArray)
