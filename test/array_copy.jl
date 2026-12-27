function _test_copy_windows(to)
    # Copy a window across two axes of a view, then overwrite part of it.
    x0 = reshape(Float32.(1:21), 7, 3)
    y0 = reshape(Float32.(-24:-1), 4, 6)
    x, y = to(copy(x0)), to(copy(y0))
    src = tape_view(x, 7:-2:1, :)
    dest = tape_view(y, :, 2:2:6)
    tape = Tape(checkpoint_interval=5)
    record!(tape) do
        @test array_copy!(dest, src; src_offset=2, dest_offset=3, count=UInt32(7)) === dest
        array_copy!(tape_view(y, 2:4, 4), tape_view(x, 1:3, 2); sync=true)
    end
    @test length(tape) == 2 && tape_bytes(tape) == 0
    src_ids = LinearIndices(x0)
    dest_ids = LinearIndices(y0)
    windows = ((dest_ids[:, 2:2:6][3:9], src_ids[7:-2:1, :][2:8]),
        (dest_ids[2:4, 4], src_ids[1:3, 2]))
    expected = copy(y0)
    for (d, s) in windows
        expected[d] .= x0[s]
    end
    @test Array(y) == expected
    @test Array(x) == x0

    # A contribution already present on x must accumulate. A seed on y
    # reaches its initial value only outside the overwritten windows.
    sx, sy = to(copy(x0)), to(copy(y0))
    backward!(tape, x => sx, y => sy)
    dx, dy = copy(x0), copy(y0)
    for (d, s) in reverse(windows)
        dx[s] .+= dy[d]
        dy[d] .= 0
    end
    @test Array(gradient(tape, x)) == dx
    @test Array(gradient(tape, y)) == dy
    @test Array(jvp(tape, y, x => sx, y => sy)) == expected
    @test Array(sx) == x0 && Array(sy) == y0
    @test Array(y) == expected
end

function _test_copy_layouts(to)
    x, y = to(Float64[3, 4, 5]), to(zeros(Float64, 2, 3))
    tape = Tape()
    array_copy!(y, x; dest_offset=2, count=0, tape)
    @test vec(Array(y)) == [0, 3, 4, 5, 0, 0]
    backward!(tape, y; seed=1)
    @test Array(gradient(tape, x)) == ones(3)
    @test vec(Array(gradient(tape, y))) == [1, 0, 0, 0, 1, 1]
    @test vec(Array(jvp(tape, y, x => 2, y => 1))) == [1, 2, 2, 2, 1, 1]

    reset!(tape)
    empty = to(Float64[])
    array_copy!(y, empty; dest_offset=7, tape)
    backward!(tape, y; seed=1)
    @test isempty(gradient(tape, empty))
    @test Array(gradient(tape, y)) == ones(2, 3)
    @test vec(Array(y)) == [0, 3, 4, 5, 0, 0]

    reset!(tape)
    v = Vec3f(1, -2, 4)
    a = Vec3SoA(to([v, 2v, 3v]))
    b = to(zeros(Vec3f, 4))
    c = Vec3SoA(to(zeros(Vec3f, 2)))
    record!(tape) do
        array_copy!(b, a; dest_offset=2)
        array_copy!(c, b; src_offset=3, count=2)
    end
    @test Array(c) == [2v, 3v]
    backward!(tape, c; seed=v)
    @test Array(gradient(tape, a)) == [zero(v), v, v]
    @test all(iszero, Array(gradient(tape, b)))
    @test Array(jvp(tape, c, a => v)) == [v, v]
end

function _test_invalid_copies(to)
    src, dest = to(Float32.(1:6)), to(fill(-1f0, 6))
    t = Tape()
    for offset in (0, -1, 1.0, true)
        @test_throws ArgumentError array_copy!(dest, src; src_offset=offset, count=1, tape=t)
        @test_throws ArgumentError array_copy!(dest, src; dest_offset=offset, count=1)
    end
    for count in (-1, 1.0, false)
        @test_throws ArgumentError array_copy!(dest, src; count, tape=t)
    end
    for k in (7, typemax(Int), typemax(UInt))
        @test_throws DimensionMismatch array_copy!(dest, src; count=k, tape=t)
        @test_throws DimensionMismatch array_copy!(dest, src; dest_offset=k, count=1, tape=t)
    end
    @test_throws DimensionMismatch array_copy!(dest, src; src_offset=2, tape=t)
    @test_throws ArgumentError array_copy!(src, src; tape=t)
    a = tape_view(src, 1:3)
    for b in (tape_view(src, 2:4), tape_view(src, 4:6))
        @test_throws ArgumentError array_copy!(a, b; tape=t)
        @test_throws ArgumentError array_copy!(b, a)
    end
    @test_throws ArgumentError array_copy!(dest, view(src, [1, 2]); tape=t)
    ints = to(Int32[1, 2, 3])
    @test_throws ArgumentError array_copy!(dest, ints; tape=t)
    @test_throws ArgumentError array_copy!(similar(ints), ints; tape=t)
    @test Array(array_copy!(similar(ints), ints)) == [1, 2, 3]
    @test length(t) == 0 && Array(src) == 1:6 && Array(dest) == fill(-1, 6)
end

function test_array_copy(to)
    @testset "Differentiable array copies" begin
        _test_copy_windows(to)
        _test_copy_layouts(to)
        _test_invalid_copies(to)
    end
end
