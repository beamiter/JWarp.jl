function _test_view_reductions(to)
    original = reshape(Float32.(1:28), 7, 4)
    x = to(copy(original))
    a = tape_view(x, 7:-2:1, 2)
    b = view(x, 3:2:7, 2)
    c = tape_view(x, :, 3)
    @test a isa SubArray && parent(a) === parent(b) === parent(c) === x
    @test Array(a) == original[7:-2:1, 2]
    @test Array(c) == original[:, 3]
    out = to(fill(-1f0, 7))
    p, q, r = map(i -> tape_view(out, i:i), (2, 4, 6))
    t = Tape()
    record!(t) do
        array_inner!(p, a, a)
        array_sum!(q, b)
        array_sum!(r, c)
    end
    @test tape_bytes(t) == sizeof(a)
    @test Array(out) == [-1, sum(abs2, Array(a)), -1, sum(Array(b)), -1, sum(Array(c)), -1]

    seed = to(Float32.(1:7))
    backward!(t, out; seed, sync=true)
    expected = zeros(Float32, size(original))
    expected[7:-2:1, 2] .+= 4Array(a)
    expected[3:2:7, 2] .+= 4
    expected[:, 3] .= 6
    @test Array(gradient(t, x)) == expected
    @test parent(gradient(t, a)) === gradient(t, x)
    @test Array(gradient(t, b)) == expected[3:2:7, 2]
    @test Array(gradient(t, out)) == [1, 0, 3, 0, 5, 0, 7]
    @test Array(seed) == 1:7

    direction = to(Float32[1, 2, 3, 4])
    tangent = jvp(t, out, a => direction; sync=true)
    @test Array(tangent) == [0, 2sum(Array(a) .* (1:4)), 0, 6, 0, 0, 0]
    @test only(Array(jvp(t, q, x => 1))) == 3
    @test Array(x) == original
    @test_throws ArgumentError backward!(t, out => seed, p => 1)
    @test_throws ArgumentError backward!(t, p => 1, q => 1)
    @test_throws ArgumentError jvp(t, p, a => 1, b => 1)
    @test_throws ArgumentError jvp(t, p, c => 1, x => 1)
    @test Array(gradient(t, x)) == expected
    backward!(t, q; accumulate=true)
    expected[3:2:7, 2] .+= 1
    @test Array(gradient(t, x)) == expected
    zero_grad!(t)
    @test all(iszero, Array(gradient(t, a)))
    reset!(t)
    @test_throws ArgumentError gradient(t, a)
end

function _test_view_scans(to)
    # Two in-place linear updates share two entries. Use a host reference
    # for the forward pass and apply the transposes in reverse order.
    i, j = 1:2:7, 5:-1:2
    input = Float32.(1:8)
    x = to(copy(input))
    a, b = tape_view(x, i), tape_view(x, j)
    t = Tape()
    array_scan!(a, a; tape=t)
    array_scan!(b, b; inclusive=false, tape=t)
    forward = copy(input)
    forward[i] = cumsum(forward[i])
    forward[j] = [0; cumsum(forward[j])[1:end-1]]
    @test Array(x) == forward
    @test Array(jvp(t, x, x => to(input))) == forward
    reverse_sum = copy(input)
    reverse_sum[j] = reverse([0; cumsum(reverse(reverse_sum[j]))[1:end-1]])
    reverse_sum[i] = reverse(cumsum(reverse(reverse_sum[i])))
    backward!(t, x; seed=to(input))
    @test Array(gradient(t, x)) == reverse_sum
    @test tape_bytes(t) == 0
end

function _test_view_selectors(to)
    x = to(reshape(Float32.(1:24), 4, 3, 2))
    dest = to(Float32[-1, 0, 1])
    a = tape_view(x, Int32(2), Int32(3):-Int32(1):Int32(1), 2)
    b = tape_view(x, 1, 1, 1)
    p = tape_view(dest, 2)
    @test size(p) == ()
    @test parent(a) === x && Array(a) == [22, 18, 14]
    @test only(Array(b)) == 1
    t = Tape()
    array_sum!(p, a; tape=t)
    @test only(Array(p)) == 54
    backward!(t, p)
    @test Array(gradient(t, a)) == ones(3)
    @test only(Array(jvp(t, p, a => 1))) == 3
    @test only(Array(jvp(t, p, b => 1))) == 0
    empty = tape_view(x, 1:0, 1, 1)
    @test parent(empty) === x && isempty(empty)
    q = tape_view(dest, 3:3)
    array_sum!(q, empty; tape=t)
    @test only(Array(q)) == 0
    backward!(t, q)
    @test all(iszero, Array(gradient(t, x)))
    @test only(Array(jvp(t, q, x => 1))) == 0
end

function _test_view_struct_of_arrays(to)
    components = map(i -> to(Float32.(i:i+6)), (1, 3, 5))
    v = Vec3SoA(map(x -> tape_view(x, 2:2:6), components)...)
    total = to(zeros(Vec3f, 1))
    t = Tape()
    array_sum!(total, v; tape=t)
    direction = Vec3f(1, 2, 3)
    backward!(t, total; seed=direction)
    dv = gradient(t, v)
    @test Array(dv) == fill(direction, 3)
    @test parent(dv.y) === gradient(t, components[2])
    @test Array(gradient(t, components[2])) == [0, 2, 0, 2, 0, 2, 0]
    @test only(Array(jvp(t, total, components[3] => 1))) == Vec3f(0, 0, 3)
    @test only(Array(jvp(t, total, v => direction))) == 3direction
    @test_throws ArgumentError jvp(t, total, v => direction, components[1] => 1)
end

function _test_view_matmul(to)
    # Matrix views with a non-unit leading stride and both dimensions kept.
    a, b = reshape(Float32.(1:20), 5, 4), reshape(Float32.(1:18), 6, 3)
    x, y, z = to(copy(a)), to(copy(b)), to(zeros(Float32, 4, 4))
    lhs = tape_view(x, 1:2:3, 2:4)
    rhs = tape_view(y, 6:-2:2, 1:2)
    dest = tape_view(z, 2:3, 1:2:3)
    t = Tape()
    tile_matmul!(dest, lhs, rhs; tape=t)
    ax, by = a[1:2:3, 2:4], b[6:-2:2, 1:2]
    @test Array(dest) == ax*by
    weights = Float32[2 3; 5 7]
    backward!(t, dest; seed=to(weights))
    dx, dy = zeros(Float32, size(a)), zeros(Float32, size(b))
    dx[1:2:3, 2:4] .= weights*transpose(by)
    dy[6:-2:2, 1:2] .= transpose(ax)*weights
    @test Array(gradient(t, x)) == dx
    @test Array(gradient(t, y)) == dy
    @test Array(jvp(t, dest, lhs => lhs)) == ax*by
end

@kernel function _test_atomic_view!(a, previous)
    i = @index(Global, Linear)
    @inbounds begin
        x = Int32(i)
        previous[1, i] = atomic_add!(a, i, x+x)
        previous[2, i] = atomic_sub!(a, i, x)
        previous[3, i] = atomic_min!(a, i, Int32(0))
        previous[4, i] = atomic_max!(a, i, x)
    end
end

function _test_view_scatter(to)
    storage = to(zeros(Int32, 7, 6))
    selected = tape_view(storage, 6:-2:2, 2:2:4)
    previous = to(zeros(Int32, 4, length(selected)))
    launch!(_test_atomic_view!, selected, previous)
    expected = zeros(Int32, size(storage))
    expected[6:-2:2, 2:2:4] .= reshape(1:6, 3, 2)
    @test Array(storage) == expected
    @test Array(previous) == [0, 2, 1, 0] * transpose(1:6)

    # Reverse interpolation scatters each seed into eight neighboring
    # voxels. All unselected elements of the parent must remain zero.
    for seed in (2f0, Vec3f(2, 3, 4))
        T = typeof(seed)
        data = to(zeros(T, 6, 6, 6))
        values = tape_view(data, 4:-2:2, 2:2:4, 2:2:4)
        fill!(values, seed)
        v = Volume(values)
        p, out = to([Vec3f(0.5)]), to(zeros(T, 1))
        t = Tape()
        batch_volume_sample!(out, v, p; tape=t)
        @test only(Array(out)) == seed
        backward!(t, out; seed)
        g = zeros(T, size(data))
        g[4:-2:2, 2:2:4, 2:2:4] .= Ref(seed/8f0)
        @test Array(gradient(t, data)) == g
        @test only(Array(jvp(t, out, values => seed))) == seed
    end
end

function _test_view_sparse(to)
    unit = one(Mat33f)
    blocks = to([unit, unit, unit, 2unit, unit])
    values = tape_view(blocks, 2:2:4)
    a = BSRMatrix(2, 2, to(Int32[1, 2, 3]), to(Int32[1, 2]), values)
    x = tape_view(to([Vec3f(i) for i in 1:5]), 2:2:4)
    y = tape_view(to(zeros(Vec3f, 5)), 4:-2:2)
    for transpose in (true, false)
        t = Tape()
        bsr_mv!(y, a, x; transpose, tape=t)
        @test Array(parent(y)) == [Vec3f(0), Vec3f(8), Vec3f(0), Vec3f(2), Vec3f(0)]
        backward!(t, y; seed=Vec3SoA(to(fill(Vec3f(1), 2))))
        @test Array(gradient(t, x)) == [Vec3f(1), Vec3f(2)]
        @test Array(jvp(t, y, x => x)) == Array(y)
    end
    out = bsr_diag(to([unit, unit]))
    t = Tape()
    bsr_mm!(out, a, a; tape=t)
    backward!(t, out.values; seed=unit)
    @test Array(gradient(t, blocks)) == [zero(unit), 2unit, zero(unit), 4unit, zero(unit)]
    @test Array(jvp(t, out.values, values => unit)) == [2unit, 4unit]
end

function _test_invalid_tape_views(to)
    x = to(Float32.(1:6))
    out = to(Float32[-1])
    @test_throws BoundsError tape_view(x, 2:8)
    @test_throws ArgumentError tape_view(x, 1, :)
    @test_throws ArgumentError tape_view(x, [2, 3])
    @test_throws ArgumentError tape_view(x, trues(6))
    @test_throws ArgumentError tape_view(x, range(1; length=3, step=0))
    @test_throws ArgumentError tape_view(tape_view(x, :), 1:2)
    t = Tape()
    left, right = tape_view(x, 1:3), tape_view(x, 4:6)
    @test_throws ArgumentError array_inner!(out, left, right; tape=t)
    @test_throws ArgumentError array_inner!(out, x, tape_view(x, :); tape=t)
    @test_throws ArgumentError array_sum!(out, view(x, [1, 3]); tape=t)
    @test_throws BoundsError array_sum!(out, SubArray(x, (2:8,)); tape=t)
    @test only(Array(out)) == -1 && length(t) == 0

    # Some backends optimize a contiguous view to a new dense array.
    # Such an alias can be used on its own but cannot be mixed with x.
    v = view(x, :)
    array_sum!(out, v; tape=t)
    if v isa SubArray || v === x
        backward!(t, out)
        @test Array(gradient(t, x)) == ones(6)
    else
        @test_throws ArgumentError array_sum!(out, left; tape=t)
        @test only(Array(out)) == 21 && length(t) == 1
    end
end

function test_tape_views(to)
    @testset "Tape array views" begin
        _test_view_reductions(to)
        _test_view_scans(to)
        _test_view_selectors(to)
        _test_view_struct_of_arrays(to)
        _test_view_matmul(to)
        _test_view_scatter(to)
        _test_view_sparse(to)
        _test_invalid_tape_views(to)
    end
end
