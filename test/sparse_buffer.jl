import Random

function check_buffer(out, ref)
    n = bsr_nnz(out)
    @test n == bsr_nnz(ref) <= bsr_capacity(out)
    @test Array(out.offsets) == ref.offsets
    @test Array(out.columns)[1:n] == ref.columns
    @test Array(out.values)[1:n] == ref.values
    @test all(iszero, Array(out.values)[n+1:end])
end

function test_bucket_shapes(to, T)
    # A skewed row exercises heap sorting. The first run of duplicates
    # verifies input-order summation even after concurrent atomic scatters.
    rng = Random.MersenneTwister(547)
    m, n, len = 517, 31, 5007
    rows = rand(rng, Int32(1):Int32(m), len)
    cols = rand(rng, Int32(1):Int32(n), len)
    vals = T.(rand(rng, -5:5, len))
    rows[1:1024] .= 0
    cols[1:3] .= 0
    vals[1:3] .= (T(1e20), T(-1e20), T(2))
    r, c, v = map(to, (rows, cols, vals))
    out = BSRBuffer(m+1, n+1, similar(v, len+3))
    w = BSRTripletWorkspace(out, len)
    trbuf = BSRBuffer(n+1, m+1, similar(v, len+3))
    transpose_work = BSRTripletWorkspace(trbuf, bsr_capacity(out))
    @test bsr_nnz(out) == 0
    @test bsr_capacity(out) == len+3
    for (count, prune) in ((len, false), (len÷2, true), (3, true), (0, false))
        ref = bsr_from_triplets(m+1, n+1, rows[1:count], cols[1:count], vals[1:count];
            index_base=0, drop_zeros=prune)
        @test bsr_set_from_triplets!(out, w, r, c, v; count=to(Int32[count]),
            index_base=0, drop_zeros=prune) === out
        @test Array(w.status) == [0, bsr_nnz(ref)]
        check_buffer(out, ref)
        @test bsr_set_transpose!(trbuf, transpose_work, out) === trbuf
        check_buffer(trbuf, bsr_transposed(ref))
        @test Array(bsr_get_diag(out)) == bsr_get_diag(ref)
        exact = bsr_compress(out; prune_numerical_zeros=false)
        check_buffer(exact, ref)
        nonzero = bsr_compress(out)
        @test Array(nonzero.values) == filter(!iszero, ref.values)
        @test bsr_capacity(nonzero) == bsr_nnz(nonzero)
        x = T.(rand(rng, -8:8, n+1, 3))
        @test Array(out*to(x)) == ref*x
        @test Array(nonzero*to(x)) == ref*x
    end
end

function test_bucket_tape(to, T)
    # Reuse the same matrix and workspace with a new pattern on the same
    # tape, then mutate every index and value before differentiation.
    rows = to(Int32[1, 1, 1, 2, 2, 2, 1])
    cols = to(Int32[1, 2, 1, 1, 2, 2, 2])
    vals = to(T[1, 3, 5, 2, -1, 1, 4])
    x = to(T[2, -3])
    out = BSRBuffer(2, 2, similar(vals, 5))
    w = BSRTripletWorkspace(out, 7)
    count = to(Int32[7])
    t = Tape()
    bsr_set_from_triplets!(out, w, rows, cols, vals; count, drop_zeros=true, tape=t)
    y = bsr_mv!(similar(x), out, x; tape=t)
    d = bsr_get_diag(out; tape=t)
    @test Array(y) == T[-9, 4] && Array(d) == T[6, 0]
    copyto!(rows, Int32[2, 1, 2, 1, 1, 2, 1])
    fill!(count, 5)
    bsr_set_from_triplets!(out, w, rows, cols, vals; count, tape=t)
    a = bsr_compress(out; tape=t)
    @test Array(a.values) == T[2, 2, 6]
    z = bsr_mv!(similar(x), a, x; tape=t)
    @test Array(z) == T[-2, 12]

    # A rejected publication must preserve the complete buffer, recording
    # and existing gradients. Neither recorded prefix can depend on count now.
    backward!(t, z; seed=1)
    before = map(Array, (out.offsets, out.columns, out.values, gradient(t, vals)))
    recorded = (length(t), tape_bytes(t))
    fill!(count, -1)
    for check in (false, true)
        if check
            @test_throws ArgumentError bsr_set_from_triplets!(out, w, rows, cols, vals; count, tape=t)
        else
            @test bsr_set_from_triplets!(out, w, rows, cols, vals; count, check=false) === out
        end
        @test Array(w.status)[1] == -1
        @test map(Array, (out.offsets, out.columns, out.values, gradient(t, vals))) == before
        @test (length(t), tape_bytes(t)) == recorded
    end
    fill!(rows, 0)
    fill!(cols, 0)
    fill!(vals, T(NaN))
    fill!(out.values, T(NaN))
    fill!(out.offsets, 1)
    # y contributes [2,-3,2,-4,0,0,-3], d contributes [3,0,3,0,0,0,0],
    # z contributes [8,3,8,-2,3,0,0]. Both calls share x and vals.
    sy, sd, sz = map(to, (T[1, -2], T[3, 1], T[-1, 4]))
    direction = to(T[1, 2, 3, 5, 7, 11, 13])
    for _ in 1:2
        backward!(t, y=>sy, d=>sd, z=>sz)
        @test Array(gradient(t, vals)) == T[13, 0, 13, -6, 3, 0, -3]
        @test Array(gradient(t, x)) == T[24, 5]
        @test Array(jvp(t, y, vals=>direction)) == T[-37, 10]
        @test Array(jvp(t, d, vals=>direction)) == T[4, 0]
        @test Array(jvp(t, z, vals=>direction)) == T[-17, 8]
    end
end

function test_sparse_buffer(to)
    @testset "Changing sparse topology ($T)" for T in (Float32, Float64)
        test_bucket_shapes(to, T)
        test_bucket_tape(to, T)
    end
    @testset "Rectangular blocks and capacity errors" begin
        r, c = to(Int32[2, 1, 2, 1]), to(Int32[2, 2, 2, 1])
        block = matrix_from_rows(Vec3f(1, 0, 3), Vec3f(2, -1, 1))
        v = to([block, 2block, -block, 3block])
        out = BSRBuffer(2, 2, similar(v, 2))
        w = BSRTripletWorkspace(out, 4)
        bsr_set_from_triplets!(out, w, r, c, v; drop_zeros=true)
        ix = to([Vec3f(1, 0, 0), Vec3f(0, 1, 0)])
        @test Array(out*ix) == [Vec2f(3, 4), Vec2f(0)]
        a = bsr_compress(out)
        @test Array(a.values) == [3block, 2block]
        transposed = BSRBuffer(2, 2, similar(v, typeof(transpose(block)), 4))
        transwork = BSRTripletWorkspace(transposed, bsr_capacity(out))
        t = Tape()
        bsr_set_transpose!(transposed, transwork, out; tape=t)
        check_buffer(transposed, bsr_transposed(bsr_from_triplets(2, 2, [1, 1], [1, 2],
            [3block, 2block])))
        backward!(t, transposed.values; seed=to(fill(transpose(block), 4)))
        @test Array(gradient(t, out.values)) == [block, block]
        @test Array(jvp(t, transposed.values, out.values=>out.values)) == Array(transposed.values)
        @test_throws ArgumentError bsr_set_transpose!(out, w, out)
        @test_throws DimensionMismatch bsr_set_transpose!(transposed, BSRTripletWorkspace(transposed, 1), a)
        @test_throws DimensionMismatch bsr_set_from_triplets!(out, w, r, c, v)
        @test Array(w.status) == [0, 3]
        @test Array(out.values) == Array(a.values)
        @test Array(out.offsets) == Array(a.offsets)
        @test_throws ArgumentError bsr_set_from_triplets!(out, w, r, c, v; count=-1)
        @test_throws ArgumentError bsr_set_from_triplets!(out, w, r, c, v; count=true)
        @test_throws ArgumentError bsr_set_from_triplets!(out, w, r, c, v; count=to(Int64[7]))
        @test Array(w.status)[1] == -1
        @test_throws ArgumentError bsr_set_from_triplets!(out, w, r, c, v; index_base=2)
        @test_throws ArgumentError bsr_set_from_triplets!(out, w, r, c, v; check=false, tape=Tape())
        @test_throws DimensionMismatch bsr_set_from_triplets!(out, BSRTripletWorkspace(out, 1), r, c, v)
        copyto!(r, Int32[-42, 0, 2, 3])
        @test_throws ArgumentError bsr_set_from_triplets!(out, w, r, c, v)
        @test Array(w.status)[1] == 3
        @test Array(out.values) == Array(a.values)
        @test Array(out.offsets) == Array(a.offsets)
        @test_throws ArgumentError BSRBuffer(-1, 3, v)
        @test_throws ArgumentError BSRTripletWorkspace(out, -1)
        for (m, n) in ((0, 0), (3, 0), (0, 4))
            empty = BSRBuffer(m, n, to(Float32[]))
            work = BSRTripletWorkspace(empty, 0)
            ids = to(Int32[])
            bsr_set_from_triplets!(empty, work, ids, ids, to(Float32[]))
            @test all(isone, Array(empty.offsets)) && bsr_nnz(empty) == 0
            @test size(bsr_compress(empty)) == (m, n)
        end
    end
end
