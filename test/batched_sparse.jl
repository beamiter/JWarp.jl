import LinearAlgebra

function test_batched_sparse(to)
    @testset "Batched sparse products and shared adjoints ($T)" for T in (Float32, Float64)
        rows, cols = [1, 1, 3, 3, 4], [1, 3, 1, 2, 1]
        m = T[2 0 -1; 0 0 0; 4 3 0; -2 0 0]
        a = bsr_from_triplets(4, 3, rows, cols, to(T[2, -1, 4, 3, -2]))
        for nrhs in (0, 1, 3, 4, 9, 67)
            x0 = T[i-j for i in 1:3, j in 1:nrhs]
            x = to(x0)
            y = to(fill(T(NaN), 4, nrhs))
            @test Array(a*x) == m*x0
            for algorithm in (:auto, :loop, :rows, :columns)
                fill!(y, T(NaN))
                @test bsr_mv!(y, a, x; algorithm, workgroupsize=17, sync=true) === y
                @test Array(y) == m*x0
                bsr_mv!(y, a, x; algorithm, alpha=3, beta=-1)
                @test Array(y) == 2m*x0
                bsr_mv!(y, a, to(fill(T(NaN), size(x))); algorithm, alpha=0, beta=-2)
                @test Array(y) == -4m*x0
                adj = to(fill(T(NaN), size(x)))
                bsr_mv!(adj, a, y; transpose=true, algorithm)
                @test Array(adj) == transpose(m)*Array(y)
                bsr_mv!(adj, a, y; transpose=true, algorithm, alpha=-1, beta=2)
                @test Array(adj) == transpose(m)*Array(y)
                bsr_mv!(adj, a, to(fill(T(NaN), size(y))); transpose=true, algorithm, alpha=0)
                @test all(iszero, Array(adj))
            end
            @test Array(LinearAlgebra.mul!(y, a, x, 2, 1)) == -2m*x0
        end
        x0, y0 = T[i-j for i in 1:3, j in 1:7], T[2i+j for i in 1:4, j in 1:7]
        seed = T[i+2j for i in 1:4, j in 1:7]
        x, y = to(x0), to(copy(y0))
        tape = Tape()
        record!(tape) do
            bsr_scale!(a, -2)
            bsr_mv!(y, a, x; alpha=3, beta=2, algorithm=:columns)
            bsr_scale!(a, -0.5)
        end
        @test Array(y) == -6m*x0 + 2y0
        @test Array(a.values) == T[2, -1, 4, 3, -2]
        @test tape_bytes(tape) == sizeof(x) + sizeof(a.values) + sizeof(a.offsets) + sizeof(a.columns)
        for _ in 1:2
            backward!(tape, y; seed=to(seed))
            @test Array(gradient(tape, y)) == 2seed
            @test Array(gradient(tape, x)) == -6transpose(m)*seed
            expected = -6seed*transpose(x0)
            @test Array(gradient(tape, a.values)) == [expected[i,j] for (i,j) in zip(rows, cols)]
            tangent = jvp(tape, y, a.values=>a.values, x=>x, y=>to(y0))
            @test Array(tangent) == -12m*x0 + 2y0
        end

        # A rectangular block shares its coefficients across all five columns.
        V, U = Vec3{T}, Vec2{T}
        block = matrix_from_rows(V(1, 2, 3), V(-1, 2, 0))
        b = bsr_diag(to([block]))
        src = [V(i, j, i+j) for i in 1:1, j in 1:5]
        g = [U(i+j, -j) for i in 1:1, j in 1:5]
        u = to(src)
        reset!(tape)
        v = bsr_mv!(similar(u, U, 1, 5), b, u; algorithm=:columns, tape)
        @test Array(v) == map(s -> block*s, src)
        backward!(tape, v; seed=to(g))
        @test Array(gradient(tape, u)) == map(s -> transpose(block)*s, g)
        @test only(Array(gradient(tape, b.values))) == sum(outer.(g, src))
        @test Array(jvp(tape, v, u=>u, b.values=>block)) == 2Array(v)

        reset!(tape)
        p, q = to(g), similar(u)
        bsr_mv!(q, b, p; algorithm=:columns, transpose=true, tape)
        @test Array(q) == map(s -> transpose(block)*s, g)
        backward!(tape, q; seed=u)
        @test Array(gradient(tape, p)) == Array(v)
        @test only(Array(gradient(tape, b.values))) == sum(outer.(g, src))
        @test Array(jvp(tape, q, p=>p, b.values=>block)) == 2Array(q)
        packed = Vec3SoA(similar(u, 1))
        bsr_mv!(packed, b, to(vec(g[:, 1])); transpose=true)
        @test Array(packed) == Array(q)[:, 1]

        mat = T[2 0 -1; 0 0 4; 1 -2 0]
        square = bsr_from_triplets(3, 3, [1, 1, 2, 3, 3], [1, 3, 3, 1, 2],
            to(T[2, -1, 4, 1, -2]))
        for transposed in (true, false)
            op = transposed ? transpose(mat) : mat
            vecs, temp = to(copy(x0)), similar(x)
            original = to(copy(x0))
            reset!(tape)
            @test bsr_mv!(vecs, square, vecs; work_buffer=temp, transpose=transposed,
                alpha=-2, beta=3, tape) === vecs
            @test Array(vecs) == -2op*x0+3x0
            for _ in 1:2
                backward!(tape, vecs; seed=original)
                @test Array(gradient(tape, vecs)) == -2transpose(op)*x0+3x0
                @test Array(jvp(tape, vecs, vecs=>original, square.values=>square.values)) ==
                    -4op*x0+3x0
            end
            @test_throws ArgumentError bsr_mv!(vecs, square, vecs; work_buffer=vecs)
            @test_throws DimensionMismatch bsr_mv!(vecs, square, vecs; work_buffer=vec(temp))
            @test_throws ArgumentError bsr_mv!(vecs, square, vecs; work_buffer=similar(temp, Int32))
        end

        reset!(tape)
        fill!(a.values, T(NaN))
        @test bsr_scale!(a, 0; tape) === a
        @test all(iszero, Array(a.values))
        backward!(tape, a.values; seed=T(NaN))
        @test all(iszero, Array(gradient(tape, a.values)))
        @test all(iszero, Array(jvp(tape, a.values, a.values=>T(NaN))))
        empty_a = bsr_from_triplets(3, 0, Int[], Int[], to(T[]))
        @test Array(empty_a*to(zeros(T, 0, 5))) == zeros(T, 3, 5)
        @test size(bsr_transposed(empty_a)*x) == (0, 7)
        @test_throws DimensionMismatch bsr_mv!(y, a, vec(x))
        @test_throws DimensionMismatch bsr_mv!(y, a, similar(x, 3, 6))
        @test_throws DimensionMismatch bsr_mv!(y, a, similar(x, 2, 7))
        @test_throws ArgumentError bsr_mv!(y, a, x; algorithm=:invalid)
        @test_throws ArgumentError bsr_mv!(x, bsr_diag(to(ones(T, 3))), x)
        @test_throws ArgumentError bsr_mv!(y, a, similar(x, Int32))
    end
end
