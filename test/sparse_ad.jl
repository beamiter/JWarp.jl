function test_sparse_ad(to)
    @testset "Sparse matrix and pattern derivatives ($T)" for T in (Float32, Float64)
        # A normal matrix, a diagonal shift and a weighted trace. Exercise
        # both operands, including gradients back through the transpose.
        vals = to(T[1, 2, 3, 4])
        shifts = to(T[5, -2, 1])
        w = T[1, 2, 3]
        tape = Tape(checkpoint_interval=3)
        diagout = record!(tape) do
            a = bsr_from_triplets(2, 3, [1, 1, 2, 2], [1, 3, 1, 2], vals)
            ata = bsr_transposed(a)*a
            c = bsr_axpy(ata, bsr_diag(shifts); alpha=2, beta=-1)
            bsr_get_diag(c)
        end
        @test Array(diagout) == T[15, 34, 7]
        backward!(tape, diagout; seed=to(w))
        @test Array(gradient(tape, vals)) == T[4, 24, 12, 32]
        @test Array(gradient(tape, shifts)) == -w
        @test Array(jvp(tape, diagout, vals=>vals, shifts=>shifts)) == T[35, 66, 15]

        # Masked updates use only stored outputs. Squaring a matrix must
        # accumulate both terms into the same array of input adjoints.
        reset!(tape)
        r = bsr_from_triplets(2, 2, [1, 1, 2, 2], [1, 2, 1, 2], to(T[1, 2, 3, -1]))
        mask = bsr_diag(to(T[3, -4]))
        bsr_mm!(mask, r, r; alpha=0.5, beta=-2, tape)
        @test Array(mask.values) == T[-2.5, 11.5]
        @test tape_bytes(tape) == sizeof(r.values)
        backward!(tape, mask.values; seed=to(T[1, 2]))
        @test Array(gradient(tape, mask.values)) == T[-2, -4]
        @test Array(gradient(tape, r.values)) == T[1, 4.5, 3, -2]
        @test Array(jvp(tape, mask.values, r.values=>r.values, mask.values=>one(T))) == T[5, 5]
        reset!(tape)
        bsr_axpy!(mask, r, r; alpha=2, beta=-1, tape)
        backward!(tape, mask.values; seed=to(T[1, 2]))
        @test Array(gradient(tape, r.values)) == T[1, 0, 0, 2]
        @test all(iszero, Array(gradient(tape, mask.values)))

        # Rectangular blocks and a nonsymmetric output seed.
        reset!(tape)
        V = Vec3{T}
        u, v = V(1, 2, 3), V(2, 0, -1)
        p, q = matrix_from_rows(u, v), matrix_from_cols(v, u)
        a, b = bsr_diag(to([p])), bsr_diag(to([q]))
        c = bsr_mm(a, b; alpha=2, tape)
        seed = Mat22{T}(1, -1, 2, 0)
        backward!(tape, c.values; seed)
        @test only(Array(gradient(tape, a.values))) == 2seed*transpose(q)
        @test only(Array(gradient(tape, b.values))) == 2transpose(p)*seed
        @test only(Array(jvp(tape, c.values, a.values=>p, b.values=>q))) == 4p*q

        reset!(tape)
        row, scale = bsr_diag(to([matrix_from_rows(u)])), bsr_diag(to(T[2]))
        product = bsr_mm(scale, row; tape)
        backward!(tape, product.values; seed=matrix_from_rows(v))
        @test only(Array(gradient(tape, scale.values))) == dot(u, v)
        @test only(Array(gradient(tape, row.values))) == matrix_from_rows(2v)
    end

    @testset "Differentiable BSR products ($T)" for T in (Float32, Float64)
        rows, cols = [1, 1, 2, 3, 3], [1, 2, 2, 1, 2]
        mat = T[2 3; 0 1; -1 4]
        a = bsr_from_triplets(3, 2, rows, cols, to(T[2, 3, 1, -1, 4]))
        x0, y0, g = T[2, 3], T[0, 1, 2], T[1, 2, -1]
        x, y = to(x0), to(copy(y0))
        tape = Tape(checkpoint_interval=5)
        bsr_mv!(y, a, x; alpha=2, beta=-3, tape)
        @test Array(y) == 2mat*x0 - 3y0
        backward!(tape, y; seed=to(g))
        @test Array(gradient(tape, x)) == 2transpose(mat)*g
        @test Array(gradient(tape, a.values)) == [2g[i]*x0[j] for (i, j) in zip(rows, cols)]
        @test Array(gradient(tape, y)) == -3g
        @test Array(jvp(tape, y, x=>x, a.values=>a.values, y=>to(y0))) == 4mat*x0 - 3y0

        reset!(tape)
        V = Vec3{T}
        u, v, w = V(1, 2, 3), V(2, -1, 1), V(1, 0, 1)
        p, s = matrix_from_rows(u, v), matrix_from_rows(w, u)
        b = bsr_from_triplets(3, 2, rows, cols, to([p, s, p, s, p]))
        initial = [u, v]
        seed = [Vec2{T}(1, 2), Vec2{T}(-1, 1), Vec2{T}(1, -2)]
        src, dest = to(initial), to(fill(Vec2{T}(0), 3))
        bsr_mv!(dest, b, src; tape)
        backward!(tape, dest; seed=to(seed))
        @test Array(gradient(tape, src)) == Array(bsr_transposed(b)*to(seed))
        @test Array(gradient(tape, b.values)) ==
              [outer(seed[i], initial[j]) for (i, j) in zip(rows, cols)]
        @test all(iszero, Array(gradient(tape, dest)))
        @test Array(jvp(tape, dest, src=>src, b.values=>b.values)) == 2Array(dest)
        @test tape_bytes(tape) == sizeof(src) + sizeof(b.values) + sizeof(b.offsets) + sizeof(b.columns)

        reset!(tape)
        c = bsr_diag(to([matrix_from_rows(u)]))
        v0, d = to([v]), to(zeros(T, 1))
        bsr_mv!(d, c, v0; tape)
        backward!(tape, d)
        @test Array(gradient(tape, v0)) == [u]
        @test Array(gradient(tape, c.values)) == [matrix_from_rows(v)]
    end
end
