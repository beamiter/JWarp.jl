function test_implicit(to)
    @testset "Implicit derivatives of SPD solves ($T)" for T in (Float32, Float64)
        rows = [1, 1, 2, 2, 2, 3, 3]
        cols = [1, 2, 1, 2, 3, 2, 3]
        dense = T[4 -1 0; -1 5 -1; 0 -1 3]
        a = bsr_from_triplets(3, 3, rows, cols, to([dense[i, j] for (i, j) in zip(rows, cols)]))
        b0, seed = T[1, 2, 3], T[-1, 0.5, 2]
        x0 = dense \ b0
        b, x = to(copy(b0)), to(fill(T(NaN), 3))
        tol = T == Float32 ? T(2e-6) : T(1e-13)
        tape = Tape(checkpoint_interval=5)
        @test record!(tape) do
            solve_spd!(x, a, b; tol, jacobi=true) === x
        end
        @test length(tape) == 1
        @test Array(x) ≈ x0 rtol=4tol
        @test tape_bytes(tape) == sizeof(x)+sizeof(a.values)+sizeof(a.offsets)+sizeof(a.columns)
        backward!(tape, x; seed=to(seed))
        lambda = dense \ seed
        @test Array(gradient(tape, b)) ≈ lambda rtol=4tol
        @test all(iszero, Array(gradient(tape, x)))
        @test Array(gradient(tape, a.values)) ≈ [-lambda[i]*x0[j] for (i, j) in zip(rows, cols)] rtol=6tol
        da = T[1 2 0; 2 -1 -2; 0 -2 0.5]
        dv = [da[i, j] for (i, j) in zip(rows, cols)]
        db = T[0.5, 0.25, -0.5]
        tangent = Array(jvp(tape, x, b=>to(db), a.values=>to(dv)))
        @test tangent ≈ dense \ (db-da*x0) rtol=6tol
        @test dot(tangent, seed) ≈ dot(db, lambda)+dot(dv, Array(gradient(tape, a.values))) atol=6tol
        h = cbrt(eps(T))
        at(s) = (dense+s*da) \ (b0+s*db)
        @test tangent ≈ (at(h)-at(-h))/(2h) rtol=16h^2
        before = Array(x)
        @test_throws ErrorException solve_spd!(x, a, b; maxiter=0, tape)
        @test Array(x) == before && length(tape)==1
        @test_throws ArgumentError solve_spd!(b, a, b)
        reset!(tape)
        I = one(Mat33{T})
        blocks = bsr_diag(to([2I, 4I]))
        vectors = to([Vec3{T}(2, 4, 6), Vec3{T}(-4, 8, -12)])
        dst = similar(vectors)
        loss = to(T[0])
        record!(tape) do
            solve_spd!(dst, blocks, vectors; jacobi=true, tol)
            array_inner!(loss, dst, dst)
        end
        backward!(tape, loss)
        @test only(Array(loss)) ≈ T(28)
        @test Array(gradient(tape, vectors)) ≈ [Vec3{T}(1, 2, 3), Vec3{T}(-0.5, 1, -1.5)]
        @test only(Array(jvp(tape, loss, vectors=>vectors))) ≈ T(56)
    end
end
