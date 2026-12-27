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

function test_implicit_batch(to)
    @testset "Shared SPD matrix and multiple loads ($T)" for T in (Float32, Float64)
        n = 5
        a, host = prepared_problem(to, T, n, true)
        mat = Matrix(host)
        rhs = T[sin(i+j) for i in 1:n, j in 1:4]
        rhs[:, 3] .= 0
        seed = T[cos(2i-j) for i in 1:n, j in 1:4]
        exact, lambda = mat \ rhs, mat \ seed
        x, b = to(fill(T(NaN), size(rhs))), to(copy(rhs))
        tol = T == Float32 ? T(2e-6) : T(1e-12)
        tape = Tape()
        @test solve_spd!(x, a, b; tol, jacobi=true, sync=true, tape) === x
        @test length(tape) == 1
        @test Array(x) ≈ exact rtol=4tol
        @test tape_bytes(tape) == sizeof(x) + sizeof(a.values) + sizeof(a.columns) + sizeof(a.offsets)

        # The full derivative is nonsymmetric even at a symmetric A.
        # A symmetric perturbation tests both stored off-diagonal entries.
        stored = [CartesianIndex(i, j) for i in 1:n for j in 1:n if abs(i-j) <= 1]
        da = T[abs(i-j) <= 1 ? cos(i+j) : 0 for i in 1:n, j in 1:n]
        db = T[cos(i*j) for i in 1:n, j in 1:4]
        for _ in 1:2
            backward!(tape, x; seed=to(seed))
            ga, gb = Array(gradient(tape, a.values)), Array(gradient(tape, b))
            @test all(iszero, Array(gradient(tape, x)))
            @test ga ≈ (-lambda*transpose(exact))[stored] rtol=5tol
            @test gb ≈ lambda rtol=4tol
            dx = Array(jvp(tape, x, b=>to(db), a.values=>to(da[stored])))
            @test dx ≈ mat \ (db - da*exact) rtol=5tol
            @test dot(dx, seed) ≈ dot(ga, da[stored]) + dot(gb, db) atol=10tol
            h = cbrt(eps(T))
            at(s) = (mat + s*da) \ (rhs + s*db)
            @test dx ≈ (at(h)-at(-h))/(2h) rtol=20h^2
        end
        xfinal = Array(x)
        @test_throws ErrorException solve_spd!(x, a, b; maxiter=1, tol, tape)
        @test Array(x) == xfinal && Array(b) == rhs && length(tape) == 1
        @test_throws DimensionMismatch solve_spd!(x, a, vec(b))
        @test_throws DimensionMismatch solve_spd!(x, a, similar(b, n, 2))
        @test_throws ArgumentError solve_spd!(x, a, x)
        @test_throws ArgumentError solve_spd!(x, a, b; tol=-1)
        empty = similar(b, n, 0)
        @test isempty(solve_spd!(similar(empty), a, empty))
        fill!(b, zero(T))
        @test all(iszero, Array(solve_spd!(x, a, b; maxiter=0)))
        @test all(iszero, Array(solve_spd!(x, a, b; tol=0, atol=0)))

        # A nonzero load below the prepared solver's safety floor still has
        # a representable squared norm. The implicit tolerance must be exact.
        tiny = ldexp(one(T), T == Float32 ? -61 : -121)
        small_b = to(T[tiny 0; 0 -tiny])
        small_x = similar(small_b)
        eye = bsr_diag(to(ones(T, 2)))
        @test Array(solve_spd!(small_x, eye, small_b; tol)) == Array(small_b)
        @test_throws ErrorException solve_spd!(small_x, eye, small_b; maxiter=0)
        @test Array(solve_spd!(small_x, eye, small_b; tol=0, atol=0)) == Array(small_b)
    end
end
