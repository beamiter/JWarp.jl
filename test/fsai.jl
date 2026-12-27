import LinearAlgebra

function fsai_test_matrix(to, mat)
    ij = findall(!iszero, mat)
    return bsr_from_triplets(size(mat)..., [i[1] for i in ij], [i[2] for i in ij], to(mat[ij]))
end

function fsai_dense(g)
    offsets, columns, values = map(Array, (g.offsets, g.columns, g.values))
    dense = zeros(eltype(g), size(g))
    for i in axes(dense, 1)
        entries = offsets[i]:(offsets[i+1]-1)
        @test all(>(0), diff(columns[entries]))
        dense[i, columns[entries]] = values[entries]
    end
    return dense
end

# Independent dense reference. Enumerate *all* earlier columns at each step,
# then solve the selected principal submatrix from scratch in Float64.
function fsai_reference(mat, width, step, kap)
    d = inv.(sqrt.(LinearAlgebra.diag(Float64.(mat))))
    c = d .* mat .* transpose(d)
    g = zeros(size(c))
    for i in axes(g, 1)
        s, z = [i], [1.0]
        while length(s) < width
            scores = abs.(c[1:i-1, s]*z)
            candidates = [k for k in eachindex(scores) if scores[k] > 0 && k ∉ s]
            isempty(candidates) && break
            sort!(candidates; by=k -> (-scores[k], k))
            append!(s, Iterators.take(candidates, min(step, width-length(s))))
            old = z[1]
            z = c[s, s] \ [1.0; zeros(length(s)-1)]
            kap > 0 && 1-old/z[1] <= kap && break
        end
        g[i, s] = d[s].*z ./ sqrt(z[1])
    end
    return g
end

function fsai_test_selection(to, T)
    n = 18
    weights = T[10^(i/6-1.5) for i in 1:n]
    mat = T[i == j ? 14+sin(i) :
        (i+j+i*j)%5 < 3 ? cos(i*j+0.2*(i+j)) : 0 for i in 1:n, j in 1:n]
    mat = (weights*transpose(weights)).*mat
    a = fsai_test_matrix(to, mat)
    blocks = [Mat33{T}(mat[i:i+2, j:j+2]) for i in 1:3:n, j in 1:3:n]
    packed = fsai_test_matrix(to, blocks)
    for (width, step, kap) in ((1, 1, 0), (6, 1, 0), (7, 3, 0.0007))
        expected = fsai_reference(mat, width, step, kap)
        opts = (; max_row_size=width, max_step_size=step, kap_tolerance=kap)
        m = FSAI(a; opts...)
        p = FSAI(packed; opts...)
        g = fsai_dense(m.G)
        @test findall(!iszero, g) == findall(!iszero, expected)
        @test g ≈ expected rtol=30eps(T)
        @test fsai_dense(m.GT) == transpose(g)
        @test fsai_dense(p.G) ≈ g rtol=10eps(T)
        @test iszero(m.truncated_rows) && m.update_status === nothing
        @test bsr_nnz(m.G) <= n*width
    end
end

function fsai_test_solve(to, T)
    n = 12
    raw = T[sin(0.7i*j+j) for i in 1:n, j in 1:n]
    mat = raw*transpose(raw) + 4LinearAlgebra.I
    blocks = [Mat33{T}(mat[i:i+2, j:j+2]) for i in 1:3:n, j in 1:3:n]
    a = fsai_test_matrix(to, blocks)
    m = FSAI(a; max_row_size=n, max_step_size=3, kap_tolerance=0, reuse_pattern=true)
    g = fsai_dense(m.G)
    @test LinearAlgebra.istril(g)
    @test all(>(0), LinearAlgebra.diag(g))
    @test transpose(g)*g ≈ inv(mat) rtol=40eps(T)
    rhs = T[sin(i*j+0.7j) for i in 1:n, j in 1:3]
    b = to(copy(reshape(reinterpret(Vec3{T}, vec(rhs)), n÷3, 3)))
    flat(x) = reshape(reinterpret(T, vec(Array(x))), n, :)
    x = copy(b)
    expected = mat \ rhs
    @test fsai_apply!(x, m, x; alpha=T(0.5), beta=T(0.25)) === x
    @test flat(x) ≈ 0.5expected + 0.25rhs rtol=40eps(T)
    @test flat(m(x, b)) ≈ expected rtol=40eps(T)
    @test Array(LinearAlgebra.mul!(similar(to(rhs)), m, to(rhs))) ≈ expected rtol=40eps(T)
    nan = to(fill(T(NaN), n, 3))
    @test Array(fsai_apply!(nan, m, nan; alpha=0, beta=2, y=to(rhs))) == 2rhs
    fill!(nan, T(NaN))
    @test Array(fsai_apply!(nan, m, to(rhs); beta=0)) ≈ expected rtol=40eps(T)

    tol = T == Float32 ? 3f-5 : 1e-11
    for method in (cg!, cr!)
        v, load = similar(x, n÷3), copy(view(b, :, 1))
        fill!(v, zero(eltype(v)))
        result = method(v, a, load; M=m, tol)
        @test result.converged && result.iterations == 1
        @test vec(flat(v)) ≈ expected[:, 1] rtol=tol
    end
    s = KrylovSolve(a; nrhs=3, M=m, tol, residual=:fresh)
    for repeat in 1:2
        if repeat == 2
            bsr_scale!(a, 2)
            @test fsai_update!(m) === m
            @test all(iszero, Array(m.update_status))
        end
        solve!(x, s, b)
        @test all(Array(s.converged))
        @test all(==(1), Array(s.iterations))
        @test flat(x) ≈ expected/repeat rtol=tol
    end
    v = Vec3SoA(copy(view(b, :, 1)))
    @test vec(flat(m(v, v))) ≈ expected[:, 1]/2 rtol=tol
end

function fsai_test_refit(to, T)
    a = fsai_test_matrix(to, T[1 0.5 0; 0.5 1 0; 0 0 3])
    bad = fsai_test_matrix(to, T[1 1 0; 1 1 0; 0 0 4])
    changed = fsai_test_matrix(to, T[1 0 0; 0 1 0.5; 0 0.5 3])
    truncated = FSAI(bad)
    @test truncated.truncated_rows == 1
    @test bsr_nnz(truncated.G) == 3
    for regularize in (false, true)
        m = FSAI(a; reuse_pattern=true, regularize_refit=regularize)
        original = fsai_dense(m.G)
        @test_throws ArgumentError fsai_update!(m, changed)
        @test Array(m.update_status)[1] > 0
        @test fsai_dense(m.G) == original
        if regularize
            @test fsai_update!(m, bad) === m && m.source === bad
            @test Array(m.update_status) == [0, 0, 0, 1]
            @test fsai_dense(m.G)[3, 3] == T(0.5)
            copyto!(bad.values, T[-1, 1, 1, 1, 4])
            @test fsai_update!(m) === m
            @test Array(m.update_status)[2] == 1
            @test Array(m.update_status)[3] >= 1
            @test fsai_dense(m.G)[1, :] == T[1, 0, 0]
        else
            @test_throws ArgumentError fsai_update!(m, bad)
            @test m.source === a
            @test Array(m.update_status) == [0, 0, 1, 0]
            @test fsai_dense(m.G) == original
        end
        @test fsai_dense(m.GT) == transpose(fsai_dense(m.G))
    end
    m = FSAI(a; reuse_pattern=true, validate_topology=false)
    bsr_scale!(a, 4)
    @test fsai_update!(m; check=false) === m
    @test fsai_dense(m.G) ≈ fsai_dense(FSAI(a).G)
    @test_throws ArgumentError fsai_update!(m, changed; check=false)
    @test_throws DimensionMismatch fsai_update!(m, bsr_diag(to(ones(T, 3))))
end

function fsai_test_storage_guards(to)
    @test_throws ArgumentError FSAI(BSRMatrix(0, 0, to(Int32[2]), to(Int32[]), to(Float32[])))
    @test_throws ArgumentError FSAI(BSRMatrix(0, 0, to(Int32[1]), to(Int32[1]), to(Float32[1]));
        reuse_pattern=true, defer_pattern=true)

    a = bsr_diag(to(Float32[4, 9]))
    m = FSAI(a; reuse_pattern=true)
    x, b = to(zeros(Float32, 2)), to(Float32[2, 3])
    copyto!(m.scratch, b)
    shared = BSRMatrix(2, 2, a.offsets, a.columns, m.scratch)
    @test_throws ArgumentError cg!(x, a, m.scratch; M=m)
    @test_throws ArgumentError cg!(x, m, m.scratch)
    @test_throws ArgumentError cg!(x, shared, b; M=m)
    @test Array(m.scratch) == Array(b)

    original = Array(m.G.values)
    for source in (m.G, m.GT, shared)
        @test_throws ArgumentError fsai_update!(m, source)
        @test m.source === a
        @test Array(m.G.values) == Array(m.GT.values) == original
    end
    # Sharing read-only offsets and columns with the old source is valid.
    next = BSRMatrix(2, 2, a.offsets, a.columns, to(Float32[16, 25]))
    @test fsai_update!(m, next) === m && m.source === next
    @test fsai_update!(m) === m
    @test Array(m.G.values) ≈ Float32[0.25, 0.2]
    @test cg!(x, next, b; M=m).converged
    @test Array(x) ≈ Float32[0.125, 0.12]
end

function test_fsai(to)
    @testset "Scalar FSAI pattern, application and refit ($T)" for T in (Float32, Float64)
        fsai_test_selection(to, T)
        fsai_test_solve(to, T)
        fsai_test_refit(to, T)
        fsai_test_deferred(to, T)
    end
    @testset "Storage, growth order and wide supports" begin
        # The same SPD matrix has different borderline pivots in sorted
        # and growth order. A no-op refit must use the latter.
        coupling = sqrt(0.018)
        mat = [1 coupling 0; coupling 1 0.99; 0 0.99 1]
        a = fsai_test_matrix(to, mat)
        m = FSAI(a; max_row_size=3, pivot_floor=0.01, reuse_pattern=true)
        @test iszero(m.truncated_rows) && bsr_nnz(m.G) == 6
        g = fsai_dense(m.G)
        fsai_update!(m)
        @test fsai_dense(m.G) ≈ g
        compressed = FSAI(a; factor_dtype=Float32, reuse_pattern=true)
        @test eltype(compressed.G) == eltype(compressed.GT) == Float32
        raw = fsai_dense(compressed.G)
        @test fsai_dense(compressed.GT) == transpose(raw)
        x = to([0.1, 0.4, -0.5])
        @test Array(compressed(similar(x), x)) ≈ transpose(Float64.(raw))*Float64.(raw)*Array(x)
        @test_throws ArgumentError FSAI(bsr_diag(to([1e-100])); factor_dtype=Float32)
        @test_throws ArgumentError FSAI(bsr_diag(to([1e100])); factor_dtype=Float32)

        # A path has one new neighbor at a time even with a large step.
        n = 36
        path = bsr_from_triplets(n, n, [1:n; 2:n; 1:n-1], [1:n; 1:n-1; 2:n],
            to([fill(3.0, n); fill(-1.0, 2n-2)]))
        m = FSAI(path; max_row_size=64, max_step_size=7, kap_tolerance=0)
        @test diff(Array(m.G.offsets)) == 1:n
        @test fsai_dense(m.GT)*fsai_dense(m.G) ≈ inv(Matrix(LinearAlgebra.Tridiagonal(
            fill(-1.0, n-1), fill(3.0, n), fill(-1.0, n-1))))
        # Force more than one tile of the bounded setup workspace.
        diag = bsr_diag(to(fill(4.0, 1111)))
        m = FSAI(diag; max_row_size=64, reuse_pattern=true)
        @test Array(m.G.values) == fill(0.5, 1111)
        bsr_scale!(diag, 4)
        fsai_update!(m)
        @test Array(m.GT.values) == fill(0.25, 1111)
    end
    @testset "Empty FSAI, invalid matrices and storage overlap" begin
        fsai_test_storage_guards(to)
        empty = to(Float32[])
        m = FSAI(bsr_diag(empty); reuse_pattern=true)
        @test bsr_nnz(m.G) == bsr_nnz(m.GT) == 0
        @test fsai_update!(m) === m
        @test fsai_apply!(empty, m, empty) === empty
        a = bsr_diag(to(Float32[1, 2, 4]))
        m = FSAI(a)
        @test_throws ArgumentError fsai_update!(m)
        @test_throws ArgumentError FSAI(a; max_step_size=65)
        @test_throws ArgumentError FSAI(a; max_row_size=0)
        @test_throws ArgumentError FSAI(a; max_row_size=true)
        @test_throws ArgumentError FSAI(a; pivot_floor=0)
        @test_throws ArgumentError FSAI(a; kap_tolerance=1)
        @test_throws ArgumentError FSAI(a; factor_dtype=Float64)
        @test_throws ArgumentError FSAI(bsr_diag(to(Float32[1, NaN])))
        @test_throws ArgumentError FSAI(bsr_diag(to(Float32[0, 1])))
        @test_throws ArgumentError FSAI(bsr_from_triplets(2, 2, [1], [1], to([1.0])))
        @test_throws ArgumentError FSAI(BSRMatrix(2, 2, to(Int32[1, 2, 9]),
            to(Int32[1, 2]), to([1.0, 1.0])))
        @test_throws ArgumentError FSAI(BSRMatrix(2, 2, to(Int32[1, 3, 4]),
            to(Int32[2, 1, 2]), to([0.2, 1.0, 1.0])))
        @test_throws DimensionMismatch FSAI(bsr_from_triplets(2, 3, [1], [1], to([1.0])))
        x = to(ones(Float32, 3))
        @test_throws ArgumentError fsai_apply!(m.G.values, m, x)
        @test_throws ArgumentError fsai_apply!(x, m, m.scratch)
        @test_throws ArgumentError fsai_apply!(x, m, to(ones(3)))
        @test_throws DimensionMismatch fsai_apply!(x, m, similar(x, 3, 1))
        shared = to(zeros(Float32, 4))
        @test_throws ArgumentError fsai_apply!(view(shared, 1:3), m, view(shared, 2:4))
        @test_throws ArgumentError record!(() -> fsai_apply!(x, m, x), Tape())
        @test_throws ArgumentError record!(() -> FSAI(a), Tape())
    end
end

function fsai_test_deferred(to, T)
    # The first update picks column 2 for row 3. Exchanging the strengths
    # would change a fresh selection, but an existing support must persist.
    first = T[3 0.1 0.2; 0.1 3 0.8; 0.2 0.8 3]
    second = T[3 0.1 0.8; 0.1 3 0.2; 0.8 0.2 3]
    a, b = fsai_test_matrix(to, first), fsai_test_matrix(to, second)
    values = copy(a.values)
    fill!(a.values, T(NaN))
    @test_throws ArgumentError FSAI(a; defer_pattern=true)
    opts = (; reuse_pattern=true, max_row_size=2, factor_dtype=Float32)
    m = FSAI(a; opts..., defer_pattern=true)
    load = to(T[1, 2, 3])
    @test m.truncated_rows === nothing && only(Array(m.pattern_ready)) == 0
    @test Array(m(similar(load), load)) == Array(load)
    @test_throws ArgumentError fsai_update!(m)
    @test Array(m.update_status)[2] == 3 && only(Array(m.pattern_ready)) == 0
    @test Array(m(similar(load), load)) == Array(load)
    copyto!(a.values, values)
    ref = FSAI(a; opts...)
    @test fsai_update!(m) === m
    @test only(Array(m.pattern_ready)) == 1
    @test Array(m.pattern_status) == [0, 0, 0]
    @test fsai_dense(m.G) == fsai_dense(ref.G)
    @test fsai_dense(m.GT) == fsai_dense(ref.GT)
    @test fsai_dense(m.G) != fsai_dense(FSAI(b; opts...).G)
    @test bsr_nnz(m.G) == 5 && bsr_capacity(m.G) == 6
    @test bsr_nnz(bsr_compress(m.G)) == 5
    @test fsai_update!(m, b) === m
    fsai_update!(ref, b)
    @test fsai_dense(m.G) == fsai_dense(ref.G)
    @test fsai_dense(m.GT) == transpose(fsai_dense(m.G))
    @test Array(m(similar(load), load)) == Array(ref(similar(load), load))
    saved = fsai_dense(m.G)
    fill!(b.values, T(-1))
    fsai_update!(m; check=false)
    @test only(Array(m.pattern_ready)) == 1
    @test Array(m.update_status)[2] == 3
    @test fsai_dense(m.G) == saved
    fail = fsai_test_matrix(to, T[1 1 0; 1 1 0; 0 0 -3])
    repaired = FSAI(fail; opts..., defer_pattern=true, regularize_refit=true)
    fsai_update!(repaired)
    @test only(Array(repaired.pattern_ready)) == 1
    @test Array(repaired.pattern_status)[2] == 1
    @test Array(repaired.update_status)[2:3] == [1, 1]
    @test fsai_dense(repaired.G) == Matrix{T}(LinearAlgebra.I, 3, 3)
    @test fsai_dense(repaired.GT) == fsai_dense(repaired.G)
end
