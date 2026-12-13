import Random

function _dense(a)
    out = zeros(eltype(a), size(a))
    offsets, cols, values = Array(a.offsets), Array(a.columns), Array(a.values)
    for i in 1:a.nrow, k in offsets[i]:(offsets[i+1]-1)
        out[i, cols[k]] = values[k]
    end
    return out
end

function test_sparse_ops(to)
    @testset "Sparse matrix arithmetic ($T)" for T in (Float32, Float64)
        rng = Random.Xoshiro(42)
        function sample(m, n, nz)
            return bsr_from_triplets(m, n, rand(rng, 1:m, nz), rand(rng, 1:n, nz), to(randn(rng, T, nz)))
        end
        a, b = sample(45, 53, 80), sample(45, 53, 81)
        c = sample(53, 34, 144)
        x, y, z = _dense(a), _dense(b), _dense(c)
        @test _dense(a+b) ≈ x+y
        @test _dense(a-b) ≈ x-y
        @test _dense(bsr_axpy(a, b; alpha=0.25, beta=-1)) ≈ x/4-y
        @test _dense(a*c) ≈ x*z
        out = bsr_mm(a, c; alpha=3)
        @test _dense(out) ≈ 3*x*z
        @test bsr_mm!(out, a, c; alpha=0.5, beta=-2, sync=true) === out
        @test _dense(out) ≈ -T(5.5)*x*z
        @test_throws DimensionMismatch bsr_mm(a, b)
        @test_throws DimensionMismatch bsr_axpy(a, c)
        @test_throws ArgumentError bsr_axpy!(a, a, b)

        q = bsr_diag(to(T[1, 2]))
        r = bsr_from_triplets(2, 2, [1, 1, 2, 2], [1, 2, 1, 2], to(T[2, 1, -1, 2]))
        mask = copy(q)
        fill!(mask.values, T(NaN))
        bsr_mm!(mask, r, r)
        @test _dense(mask) == [3 0; 0 3]
        bsr_axpy!(mask, q, r)
        @test _dense(mask) == [3 0; 0 4]
        @test_throws ArgumentError bsr_mm!(r, r, q)
        @test_throws DimensionMismatch bsr_mm!(r, a, c)
        empty = bsr_from_triplets(2, 0, Int[], Int[], to(T[]))
        @test _dense(empty*bsr_transposed(empty)) == zeros(T, 2, 2)
        @test isempty(_dense(empty+empty))

        u, v, w = Vec3{T}(1, 2, 3), Vec3{T}(2, 0, -1), Vec3{T}(0, 3, -2)
        p, s = matrix_from_rows(u, v), matrix_from_rows(w, u)
        d = bsr_from_triplets(2, 2, [1, 2, 2], [1, 1, 2], to([p, s, p]))
        e = bsr_transposed(d)
        blocks = _dense(d*e)
        @test blocks[1, 1] == p*transpose(p)
        @test blocks[1, 2] == p*transpose(s)
        @test blocks[2, 1] == s*transpose(p)
        @test blocks[2, 2] == s*transpose(s)+p*transpose(p)
        @test _dense(d+d) == 2*_dense(d)
        @test_throws DimensionMismatch bsr_mm(d, d)
    end
    @testset "Sparse block access" begin
        a = bsr_from_triplets(4, 4, [2, 2, 4], [1, 3, 2], [3.0, 2.0, 1.0])
        @test a[1, 1] == 0 && a[2, 3] == 2 && a[4, 2] == 1
        @test_throws BoundsError a[0, 1]
        @test [bsr_row_index(a, k) for k in 0:4] == [0, 2, 2, 4, 0]
        @test bsr_block_index(a, 4, 2) == 3
        @test bsr_block_index(a, 1, 5) == 0
    end
end
