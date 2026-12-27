# Expand the active structure and numerical values independently of the
# reblocking routines. These small host matrices also check inactive tails.
function _expanded_blocks(a)
    h, w = JWarp._block_shape(eltype(a))
    dense = zeros(JWarp._scalar_type(eltype(a)), h*a.nrow, w*a.ncol)
    mask = falses(size(dense))
    offsets, columns, values = Array(a.offsets), Array(a.columns), Array(a.values)
    @test offsets[1] == 1 && issorted(offsets) && offsets[end] <= length(columns)+1
    for i in 1:a.nrow
        prev = 0
        for k in offsets[i]:offsets[i+1]-1
            j = columns[k]
            @test prev < j <= a.ncol
            prev = j
            rows, cols = (i-1)*h+1:i*h, (j-1)*w+1:j*w
            dense[rows,cols] .= values[k]
            mask[rows,cols] .= true
        end
    end
    return dense, mask
end

function _check_reblock(a, dense, mask)
    values, actual = _expanded_blocks(a)
    h, w = JWarp._block_shape(eltype(a))
    @test values == dense
    # A destination block exists iff any one of its scalar positions was
    # structural in the input, even when the value at that position was zero.
    expected = falses(size(dense))
    for j in 1:w:size(dense,2), i in 1:h:size(dense,1)
        rows, cols = i:i+h-1, j:j+w-1
        expected[rows,cols] .= any(@view mask[rows,cols])
    end
    @test actual == expected
    @test bsr_nnz(a)*h*w == count(expected)
end

function _test_reblock(to::F) where {F}
    rows = Int32[1, 1, 1, 2, 3, 5, 6, 6, 10, 10, 11]
    cols = Int32[1, 3, 5, 1, 2, 6, 6, 12, 1, 11, 6]
    vals = Float64[1, 2, 3, 4, 5, 6, 7, 0, -0.75, 0.125, -2]
    a = bsr_from_triplets(12, 12, rows, cols, to(vals))
    dense = zeros(12,12)
    mask = falses(12,12)
    for (i,j,v) in zip(rows,cols,vals)
        dense[i,j] = v
        mask[i,j] = true
    end
    @test bsr_nnz(a) == length(rows)
    b = bsr_copy(a; block_shape=(2,3), scalar_type=Float32)
    @test size(b) == (6,4)
    @test eltype(b) === JWarp.StaticArrays.SMatrix{2,3,Float32,6}
    _check_reblock(b, dense, mask)
    _, packed = _expanded_blocks(b)
    for shape in ((6,1), (1,6), (2,3), (1,1))
        c = bsr_copy(b; block_shape=shape, scalar_type=Float64)
        _check_reblock(c, dense, packed)
    end
    c = bsr_copy(b; structure_only=true)
    @test c.offsets !== b.offsets && c.columns !== b.columns && c.values !== b.values
    _check_reblock(c, zero(dense), packed)
    @test bsr_assign!(c, a; sync=true) === c
    _check_reblock(c, dense, mask)
    @test bsr_assign!(c, c) === c
    @test Array(c.values) == Array(b.values)
    bsr_assign!(c, c; structure_only=true)
    @test all(iszero, Array(c.values))

    # A fixed mask drops out-of-pattern coefficients and sets unfilled
    # target positions to zero, including any previous NaNs.
    d = bsr_diag(to(fill(NaN32, 12)))
    t = Tape()
    bsr_assign!(d, a; tape=t)
    @test Array(d.values) == diag(dense)
    backward!(t, d.values; seed=1)
    @test Array(gradient(t, a.values)) == (rows .== cols)
    @test all(iszero, Array(gradient(t, d.values)))
    @test Array(jvp(t,d.values,a.values=>1)) == diag(mask)
    t = Tape()
    e = bsr_copy(a; structure_only=true, tape=t)
    backward!(t, e.values; seed=1)
    @test all(iszero, Array(gradient(t,a.values)))
    @test all(iszero, Array(jvp(t,e.values,a.values=>1)))

    empty = bsr_from_triplets(0,6,Int[],Int[],to(Float32[]))
    @test size(bsr_copy(empty; block_shape=(2,3))) == (0,2)
    @test_throws ArgumentError bsr_copy(a; scalar_type=Int32)
    @test_throws ArgumentError bsr_copy(a; block_shape=(2,0))
    @test_throws ArgumentError bsr_copy(a; block_shape=(5,2))
    @test_throws ArgumentError bsr_copy(a; block_shape=2)
    @test_throws DimensionMismatch bsr_copy(b; block_shape=(3,3))
    @test_throws DimensionMismatch bsr_copy(b; block_shape=(2,2))
    @test_throws DimensionMismatch bsr_copy(bsr_diag(to(Float32[1,2,3])); block_shape=(2,1))
    @test_throws DimensionMismatch bsr_assign!(d, empty)
    @test_throws ArgumentError bsr_assign!(BSRBuffer(12,12,a.values), a)
end

function _test_symbolic_buffer(to::F) where {F}
    rows = Int32[1,1,1,2,2,3,4,4,5,6]
    cols = Int32[1,3,5,1,4,2,2,3,6,6]
    vals = Float64[1,2,3,4,-2,5,6,7,-0.5,1]
    a = bsr_from_triplets(6,6,rows,cols,to(copy(vals)))
    x = first(_expanded_blocks(a))
    storage() = BSRBuffer(6,6,to(fill(NaN,43)))
    src, product, total = storage(), storage(), storage()
    w = BSRPatternWorkspace(src)
    block = JWarp.StaticArrays.SMatrix{2,3,Float32,6}
    packed = BSRBuffer(3,2,to(fill(zero(block),9)))
    wp = BSRPatternWorkspace(packed)
    t = Tape()
    result = record!(t) do
        bsr_assign!(src, w, a)
        bsr_mm!(product, w, src, src)
        bsr_axpy!(total, w, product, src; alpha=2, beta=-3)
        bsr_assign!(packed, wp, total)
        bsr_copy(packed; block_shape=(1,1), scalar_type=Float64)
    end
    @test Array(w.status) == [0, bsr_nnz(total)]
    @test Array(wp.status) == [0, bsr_nnz(packed)]
    @test first(_expanded_blocks(product)) == x*x
    @test first(_expanded_blocks(total)) == first(_expanded_blocks(result)) == 2x*x-3x
    @test first(_expanded_blocks(product+src)) == x*x+x
    @test first(_expanded_blocks(a-src)) == zero(x)
    @test first(_expanded_blocks(src*a)) == x*x
    @test all(iszero, Array(total.columns)[bsr_nnz(total)+1:end])
    @test all(iszero, Array(total.values)[bsr_nnz(total)+1:end])
    # Masked writes leave the active pattern unchanged, including rows
    # with zero active entries and all spare slots.
    mask = last(_expanded_blocks(src))
    bsr_mm!(src, product, a; beta=2)
    @test first(_expanded_blocks(src)) == mask .* (x*x*x+2x)
    bsr_axpy!(src, product, a; alpha=1, beta=-1)
    @test first(_expanded_blocks(src)) == mask .* (x*x-x)
    @test last(_expanded_blocks(src)) == mask

    # Replace every intermediate pattern after recording. Replaying the
    # old trace must use its recorded offsets, columns and factor values.
    other = bsr_diag(to(ones(6)))
    for m in (src,product,total)
        bsr_assign!(m, w, other)
    end
    bsr_assign!(packed, wp, other)
    fill!(a.values, NaN)
    expected = [2*(sum(x[j,:])+sum(x[:,i]))-3 for (i,j) in zip(rows,cols)]
    for _ in 1:2
        backward!(t,result.values; seed=1)
        @test Array(gradient(t,a.values)) == expected
        @test all(iszero, Array(gradient(t,total.values)))
        @test all(iszero, Array(gradient(t,packed.values)))
        direction = to(Float64.(1:length(rows)))
        @test sum(Array(jvp(t,result.values,a.values=>direction))) == dot(expected,Array(direction))
    end

    # A failed publication must preserve even the old tail storage.
    tiny = BSRBuffer(6,6,to(fill(17.0,7)))
    bsr_assign!(tiny,w,other)
    before = map(Array,(tiny.values, tiny.columns, tiny.offsets))
    for op in (check->bsr_assign!(tiny,w,a; check),
        check->bsr_axpy!(tiny,w,a,other; check), check->bsr_mm!(tiny,w,a,other; check))
        @test op(false) === tiny
        @test Array(w.status)[1] == 1
        @test Array(w.status)[2] >= length(rows)
        @test map(Array,(tiny.values, tiny.columns, tiny.offsets)) == before
        @test_throws DimensionMismatch op(true)
        @test map(Array,(tiny.values, tiny.columns, tiny.offsets)) == before
    end
    @test_throws ArgumentError bsr_mm!(tiny,w,a,other; beta=1)
    @test_throws ArgumentError bsr_mm!(tiny,w,other,other; tape=Tape(), check=false)
    @test_throws ArgumentError bsr_assign!(tiny,w,tiny)
    @test_throws DimensionMismatch bsr_assign!(tiny,wp,other)
    @test map(Array,(tiny.values, tiny.columns, tiny.offsets)) == before
    empty = BSRBuffer(0,6,to(Float64[]))
    @test bsr_assign!(empty, BSRPatternWorkspace(empty), bsr_from_triplets(0,6,Int[],Int[],to(Float64[]))) === empty
    @test bsr_nnz(empty) == 0
end

function _test_shared_sparse_values(to::F) where {F}
    # A and B have different column maps but share both numerical entries.
    # Each entry must receive the contributions from both operand positions.
    values = to(Float64[2, 3])
    a, b = BSRBuffer(2, 2, values), BSRBuffer(2, 2, values)
    diagonal = bsr_diag(to(Float64[2, 3]))
    opposite = bsr_from_triplets(2, 2, Int32[1, 2], Int32[2, 1], to(Float64[2, 3]))
    w = BSRPatternWorkspace(a)
    bsr_assign!(a, w, diagonal)
    bsr_assign!(b, w, opposite)
    product = BSRBuffer(2, 2, similar(values, 4))
    total = BSRBuffer(2, 2, similar(values, 4))
    t = Tape()
    bsr_mm!(product, w, b, a; tape=t)
    bsr_axpy!(total, w, b, a; alpha=2, beta=-3, tape=t)
    @test Array(product.values) == [6, 6, 0, 0]
    @test Array(total.values) == [-6, 4, 6, -9]

    # Swap the input patterns and replace both output patterns before replay.
    bsr_assign!(a, w, opposite)
    bsr_assign!(b, w, diagonal)
    bsr_assign!(product, w, diagonal)
    bsr_assign!(total, w, opposite)
    fill!(values, NaN)
    for _ in 1:2
        backward!(t, product.values; seed=1)
        @test Array(gradient(t, values)) == [6, 4]
        @test Array(jvp(t, product.values, values=>1)) == [5, 5, 0, 0]
        backward!(t, total.values; seed=to(Float64[1, 2, 3, 4]))
        @test Array(gradient(t, values)) == [1, -6]
        @test Array(jvp(t, total.values, values=>to(Float64[2, -1]))) == [-6, 4, -2, 3]
    end
end

function test_sparse_reblock(to)
    @testset "Sparse block conversion and masked assignment" _test_reblock(to)
    @testset "Rebuilding sparse sums and products" _test_symbolic_buffer(to)
    @testset "Shared sparse values with different patterns" _test_shared_sparse_values(to)
end
