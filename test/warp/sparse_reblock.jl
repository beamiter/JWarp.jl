function sparse_reblock_results(to)
    n = 36
    rows = repeat(Int32.(0:n-1), inner=4)
    cols = Int32[c for i in 0:n-1 for c in (i, (i+1)%n, (7i+9)%n, (13i+2)%n)]
    values = Float32[(k%17-8)/8 for k in 0:4n-1]
    a = bsr_from_triplets(n, n, rows, cols, to(values); index_base=0, drop_zeros=false)
    t = Tape()
    packed = bsr_copy(a; block_shape=(2,3), scalar_type=Float64, tape=t)
    vertical = bsr_copy(packed; block_shape=(6,1), tape=t)
    expanded = bsr_copy(vertical; block_shape=(1,1), scalar_type=Float32, tape=t)
    seed = Float32[(k%11-5)/4 for k in 0:bsr_nnz(expanded)-1]
    backward!(t, expanded.values; seed=to(seed))
    reblock_grad = gradient(t, a.values)
    mask = bsr_diag(to(ones(Float32,n)))
    bsr_assign!(mask, packed)
    reblock_diagonal = mask.values
    product = BSRBuffer(n,n,similar(a.values,n*n))
    total = BSRBuffer(n,n,similar(a.values,n*n))
    w = BSRPatternWorkspace(product)
    bsr_mm!(product, w, a, a)
    bsr_axpy!(total, w, product, a; alpha=2, beta=-3)
    # Convert Julia's one-based storage and column-major blocks to the
    # zero-based offsets, columns and row-major coefficient order in Warp.
    pattern(m) = [Array(m.offsets); Array(m.columns)[1:bsr_nnz(m)]] .- Int32(1)
    flat(m) = [x for block in Array(m.values) for x in transpose(block)]
    return (; reblock_grad, reblock_diagonal,
        reblock_23_indices=pattern(packed), reblock_23=flat(packed),
        reblock_61_indices=pattern(vertical), reblock_61=flat(vertical),
        reblock_11_indices=pattern(expanded), reblock_11=expanded.values,
        reblock_combined_indices=pattern(total),
        reblock_combined=Array(total.values)[1:bsr_nnz(total)])
end
