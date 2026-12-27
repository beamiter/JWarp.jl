function tile_factor_results(to)
    raw = cat(
        Float32[0 0 0 4; 0 0 3 0; 0 2 0 0; 5 0 0 0],
        Float32[0 1.5 0 2; 2 0 1 1; 4 0 5 -2; 0 2 1 -1],
        Float32[0 1 3 0; 1 0 0 2; 5 1 0 2; 1 2 -1 0.25],
        Float32[4 1 -2 0.25; 7 1 0 -1; 0 2 3 1; 1 0.5 1.5 -4]; dims=3)
    a = to(raw)
    s = to(raw + permutedims(raw, (2, 1, 3)))
    h = to(cat((m*transpose(m)+2*one(m) for m in eachslice(raw; dims=3))...; dims=3))
    weights = Float32[(mod(16b+4i+j, 17)-8)/8 for i in 0:3, j in 0:3, b in 0:3]
    seed = to(weights)
    tape = Tape()
    lu, rows, i = tile_lu(a; tape)
    ld, swaps, j = tile_ldlt(s; fill_mode=:upper, tape)
    chol = tile_cholesky(h; tape)
    backward!(tape, lu=>seed, ld=>seed, chol=>seed)
    rhs = to(weights[:, 1:2, :])
    lower = tile_lower_solve(chol, rhs)
    transposed = PermutedDimsArray(chol, (2, 1, 3))
    upper = tile_upper_solve(transposed, rhs)
    diagonal = tile_diag_add(transposed, to(weights[:, 1, :]))
    spd = tile_cholesky_solve(chol, rhs)
    return (;
        tile_packed=cat(Array(lu), Array(ld), Array(chol); dims=3),
        tile_factor_grad=cat((Array(gradient(tape, x)) for x in (a, s, h))...; dims=3),
        tile_solutions=cat(Array(lower), Array(upper), Array(spd); dims=3),
        tile_diagonal=Array(diagonal),
        tile_pivots=hcat(Array(rows), Array(swaps)),
        tile_info=vcat(Array(i), Array(j)),
    )
end
