function sparse_buffer_results(to)
    n = 67
    x = to(Float32[((i*11)%31-15)/16 for i in 0:n-1])
    y, f = similar(x, 2n), similar(x)
    a = BSRBuffer(2n, n, similar(x, 4n))
    at = BSRBuffer(n, 2n, similar(x, 4n))
    work = BSRTripletWorkspace(a, 6n)
    tw = BSRTripletWorkspace(at, 4n)
    incidence_counts = Matrix{Int32}(undef, 2, 4)
    incidence_loads = Matrix{Float32}(undef, 2n, 4)
    incidence_forces = Matrix{Float32}(undef, n, 4)
    incidence_direct = similar(incidence_forces)
    incidence_derivatives = Matrix{Float32}(undef, 6n, 4)
    for (j, braces) in enumerate((0, 23, 67, 45))
        rows = repeat(Int32.(0:2n-1), inner=3)
        cols = Vector{Int32}(undef, 6n)
        values = Vector{Float32}(undef, 6n)
        for i in 0:2n-1
            r = i%n
            c = (r + (i < n ? 1 : 5 + braces%17))%n
            w = (1+i%5)/4
            cols[3i+1:3i+3] .= (r, c, r)
            values[3i+1:3i+3] .= (w/4, -w, 3w/4)
        end
        r, c, v = map(to, (rows, cols, values))
        count = to(Int32[3*(n+braces)])
        t = Tape()
        record!(t) do
            bsr_set_from_triplets!(a, work, r, c, v; count, index_base=0)
            bsr_set_transpose!(at, tw, a)
            bsr_mv!(y, a, x)
            bsr_mv!(f, at, y)
        end
        backward!(t, f; seed=x)
        incidence_counts[:, j] .= (bsr_nnz(a), bsr_nnz(at))
        incidence_loads[:, j] .= Array(y)
        incidence_forces[:, j] .= Array(f)
        incidence_direct[:, j] .= Array(bsr_mv!(similar(f), a, y; transpose=true))
        incidence_derivatives[:, j] .= Array(gradient(t, v))
    end
    return (; incidence_counts, incidence_loads, incidence_forces, incidence_direct, incidence_derivatives)
end
