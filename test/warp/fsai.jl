function fsai_operator(to, T, block, changed)
    function value(i, j)
        d = abs(i-j)
        d == 0 && return T(5 + (7i)%13/8 + (changed ? 1.25 : 0))
        v = d == 1 ? -1-(i+j)%3/16 : d == 4 ? 7/16 : d == 9 ? -3/16-(i+j)%5/128 : 0
        return T(changed ? v*(0.25+(i+j)%7/16) : v)
    end
    raw = [value(i, j) for i in 0:41, j in 0:41]
    mat = block ? [Mat33{T}(raw[i:i+2, j:j+2]) for i in 1:3:42, j in 1:3:42] : raw
    ij = findall(!iszero, mat)
    return bsr_from_triplets(size(mat)..., first.(Tuple.(ij)), last.(Tuple.(ij)), to(mat[ij]))
end

function fsai_results(to)
    fsai_pattern = zeros(Int32, 42, 42, 4)
    fsai_factors = zeros(Float32, 42, 42, 4)
    fsai_products = zeros(Float32, 42, 4)
    fsai_solutions = zeros(Float32, 42, 8)
    for (T, block) in ((Float32, false), (Float64, true))
        a = fsai_operator(to, T, block, false)
        m = FSAI(a; max_row_size=6, max_step_size=2, kap_tolerance=1e-4,
            reuse_pattern=true, factor_dtype=Float32)
        data = T[((11i)%31 - 15)/16 for i in 0:41]
        b = to(block ? copy(reinterpret(Vec3d, data)) : data)
        x = similar(b)
        for changed in (false, true)
            if changed
                a = fsai_operator(to, T, block, true)
                fsai_update!(m, a)
            end
            j = 1+2block+changed
            offsets, cols, vals = map(Array, (m.G.offsets, m.G.columns, m.G.values))
            for row in 1:42, k in offsets[row]:(offsets[row+1]-1)
                fsai_pattern[row, cols[k], j] = 1
                fsai_factors[row, cols[k], j] = vals[k]
            end
            fsai_apply!(x, m, b)
            fsai_products[:, j] .= reinterpret(T, Array(x))
            for (method, solve!) in enumerate((cg!, cr!))
                fill!(x, zero(eltype(x)))
                result = solve!(x, a, b; M=m, tol=1e-6, maxiter=40)
                @assert result.converged
                fsai_solutions[:, 2(j-1)+method] .= reinterpret(T, Array(x))
            end
        end
    end
    return (; fsai_pattern, fsai_factors, fsai_products, fsai_solutions)
end
