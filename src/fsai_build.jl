# A scalar row of the inverse factor has support S = (i, j₂, …, jₚ).
# Equilibrate C = D*A*D, Dᵢᵢ = 1/sqrt(Aᵢᵢ), and solve C[S,S]*z = e₁.
# In this order the normalizing entry is always z₁. Only the final sparse
# factor is sorted. Numerical refits must use the original order of growth.

@inline _fsai_entry(a::BSRMatrix{<:AbstractFloat}, i, j) = @inbounds a[i, j]
@inline function _fsai_entry(a::BSRMatrix{B}, i, j) where {B}
    b = first(_block_shape(B))
    row, r = divrem(i-1, b)
    col, c = divrem(j-1, b)
    @inbounds return a[row+1, col+1][r+1, c+1]
end

# Check offset bounds before traversing a row. A failed topology check must
# inhibit all numerical reads, including in an asynchronously replayed graph.
@kernel function _fsai_validate!(status, a)
    i = @index(Global, Linear)
    @inbounds begin
        if a.nrow == 0
            valid = a.offsets[1] == 1 && isempty(a.columns)
        else
            first, stop = a.offsets[i], a.offsets[i+1]
            valid = 1 <= first <= stop <= length(a.columns)+1 &&
                (i > 1 || first == 1) && (i < a.nrow || stop == length(a.columns)+1)
            if valid
                prev = Int32(0)
                for k in first:(stop-1)
                    j = a.columns[k]
                    valid &= prev < j <= a.ncol
                    prev = j
                end
            end
        end
        valid || atomic_add!(status, 1, Int32(1))
    end
end

@kernel function _fsai_scale!(d, a, status)
    i = @index(Global, Linear)
    @inbounds if status[1] == 0
        v = _fsai_entry(a, i, i)
        if isfinite(v) && v > 0
            d[i] = inv(sqrt(v))
        else
            d[i] = zero(v)
            atomic_add!(status, 2, Int32(1))
        end
    end
end

# The leading dimension indexes independent workers. Tiling the rows keeps
# the quadratic Cholesky scratch bounded even on very large input meshes.
function _fsai_workspace(prototype, T, n, width, step)
    triangle = width*(width+1) ÷ 2
    bytes = (triangle + 2width + step)*sizeof(T) + (width+step)*sizeof(Int32)
    lanes = max(1, min(n, (16*1024^2) ÷ bytes))
    mat(S, k) = similar(prototype, S, lanes, k)
    return (; support=mat(Int32, width), L=mat(T, triangle), y=mat(T, width),
        z=mat(T, width), candidates=mat(Int32, step), scores=mat(T, step))
end

@inline _fsai_offset(p) = p*(p-1) ÷ 2

@inline function _fsai_init!(w, t, i)
    T = eltype(w.L)
    @inbounds begin
        w.support[t, 1] = i
        w.L[t, 1] = one(T)
        w.y[t, 1] = one(T)
        w.z[t, 1] = one(T)
    end
end

# Extend the local Cholesky factor and forward solve by a single row.
# Return 0 for a successful pivot, 1 for a repaired pivot and 2 for rejection.
function _fsai_border!(w, t, p, a, d, floor, regularize)
    T = eltype(d)
    row = _fsai_offset(p)
    pivot, rhs = one(T), zero(T)
    @inbounds begin
        i = w.support[t, p]
        iszero(d[i]) && return 2
        for k in 1:(p-1)
            j = w.support[t, k]
            iszero(d[j]) && return 2
            s = (d[i]*_fsai_entry(a, i, j))*d[j]
            prev = _fsai_offset(k)
            for h in 1:(k-1)
                s -= w.L[t, row+h]*w.L[t, prev+h]
            end
            l = s/w.L[t, prev+k]
            w.L[t, row+k] = l
            pivot -= l*l
            rhs -= l*w.y[t, k]
        end
        isfinite(pivot) || return 2
        repaired = pivot <= floor
        repaired && !regularize && return 2
        diag = sqrt(max(pivot, floor))
        w.L[t, row+p] = diag
        w.y[t, p] = rhs/diag
        return Int(repaired)
    end
end

function _fsai_backsolve!(w, t, p)
    @inbounds for k in p:-1:1
        s = w.y[t, k]
        for j in (k+1):p
            s -= w.L[t, _fsai_offset(j)+k]*w.z[t, j]
        end
        w.z[t, k] = s/w.L[t, _fsai_offset(k)+k]
    end
    return nothing
end

# Keep only the best distinct candidates. A column can be reached through
# several rows. Once rejected from a full list its score can never qualify
# later in the same step. Smaller column numbers win ties.
function _fsai_consider!(w, t, p, a, d, j, count, limit)
    score = zero(eltype(d))
    @inbounds begin
        for k in 1:p
            col = w.support[t, k]
            col == j && return count
            score += (d[j]*_fsai_entry(a, j, col))*d[col]*w.z[t, k]
        end
        score = abs(score)
        score > 0 || return count
        at = 1
        while at <= count
            old = w.candidates[t, at]
            old == j && return count
            merit = w.scores[t, at]
            (merit < score || (merit == score && old > j)) && break
            at += 1
        end
        at > limit && return count
        count = min(limit, count+1)
        for k in count:-1:(at+1)
            w.candidates[t, k] = w.candidates[t, k-1]
            w.scores[t, k] = w.scores[t, k-1]
        end
        w.candidates[t, at] = j
        w.scores[t, at] = score
        return count
    end
end

function _fsai_frontier!(w, t, p, a, d, i, limit)
    b = first(_block_shape(eltype(a)))
    count = 0
    @inbounds for k in 1:p
        row = (w.support[t, k]-1) ÷ b + 1
        for entry in a.offsets[row]:(a.offsets[row+1]-1)
            start = b*(a.columns[entry]-1)
            start+1 >= i && break
            for j in (start+1):min(start+b, i-1)
                count = _fsai_consider!(w, t, p, a, d, j, count, limit)
            end
        end
    end
    return count
end

function _fsai_grow!(w, t, a, d, i, opts)
    _fsai_init!(w, t, i)
    p, truncated = 1, false
    width = min(i, size(w.support, 2))
    @inbounds while p < width
        limit = min(width-p, size(w.candidates, 2))
        count = _fsai_frontier!(w, t, p, a, d, i, limit)
        count == 0 && break
        old = w.z[t, 1]
        for k in 1:count
            w.support[t, p+1] = w.candidates[t, k]
            if _fsai_border!(w, t, p+1, a, d, opts.floor, false) == 2
                truncated = true
                break
            end
            p += 1
        end
        _fsai_backsolve!(w, t, p)
        truncated && break
        if opts.kap > 0 && one(old)-old/w.z[t, 1] <= opts.kap
            break
        end
    end
    return p, truncated
end

@inline function _fsai_weight(w, t, k, d, scale, ::Type{F}) where {F}
    @inbounds return F((w.z[t, k]*scale)*d[w.support[t, k]])
end

@inline _fsai_pending(::Nothing) = true
@inline _fsai_pending(state) = @inbounds iszero(state.ready[1])

@kernel function _fsai_select!(columns, values, offsets, status, a, d, w, opts, start, state)
    t = @index(Global, Linear)
    i = t+start
    repair = state !== nothing && opts.regularize
    @inbounds if _fsai_pending(state) && status[1] == 0 && (status[2] == 0 || repair)
        if iszero(d[i])
            _fsai_init!(w, t, i)
            p, truncated = 1, false
        else
            p, truncated = _fsai_grow!(w, t, a, d, i, opts)
        end
        if truncated
            if state === nothing
                atomic_add!(status, 4, Int32(1))
            else
                atomic_add!(state.details, 2, Int32(1))
            end
        end
        norm = w.z[t, 1]
        valid = isfinite(norm) && norm > 0
        scale = valid ? inv(sqrt(norm)) : zero(norm)
        for k in 1:p
            v = _fsai_weight(w, t, k, d, scale, eltype(values))
            valid &= isfinite(v) && (k > 1 || v > 0)
            columns[i, k] = w.support[t, k]
            values[i, k] = v
        end
        if !valid
            atomic_add!(status, 3, Int32(1))
            if state !== nothing
                atomic_add!(state.details, 3, Int32(1))
            end
            if repair
                p = 1
                diag = eltype(values)(d[i])
                values[i, 1] = isfinite(diag) && diag > 0 ? diag : one(diag)
            end
        end
        offsets[i+1] = p
    end
end

# Insert the short rows into canonical CSR order. The compact rank map
# restores selection order for later refits without retaining a padded copy.
@kernel function _fsai_pack!(g, order, columns, values, active)
    i = @index(Global, Linear)
    @inbounds if _bucket_active(active)
        start = Int(g.offsets[i])
        count = g.offsets[i+1]-start
        for k in 1:count
            col, value = columns[i, k], values[i, k]
            j = start+k-1
            while j > start && g.columns[j-1] > col
                g.columns[j] = g.columns[j-1]
                g.values[j] = g.values[j-1]
                j -= 1
            end
            g.columns[j] = col
            g.values[j] = value
        end
        if order !== nothing
            for k in 1:count
                order[start+k-1] = bsr_block_index(g, i, columns[i, k])
            end
        end
    end
end
