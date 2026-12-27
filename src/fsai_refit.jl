# Refit a compact factor in private storage. Both G and GT are published
# only after all rows and (by default) the original topology have passed.

@kernel function _fsai_transpose_indices!(mapping, g, gt)
    i = @index(Global, Linear)
    @inbounds for k in g.offsets[i]:(g.offsets[i+1]-1)
        mapping[k] = bsr_block_index(gt, g.columns[k], i)
    end
end

@kernel function _fsai_compare!(status, a, original)
    k = @index(Global, Linear)
    @inbounds begin
        changed = k <= length(a.offsets) && a.offsets[k] != original.offsets[k]
        changed |= k <= length(a.columns) && a.columns[k] != original.columns[k]
        changed && atomic_add!(status, 1, Int32(1))
    end
end

function _fsai_refit_row!(next, g, order, a, d, w, opts, i, t)
    F = eltype(next)
    @inbounds begin
        start = Int(g.offsets[i])
        stop = Int(g.offsets[i+1])-1
        count = stop-start+1
        _fsai_init!(w, t, i)
        good = d[i] > 0
        repaired = false
        if good
            for p in 2:count
                w.support[t, p] = g.columns[order[start+p-1]]
                status = _fsai_border!(w, t, p, a, d, opts.floor, opts.regularize)
                repaired |= status == 1
                if status == 2
                    good = false
                    break
                end
            end
        end
        if good
            _fsai_backsolve!(w, t, count)
            norm = w.z[t, 1]
            good = isfinite(norm) && norm > 0
            scale = good ? inv(sqrt(norm)) : zero(norm)
            for k in 1:count
                v = _fsai_weight(w, t, k, d, scale, F)
                good &= isfinite(v) && (k > 1 || v > 0)
                next[order[start+k-1]] = v
            end
        end
        if !good && opts.regularize
            # The diagonal is the last entry in canonical lower-triangular
            # storage. Keep every other position as an explicit zero.
            for k in start:(stop-1)
                next[k] = zero(F)
            end
            diag = F(d[i])
            next[stop] = isfinite(diag) && diag > 0 ? diag : one(F)
        end
        return good, repaired
    end
end

@kernel function _fsai_refit!(next, g, order, a, d, w, opts, status, start, ready)
    t = @index(Global, Linear)
    @inbounds if _bucket_active(ready) && status[1] == 0
        ok, repaired = _fsai_refit_row!(next, g, order, a, d, w, opts, start+t, t)
        if !ok
            atomic_add!(status, 3, Int32(1))
        elseif repaired
            atomic_add!(status, 4, Int32(1))
        end
    end
end

@inline function _fsai_can_publish(status, regularize)
    @inbounds return status[1] == 0 && (regularize || (status[2] == 0 && status[3] == 0))
end

@kernel function _fsai_publish!(values, transposed, next, mapping, status, regularize, offsets, ready)
    k = @index(Global, Linear)
    @inbounds if _bucket_active(ready) && k < offsets[end] && _fsai_can_publish(status, regularize)
        values[k] = next[k]
        transposed[mapping[k]] = next[k]
    end
end

function _fsai_refit_plan(a, g, gt, order, w, d, opts, validate, deferred=nothing)
    original = validate ? (; offsets=copy(a.offsets), columns=copy(a.columns)) : nothing
    mapping = similar(order)
    if deferred === nothing
        launch!(_fsai_transpose_indices!, mapping, g, gt; ndrange=g.nrow, tape=nothing)
    end
    return (; original, nnz=bsr_nnz(a), order, mapping, w, d, opts, next=similar(g.values), deferred)
end
