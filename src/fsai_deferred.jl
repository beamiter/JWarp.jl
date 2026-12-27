# Selection is gated by a device flag. A graph may contain both paths:
# refit skips uninitialized supports, and selection leaves a published
# pattern alone. Invalid first data permit another attempt on the next replay.

@kernel function _fsai_identity!(offsets, columns, values)
    i = @index(Global, Linear)
    @inbounds begin
        offsets[i] = i
        if i < length(offsets)
            columns[i] = i
            values[i] = one(eltype(values))
        end
    end
end

function _fsai_identity(prototype, n, capacity)
    g = BSRBuffer(n, n, fill!(similar(prototype, capacity), zero(eltype(prototype))))
    launch!(_fsai_identity!, g.offsets, g.columns, g.values; tape=nothing)
    return g
end

function _fsai_deferred(a, status, d, w, opts, columns, values, offsets, validate)
    n, capacity = length(d), length(values)
    g = _fsai_identity(values, n, capacity)
    gt = _fsai_identity(values, n, capacity)
    ready = fill!(similar(status, 1), 0)
    state = (; ready, details=fill!(similar(status, 3), 0))
    deferred = (; columns, values, offsets, state, active=similar(ready),
        scan=_ScanWorkspace(offsets), buckets=BSRTripletWorkspace(gt, capacity))
    plan = _fsai_refit_plan(a, g, gt, similar(g.columns), w, d, opts, validate, deferred)
    scratch = similar(d)
    synchronize(get_backend(a))
    return FSAI(a, g, gt, nothing, scratch, plan, status, ready, state.details)
end

@kernel function _fsai_start_selection!(offsets, state)
    i = @index(Global, Linear)
    @inbounds begin
        offsets[i] = i == 1 ? 1 : 0
        if i == 1 && _fsai_pending(state)
            state.details[2] = 0
            state.details[3] = 0
        end
    end
end

@kernel function _fsai_select_offsets!(offsets, src, state, status, regularize, active)
    i = @index(Global, Linear)
    publish = _fsai_pending(state) && _fsai_can_publish(status, regularize)
    @inbounds begin
        i == 1 && (active[1] = publish)
        publish && (offsets[i] = src[i])
    end
end

@kernel function _fsai_finish_selection!(ready, active)
    @inbounds if _bucket_active(active)
        ready[1] = 1
    end
end

function _fsai_try_select!(m, a, selection)
    plan, status = m.plan, m.update_status
    n, lanes = length(plan.d), size(plan.w.support, 1)
    (; columns, values, offsets, state, active, scan, buckets) = selection
    launch!(_fsai_start_selection!, offsets, state; tape=nothing)
    for start in 0:lanes:(n-1)
        launch!(_fsai_select!, columns, values, offsets, status, a, plan.d, plan.w,
            plan.opts, start, state; ndrange=min(lanes, n-start), tape=nothing)
    end
    _scan_inclusive!(offsets, scan)
    launch!(_fsai_select_offsets!, m.G.offsets, offsets, state, status,
        plan.opts.regularize, active; tape=nothing)
    launch!(_fsai_pack!; dim=n, inputs=(m.G, plan.order, columns, values, active), tape=nothing)
    _transpose_buckets!(m.GT, buckets, m.G, plan.mapping, nothing, active)
    launch!(_fsai_finish_selection!, state.ready, active; tape=nothing)
    return nothing
end
