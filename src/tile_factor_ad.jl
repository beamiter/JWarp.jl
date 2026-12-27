# A single saved packed factor suffices for both derivatives. Apply the
# full permutation first so all panels are in their final row order.
struct _RecordedFactor{O,A,F,P,K} <: _TapeEntry
    out::O
    input::A
    factors::F
    pivots::P
    kind::K
    upper::Bool
    keep::Bool
end
_saved_bytes(e::_RecordedFactor) = sizeof(e.factors) + (e.pivots === nothing ? 0 : sizeof(e.pivots))

@inline function _factor_indices(perm, i, j, kind)
    @inbounds begin
        kind === Val(:lu) && return perm[i], j
        u, v = perm[i], perm[j]
        return max(u, v), min(u, v)
    end
end

# For a pivot block D and the panel E beneath it, L = E/D. Keep dE in
# the opposite triangle while evaluating dL = (dE - L*dD)/D.
@inline function _panel_jvp!(g, f, b, i, k, w, kind, upper)
    d, x = _tile_get(f, k, k, b, upper), _tile_get(f, i, k, b, upper)
    @inbounds begin
        if kind === Val(:ldlt)
            g[k, i] = g[i, k]
            if w == 2
                g[k+1, i] = g[i, k+1]
                y = _tile_get(f, i, k+1, b, upper)
                u = g[i, k] - x*g[k, k] - y*g[k+1, k]
                v = g[i, k+1] - x*g[k+1, k] - y*g[k+1, k+1]
                g[i, k], g[i, k+1] = _solve_pivot_pair(d, _tile_get(f, k+1, k, b, upper),
                    _tile_get(f, k+1, k+1, b, upper), u, v)
                return
            end
        end
        g[i, k] = (g[i, k] - x*g[k, k])/d
    end
end

@inline function _ldlt_panel(f, b, i, k, w, upper)
    x = _tile_get(f, i, k, b, upper)
    a = _tile_get(f, k, k, b, upper)
    w == 1 && return x*a, zero(a)
    y = _tile_get(f, i, k+1, b, upper)
    h, c = _tile_get(f, k+1, k, b, upper), _tile_get(f, k+1, k+1, b, upper)
    return x*a + y*h, x*h + y*c
end

@inline function _schur_jvp!(g, f, b, i, j, k, w, kind, upper)
    @inbounds if kind === Val(:lu)
        g[i, j] -= g[i, k]*f[k, j, b] + f[i, k, b]*g[k, j]
    elseif i >= j
        x = _tile_get(f, i, k, b, upper)
        if kind === Val(:cholesky)
            g[i, j] -= g[i, k]*_tile_get(f, j, k, b, upper) + x*g[j, k]
        else
            u, v = _ldlt_panel(f, b, j, k, w, upper)
            g[i, j] -= g[i, k]*u + x*g[k, j]
            if w == 2
                g[i, j] -= g[i, k+1]*v + _tile_get(f, i, k+1, b, upper)*g[k+1, j]
            end
        end
    end
end

# Pull back the Schur update, then the panel solve. For LDLᵀ the update
# subtracts L*E' from the stored triangle. Its two contributions to dE
# are distinct, and only the one through L contributes to dD.
@inline function _panel_vjp!(g, f, b, i, k, n, w, kind, upper)
    @inbounds begin
        u, v = g[i, k], zero(eltype(g))
        d = _tile_get(f, k, k, b, upper)
        if kind === Val(:lu)
            v = g[k, i]
            for j in (k+1):n
                u -= g[i, j]*f[k, j, b]
                v -= g[j, i]*f[j, k, b]
            end
            g[i, k], g[k, i] = u/d, v
        elseif kind === Val(:cholesky)
            for j in (k+1):n
                s = g[max(i, j), min(i, j)]
                u -= (i == j ? 2s : s)*_tile_get(f, j, k, b, upper)
            end
            g[i, k] = u/d
        else
            w == 2 && (v = g[i, k+1])
            for j in (k+w):i
                x, y = _ldlt_panel(f, b, j, k, w, upper)
                u -= g[i, j]*x
                v -= g[i, j]*y
            end
            if w == 2
                u, v = _solve_pivot_pair(d, _tile_get(f, k+1, k, b, upper),
                    _tile_get(f, k+1, k+1, b, upper), u, v)
                g[k+1, i] = v
            else
                u /= d
            end
            g[k, i] = u
            for j in i:n
                u -= g[j, i]*_tile_get(f, j, k, b, upper)
                if w == 2
                    v -= g[j, i]*_tile_get(f, j, k+1, b, upper)
                end
            end
            g[i, k] = u
            w == 2 && (g[i, k+1] = v)
        end
    end
end

@inline function _pivot_vjp!(g, f, b, k, n, w, kind, upper)
    @inbounds begin
        for i in (k+w):n
            x = _tile_get(f, i, k, b, upper)
            u = kind === Val(:ldlt) ? g[k, i] : g[i, k]
            g[k, k] -= x*u
            if w == 2
                y, v = _tile_get(f, i, k+1, b, upper), g[k+1, i]
                g[k+1, k] -= y*u + x*v
                g[k+1, k+1] -= y*v
            end
        end
        if kind === Val(:cholesky)
            g[k, k] /= 2*_tile_get(f, k, k, b, upper)
        end
    end
end

@kernel function _factor_derivative!(out, src, f, pivots, kind, upper, keep, inplace,
    ::Val{Reverse}, ::Val{N}, ::Val{W}) where {Reverse,N,W}
    b = @index(Group, Linear)
    lane = @index(Local, Linear)
    n = @uniform size(f, 1)
    g = @localmem eltype(f) (N, N)
    perm = @localmem Int32 N
    blocks = @localmem Int32 N
    if lane == 1
        _tile_permutation!(perm, blocks, pivots, b, n, kind)
    end
    @synchronize
    @inbounds for t in (lane-1):W:(n*n-1)
        i, j = rem(t, n)+1, div(t, n)+1
        if kind === Val(:lu) || i >= j
            u, v = Reverse ? (i, j) : _factor_indices(perm, i, j, kind)
            g[i, j] = _tile_get(src, u, v, b, upper)
        end
    end
    @synchronize
    for k in (Reverse ? (n:-1:1) : (1:1:n))
        @inbounds if !Reverse && kind === Val(:cholesky) && lane == 1
            g[k, k] /= 2*_tile_get(f, k, k, b, upper)
        end
        @synchronize
        @inbounds if blocks[k] != 0
            for i in (k+blocks[k]+lane-1):W:n
                if Reverse
                    _panel_vjp!(g, f, b, i, k, n, blocks[k], kind, upper)
                else
                    _panel_jvp!(g, f, b, i, k, blocks[k], kind, upper)
                end
            end
        end
        @synchronize
        @inbounds if blocks[k] != 0
            if Reverse
                lane == 1 && _pivot_vjp!(g, f, b, k, n, blocks[k], kind, upper)
            else
                start = k+blocks[k]
                m = n-start+1
                for t in (lane-1):W:(m*m-1)
                    _schur_jvp!(g, f, b, start+rem(t, m), start+div(t, m), k, blocks[k], kind, upper)
                end
            end
        end
        @synchronize
    end
    @inbounds for t in (lane-1):W:(n*n-1)
        i, j = rem(t, n)+1, div(t, n)+1
        if kind === Val(:lu) || i >= j
            u, v = Reverse ? _factor_indices(perm, i, j, kind) : (i, j)
            old = Reverse && !inplace ? _tile_get(out, u, v, b, upper) : zero(eltype(f))
            _tile_set!(out, u, v, b, upper, old+g[i, j])
        elseif !keep && (!Reverse || inplace)
            _tile_set!(out, i, j, b, upper, zero(eltype(f)))
        end
        if Reverse && !inplace
            _tile_set!(src, i, j, b, upper, zero(eltype(f)))
        end
    end
end

function _factor_replay!(e, out, src, reverse)
    _factor_launch!(_factor_derivative!, out, src, e.factors, e.pivots, e.kind, e.upper, e.keep,
        e.out === e.input, reverse; n=size(e.factors, 1), count=size(e.factors, 3))
    return nothing
end
_reverse_launch!(e::_RecordedFactor, adjoints) =
    _factor_replay!(e, adjoints[e.input], adjoints[e.out], Val(true))
_forward_launch!(e::_RecordedFactor, tangents) =
    _factor_replay!(e, tangents[e.out], tangents[e.input], Val(false))
