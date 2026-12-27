struct _RecordedTileSolve{O,A,B,X,F,P,K} <: _TapeEntry
    out::O
    matrix::A
    rhs::B
    solution::X
    factors::F
    pivots::P
    kind::K
    upper::Bool
    transposed::Bool
    nrhs::Int
end
_saved_bytes(e::_RecordedTileSolve) =
    sizeof(e.solution) + sizeof(e.factors) + (e.pivots === nothing ? 0 : sizeof(e.pivots))

@inline function _add_tile_grad!(df, i, j, b, upper, v)
    _tile_set!(df, i, j, b, upper, _tile_get(df, i, j, b, upper)+v)
end

# Transform z and its tangent through the block diagonal. In reverse
# mode v holds the adjoint of D*z. Accumulate into D before overwriting z.
@inline function _solve_block_grad!(z, v, f, df, b, i, w, upper, reverse)
    @inbounds if w == 1
        d = f[i, i, b]
        if reverse
            df[i, i, b] -= v[i]*z[i]
            v[i] *= d
        else
            v[i] = d*v[i] + df[i, i, b]*z[i]
        end
        z[i] *= d
    elseif w == 2
        a, h, c = f[i, i, b], _tile_get(f, i+1, i, b, upper), f[i+1, i+1, b]
        x, y = z[i], z[i+1]
        s, t = v[i], v[i+1]
        z[i], z[i+1] = a*x + h*y, h*x + c*y
        v[i], v[i+1] = a*s + h*t, h*s + c*t
        if reverse
            df[i, i, b] -= s*x
            df[i+1, i+1, b] -= t*y
            _add_tile_grad!(df, i+1, i, b, upper, -s*y-t*x)
        else
            dh = _tile_get(df, i+1, i, b, upper)
            v[i] += df[i, i, b]*x + dh*y
            v[i+1] += dh*x + df[i+1, i+1, b]*y
        end
    end
end

@inline function _solve_factor_grad!(df, b, i, j, y, q, z, v, blocks, kind, upper)
    @inbounds if kind === Val(:lu)
        df[i, j, b] -= i > j ? q[i]*z[j] : v[i]*y[j]
    elseif _tile_symmetric(kind)
        if i >= j && !(kind === Val(:ldlt) && (i == j || (i == j+1 && blocks[j] == 2)))
            _add_tile_grad!(df, i, j, b, upper, -q[i]*z[j]-y[i]*v[j])
        end
    elseif kind === Val(:lower) ? i >= j : i <= j
        df[i, j, b] -= q[i]*y[j]
    end
end

# P*A*Q' = L*D*R, y = Q*x. In forward mode subtract d(L*D*R)*y
# from P*db before solving. In reverse mode solve A'*lambda = dx first,
# then use q = P*lambda and the outer product -q*y' to differentiate the
# packed factors. A workgroup owns all columns of one system, so shared
# factor gradients accumulate in column order without atomics. For a
# transposed LU solve the reverse pass exchanges the roles of x and
# lambda, and the forward pass uses U' and L' in place of L and U.
@kernel function _tile_solve_terms!(out, src, df, f, pivots, x, nrhs, kind, upper, inplace,
    ::Val{Reverse}, ::Val{Transposed}, ::Val{N}, ::Val{W}) where {Reverse,Transposed,N,W}
    b = @index(Group, Linear)
    lane = @index(Local, Linear)
    n = @uniform size(f, 1)
    y = @localmem eltype(f) N
    q = @localmem eltype(f) N
    z = @localmem eltype(f) N
    v = @localmem eltype(f) N
    perm = @localmem Int32 N
    blocks = @localmem Int32 N
    if lane == 1
        _tile_permutation!(perm, blocks, pivots, b, n, kind)
    end
    @synchronize
    for r in 1:nrhs
        @inbounds for i in lane:W:n
            offset = ((b-1)*nrhs+r-1)*n
            if Transposed && Reverse
                y[i] = src[offset+i]
                q[i] = x[offset+perm[i]]
            else
                y[i] = x[offset+(!Transposed && kind === Val(:lu) ? i : perm[i])]
                Reverse && (q[i] = src[offset+perm[i]])
            end
        end
        @synchronize
        @inbounds for i in lane:W:n
            t, u = zero(eltype(f)), zero(eltype(f))
            for j in i:n
                flip = Transposed && !Reverse
                row, col = flip ? (j, i) : (i, j)
                t += _tri_entry(f, blocks, row, col, b, kind, upper, flip, false)*y[j]
                if Reverse
                    u += _tri_entry(f, blocks, j, i, b, kind, upper, true, false)*q[j]
                else
                    u += _tri_entry(df, blocks, row, col, b, kind, upper, flip, true)*y[j]
                end
            end
            z[i], v[i] = t, u
        end
        @synchronize
        @inbounds if kind === Val(:ldlt)
            for i in lane:W:n
                _solve_block_grad!(z, v, f, df, b, i, blocks[i], upper, Reverse)
            end
        end
        @synchronize
        @inbounds if Reverse
            for t in (lane-1):W:(n*n-1)
                _solve_factor_grad!(df, b, rem(t, n)+1, div(t, n)+1, y, q, z, v, blocks, kind, upper)
            end
            if !inplace
                for i in lane:W:n
                    k = ((b-1)*nrhs+r-1)*n+i
                    out[k] += src[k]
                    src[k] = zero(eltype(f))
                end
            end
        else
            for i in lane:W:n
                k = ((b-1)*nrhs+r-1)*n+(Transposed ? i : perm[i])
                val = src[k]
                for j in 1:i
                    row, col = Transposed ? (j, i) : (i, j)
                    val -= _tri_entry(df, blocks, row, col, b, kind, upper, !Transposed, true)*z[j]
                    val -= _tri_entry(f, blocks, row, col, b, kind, upper, !Transposed, false)*v[j]
                end
                out[k] = val
            end
        end
        @synchronize
    end
end

function _reverse_launch!(e::_RecordedTileSolve, adjoints)
    dx, df, db = adjoints[e.out], adjoints[e.matrix], adjoints[e.rhs]
    n, count = size(e.factors, 1), size(e.factors, 3)
    _launch_solves!(dx, e.factors, e.pivots, dx, e.nrhs, e.kind, e.upper, !e.transposed)
    _factor_launch!(_tile_solve_terms!, db, dx, df, e.factors, e.pivots, e.solution, e.nrhs,
        e.kind, e.upper, e.out === e.rhs, Val(true), Val(e.transposed); n, count)
    return nothing
end

function _forward_launch!(e::_RecordedTileSolve, tangents)
    dx, df, db = tangents[e.out], tangents[e.matrix], tangents[e.rhs]
    n, count = size(e.factors, 1), size(e.factors, 3)
    _factor_launch!(_tile_solve_terms!, dx, db, df, e.factors, e.pivots, e.solution, e.nrhs,
        e.kind, e.upper, e.out === e.rhs, Val(false), Val(e.transposed); n, count)
    _launch_solves!(dx, e.factors, e.pivots, dx, e.nrhs, e.kind, e.upper, e.transposed)
    return nothing
end
