# Topology is fixed during replay. Snapshot the positions and coefficients,
# since both may be overwritten by later launches on the same tape.
_snapshot_space(s::P1Space) =
    P1Space(copy(s.points), s.cells, s.starts, s.incident, s.offsets, s.columns)
_coefficient_bytes(x::AbstractArray) = sizeof(x)
_coefficient_bytes(::Union{Real,Nothing}) = 0
_coefficient_bytes(::Mat33) = 0
_coefficient_derivative(buffers, x::Real) = zero(x)
_coefficient_derivative(buffers, x::Mat33) = zero(x)
_coefficient_derivative(buffers, x::AbstractArray) = buffers[x]

@inline function _cell_displacement(dx, ids, g)
    h = zero(Mat33{eltype(eltype(dx))})
    # Translation cancels before forming any products.
    @inbounds for k in 2:length(ids)
        h += outer(dx[ids[k]]-dx[ids[1]], g[k])
    end
    return h
end

# If H is the displacement gradient, a world gradient g changes by
# (-H' + Q*H)*g, where Q projects onto the normal space of the cell.
# The Q terms vanish for isotropic diffusion. A fixed world tensor can mix
# tangent and normal components, even when both input gradients are tangent.
@inline _diffusion_strain(mu::Real, h, space, ids) = mu*(h+transpose(h))
@inline function _diffusion_strain(k::Mat33, h, space, ids)
    b = transpose(h) - _normal_projector(space, ids)*h
    return transpose(b)*k + k*b
end

@inline function _diffusion_adjoint(mu::Real, metric, space, ids)
    dmu = tr(metric)
    return dmu, mu*dmu, -mu*(metric+transpose(metric))
end
@inline function _diffusion_adjoint(k::Mat33, metric, space, ids)
    c = k*transpose(metric) + transpose(k)*metric
    return metric, ddot(k, metric), _normal_projector(space, ids)*c - transpose(c)
end

struct _RecordedAssembly{A,S,D,M} <: _TapeEntry
    args::A
    space::S
    diffusion::D
    mass::M
    lumped::Bool
end
_saved_bytes(e::_RecordedAssembly) =
    _payload_bytes(_fem_geometry(e.space).points) +
    _coefficient_bytes(e.diffusion) + (e.diffusion === e.mass ? 0 : _coefficient_bytes(e.mass))

function _record_assembly!(tape, a, s::_SimplexSpace{N}, diff, mass, lumped, sync) where {N}
    backend = get_backend(a)
    _check_backend(backend, a, s, diff, mass)
    points = _fem_geometry(s).points
    args = (a.values, points, diff, mass)
    active =
        diff isa Mat33 ? (a.values, points, mass) :
        diff === mass ? (a.values, points, diff) : args
    _validate_tape_args(tape, active)
    saved = copy(diff)
    entry = _RecordedAssembly(args, _snapshot_space(s), saved, diff === mass ? saved : copy(mass), lumped)
    launch!(_assemble_fem!, a.values, a, s, diff, mass, lumped, nothing, Val(N);
        ndrange=a.nrow, sync, tape=nothing)
    _commit!(tape, entry, active)
end

function _assembly_matrix(s, values)
    n = fem_dof_count(s)
    return BSRMatrix(n, n, s.offsets, s.columns, values)
end

function _forward_launch!(e::_RecordedAssembly, tangents)
    values, points, diff, mass = e.args
    a = _assembly_matrix(e.space, tangents[values])
    direction = (tangents[points], _coefficient_derivative(tangents, diff),
        _coefficient_derivative(tangents, mass))
    n = fieldcount(eltype(_fem_geometry(e.space).cells))
    launch!(_assemble_fem!, a.values, a, e.space, e.diffusion, e.mass, e.lumped, direction, Val(n);
        ndrange=a.nrow, tape=nothing)
    return nothing
end

@kernel function _assembly_reverse!(
    dpoints,
    ddiff,
    dmass,
    da,
    space,
    diff,
    mass,
    lumped,
    ::Val{N},
) where {N}
    cell = @index(Global, Linear)
    @inbounds begin
        T = eltype(da.values)
        ids = space.cells[cell]
        geometry = _fem_geometry(space)
        vertices = geometry.cells[cell]
        measure, g = fem_cell_geometry(geometry, cell)
        if !iszero(measure)
            # Contract the local matrix differential with its output adjoint.
            # Shape terms come from the measure and the inverse cell metric.
            drho = zero(T)
            metric = zero(Mat33{T})
            for i in 1:length(ids), j in 1:length(ids)
                k = bsr_block_index(da, ids[i], ids[j])
                w = da.values[k]*measure
                drho += w*_mass_weight(T, space, i, j, lumped)/T(N)
                metric += w*_fem_stiffness(space, nothing, g, i, j)
            end
            mu, rho = _coeff(diff, cell), _coeff(mass, cell)
            dmu, energy, stress = _diffusion_adjoint(mu, metric, geometry, vertices)
            term = (energy+rho*drho)*one(Mat33{T}) + stress
            for i in 1:N
                _scatter_add!(dpoints, vertices[i], term*g[i])
            end
            if ddiff isa AbstractVector
                ddiff[cell] += dmu
            end
            if dmass isa AbstractArray
                dmass[cell] += drho
            end
        end
    end
end

function _reverse_launch!(e::_RecordedAssembly, adjoints)
    values, points, diff, mass = e.args
    da = _assembly_matrix(e.space, adjoints[values])
    dx = _scatter_storage(eltype(values), adjoints[points])
    n = fieldcount(eltype(_fem_geometry(e.space).cells))
    launch!(_assembly_reverse!, dx, _coefficient_derivative(adjoints, diff),
        _coefficient_derivative(adjoints, mass), da, e.space, e.diffusion, e.mass, e.lumped, Val(n);
        ndrange=length(e.space), tape=nothing)
    fill!(da.values, zero(eltype(values)))
    return nothing
end

# Spatial gradients rotate with the tangent space of an embedded simplex.
# Project onto its orthogonal complement to account for that rotation.
@inline function _normal_projector(s::P1Space{2,T}, ids) where {T}
    i, j = ids
    t = @inbounds normalize(s.points[j]-s.points[i])
    return one(Mat33{T}) - outer(t, t)
end
@inline function _normal_projector(s::P1Space{3}, ids)
    i, j, k = ids
    n = @inbounds _face_normal(s.points[i], s.points[j], s.points[k])
    return outer(n, n)
end
@inline _normal_projector(::P1Space{4,T}, ids) where {T} = zero(Mat33{T})
@inline _normal_component(s, ids, value) = _normal_projector(s, ids)*value

struct _RecordedFieldGradient{A,S,F,C} <: _TapeEntry
    args::A
    space::S
    field::F
    coords::C
end
_saved_bytes(e::_RecordedFieldGradient) =
    _payload_bytes(_fem_geometry(e.space).points) + sizeof(e.field)

function _record_field_gradient!(tape, out, s, field, coords, sync)
    backend = get_backend(out)
    _check_backend(backend, out, s, field)
    args = (out, _fem_geometry(s).points, field)
    _validate_tape_args(tape, args)
    entry = _RecordedFieldGradient(args, _snapshot_space(s), copy(field), coords)
    launch!(_fem_gradient!, out, s, field, coords; sync, tape=nothing)
    _commit!(tape, entry, args)
end

@kernel function _field_forward!(out, dx, df, s, field, coords)
    cell = @index(Global, Linear)
    @inbounds begin
        geometry = _fem_geometry(s)
        ids, vertices = s.cells[cell], geometry.cells[cell]
        _, g = fem_cell_geometry(geometry, cell)
        basis = _fem_basis_gradients(s, g, coords)
        value = _field_gradient(field, ids, basis)
        h = _cell_displacement(dx, vertices, g)
        out[cell] = _field_gradient(df, ids, basis) - transpose(h)*value +
                    _normal_component(geometry, vertices, h*value)
    end
end

@kernel function _field_reverse!(out, dx, df, s, field, coords)
    cell = @index(Global, Linear)
    @inbounds begin
        geometry = _fem_geometry(s)
        ids, vertices = s.cells[cell], geometry.cells[cell]
        _, g = fem_cell_geometry(geometry, cell)
        basis = _fem_basis_gradients(s, g, coords)
        value = _field_gradient(field, ids, basis)
        seed = out[cell]
        normal = _normal_component(geometry, vertices, seed)
        for i in 1:length(ids)
            _scatter_add!(df, ids[i], dot(seed, basis[i]))
        end
        for i in 1:length(vertices)
            w = dot(seed, g[i])
            _scatter_add!(dx, vertices[i], dot(value, g[i])*normal - w*value)
        end
        out[cell] = zero(value)
    end
end

function _forward_launch!(e::_RecordedFieldGradient, tangents)
    out, points, field = e.args
    launch!(_field_forward!, tangents[out], tangents[points], tangents[field], e.space,
        e.field, e.coords; tape=nothing)
    return nothing
end

function _reverse_launch!(e::_RecordedFieldGradient, adjoints)
    out, points, field = e.args
    dx = _scatter_storage(eltype(field), adjoints[points])
    launch!(_field_reverse!, adjoints[out], dx, adjoints[field], e.space, e.field, e.coords;
        tape=nothing)
    return nothing
end

struct _RecordedDirichlet{A,B,M,P,V,D} <: _TapeEntry
    matrix::A
    rhs::B
    mask::M
    prescribed::P
    original::V
    data::D
end
_saved_bytes(e::_RecordedDirichlet) =
    sizeof(e.mask) + _coefficient_bytes(e.original) + _coefficient_bytes(e.data)

function _record_dirichlet!(tape, a, rhs, mask, data, sync)
    backend = get_backend(rhs)
    _check_backend(backend, rhs, a, mask, data)
    args = (a.values, rhs, data)
    _validate_tape_args(tape, args)
    # Original column values are needed only to differentiate the
    # prescribed values. A scalar prescription is constant.
    original = data isa Real ? nothing : copy(a.values)
    entry = _RecordedDirichlet(a, rhs, copy(mask), data, original, copy(data))
    launch!(_dirichlet!, rhs, a, mask, data; sync, tape=nothing)
    _commit!(tape, entry, args)
end

@kernel function _dirichlet_derivative!(
    db,
    da,
    dp,
    a,
    mask,
    data,
    original,
    ::Val{Reverse},
) where {Reverse}
    i = @index(Global, Linear)
    @inbounds begin
        T = eltype(db)
        b = db[i]
        if mask[i]
            if Reverse
                if dp isa AbstractArray
                    atomic_add!(dp, i, b)
                end
                b = zero(T)
            else
                b = _coeff(dp, i)
            end
        end
        for k in a.offsets[i]:(a.offsets[i+1]-1)
            j = a.columns[k]
            if mask[i]
                da[k] = zero(T)
            elseif mask[j]
                # The free row loses A[i,j]*prescribed[j]. The corresponding
                # entry of the constrained matrix is identically zero.
                if Reverse
                    da[k] = -b*_coeff(data, j)
                    if dp isa AbstractArray
                        atomic_add!(dp, j, -b*original[k])
                    end
                else
                    b -= da[k]*_coeff(data, j)
                    if dp isa AbstractArray
                        b -= original[k]*dp[j]
                    end
                    da[k] = zero(T)
                end
            end
        end
        db[i] = b
    end
end

function _replay_dirichlet!(e, buffers, reverse)
    dp = _coefficient_derivative(buffers, e.prescribed)
    launch!(_dirichlet_derivative!, buffers[e.rhs], buffers[e.matrix.values], dp,
        e.matrix, e.mask, e.data, e.original, reverse; tape=nothing)
    return nothing
end
_forward_launch!(e::_RecordedDirichlet, tangents) = _replay_dirichlet!(e, tangents, Val(false))
_reverse_launch!(e::_RecordedDirichlet, adjoints) = _replay_dirichlet!(e, adjoints, Val(true))
