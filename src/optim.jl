abstract type _Optimizer end

_params(a::AbstractArray) = (a,)
_params(a::Tuple) = a

function _check_parameters(params)
    length(params) > 0 && all(a -> a isa AbstractArray, params) ||
        throw(ArgumentError("provide a parameter array or a nonempty tuple of arrays"))
    _check_backend(get_backend(first(params)), params...)
    for (i, p) in pairs(params)
        _is_active(eltype(p)) && isbitstype(eltype(p)) ||
            throw(ArgumentError("parameters require floating point scalars, packed vectors or matrices"))
        Base.require_one_based_indexing(p)
        _check_writable(p)
        _check_noalias(p, params[1:(i-1)]...)
    end
end

_zero_buffer(p) = fill!(similar(p), zero(eltype(p)))

"""
    Adam(params; lr=0.001, betas=(0.9,0.999), eps=1e-8)

Adam with bias correction and componentwise second moments. Params is an
array or a tuple of arrays. State is allocated on the same backend. Use
`step!(optimizer, gradients)` to update the parameters in place.
"""
mutable struct Adam{P,S} <: _Optimizer
    params::P
    first::S
    second::S
    lr::Float64
    betas::Tuple{Float64,Float64}
    eps::Float64
    iterations::Int
end

function Adam(params; lr::Real=0.001, betas::Tuple{Real,Real}=(0.9, 0.999), eps::Real=1e-8)
    ps = _params(params)
    _check_parameters(ps)
    opt = Adam(
        ps,
        map(_zero_buffer, ps),
        map(_zero_buffer, ps),
        Float64(lr),
        Float64.(betas),
        Float64(eps),
        0,
    )
    _check_options(opt)
    return opt
end
_state(o::Adam) = (o.first, o.second)

"""
    SGD(params; lr=0.001, momentum=0, dampening=0, weight_decay=0, nesterov=false)

Stochastic gradient descent with optional momentum, L2 regularization and
Nesterov updates. The first momentum buffer is initialized to the first
regularized gradient without dampening.
"""
mutable struct SGD{P,S} <: _Optimizer
    params::P
    velocity::S
    lr::Float64
    momentum::Float64
    dampening::Float64
    weight_decay::Float64
    nesterov::Bool
    iterations::Int
end

function SGD(params; lr::Real=0.001, momentum::Real=0, dampening::Real=0,
    weight_decay::Real=0, nesterov::Bool=false)
    ps = _params(params)
    _check_parameters(ps)
    opt = SGD(ps, map(_zero_buffer, ps), Float64(lr), Float64(momentum), Float64(dampening),
        Float64(weight_decay), nesterov, 0)
    _check_options(opt)
    return opt
end
_state(o::SGD) = (o.velocity,)

function _check_options(o::_Optimizer)
    for p in o.params
        T = _scalar_type(eltype(p))
        rate = T(o.lr)
        isfinite(rate) && rate >= 0 || throw(ArgumentError("lr must be finite and nonnegative"))
        if o isa Adam
            all(b -> 0 <= T(b) < 1, o.betas) || throw(ArgumentError("betas must lie in [0,1)"))
            isfinite(T(o.eps)) && T(o.eps) > 0 || throw(ArgumentError("eps must be finite and positive"))
        else
            all(v -> isfinite(T(v)) && T(v) >= 0, (o.momentum, o.dampening, o.weight_decay)) ||
                throw(ArgumentError("SGD options must be finite and nonnegative"))
            if o.nesterov && (T(o.momentum) <= 0 || !iszero(o.dampening))
                throw(ArgumentError("Nesterov requires positive momentum and zero dampening"))
            end
        end
    end
end

@kernel function _adam!(p, gradient, first, second, rate, b1, b2, c1, c2, epsilon)
    i = @index(Global, Linear)
    @inbounds begin
        g = gradient[i]
        m = b1 * first[i] + (one(b1)-b1) * g
        v = b2 * second[i] + (one(b2)-b2) * (g .* g)
        first[i], second[i] = m, v
        p[i] -= rate .* (m ./ c1) ./ (sqrt.(v ./ c2) .+ epsilon)
    end
end

function _step!(o::Adam, i, g, T)
    b1, b2 = T.(o.betas)
    c1, c2 = one(T)-b1^(o.iterations+1), one(T)-b2^(o.iterations+1)
    launch!(
        _adam!,
        o.params[i],
        g,
        o.first[i],
        o.second[i],
        T(o.lr),
        b1,
        b2,
        c1,
        c2,
        T(o.eps);
        tape=nothing,
    )
end

@kernel function _sgd!(p, gradient, velocity, rate, mu, damp, decay, nesterov, initialize)
    i = @index(Global, Linear)
    @inbounds begin
        g = gradient[i] + decay * p[i]
        if !iszero(mu)
            buf = initialize ? g : mu * velocity[i] + (one(damp)-damp)*g
            velocity[i] = buf
            g = nesterov ? g + mu*buf : buf
        end
        p[i] -= rate*g
    end
end

function _step!(o::SGD, i, g, T)
    launch!(_sgd!, o.params[i], g, o.velocity[i], T(o.lr), T(o.momentum), T(o.dampening),
        T(o.weight_decay), o.nesterov, iszero(o.iterations); tape=nothing)
end

"""
    step!(optimizer, gradients; sync=false, stream=nothing)
    step!(optimizer, tape; sync=false, stream=nothing)

Update every parameter from a matching gradient array, tuple of gradients,
or the result of `backward!`. Gradients are read only. Apply updates outside
a recording. The iteration counter is maintained on the host.
"""
function step!(o::_Optimizer, grads; sync::Bool=false, stream=nothing)
    _current_tape() === nothing || throw(ArgumentError("apply optimizer updates outside record!"))
    gs = grads isa Tape ? map(p -> gradient(grads, p), o.params) : _params(grads)
    length(gs) == length(o.params) || throw(DimensionMismatch("expected one gradient per parameter"))
    backend = get_backend(first(o.params))
    _check_backend(backend, o.params, gs, _state(o))
    _check_options(o)
    _with_stream(backend, stream) do
        # Validate the complete step before writing the first parameter.
        for (i, g) in pairs(gs)
            p = o.params[i]
            g isa AbstractArray && eltype(g) == eltype(p) ||
                throw(ArgumentError("gradient type mismatch"))
            axes(g) == axes(p) && all(buf -> axes(buf[i]) == axes(p), _state(o)) ||
                throw(DimensionMismatch("parameter, state and gradient shapes must match"))
            _check_noalias(g, o.params, _state(o))
        end
        for (i, g) in pairs(gs)
            _step!(o, i, g, _scalar_type(eltype(g)))
        end
        sync && synchronize(backend)
    end
    o.iterations += 1
    return o
end

"""Zero optimizer state and restart bias correction without changing parameters."""
function reset!(o::_Optimizer)
    _check_backend(get_backend(first(o.params)), _state(o))
    for group in _state(o), a in group
        fill!(a, zero(eltype(a)))
    end
    o.iterations = 0
    return o
end
