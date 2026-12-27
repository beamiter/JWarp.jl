# Derivatives inside a kernel

Each worker can evaluate a small function and read its derivatives immediately.
`JetSpace` propagates first derivatives. `JetSpace2` also propagates a dense
Hessian. Both work on CPU and CUDA without a tape or an AD package.
The [Warp 1.20 release notes](https://github.com/NVIDIA/warp/releases/tag/v1.20.0)
describe the corresponding experimental Python API.

## One Newton step

Create a space on the host. Pass it by value to a kernel or bind it to a
`const`. Its input types, derivative width and order are compile-time
parameters. Here each worker takes one Newton step for a separate pair of
unknowns.

```julia
using JWarp

@inline loss(p) = (p.x-1)^2 + (p.y+2)^2 + (p.x-p.y)^4/4

@kernel function improve!(points, space)
    i = @index(Global, Linear)
    @inbounds begin
        p = points[i]
        f = loss(jet_seed(space, p))
        points[i] = p - Vec2f(inv(f.hess)*f.grad)
    end
end

points = [Vec2f(0,0), Vec2f(1,1)]
launch!(improve!, points, JetSpace2(Vec2f); sync=true)
@assert all(==(Vec2f(1,-2)), points)
```

This loss has a positive definite Hessian. For other objectives check
conditioning and choose an appropriate step length before applying the
update. [The localization example](../examples/jet_localization.jl) recovers
1,025 positions from distances to four beacons in a single launch.
For Jacobian solves with backtracking and constrained projection, see
[small nonlinear systems](NEWTON.md).

```sh
julia --project=. examples/jet_localization.jl
julia --project=. examples/jet_localization.jl --cuda
```

Use an environment containing JWarp and CUDA for the second command.

## Inputs and outputs

| Warp expression | Julia expression |
|---|---|
| `wp.JetSpace(2, dtype=wp.float64)` | `JetSpace(2; dtype=Float64)` |
| `wp.JetSpace2((wp.vec3, wp.float32))` | `JetSpace2((Vec3f, Float32))` |
| `s.seed(p, t)` | `jet_seed(s, p, t)` |
| `s.directional(p, t, dp, dt)` | `jet_directional(s, p, t, dp, dt)` |
| `s.variable(x, 0)` | `jet_variable(s, x, 1)` |
| `s.with_grad(x, g)` | `jet_variable(s, x, g)` |
| `s.exp_map(w)` | `quat_exp_map(w)` |
| `y.value` | `jet_value(y)` |
| `y.grad` | `jet_gradient(y)` |
| `y.hess` | `jet_hessian(y)` for a second-order scalar |

With an integer input count the default precision is `Float32`. Typed
slots use one common precision, `Float16`, `Float32` or `Float64`. Supply
exactly the declared types when seeding. A single slot gives one result.
Multiple slots give a tuple. Each packed vector, quaternion or static matrix
occupies one slot and contributes one coordinate per component.

```julia
s = JetSpace2((Vec2d, Float64))
p, t = jet_seed(s, Vec2d(3,4), 2.0)
f = t*length_sq(p)
@assert f.value == 50
@assert f.grad == [12,16,25]
@assert f.hess == [4 0 6; 0 4 8; 6 8 0]
```

* Directions use one-based indexing, ordered by slot and then by component.
  Quaternions use `x,y,z,w`. Matrix directions run **by row** to match
  Warp, even though Julia matrix constructors and storage use column order.
* Scalar jets expose `.value`, `.grad` and `.hess`. First-order jets carry
  `nothing` in the Hessian field. Composite results are ordinary JWarp
  values with a jet at each component. Use `jet_value(y)` for the primal
  and `jet_gradient(y)` for a Jacobian with output components in rows and
  input directions in columns. Read a component Hessian as `y.x.hess` or
  `y[i,j].hess`.
* `jet_constant(s, v)` sets all derivatives to zero. `jet_variable(s, x, j)`
  seeds one scalar in direction `j`. Pass a static vector or tuple of partials
  in place of `j` to inject a known gradient. In a second-order space
  `jet_variable(s, x, g, h)` also accepts a known Hessian as a static matrix.
  Use `jet_type(s)` or `jet_type(s, Vec3f)`
  to allocate arrays when the kernel should return complete jets.
* Generic functions should preserve the component type. Use `Vec3(x,y,z)`,
  `zero(x)` or `one(x)` when an input can be a jet. Use `jet_value(x)`
  explicitly to stop propagation. Comparisons use only primal values.

## A few chosen directions

With `n` directions each scalar carries `1+n` floats for first order or
`1+n+n^2` for second order. Large dense spaces increase compilation time,
register use and memory traffic. For a Jacobian-vector product set
`width=1`. Supply the primal slots followed by a full set of perturbations
for each direction.

```julia
s = JetSpace((Vec3f, Float32); width=2)
x, a = jet_directional(s, Vec3f(1,2,3), 2f0,
                       Vec3f(1,0,0), 0f0,
                       Vec3f(0,0,0), 1f0)
y = a*x
@assert jet_gradient(y) == Float32[2 1; 0 2; 0 3]
```

## Hessian-vector products with Enzyme

A first-order jet can also supply one derivative to a [tape](AD.md).
Inside the kernel, seed `x` along `d` and write `f(x).grad[1]` to an ordinary
scalar buffer. Each entry is the directional derivative of a scalar loss
at that worker's point. After `backward!` with unit seeds, `gradient(tape,x)`
contains the Hessian times `d` and `gradient(tape,d)` contains the gradient
of the loss. This avoids storing a dense Hessian. The
[CPU and CUDA test](../test/enzyme_jets.jl) checks both results against
analytic formulas, including nonuniform output seeds and repeated replay.
This composition needs Enzyme and is subject to its kernel and operator
support. Keep the jets local and pass ordinary differentiable arrays to
the tape.

## Supported operations and conventions

Scalar arithmetic and powers, trigonometric and hyperbolic functions,
logarithms, exponentials, roots, `atan(y,x)`, `lerp` and `smoothstep`
propagate local derivatives. Packed vector algebra, `perp`, `cross2`,
quaternion rotation and static matrix operations use the same scalars.
`Vec4`, `SpatialVector` and second-order static matrices extend the input
choices beyond Warp 1.20. No overload for `erf` is provided.

* At zero, `abs` takes the positive slope, `sign` returns a constant one
  and `atan(0,0)` has zero derivatives. `min` and `max` choose the second
  operand on ties. For constant bounds, `clamp` passes the derivative at
  the lower endpoint and stops it at the upper endpoint. `smoothstep` has
  zero derivatives at both endpoints. Inverse sine and cosine clamp at
  ±1 with zero derivatives on and beyond the endpoints.
* `norm` returns zero derivatives at the origin. Normalizing a zero vector
  returns zero. Normalizing a zero quaternion returns the identity.
  Ordinary domain and precision limits still apply, including singular
  derivatives of scalar roots at zero. Half-precision jets widen sensitive
  intermediates to `Float32` and round results back to `Float16`.
* For a rotation with three independent parameters use `quat_exp_map(w)`.
  Its series at the origin preserves the first and second derivatives.
  Seeding a `Quat` directly treats all four entries as independent.
  `quat_rotate` and `quat_to_matrix` assume a unit quaternion. For
  `q = (u,w)` both now use `(2w²−1)v + 2(u⋅v)u + 2w(u×v)` for the action
  on a vector. This matches Warp's extension away from
  the unit sphere, changing values for non-unit inputs and derivatives
  normal to the sphere. The action on unit inputs is unchanged up to
  floating-point rounding.
* `svd2`, `svd3` and symmetric `eig3` differentiate the factorization
  identities. Both the input and perturbations of `eig3` must be symmetric.
  Repeated spectra have no unique vector derivatives. `svd2` retains the
  relative polar rotation at equal nonzero singular values. `svd3` limits
  squared gaps from below by `1e-6` or `1e-12` in double precision.
  `eig3` limits absolute gaps from below by `1e-6`. Use Hessians only where
  the factors are smooth and the gaps clear these thresholds.

[Portable checks](../test/jets.jl) use analytic identities and high-precision
finite differences. [The live comparison](../test/warp/jets.py) runs the
corresponding Warp jet operations on matching inputs.

## Measuring derivative cost

The paired [Julia](../benchmarks/jet_springs.jl) and
[Warp](../benchmarks/jet_springs_warp.py) benchmarks compute the same
spring energy for 1,024 and 65,536 pairs of 3D endpoints. Each worker
writes either one directional derivative, all six partial derivatives,
or the gradient and the full 6×6 Hessian. All cases write the value too.
Each script checks every output against an analytic double-precision
reference outside the timed region.

```sh
julia --project=. -t1 benchmarks/jet_springs.jl
python benchmarks/jet_springs_warp.py
```

For CUDA, activate a Julia environment containing JWarp and CUDA and append
`--cuda` to both commands. The Python script requires Warp 1.20 and NumPy.
Both programs warm up each kernel, synchronize after each batch, and report
the median of seven per-launch timings. Keep CPU thread counts and machine
load in mind when comparing results. Dense second-order output alone uses
43 floats per worker, compared with two for the directional case.
