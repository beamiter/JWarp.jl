# Small nonlinear systems inside kernels

`local_newton` solves a square system for one scalar or one `Vec2`, `Vec3`
or `Vec4` per worker. `project_level_set` specializes the same iteration
to a distance problem in 2D or 3D. Both use [local jets](JETS.md) to
build derivatives, with [pivoted LU](TILE_FACTORS.md) for matrix solves.
They run on CPU and CUDA with `Float32` or `Float64`.

## Solve a scalar equation

The first trial step below is much too large. Backtracking halves it
until the residual decreases sufficiently.

```julia
using JWarp

@inline cubic(x, a) = x^3-a
r = local_newton(cubic, 0.1, 8.0)
@assert r.converged && r.backtracks > 0
@assert r.x ≈ 2
@assert newton_jvp(cubic, r, 8.0, 3.0) ≈ 0.25
@assert newton_vjp(cubic, r, 8.0, 6.0) ≈ 0.5
```

The residual function must work on ordinary and jet inputs. Use generic
arithmetic and return a residual matching the state dimension. The solver
may evaluate a function multiple times at different trial points. Keep it
free of side effects. If only some points are in the domain, guard those
operations explicitly and return a nonfinite residual for invalid trials.
A line search can reject that value. It cannot recover from an exception.

## Project a point

Normal corrections of the form `-f*grad(f)/dot(grad(f), grad(f))` reduce
the field residual. Successive normals can change direction. The final
displacement need not be normal to the surface.

`project_level_set(field, p, args...)` solves the stationarity
conditions for minimizing `length_sq(x-p)/2` subject to `field(x, args...) = 0`.
It starts at `x=p` with multiplier `λ=0`. With gradient `g` and Hessian `H`,
the residual is `(x-p + λ*g, field(x, args...))` and the Newton matrix is

```text
[ I + λ H     g ]
[     gᵀ      0 ]
```

```julia
@inline circle(x, radius) = length_sq(x)-radius^2
p = Vec2d(3,4)
s = project_level_set(circle, p, 2.0)
@assert s.converged && s.x ≈ Vec2d(1.2,1.6)
@assert s.multiplier ≈ 0.75
d = newton_jvp(circle, s, p, Vec2d(1,0), 2.0)
@assert d ≈ Vec2d(0.256,-0.192)
```

Convergence establishes stationarity. On a nonconvex surface the solver
can converge to a local minimum or another stationary point. A zero
gradient can make the matrix singular. For example, the center of the
circle has no unique nearest point.

[The projection example](../examples/implicit_projection.jl) compares both
methods for 1,024 exterior queries on a smooth convex curve. It checks the
directional derivatives using two perturbed copies of each query in the
same launch.

```sh
julia --project=. examples/implicit_projection.jl
julia --project=. examples/implicit_projection.jl --cuda
```

Run the CUDA command in an environment containing JWarp and CUDA.

## Read the status

Both functions return an immutable `NewtonResult`. Inspect `.converged`
before using `.x`. The result also reports `.residual_norm`, the number of
accepted steps in `.iterations`, total step halvings in `.backtracks` and
the projection `.multiplier`. The multiplier is `nothing` for ordinary roots.

| `.info` | Meaning |
|---|---|
| `0` | Residual met the stopping criterion |
| Positive integer | Singular Jacobian, with the index of its first zero pivot |
| `-1` | Iteration budget exhausted |
| `-2` | Line search failed to find a finite step with sufficient decrease |
| `-3` | Nonfinite initial state, residual, Jacobian or linear solve |
| `-4` | Invalid tolerance or negative iteration or backtracking budget |

The default budget is `maxiter=20` accepted steps and `maxbacktracks=12`
halvings per step. The stopping threshold for the Euclidean residual
norm is `max(atol, rtol*initial_norm)`. Both tolerances default to
`8eps(T)` in the working precision. Choose tolerances and scale the rows
of the equations to suit the physical units. A small residual can still
give a large state error near a singular Jacobian.

## Differentiate an isolated root

For `local_newton(f, x0, p, args...)`, let `A` and `B` be the derivatives
of `f` with respect to the state and the first parameter at the accepted
root. The parameter can be a scalar or packed two-, three- or four-vector
in the state precision. Additional arguments are held fixed.

* `newton_jvp(f, result, p, dp, args...)` solves `A * dx = -B * dp`.
* `newton_vjp(f, result, p, seed, args...)` solves `Aᵀ * v = seed` and
  returns `-Bᵀ * v` in the shape of the parameter.

For `project_level_set` these products differentiate the projected point
with respect to the query. They solve the matrix above or its transpose
with an extra zero on the right-hand side. Pass the original field
arguments unchanged. The functions return NaNs if the primal solve failed
or the linearization is singular, even at an exact root.

Call these functions explicitly to differentiate the converged equations.
They omit the algorithm's initialization, line search and stopping
decisions and require a smooth solution branch.
An ordinary [tape](AD.md) recording a user kernel does not automatically
replace its iterations with these implicit products.

[Portable tests](../test/newton.jl) check analytic derivatives, including
non-square parameter Jacobians and ellipsoid projections.
[The live Warp comparison](../test/warp/newton.py) assembles the same
projection system with Warp jets and uses a direct small matrix inverse.
