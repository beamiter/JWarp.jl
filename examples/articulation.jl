# A planar two-link mechanism initially at rest, with a force at the tip.
# Jacobians and inertias use a common world orientation. The third link is
# a massless fixed frame attached to the tip. No gravity or velocity terms.
using JWarp
include("backend.jl")

function articulation()
    l1, l2 = 1.5, 0.8
    m1, m2 = 2.0, 1.25
    a, b = 0.4, -0.75
    z = Vec3d(0, 0, 1)
    direction(q) = Vec3d(cos(q), sin(q), 0)
    elbow, forearm = l1*direction(a), l2*direction(a+b)
    tip = elbow + forearm
    motion = to_device([SpatialVectord(z, Vec3d(0)), SpatialVectord(z, -cross(z, elbow))])
    points = to_device([elbow/2, elbow+forearm/2, tip])
    plan = SpatialJacobianPlan(to_device(Int32[0, 1, 2]), [1, 1, 0])
    i1, i2 = m1*l1^2/12, m2*l2^2/12
    rod(m, i) = spatial_inertia(m, Vec3d(0), diag(Vec3d(0, i, i)))
    inertias = to_device([rod(m1, i1), rod(m2, i2), zero(SpatialMatrixd)])
    force = Vec3d(2, -1, 0)
    loads = to_device([zero(SpatialVectord), zero(SpatialVectord), SpatialVectord(Vec3d(0), force)])
    tau = to_device(zeros(2))
    accel, loss = similar(tau), similar(tau, 1)
    tape = Tape()
    record!(tape) do
        J = spatial_jacobian(plan, motion; points)
        M = spatial_mass(J, inertias)
        bsr_mv!(tau, bsr_transposed(J), loads)
        solve_spd!(accel, M, tau; tol=1e-12, maxiter=8)
        array_inner!(loss, accel, accel)
    end
    backward!(tape, loss)
    sensitivity = spatial_bottom(last(Array(gradient(tape, loads))))

    # Independent closed-form mass matrix and moments about the two joints.
    coupling = m2*l1*l2*cos(b)/2
    m22 = i2+m2*l2^2/4
    m12 = m22+coupling
    m11 = i1+m1*l1^2/4+m22+m2*l1^2+2coupling
    mass = [m11 m12; m12 m22]
    moments(f) = [cross(tip, f).z, cross(forearm, f).z]
    prediction(f) = mass \ moments(f)
    energy(f) = sum(abs2, prediction(f))
    step = Vec3d(1e-5, 0, 0)
    numerical = (energy(force+step)-energy(force-step))/(2step.x)
    @assert Array(tau) ≈ moments(force)
    @assert Array(accel) ≈ prediction(force)
    @assert isapprox(sensitivity.x, numerical; rtol=1e-7)
    println("joint accelerations = ", Array(accel))
    println("derivative of squared acceleration with respect to the tip force = ", sensitivity)
end

articulation()
