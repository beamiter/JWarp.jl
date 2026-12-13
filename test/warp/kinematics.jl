function articulation_results(to, points, angular, linear, rates)
    count = length(points) ÷ 4
    n = 4count
    parent = reduce(vcat, (Int32[0, i+1, i+1, i+3] for i in 0:4:(n-1)))
    plan = SpatialJacobianPlan(to(parent), repeat([1, 0, 2, 1], count))
    x, w, v, q = map(a -> a[1:n], (points, angular, linear, rates))
    axes = SpatialVector.(w, v)
    wrenches = SpatialVector.(v, x)
    tape = Tape()
    J = spatial_jacobian(plan, axes; points=x, tape)
    link_velocities = similar(axes)
    bsr_mv!(link_velocities, J, q; tape)
    backward!(tape, link_velocities; seed=wrenches)
    joint_forces = bsr_transposed(J)*wrenches
    @assert Array(joint_forces) ≈ Array(gradient(tape, q))
    return (; link_velocities, joint_forces, daxes=gradient(tape, axes), dcenters=gradient(tape, x))
end
