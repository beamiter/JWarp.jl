# Measure a sphere by integrating the constant function on the extracted
# triangle mesh. Differentiate the area with respect to the sphere radius.
using JWarp
include("backend.jl")

function sphere_area(extract, n=40, radius=0.56f0)
    grid = range(-1.0f0, 1.0f0; length=n)
    samples = to_device([norm(Vec3f(x, y, z))-radius for x in grid, y in grid, z in grid])
    tape = Tape()
    verts, indices = extract(samples; lower=Vec3f(-1), upper=Vec3f(1), tape)
    mesh = Mesh(verts, indices)

    # The entries of the P1 mass matrix sum to the integral of one because
    # the nodal basis sums to one everywhere on each triangle.
    mass = fem_assemble(P1Space(mesh); diffusion=0, mass=1, tape)
    area = array_sum!(similar(samples, 1), mass.values; tape)
    backward!(tape, area)
    # Increasing the radius lowers every sample at unit speed.
    slope = -array_sum(gradient(tape, samples))
    tangent = only(Array(jvp(tape, area, samples=>-1.0f0)))
    value = only(Array(area))
    println(extract, " produced ", length(verts), " vertices, ", length(mesh), " triangles")
    println("area = ", value, ",  analytic = ", 4π*radius^2)
    println("d(area)/d(radius) = ", slope, ",  analytic = ", 8π*radius)
    @assert isapprox(slope, tangent; rtol=2e-5)
    @assert isapprox(value, 4π*radius^2; rtol=0.03)
    @assert isapprox(slope, 8π*radius; rtol=0.05)
end

sphere_area(surface_nets)
sphere_area(marching_cubes)
