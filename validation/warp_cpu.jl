# Stream final positions and velocities to the Python comparator as CSV.
using JWarp

length(ARGS) == 4 || error("expected input CSV, Float32/Float64, step count, and dt")
T = ARGS[2] == "Float32" ? Float32 : ARGS[2] == "Float64" ? Float64 : error("unsupported dtype")
p, v, a = (Vec3{T}[] for _ in 1:3)
for line in eachline(ARGS[1])
    vals = parse.(T, split(line, ','))
    length(vals) == 9 || error("expected 9 components per particle")
    push!(p, Vec3{T}(vals[1:3]...))
    push!(v, Vec3{T}(vals[4:6]...))
    push!(a, Vec3{T}(vals[7:9]...))
end
steps = parse(Int, ARGS[3])
dt = parse(T, ARGS[4])
for _ in 1:steps
    integrate_particles!(p, v, a, dt; workgroupsize = 64, sync = true)
end
for (position, velocity) in zip(p, v)
    println(join((position.x, position.y, position.z, velocity.x, velocity.y, velocity.z), ','))
end
