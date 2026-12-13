# Sweep a vertical triangle through a triangulated square. The intersection
# line crosses both triangles in every square of just one column.
using JWarp
include("backend.jl")
include("unit_square.jl")

function check_sheet(n=32)
    points, cells, _ = unit_square(n)
    sheet = Mesh(to_device(Vec3f.(points)), to_device(cells))
    counts = similar(sheet.indices, Int32, length(sheet))
    count_mesh_intersections!(counts, sheet)
    @assert sum(counts) == 0  # edges shared by neighboring faces are allowed

    triangle(x) = [Vec3f(x, -2, -1), Vec3f(x, 3, -1), Vec3f(x, 0.5, 2)]
    probe = Mesh(to_device(triangle(-1)), [(1, 2, 3)])
    @assert isempty(mesh_intersections(sheet, probe))
    for column in (1, n÷2, n)
        x = (column-0.625f0)/n
        copyto!(probe.points, triangle(x))
        refit!(probe)
        count_mesh_intersections!(counts, sheet, probe)
        pairs = Array(mesh_intersections(sheet, probe))
        expected = [2*(row*n + column-1) + local_id for row in 0:(n-1) for local_id in 1:2]
        @assert sum(counts) == length(pairs) == 2n
        @assert first.(pairs) == expected
        @assert all(==(1), last.(pairs))
        println("probe x = ", x, ", intersected faces = ", length(pairs))
    end
end

check_sheet()
