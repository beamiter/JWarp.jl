# Committed fixtures keep Pkg.test independent of Python/Warp installation.
function fixture_rows(::Type{T}, name) where {T}
    path = joinpath(@__DIR__, "fixtures", name)
    return [parse.(T, split(line, ',')) for line in eachline(path) if !startswith(line, '#')]
end

@kernel function fixture_coordinates!(output)
    row, col = @index(Global, NTuple)
    @inbounds output[row, col] = 100row + col
end

@testset "Pinned Warp CPU fixtures" begin
    rows = fixture_rows(Float32, "warp_cpu_contacts.csv")
    @test length(rows) == 4 && all(r -> length(r) == 12, rows)
    a = [Vec3f(r[1:3]...) for r in rows]
    b = [Vec3f(r[4:6]...) for r in rows]
    distance = fill(Float32(NaN), length(rows))
    normals = fill(Vec3f(0, 0, 0), length(rows))
    batch_sphere_contacts!(distance, normals, a, [r[7] for r in rows],
                           b, [r[8] for r in rows]; sync=true)
    @test distance == [r[9] for r in rows]
    @test normals == [Vec3f(r[10:12]...) for r in rows]
    for (i, r) in enumerate(rows)
        contact = sphere_sphere_contact(a[i], r[7], b[i], r[8])
        @test contact.signed_distance == r[9]
        @test contact.normal == Vec3f(r[10:12]...)
    end

    shape = fixture_rows(Int32, "warp_cpu_shape.csv")
    @test length(shape) == 15 && all(r -> length(r) == 3, shape)
    indices = Set((r[1], r[2]) for r in shape)
    @test indices == Set((row, col) for row in 1:3 for col in 1:5)
    output = fill(Int32(-1), 3, 5)
    launch!(fixture_coordinates!, output; ndrange=(3, 5), workgroupsize=4, sync=true)
    for (row, col, value) in shape
        @test output[row, col] == value
    end
end
