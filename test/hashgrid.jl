@kernel function grid_order!(out, grid)
    i = @index(Global, Linear)
    @inbounds out[i] = hash_grid_point_id(grid, i)
end

function test_hash_grid(to)
    @testset "Hash grid on backend ($T)" for T in (Float32, Float64)
        V = Vec3{T}
        points = [V(sin(i)*3, cos(i*0.2)*2, cos(i)) for i in 1:259]
        append!(points, [V(-0.5, 0, 0), V(0), V(0.5, 0, 0), V(0), V(-10)])
        n = length(points)
        labels = Int32[mod(i, 3)-1 for i in 1:n]
        for dims in ((1, 1, 1), (2, 3, 7), (11, 8, 9)), grouped in (false, true)
            positions = to(copy(points))
            groups = grouped ? to(copy(labels)) : nothing
            g = HashGrid(positions, T(0.5); dims, groups)
            @test length(g) == n
            counts = to(zeros(Int32, n))
            launch!(grid_order!, counts, g; sync=true)
            order = Array(counts)
            @test sort(order) == 1:n
            rebuild!(g, positions)
            launch!(grid_order!, counts, g; sync=true)
            @test Array(counts) == order
            for r in T[0, 0.1, 0.5, 1.1, 100]
                count_neighbors!(counts, g, positions, r; sync=true)
                expected = [
                    count(
                        j ->
                            j != i && (!grouped || labels[j] == labels[i]) &&
                            norm(points[j]-points[i]) <= r, eachindex(points)) for
                    i in eachindex(points)
                ]
                @test Array(counts) == expected
            end
            newpoints = fill(V(10), n)
            copyto!(positions, newpoints)
            @test rebuild!(g, positions; sync=true) === g
            count_neighbors!(counts, g, positions, T(0); include_self=true, sync=true)
            @test Array(counts) == [grouped ? count(==(id), labels) : n for id in labels]
        end
        empty_grid = HashGrid(to(V[]), 1)
        @test isempty(Array(count_neighbors!(to(Int32[]), empty_grid, to(V[]), 1; sync=true)))

        # Invalid inputs cannot become candidates, even with one bucket.
        tiny, huge = floatmin(T), sqrt(floatmax(T))*T(4)
        extremes = to([V(NaN), V(0), V(tiny, 0, 0), V(Inf), V(huge, 0, 0), V(huge, huge, 0)])
        g = HashGrid(extremes, one(T); dims=(1, 1, 1))
        counts = to(zeros(Int32, 6))
        @test Array(count_neighbors!(counts, g, extremes, zero(T); include_self=true)) ==
              [0, 1, 1, 0, 1, 1]
        @test Array(count_neighbors!(counts, g, extremes, tiny)) == [0, 1, 1, 0, 0, 0]
        @test Array(count_neighbors!(counts, g, extremes, huge)) == [0, 2, 2, 0, 3, 1]
    end
end

function test_hash_grid_host()
    @testset "Hash grid candidates and validation" begin
        v = [Vec3f(0), Vec3f(0.9), Vec3f(-0.1), Vec3f(4)]
        g = HashGrid(v, 1; dims=(1, 1, 1), groups=Int32[-4, -4, 2, 2])
        @test collect(hash_grid_query(g, Vec3f(0), 0)) == [1, 2]
        @test collect(hash_grid_query(g, Vec3f(0), 0.1, 2)) == [3]
        @test collect(hash_grid_query(g, Vec3f(0), Inf)) == 1:4
        @test isempty(collect(hash_grid_query(g, Vec3f(0), -1)))
        @test isempty(collect(hash_grid_query(g, Vec3f(NaN), 1)))
        @test_throws ArgumentError HashGrid(v, 0)
        @test_throws ArgumentError HashGrid(v, Inf)
        @test_throws ArgumentError HashGrid(v, 1; dims=(2, 0, 1))
        @test_throws ArgumentError HashGrid(v, 1; dims=(100000, 100000, 1))
        @test_throws DimensionMismatch HashGrid(v, 1; groups=Int32[1])
        @test_throws DimensionMismatch rebuild!(g, v[1:2])
        @test_throws ArgumentError count_neighbors!(g.groups, g, v, 1)
        @test_throws ArgumentError count_neighbors!(zeros(Int32, 4), g, v, -1)
    end
end
