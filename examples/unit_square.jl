function unit_square(n)
    id(i, j) = 1 + i + (n+1)*j
    points = [Vec3d(i/n, j/n, 0) for j in 0:n for i in 0:n]
    boundary = [i in (0, n) || j in (0, n) for j in 0:n for i in 0:n]
    cells = NTuple{3,Int}[]
    for j in 0:(n-1), i in 0:(n-1)
        a, b, c, d = id(i, j), id(i+1, j), id(i+1, j+1), id(i, j+1)
        push!(cells, (a, b, c), (a, c, d))
    end
    return points, cells, boundary
end
