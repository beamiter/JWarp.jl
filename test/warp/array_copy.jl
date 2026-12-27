function copy_view_results(to, n)
    function matrix(width, period, denominator)
        data = Float32[(mod(j, period)-period÷2)/denominator for j in 0:(n*width-1)]
        return to(reshape(data, width, n))
    end
    src = matrix(3, 97, 16)
    dest = matrix(4, 61, 8)
    # A Julia row has the same stride as the corresponding Warp column.
    t = Tape()
    record!(t) do
        a, b = tape_view(src, 2, :), tape_view(dest, 3, :)
        array_copy!(b, a; dest_offset=4, src_offset=2, count=n-7)
        array_copy!(b, tape_view(src, 1, :); dest_offset=6, src_offset=3, count=n-10)
        array_copy!(tape_view(dest, 1, :), a)
    end
    backward!(t, src => matrix(3, 19, 8), dest => matrix(4, 31, 4))
    return (; copy_views=vcat(dest, gradient(t, src), gradient(t, dest)))
end
