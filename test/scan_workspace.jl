function test_scan_workspace(to)
    @testset "Reusable inclusive scan ($T)" for T in (Int32, UInt32, Int64, UInt64)
        for n in (0, 1, 255, 256, 257, 65536, 65537)
            initial = T[mod(3i-2, 7) for i in 1:n]
            # One-based offsets begin at one. Exercise the upper bits, too.
            n >= 3 && (initial[3] = typemax(T) >> 2)
            values = to(copy(initial))
            scan = JWarp._ScanWorkspace(values)
            @test JWarp._scan_inclusive!(values, scan) === values
            @test Array(values) == accumulate(+, initial)
            fresh = to(ones(T, n))
            @test Array(JWarp._scan_inclusive!(fresh, scan)) == T.(1:n)
        end
        v = to(zeros(T, 9))
        scan = JWarp._ScanWorkspace(v)
        @test_throws DimensionMismatch JWarp._scan_inclusive!(similar(v, 8), scan)
        @test_throws ArgumentError JWarp._scan_inclusive!(similar(v, Float32), scan)
        @test_throws ArgumentError JWarp._ScanWorkspace(similar(v, Float32))
    end
end
