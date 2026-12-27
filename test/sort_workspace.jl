import Random

function _sort_test_keys(rng, ::Type{T}, n) where {T<:Integer}
    a = rand(rng, T, n)
    if n > 1
        a[1] = typemax(T)
        a[end] = typemin(T)
    end
    return a
end
function _sort_test_keys(rng, ::Type{Tuple{UInt64,Int32}}, n)
    keys = rand(rng, UInt64(0):UInt64(15), n)
    return [(keys[i], Int32(n-i)) for i in 1:n]
end
function _sort_test_keys(rng, ::Type{NTuple{2,UInt64}}, n)
    return [(rand(rng, UInt64) % UInt64(7), rand(rng, UInt64)) for _ in 1:n]
end

function test_sort_workspace(to)
    @testset "Reusable integer sort ($T)" for T in (Int32, UInt64, Tuple{UInt64,Int32}, NTuple{2,UInt64})
        rng = Random.Xoshiro(1729)
        for n in (0, 1, 3, 255, 256, 257, 512, 769, 1024, 4099, 65537)
            initial = _sort_test_keys(rng, T, n)
            keys = to(copy(initial))
            w = JWarp._SortWorkspace(keys)
            @test JWarp._sort_inplace!(keys, w) === keys
            @test Array(keys) == sort(initial)
            # Exercise equal keys, including a key equal to the padding value.
            repeated = fill(w.sentinel, n)
            copyto!(keys, repeated)
            @test Array(JWarp._sort_inplace!(keys, w)) == repeated
        end
        keys = to(_sort_test_keys(rng, T, 9))
        w = JWarp._SortWorkspace(keys)
        @test_throws DimensionMismatch JWarp._sort_inplace!(similar(keys, 8), w)
        @test_throws ArgumentError JWarp._sort_inplace!(similar(keys, Float32), w)
        @test_throws ArgumentError JWarp._SortWorkspace(similar(keys, Float32))
        @test_throws ArgumentError JWarp._SortWorkspace(similar(keys, Tuple{Int,Float32}))
    end
end
