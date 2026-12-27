@testset "CUDA integer sort graph replay" begin
    initial = [(UInt64(i%13), Int32(8194-i)) for i in 1:8193]
    keys = CUDA.CuArray(initial)
    w = JWarp._SortWorkspace(keys)
    sort_once!() = JWarp._sort_inplace!(keys, w)
    sort_once!()
    exec = CUDA.instantiate(CUDA.capture(sort_once!))
    for input in (initial, reverse(initial), fill(first(initial), length(initial)))
        copyto!(keys, input)
        CUDA.launch(exec)
        @test Array(keys) == sort(input)
    end
    stream = CUDA.CuStream()
    copyto!(keys, initial)
    JWarp._sort_inplace!(keys, w; stream, sync=true)
    @test Array(keys) == sort(initial)
    @test_throws ArgumentError JWarp._sort_inplace!(w.scratch, w)
    @test_throws ArgumentError JWarp._sort_inplace!(initial, w)
end
