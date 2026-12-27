@testset "CUDA graph replay with changing sparse topology" begin
    m, n, capacity, len = 769, 23, 2056, 4011
    r, c = CUDA.zeros(Int32, len), CUDA.zeros(Int32, len)
    v = CUDA.ones(Float32, len)
    used = CUDA.zeros(Int32, 1)
    out = BSRBuffer(m, n, CUDA.zeros(Float32, capacity))
    work = BSRTripletWorkspace(out, len)
    transposed = BSRBuffer(n, m, similar(out.values))
    transpose_work = BSRTripletWorkspace(transposed, capacity)
    x = CUDA.CuArray(Float32.(1:n))
    y = CUDA.zeros(Float32, m)
    function assemble_apply!()
        bsr_set_from_triplets!(out, work, r, c, v; count=used, drop_zeros=true, check=false)
        bsr_set_transpose!(transposed, transpose_work, out; check=false)
        bsr_mv!(y, out, x)
    end
    assemble_apply!()
    exec = CUDA.instantiate(CUDA.capture(assemble_apply!))
    rng = Random.MersenneTwister(512)
    host = rand(rng, Int32(1):Int32(m), len)
    cols = rand(rng, Int32(1):Int32(n), len)
    values = Float32.(rand(rng, -4:4, len))
    before = copy(y)
    for count in (1749, 300, len, -1, 1500, 0)
        host = circshift(host, 19)
        copyto!(r, host)
        copyto!(c, cols)
        copyto!(v, values)
        fill!(used, Int32(count))
        CUDA.launch(exec)
        if count < 0
            @test Array(work.status)[1] == -1
            @test Array(y) == Array(before)
        else
            a = bsr_from_triplets(m, n, host[1:count], cols[1:count], values[1:count]; drop_zeros=true)
            @test Array(work.status) == [0, bsr_nnz(a)]
            if count == len
                @test bsr_nnz(a) > capacity
                @test Array(y) == Array(before)
            else
                check_buffer(out, a)
                check_buffer(transposed, bsr_transposed(a))
                @test Array(y) == a*Array(x)
            end
        end
        copyto!(before, y)
    end
    original, stream = CUDA.stream(), CUDA.CuStream()
    bsr_set_from_triplets!(out, work, r, c, v; count=1, stream, sync=true)
    @test CUDA.stream() == original
    @test bsr_nnz(out) == 1
    @test_throws ArgumentError bsr_set_from_triplets!(out, work, r, c, values)
end
