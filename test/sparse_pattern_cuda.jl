@testset "CUDA graph with changing block shapes, sums and products" begin
    # More than one prefix-scan tile for both the scalar and packed rows.
    n = 516
    rows = CUDA.CuArray(repeat(Int32.(1:n), 2))
    cols = CUDA.CuArray(Int32[1:n; 2:n; 1])
    values = CUDA.CuArray([fill(2.0f0,n); fill(-1.0f0,n)])
    count = CUDA.CuArray(Int32[n])
    src = BSRBuffer(n,n,CUDA.zeros(Float32,2n))
    packed = BSRBuffer(n÷2,n÷3,similar(values,JWarp.StaticArrays.SMatrix{2,3,Float64,6},2n))
    expanded = BSRBuffer(n,n,CUDA.zeros(Float32,12n))
    product = BSRBuffer(n,n,CUDA.zeros(Float32,3n))
    total = BSRBuffer(n,n,CUDA.zeros(Float32,3n))
    tiny = BSRBuffer(n,n,CUDA.zeros(Float32,n))
    tw = BSRTripletWorkspace(src,2n)
    pw, ew, mw, sw, guard = map(BSRPatternWorkspace,(packed,expanded,product,total,tiny))
    x = CUDA.CuArray(Float32.(1:n))
    y, z = similar(x), similar(x)
    function update_pattern!()
        bsr_set_from_triplets!(src,tw,rows,cols,values; count, check=false)
        bsr_assign!(packed,pw,src; check=false)
        bsr_assign!(expanded,ew,packed; check=false)
        bsr_mm!(product,mw,src,src; check=false)
        bsr_axpy!(total,sw,product,src; beta=-1, check=false)
        bsr_mm!(tiny,guard,src,src; check=false)
        bsr_mv!(y,expanded,x)
        bsr_mv!(z,total,x)
    end
    update_pattern!()
    CUDA.synchronize()
    exec = CUDA.instantiate(CUDA.capture(update_pattern!))
    previous = map(Array,(tiny.values, tiny.columns, tiny.offsets))
    for k in (n, n+1, 2n, n+137, 0, 3, n)
        copyto!(count, Int32[k])
        CUDA.launch(exec)
        for w in (tw,pw,ew,mw,sw)
            @test first(Array(w.status)) == 0
        end
        a = zeros(Float32,n,n)
        for i in 1:min(k,n)
            a[i,i] = 2
        end
        for i in 1:k-n
            a[i,mod1(i+1,n)] = -1
        end
        input = Float32.(1:n)
        @test Array(y) == a*input
        @test Array(z) == a*(a*input)-a*input
        @test bsr_nnz(expanded) == 6bsr_nnz(packed)
        @test bsr_nnz(src) == k
        @test last(Array(mw.status)) == bsr_nnz(product)
        @test last(Array(sw.status)) == bsr_nnz(total)
        required = bsr_nnz(product)
        @test Array(guard.status) == [Int(required>n),required]
        current = map(Array,(tiny.values, tiny.columns, tiny.offsets))
        if required > n
            @test current == previous
        else
            @test Array(tiny*x) == a*(a*input)
            previous = current
        end
    end
end
