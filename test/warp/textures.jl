function texture_results(to, points, levels)
    line = Float32[0.25, 1, 0.5, 0.75, -1.5, 0.625, 0]
    image = [(UInt8(16x+4y), UInt8(8x+32y)) for x in 0:7, y in 0:3]
    field = Float32[(x*y+y*z-3x+2z)/8 for x in 0:3, y in 0:3, z in 0:3]
    t1 = Texture1D(to(line); address_mode=TEXTURE_WRAP, num_mip_levels=0)
    t2 = Texture2D(to(image); address_mode=(TEXTURE_BORDER, TEXTURE_MIRROR), num_mip_levels=0)
    t3 = Texture3D(to(field); num_mip_levels=0)
    x, uv = map(p -> p.x, points), map(p -> Vec2f(p.x, p.y), points)
    a, b, c = similar(x), similar(uv), similar(x)
    tape = Tape()
    record!(tape) do
        batch_texture_sample!(a, t1, x; lod=levels)
        batch_texture_sample!(b, t2, uv; lod=levels)
        batch_texture_sample!(c, t3, points; lod=levels)
    end
    backward!(tape, a=>0.5f0, b=>Vec2f(-0.25, 0.75), c=>(-1.0f0))
    textures = map((a, b, c) -> Vec4f(a, b.x, b.y, c), Array(a), Array(b), Array(c))
    dx, duv, dp = map(v -> Array(gradient(tape, v)), (x, uv, points))
    dtexcoords = map((x, u, p) -> p+Vec3f(x+u.x, u.y, 0), dx, duv, dp)
    return (; textures, dtexcoords, dlod=gradient(tape, levels))
end
