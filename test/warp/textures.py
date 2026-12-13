"""Warp reference for a shared coordinate and level across three textures."""

import numpy as np
import warp as wp


@wp.kernel
def texture_queries(
    t1: wp.Texture1D,
    t2: wp.Texture2D,
    t3: wp.Texture3D,
    positions: wp.array(dtype=wp.vec3),
    levels: wp.array(dtype=float),
    output: wp.array(dtype=wp.vec4),
):
    i = wp.tid()
    p = positions[i]
    level = levels[i]
    a = wp.texture_sample(t1, p[0], lod=level, dtype=float)
    b = wp.texture_sample(t2, wp.vec2(p[0], p[1]), lod=level, dtype=wp.vec2)
    c = wp.texture_sample(t3, p, lod=level, dtype=float)
    output[i] = wp.vec4(a, b[0], b[1], c)


def texture_results(folder, device, points, levels, *, baseline=False):
    mode = wp.TextureAddressMode
    line = np.array([0.25, 1, 0.5, 0.75, -1.5, 0.625, 0], dtype=np.float32)
    y, x = np.indices((4, 8))
    image = np.stack((16 * x + 4 * y, 8 * x + 32 * y), axis=-1).astype(np.uint8)
    z, y, x = np.indices((4, 4, 4))
    field = (x * y + y * z - 3 * x + 2 * z).astype(np.float32) / 8.0
    options = {"device": device, "num_mip_levels": 0}
    t1 = wp.Texture1D(line, address_mode=mode.WRAP, **options)
    t2 = wp.Texture2D(image, address_mode=(mode.BORDER, mode.MIRROR), **options)
    t3 = wp.Texture3D(field, address_mode=mode.CLAMP, **options)
    values = wp.empty(len(points), dtype=wp.vec4, device=device, requires_grad=True)
    tape = wp.Tape()
    with tape:
        wp.launch(
            texture_queries,
            len(points),
            inputs=[t1, t2, t3, points, levels],
            outputs=[values],
            device=device,
        )
    if baseline:
        values.numpy().tofile(folder / "textures_cpu")
        return
    seed = wp.full(len(points), wp.vec4(0.5, -0.25, 0.75, -1.0), dtype=wp.vec4, device=device)
    tape.backward(grads={values: seed})
    for name, result in (("textures", values), ("dtexcoords", points.grad), ("dlod", levels.grad)):
        result.numpy().tofile(folder / name)
    if wp.get_device(device).is_cuda:
        # Isolate finite-precision CUDA filtering from implementation error
        # using a second, independent Warp sample on the same inputs.
        with wp.ScopedDevice("cpu"):
            texture_results(folder, "cpu", points.to("cpu"), levels.to("cpu"), baseline=True)
