# Differentiating array views

Use `tape_view(a, indices...)` to select part of a dense array while retaining
its identity on CPU and CUDA. The result is a Julia `SubArray`. It shares
primal storage with `a` and the tape allocates a single derivative buffer for
the whole parent. Separate recorded operations can use different selections,
including overlapping ones, or the whole parent.

## Overlapping selections

Here one operation sums squares and a second operation sums a different
slice. Entries 3 and 5 contribute to both outputs.

```julia
using JWarp

x = Float32[1, 2, 3, 4, 5, 6, 7]
a = tape_view(x, 7:-2:1)
b = tape_view(x, 3:5)
out = zeros(Float32, 2)
t = Tape()
record!(t) do
    array_inner!(tape_view(out, 1:1), a, a)
    array_sum!(tape_view(out, 2:2), b)
end
@assert out == [84, 12]

backward!(t, out; seed=Float32[1, 2])
@assert gradient(t, x) == [2, 0, 8, 2, 12, 0, 14]
@assert gradient(t, b) == [8, 2, 12]
@assert parent(gradient(t, a)) === gradient(t, x)
@assert jvp(t, out, a => 1) == [32, 2]
```

The seed `a => 1` sets the input tangent to one at the four selected
coordinates and zero elsewhere. A seed on an output view has the same
selection semantics in `backward!`. To specify several seeds for one
parent, assemble a single array with the parent's shape on its backend.
Passing both a view and its parent, or two views of one parent, in a seed
list raises an error even for disjoint slices.

## Copying a window

Use `array_copy!` to include a copy in the recording. Its offsets are
one-based starting indices into the selected arrays, in Julia linear order.
The default `count=0` means the full source length, as in Warp. Supply a
positive count for a partial copy. This example copies two elements of a
strided view into the middle of a second array.

```julia
using JWarp

src = Float32[1, 2, 3, 4, 5, 6]
dest = Float32[10, 20, 30, 40]
tape = Tape()
array_copy!(dest, tape_view(src, 2:2:6);
    dest_offset=2, src_offset=2, count=2, tape)
@assert dest == [10, 4, 6, 40]
@assert tape_bytes(tape) == 0

backward!(tape, dest; seed=Float32[1, 2, 3, 4])
@assert gradient(tape, src) == [0, 0, 0, 2, 0, 3]
@assert gradient(tape, dest) == [1, 0, 0, 4]
@assert jvp(tape, dest, src => 1) == [0, 1, 1, 0]
```

Reverse replay adds each copied element's output seed to the corresponding
source adjoint. The initial destination contributes only outside the copied
window. Repeated copies into a destination can overwrite parts of earlier
copies, as demonstrated in the [live Warp test](../test/warp/array_copy.py).

Use matching element types and separate parents on one backend. The copy
supports dense storage, fixed views and `Vec3SoA`, including copies between
packed vectors and a structure of arrays. The tape requires differentiable
element types. For a transfer between devices, perform the transfer outside
the recording.

## Which views work

* Supply one selector per dimension. Use scalar integers to drop axes,
  `:` for a full axis and integer ranges such as `2:2:10` or `9:-1:3`.
  The parent must be a dense array supported by the operation and the
  [tape](AD.md). Use `array_gather!` or `array_scatter_add!` with an index
  plan for repeated or arbitrary indices.
* Ordinary `view` and `@view` work when they produce a `SubArray` with a
  dense parent and supported selectors. Check `parent(v) === a` if in
  doubt. CUDA can represent a contiguous selection as a new dense array.
  Such a result has no link to the original parent for differentiation.
  A reshape can also change the parent object. Prefer `tape_view` on the
  original array when combining several slices.
* Pass each parent once per operation, including inside tuples, registered
  kernel structs and `Vec3SoA` components. Operations that explicitly accept
  identical arguments still do, as in `array_inner!(out, a, a)` or an
  in-place `array_scan!(a, a)`. The tape rejects distinct aliases within
  one operation before updating the output.
* Keep shapes fixed and perform all mutations through recorded operations.
  For user kernels, each checkpoint segment saves a full parent at its
  first use, even for a small view. Built-in rules can save less. The
  squared norm in the first example saves only the elements of `a`.

The [portable tests](../test/tape_views.jl) cover reductions, in-place
scans, matrix products, structure-of-arrays components and scatter
adjoints for volume sampling and sparse products. The
[copy tests](../test/array_copy.jl) check partial overwrites and invalid
windows. The [Enzyme tests](../test/enzyme_views.jl) cover checkpoint
replay of kernels that modify overlapping slices and kernels with nested
views.
