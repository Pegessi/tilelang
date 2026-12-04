"""Strided slices preserve the physical buffer's base and row pitch."""

import pytest

from tilelang import tvm
from tilelang.layout import Layout, make_ascend_major_k_layout, make_strided_slice
from tvm import tirx


@pytest.mark.parametrize(
    "strides,symbolic,first_offset,second_offset",
    [(None, False, 10, 19), ((16, 1), False, 18, 35), ((16, 1), True, 18, 35)],
    ids=["compact", "explicit-strides", "symbolic-base"],
)
def test_strided_slice_accumulates_base_offsets(strides, symbolic, first_offset, second_offset):
    base = tirx.Var("base", "int64") if symbolic else 128
    physical = tirx.decl_buffer((4, 8), "int32", strides=strides, elem_offset=base, scope="shared.dyn")
    # Logical (2, 1) maps to physical (1, 2).
    layout = Layout((8, 4), lambda i, j: (j, i))
    region = [tvm.ir.Range.from_min_extent(2, 4), tvm.ir.Range.from_min_extent(1, 2)]
    view = make_strided_slice(physical, layout, region)
    nested = make_strided_slice(
        view,
        Layout((2, 4), lambda i, j: (i, j)),
        [tvm.ir.Range.from_min_extent(1, 1), tvm.ir.Range.from_min_extent(1, 2)],
    )

    analyzer = tvm.arith.Analyzer()
    for result, shape, relative_offset in [(view, (2, 4), first_offset), (nested, (1, 2), second_offset)]:
        assert result.data.same_as(physical.data)
        assert result.dtype == physical.dtype
        assert list(result.shape) == list(shape)
        assert list(result.strides) == list(strides or (8, 1))
        assert analyzer.can_prove_equal(result.elem_offset, base + relative_offset)


def test_strided_slice_nz_aligned_vs_cross_fractal_unaligned():
    logical = tirx.decl_buffer((32, 32), "float16", scope="shared.l1")
    nz_layout = make_ascend_major_k_layout(logical)
    phys = tirx.decl_buffer((2, 2, 16, 16), "float16", scope="shared.l1")

    aligned = make_strided_slice(
        phys,
        nz_layout,
        [tvm.ir.Range.from_min_extent(0, 16), tvm.ir.Range.from_min_extent(16, 16)],
    )
    assert [int(x) for x in aligned.shape] == [1, 1, 16, 16]
    assert int(aligned.elem_offset) == 512

    sub_c0 = make_strided_slice(
        phys,
        nz_layout,
        [tvm.ir.Range.from_min_extent(0, 16), tvm.ir.Range.from_min_extent(8, 4)],
    )
    assert [int(x) for x in sub_c0.shape] == [1, 1, 16, 4]
    assert int(sub_c0.elem_offset) == 8

    # Cross-C0 / unaligned fractal slice [0:16, 8:24] spans two fractals and cannot
    # be represented as a single strided view without inflating volume to 512 and
    # shifting base offset to col=0.
    with pytest.raises(ValueError, match="does not map bijectively"):
        make_strided_slice(
            phys,
            nz_layout,
            [tvm.ir.Range.from_min_extent(0, 16), tvm.ir.Range.from_min_extent(8, 16)],
        )

    with pytest.raises(ValueError, match="does not match physical bounding-box origin"):
        rev_layout = Layout((4,), lambda i: (3 - i,))
        rev_phys = tirx.decl_buffer((4,), "float16", scope="shared.dyn")
        make_strided_slice(rev_phys, rev_layout, [tvm.ir.Range.from_min_extent(1, 2)])

