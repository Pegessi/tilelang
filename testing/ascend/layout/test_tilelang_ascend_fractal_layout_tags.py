import pytest

import tilelang
import tilelang.testing
from tilelang import tvm
from tilelang.ascend import transform
from tvm import tirx
from tilelang.layout import (
    Layout,
    make_ascend_l0c_layout,
    make_ascend_major_k_layout,
    make_ascend_major_mn_layout,
    make_ascend_sf_layout,
    try_extract_fractal_layout,
)


@pytest.mark.parametrize(
    "factory,shape,dtype,expected",
    [
        (make_ascend_major_k_layout, (16, 32), "float8_e4m3fn", (0, 1, 0)),
        (make_ascend_major_mn_layout, (32, 16), "float8_e4m3fn", (3, 0, 1)),
        (make_ascend_l0c_layout, (16, 16), "float32", (1, 1, 0)),
        (make_ascend_sf_layout, (16, 1), "uint16", (2, 1, 0)),
        (make_ascend_sf_layout, (32, 1), "uint16", (2, 1, 0)),
        # The same small shape has different semantics despite identical indices.
        (make_ascend_major_k_layout, (16, 1), "uint16", (0, 1, 0)),
    ],
)
def test_canonical_layout_tags(factory, shape, dtype, expected):
    buf = tirx.decl_buffer(shape, dtype, name="A", scope="shared")
    info = try_extract_fractal_layout(factory(buf), buf)

    assert (info.kind, info.c0_axis, info.row16_axis) == expected


def test_expand_preserves_sf_tag():
    base_buf = tirx.decl_buffer((16, 1), "uint16", name="SF2", scope="shared")
    expanded_buf = tirx.decl_buffer((2, 16, 1), "uint16", name="SF3", scope="shared")

    layout = make_ascend_sf_layout(base_buf).expand([2])
    info = try_extract_fractal_layout(layout, expanded_buf)

    assert info.kind == 2
    assert list(layout.get_input_shape()) == [2, 16, 1]


def test_fractal_layout_is_equal_distinguishes_kinds_and_untagged_layouts():
    sf_buf = tirx.decl_buffer((16, 1), "uint16", name="SF", scope="shared.l1")
    major_k_sf = make_ascend_major_k_layout(sf_buf)
    sf_layout = make_ascend_sf_layout(sf_buf)
    assert major_k_sf.is_equal(make_ascend_major_k_layout(sf_buf))
    assert not major_k_sf.is_equal(sf_layout)
    assert not sf_layout.is_equal(major_k_sf)

    tile_buf = tirx.decl_buffer((16, 16), "bfloat16", name="Tile", scope="shared.l1")
    major_k_tile = make_ascend_major_k_layout(tile_buf)
    l0c_tile = make_ascend_l0c_layout(tile_buf)
    untagged_tile = Layout((16, 16), lambda i, j: (0, 0, i, j))
    assert not major_k_tile.is_equal(l0c_tile)
    assert not major_k_tile.is_equal(untagged_tile)
    assert not untagged_tile.is_equal(major_k_tile)

    unit_buf = tirx.decl_buffer((1, 1), "bfloat16", name="Unit", scope="shared.l1")
    assert not make_ascend_major_k_layout(unit_buf).is_equal(make_ascend_major_mn_layout(unit_buf))

    b0 = tirx.SBlock([], [], [], "b0", tirx.Evaluate(0), annotations={"layout_map": {tile_buf: major_k_tile}})
    b1 = tirx.SBlock([], [], [], "b1", tirx.Evaluate(0), annotations={"layout_map": {tile_buf: l0c_tile}})
    root = tirx.SBlock(
        [],
        [],
        [],
        "root",
        tirx.SeqStmt([tirx.SBlockRealize([], True, b0), tirx.SBlockRealize([], True, b1)]),
        alloc_buffers=[tile_buf],
    )
    mod = tvm.IRModule({"main": tirx.PrimFunc([], tirx.SBlockRealize([], True, root))})
    with pytest.raises(tvm.error.InternalError, match="Conflicting layouts for Tile"):
        transform.NormalizeAscendFractalStorage()(mod)


if __name__ == "__main__":
    tilelang.testing.main()
