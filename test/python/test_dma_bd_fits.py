# test_dma_bd_fits.py -*- Python -*-
#
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#

# RUN: %pytest %s
"""Device.dma_bd_fits: one buffer descriptor's limits, as the DMA lowerings verify them.

Every pattern is also lowered as a runtime-sequence task on the same tile
(aie-dma-tasks-to-npu), and the compiler must refuse exactly the patterns
`dma_bd_fits` says do not fit.
"""

import numpy as np
import pytest
from ml_dtypes import bfloat16

from aie.dialects._aie_enum_gen import AIETileType
from aie.dialects.aie import objectfifo_walk_bds
from aie.helpers.taplib import TensorAccessPattern
from aie.ir import (
    BF16Type,
    Context,
    IntegerAttr,
    IntegerType,
    Location,
    MLIRError,
    Module,
)
from aie.iron.device import NPU1Col1, NPU2Col1
from aie.passmanager import PassManager

TILES = [AIETileType.ShimNOCTile, AIETileType.MemTile, AIETileType.CoreTile]
SPAN = 1 << 24


def lowers(dev, col, row, sizes, strides):
    """Whether aie-dma-tasks-to-npu lowers the int32 pattern as one task's BD.

    aie-normalize-dma-bd-dims runs first, as it does in aiecc's pipelines.

    The buffer is as long as the pattern reaches, and the BD's length leaves
    out the iteration dimension, as the BD verifier requires.
    """
    shim = dev.get_tile_type(col, row) is AIETileType.ShimNOCTile
    reach = 1 + sum((n - 1) * s for n, s in zip(sizes, strides))
    memref = f"memref<{reach}xi32>"
    buffer = "" if shim else f"%buf = aie.buffer(%t) {{address = 0 : i32}} : {memref}"
    length = int(np.prod(sizes[1:]))
    text = f"""
        aie.device({dev.name}) {{
          %t = aie.tile({col}, {row})
          {buffer}
          aie.runtime_sequence({"%buf: " + memref if shim else ""}) {{
            %task = aiex.dma_configure_task(%t, MM2S, 0) {{
              aie.dma_bd(%buf : {memref} offset = 0 len = {length}
                sizes = {list(sizes)} strides = {list(strides)}) {{bd_id = 0 : i32}}
              aie.end
            }}
            aiex.dma_start_task(%task)
          }}
        }}"""
    with Context(), Location.unknown():
        try:
            module = Module.parse(text)
            PassManager.parse(
                "builtin.module(aie.device(aie-normalize-dma-bd-dims,"
                "aie-dma-tasks-to-npu))"
            ).run(module.operation)
        except MLIRError:
            return False
    return True


def tile_of(dev, tile_type):
    return next((0, r) for r in range(dev.rows) if dev.get_tile_type(0, r) is tile_type)


def limits(dev, col, row):
    """The cases at each limit, and one past it, as (name, sizes, strides, fits)."""
    wrap = (1 << dev.get_dma_bd_wrap_bits(col, row)) - 1
    step = 1 << dev.get_dma_bd_step_bits(col, row)
    iterations = 1 << dev.get_dma_bd_iter_bits(col, row)
    repeats = dev.max_repeat_count + 1
    cases = []
    for past in (0, 1):
        fits = not past
        d0, d1 = wrap + past, wrap + past
        cases += [
            (f"d0 {d0}", [1, 1, 2, d0], [0, 0, d0 + 1, 1], fits),
            (f"d1 {d1}", [1, 1, d1, 2], [0, 0, 4, 1], fits),
            (f"d1 step {step + past}", [1, 1, 2, 4], [0, 0, step + past, 1], fits),
            (f"d2 step {step + past}", [1, 2, 2, 4], [0, step + past, 8, 1], fits),
            (
                f"iterations {iterations + past}",
                [iterations + past, 1, 1, 4],
                [8, 0, 0, 1],
                fits,
            ),
            (
                f"repeats {repeats + past}",
                [repeats + past, 1, 1, 4],
                [0, 0, 0, 1],
                fits,
            ),
        ]
    return cases


@pytest.mark.parametrize("device", [NPU1Col1, NPU2Col1])
@pytest.mark.parametrize("tile_type", TILES, ids=lambda t: t.name)
def test_each_limit_fits_and_one_past_it_does_not(device, tile_type):
    dev = device()
    col, row = tile_of(dev, tile_type)
    for name, sizes, strides, fits in limits(dev, col, row):
        tap = TensorAccessPattern((SPAN,), 0, sizes, strides)
        assert dev.dma_bd_fits(col, row, tap, np.int32, iteration=True) is fits, name
        assert lowers(dev, col, row, sizes, strides) is fits, name


@pytest.mark.parametrize("device", [NPU1Col1, NPU2Col1])
@pytest.mark.parametrize("tile_type", TILES, ids=lambda t: t.name)
def test_a_linear_transfer_fits_past_the_wrap(device, tile_type):
    dev = device()
    col, row = tile_of(dev, tile_type)
    wrap = (1 << dev.get_dma_bd_wrap_bits(col, row)) - 1
    tap = TensorAccessPattern((SPAN,), 0, [4 * wrap], [1])
    assert dev.dma_bd_fits(col, row, tap, np.int32, iteration=True)
    assert lowers(dev, col, row, [1, 1, 1, 4 * wrap], [0, 0, 0, 1])


@pytest.mark.parametrize("device", [NPU1Col1, NPU2Col1])
@pytest.mark.parametrize("tile_type", TILES, ids=lambda t: t.name)
def test_the_buffer_length_field_bounds_linear_and_nd_transfers(device, tile_type):
    # Each side of the core (2^14 words) and memtile (2^17) length fields.
    dev = device()
    col, row = tile_of(dev, tile_type)
    for words in (1 << 13, (1 << 14) - 1, 1 << 14, (1 << 17) - 1, 1 << 17):
        for sizes, strides in (
            ([1, 1, 1, words], [0, 0, 0, 1]),
            ([1, words // 256, 2, 128], [0, 256, 128, 1]),
        ):
            tap = TensorAccessPattern((SPAN,), 0, sizes, strides)
            fits = dev.dma_bd_fits(col, row, tap, np.int32, iteration=True)
            assert fits is lowers(dev, col, row, sizes, strides), (words, sizes)
    if tile_type is not AIETileType.ShimNOCTile:
        tap = TensorAccessPattern((SPAN,), 0, [1 << 17], [1])
        assert not dev.dma_bd_fits(col, row, tap, np.int32, iteration=True)


@pytest.mark.parametrize("device", [NPU1Col1, NPU2Col1])
@pytest.mark.parametrize("tile_type", TILES, ids=lambda t: t.name)
def test_a_contiguous_2d_transfer_is_linear_only_on_a_shim(device, tile_type):
    # Re-read twice, so the normalize pass leaves it as written: only a shim
    # takes a contiguous transfer in linear mode.
    dev = device()
    col, row = tile_of(dev, tile_type)
    wrap = (1 << dev.get_dma_bd_wrap_bits(col, row)) - 1
    shim = tile_type is AIETileType.ShimNOCTile
    sizes, strides = [2, 1, 2, wrap + 1], [0, 0, wrap + 1, 1]
    tap = TensorAccessPattern((SPAN,), 0, [2, 2, wrap + 1], [0, wrap + 1, 1])
    assert dev.dma_bd_fits(col, row, tap, np.int32, iteration=True) is shim
    assert lowers(dev, col, row, sizes, strides) is shim


@pytest.mark.parametrize("device", [NPU1Col1, NPU2Col1])
@pytest.mark.parametrize("tile_type", TILES, ids=lambda t: t.name)
def test_a_contiguous_2d_transfer_the_normalize_pass_flattens_fits(device, tile_type):
    # Its length is all of it, so aie-normalize-dma-bd-dims makes it one
    # linear transfer on every tile.
    dev = device()
    col, row = tile_of(dev, tile_type)
    wrap = (1 << dev.get_dma_bd_wrap_bits(col, row)) - 1
    tap = TensorAccessPattern((SPAN,), 0, [2, wrap + 1], [wrap + 1, 1])
    assert dev.dma_bd_fits(col, row, tap, np.int32, iteration=True)
    assert lowers(dev, col, row, [1, 1, 2, wrap + 1], [0, 0, wrap + 1, 1])


@pytest.mark.parametrize("device", [NPU1Col1, NPU2Col1])
def test_a_leading_re_read_stays_in_the_iteration_dimension(device):
    # As shim_dma_single_bd_task lays it out: [3, 1, 16, 512], the re-read
    # outside the length. Padded in front instead, the zero stride would land
    # in d2.
    dev = device()
    col, row = tile_of(dev, AIETileType.ShimNOCTile)
    tap = TensorAccessPattern((16 * 512,), 0, [3, 16, 512], [0, 512, 1])
    assert dev.dma_bd_fits(col, row, tap, np.int32, iteration=True)
    assert lowers(dev, col, row, [3, 1, 16, 512], [0, 0, 512, 1])


@pytest.mark.parametrize("device", [NPU1Col1, NPU2Col1])
@pytest.mark.parametrize("tile_type", TILES, ids=lambda t: t.name)
def test_dropping_a_unit_dimension_can_move_one_into_a_wrap(device, tile_type):
    # [1, 2000, 1, 512] is [2000, 512] once its unit dimensions go, and 2000
    # lands in d1's wrap.
    dev = device()
    col, row = tile_of(dev, tile_type)
    wrap = (1 << dev.get_dma_bd_wrap_bits(col, row)) - 1
    n = wrap + 977
    unit = TensorAccessPattern((SPAN,), 0, [1, n, 1, 512], [0, 1024, 0, 1])
    assert not dev.dma_bd_fits(col, row, unit, np.int32, iteration=True)
    assert not lowers(dev, col, row, [1, n, 1, 512], [0, 1024, 0, 1])


def test_offsets_and_element_sizes_are_whole_granules():
    dev = NPU2Col1()
    col, row = tile_of(dev, AIETileType.ShimNOCTile)
    for offset, sizes, strides, fits in (
        (2, [32], [1], True),
        (1, [32], [1], False),
        (0, [2, 3], [4, 1], False),
        (0, [2, 4], [3, 1], False),
    ):
        tap = TensorAccessPattern((64,), offset, sizes, strides)
        assert dev.dma_bd_fits(col, row, tap, bfloat16, iteration=True) is fits


# GEMM C's 32x32 tile, blocked 8x8 by the kernel, read out row-major.
DEBLOCK = ([4, 8, 4, 8], [256, 8, 64, 1])
DEBLOCK_3D = ([4, 32, 8], [8, 32, 1])


def fifo_bds(dev, tile_type, sizes, strides, length=None, in_order=False, dtype="bf16"):
    """The descriptors an objectfifo from a tile of `tile_type` moving each object (`length` `dtype` elements, else the walk's) by the pattern, or in order where `sizes` is empty, takes on that tile, as aie-objectFifo-stateful-transform lowers it one object deep; None where it does not lower. With `in_order`, a walk the lowering moves in order counts too."""
    col, row = tile_of(dev, tile_type)
    core = tile_of(dev, AIETileType.CoreTile)
    reader = (core[0], core[1] + 2)
    obj = f"memref<{length or int(np.prod(sizes))}x{dtype}>"
    walk = ", ".join(f"<size = {n}, stride = {s}>" for n, s in zip(sizes, strides))
    walks = f"dimensionsToStream [{walk}]" if sizes else ""
    if tile_type is AIETileType.CoreTile:
        fill = f"""
          %core = aie.core(%t) {{
            %0 = aie.objectfifo.acquire @of(Produce, 1) : {obj}
            aie.objectfifo.release @of(Produce, 1)
            aie.end
          }}"""
    else:
        shim = tile_of(dev, AIETileType.ShimNOCTile)
        fill = f"""
          %s = aie.tile({shim[0]}, {shim[1]})
          aie.objectfifo @in(%s, {{%t}}, 1 : i32) : !aie.objectfifo<{obj}>
          aie.objectfifo.link [@in] -> [@of]([] [])"""
    text = f"""
        aie.device({dev.name}) {{
          %t = aie.tile({col}, {row})
          %r = aie.tile({reader[0]}, {reader[1]})
          aie.objectfifo @of(%t {walks}, {{%r}}, 1 : i32) : !aie.objectfifo<{obj}>
          {fill}
          %read = aie.core(%r) {{
            %0 = aie.objectfifo.acquire @of(Consume, 1) : {obj}
            aie.objectfifo.release @of(Consume, 1)
            aie.end
          }}
        }}"""
    with Context(), Location.unknown():
        try:
            module = Module.parse(text)
            PassManager.parse(
                "builtin.module(aie.device(aie-objectFifo-stateful-transform))"
            ).run(module.operation)
        except MLIRError:
            return None
        (device_op,) = module.body.operations
        dmas = [
            op
            for op in device_op.regions[0].blocks[0].operations
            if op.operation.name in ("aie.mem", "aie.memtile_dma")
            and IntegerAttr(op.operands[0].owner.attributes["col"]).value == col
            and IntegerAttr(op.operands[0].owner.attributes["row"]).value == row
        ]
        return sum(
            moving_bds(op.operation, walked=bool(sizes) and not in_order) for op in dmas
        )


def moving_bds(op, walked):
    """The `aie.dma_bd`s under `op` that walk dimensions (`walked`), else all of them."""
    here = op.name == "aie.dma_bd" and (not walked or "static_sizes" in op.attributes)
    return here + sum(
        moving_bds(inner.operation, walked)
        for region in op.regions
        for block in region.blocks
        for inner in block.operations
    )


@pytest.mark.parametrize("device", [NPU1Col1, NPU2Col1])
@pytest.mark.parametrize(
    "tile_type", [AIETileType.MemTile, AIETileType.CoreTile], ids=lambda t: t.name
)
def test_an_objectfifo_walk_takes_one_descriptor_or_a_chain_of_them(device, tile_type):
    """GEMM C's four-dimensional de-block fits one descriptor where its iteration takes the outermost dimension; as an objectfifo's walk, one of a memtile's, or a chain of four on a core, a descriptor a row of blocks, as the stateful transform lowers it."""
    dev = device()
    col, row = tile_of(dev, tile_type)
    memtile = tile_type is AIETileType.MemTile
    for (sizes, strides), one in ((DEBLOCK, memtile), (DEBLOCK_3D, True)):
        tap = TensorAccessPattern((32, 32), 0, sizes, strides)
        assert dev.dma_bd_fits(col, row, tap, bfloat16, iteration=True)
        assert dev.dma_bd_fits(col, row, tap, bfloat16, iteration=False) is one
        bds = dev.objectfifo_walk_bds(col, row, tap, bfloat16, length=32 * 32)
        assert bds == (1 if one else 4)
        assert fifo_bds(dev, tile_type, sizes, strides) == bds


@pytest.mark.parametrize("device", [NPU1Col1, NPU2Col1])
def test_a_memtile_walk_without_the_iteration_holds_all_four_dimensions_in_its_length(
    device,
):
    """A memtile's i32 [4, 64, 32, 32] walk is 2^18 words: past one descriptor's 2^17 as an objectfifo walks it, its four dimensions all in the length; within it where the iteration takes the outermost, and a chain of four as the lowering moves the object.

    Interleaved, so no dimension coalesces into a linear transfer. No
    memtile holds such an object, so the lowering's chain is not built here.
    """
    dev = device()
    col, row = tile_of(dev, AIETileType.MemTile)
    sizes, strides = [4, 64, 32, 32], [1, 4096, 128, 4]
    tap = TensorAccessPattern((int(np.prod(sizes)),), 0, sizes, strides)
    assert dev.dma_bd_fits(col, row, tap, np.int32, iteration=True)
    assert not dev.dma_bd_fits(col, row, tap, np.int32, iteration=False)
    bds = dev.objectfifo_walk_bds(col, row, tap, np.int32, length=int(np.prod(sizes)))
    assert bds == 4


@pytest.mark.parametrize("device", [NPU1Col1, NPU2Col1])
def test_an_end_with_no_walk_moves_an_object_past_one_descriptor_s_length_as_a_chain(
    device,
):
    """A core's object one descriptor's length long moves in one; a few elements longer, in two, as the lowering chains it."""
    dev = device()
    col, row = tile_of(dev, AIETileType.CoreTile)
    # The bf16 elements in a core descriptor's 2^14 - 1 words.
    most = 2 * ((1 << 14) - 1)
    for length, bds in ((most, 1), (most + 64, 2)):
        assert dev.objectfifo_walk_bds(col, row, None, bfloat16, length=length) == bds
        assert fifo_bds(dev, AIETileType.CoreTile, [], [], length=length) == bds


@pytest.mark.parametrize("device", [NPU1Col1, NPU2Col1])
def test_a_memtile_walk_holds_its_outermost_dimension_in_d3(device):
    """GEMM's two column lanes into 128 rows: a memtile walk of four dimensions whose outermost, 128, is past the iteration's wrap holds it in D3, which has no wrap: one descriptor, as the lowering builds it."""
    dev = device()
    col, row = tile_of(dev, AIETileType.MemTile)
    sizes, strides = [128, 2, 2, 32], [32, 8192, 4096, 1]
    tap = TensorAccessPattern((16384,), 0, sizes, strides)
    assert dev.dma_bd_fits(col, row, tap, bfloat16, iteration=False)
    assert dev.objectfifo_walk_bds(col, row, tap, bfloat16, length=16384) == 1
    assert fifo_bds(dev, AIETileType.MemTile, sizes, strides) == 1


@pytest.mark.parametrize("device", [NPU1Col1, NPU2Col1])
def test_a_walk_of_unit_dimensions_moves_its_object_as_the_lowering_does(device):
    """Four dimensions of one size on a core, one past its descriptor's, move a bf16 object in order at a stride of 0 or 1: one descriptor, as the lowering builds it. At a stride of 2 they would move its elements 2 apart, past the object, for 32-bit elements as for bf16: refused (-2), as the lowering refuses the walk."""
    dev = device()
    col, row = tile_of(dev, AIETileType.CoreTile)
    for stride in (0, 1):
        sizes, strides = [1, 1, 1, 1], [stride, 0, 0, 0]
        tap = TensorAccessPattern((16,), 0, sizes, strides)
        assert dev.objectfifo_walk_bds(col, row, tap, bfloat16, length=16) == 1
        bds = fifo_bds(
            dev, AIETileType.CoreTile, sizes, strides, length=16, in_order=True
        )
        assert bds == 1
    # A TensorAccessPattern keeps no stride on a dimension of one size, so the
    # stride of 2 is asked of the binding directly.
    sizes, strides = [1, 1, 1, 1], [2, 0, 0, 0]
    for dtype in ("bf16", "i32"):
        with Context(), Location.unknown():
            element = (
                BF16Type.get() if dtype == "bf16" else IntegerType.get_signless(32)
            )
            assert (
                objectfifo_walk_bds(
                    dev.resolve().value, col, row, element, sizes, strides, 16
                )
                == -2
            ), dtype
        bds = fifo_bds(
            dev, AIETileType.CoreTile, sizes, strides, length=16, dtype=dtype
        )
        assert bds is None, dtype


@pytest.mark.parametrize("device", [NPU1Col1, NPU2Col1])
def test_a_walk_whose_pieces_pass_a_descriptor_s_wrap_splits_the_dimension(device):
    """A core walk whose dimension of wrap + 1 steps no descriptor field holds splits it in two, outermost first, and chains what is then too deep: four descriptors, as the lowering builds them."""
    dev = device()
    col, row = tile_of(dev, AIETileType.CoreTile)
    wrap = (1 << dev.get_dma_bd_wrap_bits(col, row)) - 1
    # Each half of the object read two at a time, a column of them past the wrap.
    sizes = [2, 2, wrap + 1, 2]
    strides = [4 * (wrap + 1), 2, 4, 1]
    tap = TensorAccessPattern((int(np.prod(sizes)),), 0, sizes, strides)
    bds = dev.objectfifo_walk_bds(col, row, tap, bfloat16, length=int(np.prod(sizes)))
    assert bds == 4
    assert fifo_bds(dev, AIETileType.CoreTile, sizes, strides) == bds


@pytest.mark.parametrize("device", [NPU1Col1, NPU2Col1])
def test_a_unit_dimension_leaves_the_outermost_of_the_walk_it_normalizes_to_wrapped(
    device,
):
    """A core walk [2046, 5, 1] of i32 fills the core's three fields only by its unit dimension, which aie-normalize-dma-bd-dims strips, wrapping the 2046: it splits as [11, 186, 5] does without it, one descriptor, as the lowering builds it."""
    dev = device()
    col, row = tile_of(dev, AIETileType.CoreTile)
    for sizes, strides in (([2046, 5, 1], [1, 2046, 1]), ([2046, 5], [1, 2046])):
        tap = TensorAccessPattern((10230,), 0, sizes, strides)
        assert dev.objectfifo_walk_bds(col, row, tap, np.int32, length=10230) == 1
        assert fifo_bds(dev, AIETileType.CoreTile, sizes, strides, dtype="i32") == 1


def test_a_pattern_of_five_dimensions_does_not_fit():
    dev = NPU2Col1()
    tap = TensorAccessPattern((SPAN,), 0, [2, 2, 2, 2, 4], [1000, 300, 70, 9, 1])
    assert not dev.dma_bd_fits(0, 0, tap, np.int32, iteration=True)
    # On a shim, five dimensions that coalesce to fewer fit, as a fill
    # coalesces them; elsewhere a descriptor takes them as written.
    contiguous = TensorAccessPattern((SPAN,), 0, [2, 2, 2, 2, 4], [64, 32, 16, 8, 1])
    assert dev.dma_bd_fits(0, 0, contiguous, np.int32, iteration=True)
    col, row = tile_of(dev, AIETileType.MemTile)
    assert not dev.dma_bd_fits(col, row, contiguous, np.int32, iteration=True)


def test_coordinates_outside_the_device_raise():
    with pytest.raises(ValueError, match="out of range"):
        NPU2Col1().dma_bd_fits(
            5, 0, TensorAccessPattern((64,), 0, [64], [1]), np.int32, iteration=True
        )
