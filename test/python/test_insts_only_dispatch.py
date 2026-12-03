# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# RUN: %pytest %s
# REQUIRES: peano, hrxxclbinutil
"""An instructions-only design with DispatchTime[T] parameters builds its
dispatch library against the image it runs on, with no image of its own: per
call it generates the stream the image's own build generates. Its static
design is checked against the image's as an instructions-only stream's is
(test_insts_only_image_check.py).

No NPU is needed: each library is driven host-side.
"""

import numpy as np
import pytest

import aie.iron as iron
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import (
    CompileTime,
    DispatchTime,
    In,
    ObjectFifo,
    Out,
    Program,
    Runtime,
    TaskGroup,
    Worker,
)
from aie.iron.controlflow import range_
from aie.iron.device import NPU1Col1
from aie.utils import set_current_device
from aie.utils.compile.jit._dispatch_bridge import DispatchBridge

MAX_TILES = 8


@pytest.fixture(autouse=True)
def _device():
    with set_current_device(NPU1Col1()):
        yield


@iron.jit
def tiled_copy(
    a: In,
    b: Out,
    *,
    n_tiles: DispatchTime[np.int32] = 3,
    start_tile: DispatchTime[np.int32] = 0,
    tile_size: CompileTime[int] = 256,
):
    tile_ty = np.ndarray[(tile_size,), np.dtype[np.int32]]
    max_ty = np.ndarray[(MAX_TILES * tile_size,), np.dtype[np.int32]]
    of_in = ObjectFifo(tile_ty, name="of_in", depth=2)
    of_out = ObjectFifo(tile_ty, name="of_out", depth=2)

    def core_fn(in_cons, out_prod):
        elem_in = in_cons.acquire(1)
        elem_out = out_prod.acquire(1)
        for i in range_(tile_size):
            elem_out[i] = elem_in[i]
        in_cons.release(1)
        out_prod.release(1)

    worker = Worker(core_fn, [of_in.cons(), of_out.prod()])

    def seq(a_h, b_h, start, n, in_prod, out_cons):
        chunks = TensorAccessPattern.full((MAX_TILES * tile_size,)).partition(MAX_TILES)
        for tile in range_(n):
            tap = chunks[start + tile]
            tg = TaskGroup()
            out_cons.drain(b_h, tap=tap, wait=True, group=tg)
            in_prod.fill(a_h, tap=tap, group=tg)
            tg.finish()

    rt = Runtime(
        seq, [max_ty, max_ty, start_tile, n_tiles, of_in.prod(), of_out.cons()]
    )
    return Program(iron.get_current_device(), rt, workers=[worker]).resolve_program()


@pytest.fixture
def image():
    design = tiled_copy.specialize(use_cache=False).compilable
    design.compile()
    return design


def test_a_dispatch_streams_library_built_against_its_image_generates_the_images_streams(
    image,
):
    stream = tiled_copy.specialize(insts_only=True, use_cache=False).compilable
    assert stream.compile(image=image) == (None, None)
    params = list(image.dispatch_params)
    own = DispatchBridge(stream.get_dispatch_lib_path(), params)
    images = DispatchBridge(image.get_dispatch_lib_path(), params)
    for start, n in ((0, 3), (1, 6), (5, 3), (0, MAX_TILES)):
        values = {"n_tiles": n, "start_tile": start}
        np.testing.assert_array_equal(own.generate(values), images.generate(values))


def test_a_dispatch_stream_takes_no_static_stream_path(tmp_path, image):
    stream = tiled_copy.specialize(insts_only=True, use_cache=False).compilable
    with pytest.raises(ValueError, match="no static instructions"):
        stream.compile(inst_path=tmp_path / "insts.bin", image=image)


def test_a_dispatch_stream_of_another_tile_size_is_refused(image):
    """Its buffers and chains keep the image's names and places at half the bytes."""
    stream = tiled_copy.specialize(
        insts_only=True, use_cache=False, tile_size=128
    ).compilable
    with pytest.raises(Exception) as refused:
        stream.compile(image=image)
    assert "image 1024 bytes, this stream 512 bytes" in str(refused.value)
