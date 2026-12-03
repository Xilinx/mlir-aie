# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#

# RUN: %run_on_npu2_xrt% %pytest %s
# REQUIRES: xrt_python_bindings
"""Numeric gates for softmax.cc's float32 block passes on AIE2P.

``softmax_max_f32``, ``softmax_sum_f32`` and ``softmax_scale_f32`` over a row
cut into blocks are bit-identical to ``softmax_f32_bf16`` on the whole row, so
a row too long for a core streams.
"""

import aie.iron as iron
import numpy as np
import pytest
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import (
    Buffer,
    CompileTime,
    In,
    ObjectFifo,
    Out,
    Program,
    Runtime,
    Worker,
    jit,
    kernels,
)
from aie.iron.controlflow import range_
from aie.iron.kernels.activation import softmax_f32_bound, softmax_ref
from ml_dtypes import bfloat16

_ROW = 4096
# The per-lane sums and the row's maximum the passes carry: SM_VEC_LEN + 1.
_STATE = 33


@jit
def softmax_whole_and_blocked(
    whole_in: In,
    blocks_in: In,
    whole_out: Out,
    blocks_out: Out,
    *,
    block: CompileTime[int],
):
    """Run the row through ``softmax_f32_bf16`` whole and through the block passes.

    The block passes take ``block`` elements a call.
    """
    row_f32 = np.ndarray[(_ROW,), np.dtype[np.float32]]
    row_bf16 = np.ndarray[(_ROW,), np.dtype[bfloat16]]
    block_f32 = np.ndarray[(block,), np.dtype[np.float32]]
    block_bf16 = np.ndarray[(block,), np.dtype[bfloat16]]
    state_ty = np.ndarray[(_STATE,), np.dtype[np.float32]]
    whole = kernels.softmax(_ROW, input_dtype=np.float32)
    blocked = kernels.softmax(block, input_dtype=np.float32).object_file
    row_max = blocked.bind("softmax_max_f32", [block_f32, state_ty, np.int32, np.int32])
    row_sum = blocked.bind("softmax_sum_f32", [block_f32, state_ty, np.int32])
    row_scale = blocked.bind(
        "softmax_scale_f32", [block_f32, block_bf16, state_ty, np.int32]
    )
    blocks = _ROW // block

    of_whole = ObjectFifo(row_f32, name="whole", depth=1)
    of_whole_y = ObjectFifo(row_bf16, name="whole_y", depth=1)
    of_blocks = ObjectFifo(block_f32, name="blocks", depth=2)
    of_blocks_y = ObjectFifo(block_bf16, name="blocks_y", depth=2)
    state = Buffer(state_ty)

    def core(of_whole, of_whole_y, of_blocks, of_blocks_y, whole, mx, sm, sc, st):
        whole(of_whole.acquire(1), of_whole_y.acquire(1), _ROW)
        of_whole.release(1)
        of_whole_y.release(1)
        mx(of_blocks.acquire(1), st, 1, block)
        of_blocks.release(1)
        for _ in range_(blocks - 1):
            mx(of_blocks.acquire(1), st, 0, block)
            of_blocks.release(1)
        for _ in range_(blocks):
            sm(of_blocks.acquire(1), st, block)
            of_blocks.release(1)
        for _ in range_(blocks):
            sc(of_blocks.acquire(1), of_blocks_y.acquire(1), st, block)
            of_blocks.release(1)
            of_blocks_y.release(1)

    worker = Worker(
        core,
        fn_args=[
            of_whole.cons(),
            of_whole_y.prod(),
            of_blocks.cons(),
            of_blocks_y.prod(),
            whole,
            row_max,
            row_sum,
            row_scale,
            state,
        ],
    )

    def sequence(whole_h, blocks_h, whole_y_h, blocks_y_h, w, b, wy, by):
        w.fill(whole_h)
        # The row three times, once a pass.
        b.fill(
            blocks_h, tap=TensorAccessPattern((_ROW,), 0, [1, 1, 3, _ROW], [0, 0, 0, 1])
        )
        wy.drain(whole_y_h, wait=True)
        by.drain(blocks_y_h, wait=True)

    rt = Runtime(
        sequence,
        [
            row_f32,
            row_f32,
            row_bf16,
            row_bf16,
            of_whole.prod(),
            of_blocks.prod(),
            of_whole_y.cons(),
            of_blocks_y.cons(),
        ],
    )
    return Program(iron.get_current_device(), rt, workers=[worker]).resolve_program()


@pytest.mark.parametrize("block", [256, 512, 1024])
@pytest.mark.parametrize("draw", ["typical", "stress"])
def test_softmax_f32_blocks_are_bit_identical_to_the_whole_row(block, draw):
    rng = np.random.default_rng(20261124 + block)
    x = rng.uniform(-8, 8, _ROW)
    if draw == "stress":
        x = x * 10.0 ** rng.uniform(-2, 2, _ROW)
    x = x.astype(np.float32)
    whole_y = iron.zeros((_ROW,), dtype=bfloat16)
    blocks_y = iron.zeros((_ROW,), dtype=bfloat16)
    softmax_whole_and_blocked(
        iron.tensor(x, dtype=np.float32),
        iron.tensor(x, dtype=np.float32),
        whole_y,
        blocks_y,
        block=block,
    )
    whole, blocked = whole_y.numpy(), blocks_y.numpy()
    assert np.array_equal(whole.view(np.uint16), blocked.view(np.uint16))
    ref = softmax_ref(x[None], tile_size=_ROW)
    bound = softmax_f32_bound(x[None], tile_size=_ROW)
    assert np.all(np.abs(blocked.astype(np.float32) - ref) <= bound)
