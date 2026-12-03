# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

# RUN: %python %s | FileCheck %s
# RUN: %python %s | aie-opt --aie-place-tiles --aie-objectFifo-stateful-transform --aie-substitute-shim-dma-allocations --canonicalize --aie-assign-runtime-sequence-bd-ids --aie-dma-tasks-to-npu | FileCheck %s --check-prefix=NPU

# fill/drain taps= move several walks as one task of chained buffer
# descriptors: one dma_configure_task_for whose BDs end in aie.next_bd but the
# last, one start, one token. Only the module goes to stdout, for aie-opt.

import numpy as np
import pytest

from aie.iron import ObjectFifo, Program, Runtime, Worker
from aie.iron.controlflow import range_
from aie.iron.device import NPU2Col1
from aie.iron.scratchpad_parameter import ScratchpadParameter
from aie.helpers.taplib import TensorAccessPattern


def _copy_program(sequence):
    """Return a one-core copy of four 8-element objects with `sequence` as its runtime."""
    buf_ty = np.ndarray[(32,), np.dtype[np.int32]]
    row_ty = np.ndarray[(8,), np.dtype[np.int32]]
    of_in = ObjectFifo(row_ty, name="of_in")
    of_out = ObjectFifo(row_ty, name="of_out")

    def core_fn(of_in, of_out):
        for _ in range_(4):
            in_elem = of_in.acquire(1)
            out_elem = of_out.acquire(1)
            for i in range_(8):
                out_elem[i] = in_elem[i]
            of_in.release(1)
            of_out.release(1)

    worker = Worker(core_fn, [of_in.cons(), of_out.prod()], while_true=False)
    rt = Runtime(sequence, [buf_ty, buf_ty, of_in.prod(), of_out.cons()])
    return Program(NPU2Col1(), rt, workers=[worker])


# CHECK: %[[IN:.*]] = aiex.dma_configure_task_for @of_in {
# CHECK-NEXT: aie.dma_bd(%arg0 : memref<32xi32> offset = 16 len = 16 sizes = [1, 1, 1, 16] strides = [0, 0, 0, 1])
# CHECK-NEXT: aie.next_bd ^bb1
# CHECK-NEXT: ^bb1:
# CHECK-NEXT: aie.dma_bd(%arg0 : memref<32xi32> offset = 0 len = 16 sizes = [1, 1, 1, 16] strides = [0, 0, 0, 1])
# CHECK-NEXT: aie.end
# CHECK-NEXT: }
# CHECK-NEXT: aiex.dma_start_task(%[[IN]])
# CHECK: %[[OUT:.*]] = aiex.dma_configure_task_for @of_out {
# CHECK-NEXT: aie.dma_bd(%arg1 : memref<32xi32> offset = 0 len = 8 sizes = [1, 1, 1, 8] strides = [0, 0, 0, 1])
# CHECK-NEXT: aie.next_bd ^bb1
# CHECK-NEXT: ^bb1:
# CHECK-NEXT: aie.dma_bd(%arg1 : memref<32xi32> offset = 8 len = 24 sizes = [1, 1, 3, 8] strides = [0, 0, 8, 1])
# CHECK-NEXT: aie.end
# CHECK-NEXT: } {issue_token = true}
# CHECK-NEXT: aiex.dma_start_task(%[[OUT]])
# CHECK: aiex.dma_await_task(%[[OUT]])


# Lowered, each chain is BDs linked by next_bd, the head pushed once.
# NPU-LABEL: aie.runtime_sequence
# NPU: aiex.npu.writebd {{.*}} bd_id = 0 : i32, buffer_length = 16 : i32, buffer_offset = 64 : i32, {{.*}} next_bd = 1 : i32, {{.*}} use_next_bd = 1 : i32,
# NPU-NOT: aiex.npu.push_queue
# NPU: aiex.npu.writebd {{.*}} bd_id = 1 : i32, buffer_length = 16 : i32, buffer_offset = 0 : i32, {{.*}} use_next_bd = 0 : i32,
# NPU: aiex.npu.push_queue(0, 0, MM2S : 0) bd_id %{{.*}} repeat %{{.*}} {issue_token = false}
# NPU: aiex.npu.writebd {{.*}} bd_id = 2 : i32, buffer_length = 8 : i32, buffer_offset = 0 : i32, {{.*}} next_bd = 3 : i32, {{.*}} use_next_bd = 1 : i32,
# NPU-NOT: aiex.npu.push_queue
# NPU: aiex.npu.writebd {{.*}} bd_id = 3 : i32, buffer_length = 24 : i32, buffer_offset = 32 : i32, {{.*}} use_next_bd = 0 : i32,
# NPU: aiex.npu.push_queue(0, 0, S2MM : 0) bd_id %{{.*}} repeat %{{.*}} {issue_token = true}
def test_chained_fill_and_drain():
    def sequence(a, b, in_h, out_h):
        # The input's second half first, then its first: one chain, in order.
        in_h.fill(
            a,
            taps=[
                TensorAccessPattern((32,), 16, [16], [1]),
                TensorAccessPattern((32,), 0, [16], [1]),
            ],
        )
        out_h.drain(
            b,
            taps=[
                TensorAccessPattern((32,), 0, [8], [1]),
                TensorAccessPattern((32,), 8, [3, 8], [8, 1]),
            ],
            wait=True,
        )

    print(_copy_program(sequence).resolve_program())


def test_refusals():
    rows = ScratchpadParameter("rows", np.int32)
    walk = TensorAccessPattern((32,), 0, [16], [1])
    for fill, why in (
        # A repeat would run the whole chain again: the walk's outer
        # dimension has no descriptor of its own to iterate.
        (dict(taps=[TensorAccessPattern((32,), 0, [2, 16], [0, 1])]), "iterates 2"),
        (dict(taps=[walk], tap=walk), "takes no tap"),
        (dict(taps=[walk], length_parameter=rows), "takes no length_parameter"),
        (dict(taps=[]), "needs at least one walk"),
    ):

        def sequence(a, b, in_h, out_h, fill=fill):
            in_h.fill(a, **fill)
            out_h.drain(b, wait=True)

        with pytest.raises(ValueError, match=why):
            _copy_program(sequence).resolve_program()


test_chained_fill_and_drain()
test_refusals()
