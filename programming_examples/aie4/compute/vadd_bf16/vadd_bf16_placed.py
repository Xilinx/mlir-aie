# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# C = A + B over 256 bf16 elements, typed as 128 i32 words (the kernel casts)
# to keep the external_func call well typed.
# See ../README.md for the dataflow and CERT setup shared by all examples.

import argparse
import sys

import numpy as np

from aie.dialects.aie import *
from aie.dialects.aiex import *
from aie.extras.context import mlir_mod_ctx
from aie.helpers.dialects.scf import _for as range_

# 256 bf16 = 512 bytes = 128 i32 words (matches kernel.cc).
N_WORDS = 128

COL = 0
COMPUTE_ROW = 2


def build(dev, iters_per_call=1):
    @device(dev)
    def device_body():
        a_ty = np.ndarray[(N_WORDS,), np.dtype[np.int32]]
        b_ty = np.ndarray[(N_WORDS,), np.dtype[np.int32]]
        c_ty = np.ndarray[(N_WORDS,), np.dtype[np.int32]]

        vadd = external_func(
            "vadd_bf16",
            inputs=[a_ty, b_ty, c_ty],
            link_with="project/kernel.o",
        )

        shim = tile(COL, 0)
        shim.attributes["controller_id"] = AttrBuilder.get("PacketInfoAttr")([0, COL])
        compute = tile(COL, COMPUTE_ROW)

        # CERT control-packet return path; see ../README.md.
        packetflow(
            COL,
            shim,
            WireBundle.Control32,
            0,
            [{"dest": shim, "port": WireBundle.Controller32, "channel": 0}],
        )

        inA = object_fifo("inA", shim, compute, 2, a_ty)
        inB = object_fifo("inB", shim, compute, 2, b_ty)
        outC = object_fifo("outC", compute, shim, 2, c_ty)

        @core(compute)
        def _():
            for _ in range_(sys.maxsize):
                elem_a = inA.acquire(ObjectFifoPort.Consume, 1)
                elem_b = inB.acquire(ObjectFifoPort.Consume, 1)
                elem_c = outC.acquire(ObjectFifoPort.Produce, 1)
                vadd(elem_a, elem_b, elem_c)
                inA.release(ObjectFifoPort.Consume, 1)
                inB.release(ObjectFifoPort.Consume, 1)
                outC.release(ObjectFifoPort.Produce, 1)

        @runtime_sequence(a_ty, b_ty, c_ty)
        def sequence(A, B, C):
            for _ in range(iters_per_call):
                ta = shim_dma_single_bd_task(
                    inA, A, sizes=[1, 1, 1, N_WORDS], issue_token=True
                )
                tb = shim_dma_single_bd_task(
                    inB, B, sizes=[1, 1, 1, N_WORDS], issue_token=True
                )
                tc = shim_dma_single_bd_task(
                    outC, C, sizes=[1, 1, 1, N_WORDS], issue_token=True
                )
                dma_start_task(ta, tb, tc)
                dma_await_task(ta, tb, tc)


parser = argparse.ArgumentParser(description="vadd_bf16 for npu3")
parser.add_argument("-d", "--dev", default="npu3", help="AIE device (npu3 only)")
parser.add_argument(
    "-i", "--iters", type=int, default=1, help="iterations per kernel call"
)
args = parser.parse_args()

if args.dev != "npu3":
    raise ValueError(f"This example targets npu3; got {args.dev}")

with mlir_mod_ctx() as ctx:
    build(AIEDevice.npu3, iters_per_call=args.iters)
    res = ctx.module.operation.verify()
    if res is True:
        print(ctx.module)
    else:
        print(res, file=sys.stderr)
        sys.exit(1)
