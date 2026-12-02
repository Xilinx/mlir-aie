# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

# RUN: %python %s | FileCheck %s

# One Worker fills a pool and drains it twice, at its own pace per reader:
# SiLU's output feeds ReLU and Tanh on the same core. Each reader holds a
# whole-object segment with a lock pair of its own, and the filler takes both.

import numpy as np
from ml_dtypes import bfloat16

from aie.iron import (
    Kernel,
    ObjectFifo,
    ObjectFifoPool,
    PoolSegment,
    Program,
    Runtime,
    Worker,
)
from aie.iron.controlflow import range_
from aie.iron.device import NPU2Col1, Tile
from aie.passmanager import PassManager

N = 1024
obj_type = np.ndarray[(N,), np.dtype[bfloat16]]
host_type = np.ndarray[(4 * N,), np.dtype[bfloat16]]


def fan_out_on_one_core():
    tile = Tile(0, 2)
    silu = Kernel("silu", "silu.o", [obj_type, obj_type])
    relu = Kernel("relu", "relu.o", [obj_type, obj_type])
    tanh = Kernel("tanh", "tanh.o", [obj_type, obj_type])
    x_in = ObjectFifo(obj_type, name="x_in")
    relu_out = ObjectFifo(obj_type, name="relu_out")
    tanh_out = ObjectFifo(obj_type, name="tanh_out")
    relu_seg, tanh_seg = PoolSegment(N, name="relu_in"), PoolSegment(N, name="tanh_in")
    mid = ObjectFifoPool(
        obj_type, tile=tile, depth=4, name="mid", segments=[relu_seg, tanh_seg]
    )

    def body(x, y, relu_src, tanh_src, r_out, t_out, silu, relu, tanh):
        for _ in range_(4):
            a, b = x.acquire(1), y.acquire(1)
            silu(a, b)
            x.release(1)
            y.release(1)
        for src, kernel, out in ((relu_src, relu, r_out), (tanh_src, tanh, t_out)):
            for _ in range_(4):
                a, b = src.acquire(1), out.acquire(1)
                kernel(a, b)
                src.release(1)
                out.release(1)

    worker = Worker(
        body,
        fn_args=[
            x_in.cons(),
            mid.prod([relu_seg, tanh_seg], name="mid_silu"),
            mid.cons([relu_seg], name="mid_relu"),
            mid.cons([tanh_seg], name="mid_tanh"),
            relu_out.prod(),
            tanh_out.prod(),
            silu,
            relu,
            tanh,
        ],
        tile=tile,
    )

    def sequence(x, r, t, x_h, r_h, t_h):
        x_h.fill(x)
        r_h.drain(r, wait=True)
        t_h.drain(t, wait=True)

    rt = Runtime(
        sequence,
        [host_type] * 3 + [x_in.prod(), relu_out.cons(), tanh_out.cons()],
    )
    module = Program(NPU2Col1(), rt, workers=[worker]).resolve_program()
    print(module)
    PassManager.parse(
        "builtin.module(aie-place-tiles,aie.device(aie-objectfifo-verify,"
        "aie-objectFifo-stateful-transform))",
        context=module.context,
    ).run(module.operation)
    print(module)


# CHECK:     aie.objectfifo.pool @mid({{.*}}) {depth = 4 : i32} : memref<1024xbf16> {
# CHECK-NEXT:  aie.objectfifo.segment @relu_in {offset = 0 : i32, size = 1024 : i32}
# CHECK-NEXT:  aie.objectfifo.segment @tanh_in {offset = 0 : i32, size = 1024 : i32}
# CHECK-NEXT: }
# CHECK-DAG: aie.objectfifo.core_endpoint @mid_silu({{.*}}) fills @mid {segments = [@relu_in, @tanh_in]}
# CHECK-DAG: aie.objectfifo.core_endpoint @mid_relu({{.*}}) drains @mid {segments = [@relu_in]}
# CHECK-DAG: aie.objectfifo.core_endpoint @mid_tanh({{.*}}) drains @mid {segments = [@tanh_in]}
# CHECK:     aie.objectfifo.acquire @mid_silu(1) : memref<1024xbf16>
# CHECK:     aie.objectfifo.acquire @mid_relu(1) : memref<1024xbf16>
# CHECK:     aie.objectfifo.acquire @mid_tanh(1) : memref<1024xbf16>

# Lowered: a lock pair per reader, both counting the pool's four buffers.
# CHECK-NOT: aie.objectfifo.pool @mid
# CHECK-DAG: %[[P0:.*]] = aie.lock({{.*}}) {init = 4 : i32, sym_name = "mid__prodlock0"}
# CHECK-DAG: %[[C0:.*]] = aie.lock({{.*}}) {init = 0 : i32, sym_name = "mid__conslock0"}
# CHECK-DAG: %[[P1:.*]] = aie.lock({{.*}}) {init = 4 : i32, sym_name = "mid__prodlock1"}
# CHECK-DAG: %[[C1:.*]] = aie.lock({{.*}}) {init = 0 : i32, sym_name = "mid__conslock1"}
# CHECK-NOT: mid__prodlock2
# CHECK:     aie.core(
# The filler takes both readers' produce locks and hands each its object.
# CHECK:       aie.use_lock(%[[P0]], AcquireGreaterEqual
# CHECK-NEXT:  aie.use_lock(%[[P1]], AcquireGreaterEqual
# CHECK:       aie.use_lock(%[[C0]], Release
# CHECK-NEXT:  aie.use_lock(%[[C1]], Release
# Each reader waits on its own consume lock and frees its own produce lock.
# CHECK:       aie.use_lock(%[[C0]], AcquireGreaterEqual
# CHECK:       aie.use_lock(%[[P0]], Release
# CHECK:       aie.use_lock(%[[C1]], AcquireGreaterEqual
# CHECK:       aie.use_lock(%[[P1]], Release
fan_out_on_one_core()
