# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

# RUN: %python %s | FileCheck %s

# A Worker that writes an ObjectFifo and reads it through several consumer
# handles (SiLU's output feeding ReLU and Tanh on one core) keeps its objects
# in a pool on its tile, one whole-object segment and lock pair per reader.

import numpy as np
from ml_dtypes import bfloat16

from aie.iron import Kernel, ObjectFifo, Program, Runtime, Transport, Worker
from aie.iron.controlflow import range_
from aie.iron.device import NPU2Col1
from aie.passmanager import PassManager

N = 1024
obj_type = np.ndarray[(N,), np.dtype[bfloat16]]
host_type = np.ndarray[(4 * N,), np.dtype[bfloat16]]


def stage(src, dst, kernel):
    for _ in range_(4):
        a, b = src.acquire(1), dst.acquire(1)
        kernel(a, b)
        src.release(1)
        dst.release(1)


def silu_relu_tanh(x, y, y_relu, y_tanh, r, t, silu, relu, tanh):
    stage(x, y, silu)
    stage(y_relu, r, relu)
    stage(y_tanh, t, tanh)


def build(workers, x_in, relu_out, tanh_out):
    def sequence(x, r, t, x_h, r_h, t_h):
        x_h.fill(x)
        r_h.drain(r, wait=True)
        t_h.drain(t, wait=True)

    rt = Runtime(
        sequence,
        [host_type] * 3 + [x_in.prod(), relu_out.cons(), tanh_out.cons()],
    )
    return Program(NPU2Col1(), rt, workers=workers).resolve_program()


def lower(module):
    PassManager.parse(
        "builtin.module(aie-place-tiles,aie.device(aie-objectfifo-verify,"
        "aie-objectFifo-stateful-transform))",
        context=module.context,
    ).run(module.operation)
    return module


def fifos():
    kernels = [
        Kernel(k, f"{k}.o", [obj_type, obj_type]) for k in ("silu", "relu", "tanh")
    ]
    ends = [
        ObjectFifo(obj_type, name=name)
        for name in ("x_in", "y", "relu_out", "tanh_out")
    ]
    return kernels, ends


# CHECK-LABEL: one worker
# CHECK-NOT: aie.objectfifo @y(
# CHECK:     aie.objectfifo.pool @y(%[[CORE:.*]]) {depth = 2 : i32} : memref<1024xbf16> {
# CHECK-NEXT:  aie.objectfifo.segment @y_s0 {offset = 0 : i32, size = 1024 : i32}
# CHECK-NEXT:  aie.objectfifo.segment @y_s1 {offset = 0 : i32, size = 1024 : i32}
# CHECK-NEXT: }
# CHECK-NEXT: aie.objectfifo.core_endpoint @y__prod(%[[CORE]]) fills @y {segments = [@y_s0, @y_s1]}
# CHECK-NEXT: aie.objectfifo.core_endpoint @y__cons0(%[[CORE]]) drains @y {segments = [@y_s0]}
# CHECK-NEXT: aie.objectfifo.core_endpoint @y__cons1(%[[CORE]]) drains @y {segments = [@y_s1]}
# CHECK:     aie.core(%[[CORE]])
# CHECK:       aie.objectfifo.acquire @y__prod(1) : memref<1024xbf16>
# CHECK:       aie.objectfifo.release @y__prod(1)
# CHECK:       aie.objectfifo.acquire @y__cons0(1) : memref<1024xbf16>
# CHECK:       aie.objectfifo.release @y__cons0(1)
# CHECK:       aie.objectfifo.acquire @y__cons1(1) : memref<1024xbf16>
# CHECK:       aie.objectfifo.release @y__cons1(1)
# Lowered: a lock pair per reader, and the writer takes both.
# CHECK-LABEL: lowered
# CHECK-DAG: %[[P0:.*]] = aie.lock({{.*}}) {init = 2 : i32, sym_name = "y__prodlock0"}
# CHECK-DAG: %[[C0:.*]] = aie.lock({{.*}}) {init = 0 : i32, sym_name = "y__conslock0"}
# CHECK-DAG: %[[P1:.*]] = aie.lock({{.*}}) {init = 2 : i32, sym_name = "y__prodlock1"}
# CHECK-DAG: %[[C1:.*]] = aie.lock({{.*}}) {init = 0 : i32, sym_name = "y__conslock1"}
# CHECK:     aie.core(
# CHECK:       aie.use_lock(%[[P0]], AcquireGreaterEqual
# CHECK-NEXT:  aie.use_lock(%[[P1]], AcquireGreaterEqual
# CHECK:       aie.use_lock(%[[C0]], Release
# CHECK-NEXT:  aie.use_lock(%[[C1]], Release
# CHECK:       aie.use_lock(%[[C0]], AcquireGreaterEqual
# CHECK:       aie.use_lock(%[[P0]], Release
# CHECK:       aie.use_lock(%[[C1]], AcquireGreaterEqual
# CHECK:       aie.use_lock(%[[P1]], Release
def one_worker():
    (silu, relu, tanh), (x_in, y, relu_out, tanh_out) = fifos()
    worker = Worker(
        silu_relu_tanh,
        fn_args=[
            x_in.cons(),
            y.prod(),
            y.cons(),
            y.cons(),
            relu_out.prod(),
            tanh_out.prod(),
            silu,
            relu,
            tanh,
        ],
    )
    module = build([worker], x_in, relu_out, tanh_out)
    print("one worker")
    print(module)
    print("lowered")
    print(lower(module))


# Three Workers joined onto one core hand their handles to the joined Worker,
# which then writes y and reads it twice.
# CHECK-LABEL: joined workers
# CHECK:     aie.objectfifo.pool @y(%[[CORE:.*]]) {depth = 2 : i32}
# CHECK:     aie.objectfifo.core_endpoint @y__prod(%[[CORE]]) fills @y {segments = [@y_s0, @y_s1]}
# CHECK:     aie.objectfifo.core_endpoint @y__cons0(%[[CORE]]) drains @y {segments = [@y_s0]}
# CHECK:     aie.objectfifo.core_endpoint @y__cons1(%[[CORE]]) drains @y {segments = [@y_s1]}
# CHECK:     aie.core(%[[CORE]])
# CHECK:       aie.objectfifo.acquire @y__prod(1)
# CHECK:       aie.objectfifo.acquire @y__cons0(1)
# CHECK:       aie.objectfifo.acquire @y__cons1(1)
# CHECK-LABEL: joined lowered
# CHECK: sym_name = "y__prodlock1"
def joined_workers():
    (silu, relu, tanh), (x_in, y, relu_out, tanh_out) = fifos()
    workers = [
        Worker(stage, fn_args=[x_in.cons(), y.prod(), silu]),
        Worker(stage, fn_args=[y.cons(), relu_out.prod(), relu]),
        Worker(stage, fn_args=[y.cons(), tanh_out.prod(), tanh]),
    ]
    module = build([Worker.join(workers)], x_in, relu_out, tanh_out)
    print("joined workers")
    print(module)
    print("joined lowered")
    print(lower(module))


# CHECK-LABEL: refusals
# CHECK: NotImplementedError: ObjectFifo 'y' is read 2 times by Worker('writer'), which writes it, so it lowers to a pool on that core's tile, which is not yet built with another end reading it, as Worker('elsewhere') does
# CHECK: ValueError: ObjectFifo 'y' is read 2 times by Worker('writer'), which writes it, so it lowers to a pool on that core's tile, which takes no transport
def refusals():
    print("refusals")
    for case in ("another reader", "transport"):
        (silu, relu, tanh), (x_in, y, relu_out, tanh_out) = fifos()
        if case == "transport":
            y = ObjectFifo(obj_type, name="y", transport=Transport.shared_mem())
        workers = [
            Worker(
                silu_relu_tanh,
                fn_args=[
                    x_in.cons(),
                    y.prod(),
                    y.cons(),
                    y.cons(),
                    relu_out.prod(),
                    tanh_out.prod(),
                    silu,
                    relu,
                    tanh,
                ],
                name="writer",
            )
        ]
        if case == "another reader":
            workers.append(Worker(lambda h: None, fn_args=[y.cons()], name="elsewhere"))
        try:
            build(workers, x_in, relu_out, tanh_out)
            raise AssertionError(f"{case} lowered")
        except (ValueError, NotImplementedError) as e:
            print(f"{type(e).__name__}: {e}")


one_worker()
joined_workers()
refusals()
