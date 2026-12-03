# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

# RUN: %python %s | FileCheck %s

# A Worker that writes an ObjectFifo and reads it through several consumer
# handles (SiLU's output feeding ReLU and Tanh on one core) keeps its objects
# in a pool on its tile, one whole-object segment and lock pair per reader.

import numpy as np
from ml_dtypes import bfloat16

from aie.helpers.taplib import TensorAccessPattern
from aie.iron import Kernel, ObjectFifo, Program, Runtime, Transport, Worker
from aie.iron.buffer import Resident
from aie.iron.controlflow import range_
from aie.iron.dataflow import Port
from aie.iron.device import NPU2Col1, Tile
from aie.passmanager import PassManager

N = 1024
obj_type = np.ndarray[(N,), np.dtype[bfloat16]]
host_type = np.ndarray[(4 * N,), np.dtype[bfloat16]]
half_type = np.ndarray[(N // 2,), np.dtype[bfloat16]]


def stage(src, dst, kernel):
    for _ in range_(4):
        a, b = src.acquire(1), dst.acquire(1)
        kernel(a, b)
        src.release(1)
        dst.release(1)


def drain(src):
    for _ in range_(4):
        src.acquire(1)
        src.release(1)


def tanh_and_drain(y_tanh, y_drained, t, tanh):
    stage(y_tanh, t, tanh)
    drain(y_drained)


def silu_relu_drain(x, y, y_relu, y_drained, r, silu, relu):
    stage(x, y, silu)
    stage(y_relu, r, relu)
    drain(y_drained)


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


# A Worker on another core reading y too takes it from a DMA broadcast of a
# whole-object segment of its own in the writer's pool, into a pool on its
# tile, through the resource stages (placement, routing, addresses).
# CHECK-LABEL: another worker
# CHECK:     aie.objectfifo.pool @y(%[[CORE:[a-z0-9_]+]]) {depth = 2 : i32} : memref<1024xbf16> {
# CHECK-NEXT:  aie.objectfifo.segment @y_s0 {offset = 0 : i32, size = 1024 : i32}
# CHECK-NEXT:  aie.objectfifo.segment @y_s1 {offset = 0 : i32, size = 1024 : i32}
# CHECK-NEXT:  aie.objectfifo.segment @y_s2 {offset = 0 : i32, size = 1024 : i32}
# CHECK-NEXT: }
# CHECK-DAG: aie.objectfifo.core_endpoint @y__prod(%[[CORE]]) fills @y {segments = [@y_s0, @y_s1, @y_s2]}
# CHECK-DAG: aie.objectfifo.core_endpoint @y__cons0(%[[CORE]]) drains @y {segments = [@y_s1]}
# CHECK-DAG: aie.objectfifo.core_endpoint @y__cons1(%[[CORE]]) drains @y {segments = [@y_s2]}
# CHECK-DAG: aie.objectfifo.dma_endpoint @y__prod__dma(%[[CORE]]) drains @y {segments = [@y_s0]}
# CHECK-DAG: aie.objectfifo.pool @y__cons2__pool(%[[FAR:[a-z0-9_]+]]) {depth = 2 : i32} : memref<1024xbf16>
# CHECK-DAG: aie.objectfifo.dma_endpoint @y__cons2__dma(%[[FAR]]) fills @y__cons2__pool {segments = [@y__cons2__pool_s0]}
# CHECK-DAG: aie.objectfifo.core_endpoint @y__cons2(%[[FAR]]) drains @y__cons2__pool {segments = [@y__cons2__pool_s0]}
# CHECK-DAG: aie.route from @y__prod__dma to [@y__cons2__dma]
# CHECK-LABEL: another worker resourced
# CHECK-DAG: aie.lock({{.*}}) {init = 2 : i32, sym_name = "y__prodlock0"}
# CHECK-DAG: aie.lock({{.*}}) {init = 2 : i32, sym_name = "y__prodlock2"}
# CHECK-DAG: aie.lock({{.*}}) {init = 2 : i32, sym_name = "y__cons2__prodlock0"}
# The broadcast leaves the writer's second MM2S channel for the far tile's S2MM.
# CHECK:     aie.switchbox(%tile_0_2) {
# CHECK:       aie.connect<DMA : 1, North : [[N:[0-9]+]]>
# CHECK:     aie.switchbox(%tile_0_3) {
# CHECK:       aie.connect<South : [[N]], DMA : 0>
def another_worker():
    (silu, relu, tanh), (x_in, y, relu_out, tanh_out) = fifos()
    writer = Worker(
        silu_relu_drain,
        fn_args=[
            x_in.cons(),
            y.prod(),
            y.cons(),
            y.cons(),
            relu_out.prod(),
            silu,
            relu,
        ],
        name="writer",
    )
    far = Worker(stage, fn_args=[y.cons(), tanh_out.prod(), tanh], name="far")
    module = build([writer, far], x_in, relu_out, tanh_out)
    print("another worker")
    print(module)
    PassManager.parse(
        "builtin.module(aie-resource-stages{placer=sequential_placer "
        "load-pdi-to-ctrl-pkt=false})",
        context=module.context,
    ).run(module.operation)
    print("another worker resourced")
    print(module)


# A Worker elsewhere reading y twice takes it into one pool on its tile, a
# whole-object segment per handle, through one receiving channel.
# CHECK-LABEL: far worker reading twice
# CHECK-DAG: aie.objectfifo.pool @y__cons2__pool(%[[FAR:[a-z0-9_]+]]) {depth = 2 : i32} : memref<1024xbf16> {
# CHECK-DAG: aie.objectfifo.dma_endpoint @y__cons2__dma(%[[FAR]]) fills @y__cons2__pool {segments = [@y__cons2__pool_s0, @y__cons2__pool_s1]}
# CHECK-DAG: aie.objectfifo.core_endpoint @y__cons2(%[[FAR]]) drains @y__cons2__pool {segments = [@y__cons2__pool_s0]}
# CHECK-DAG: aie.objectfifo.core_endpoint @y__cons3(%[[FAR]]) drains @y__cons2__pool {segments = [@y__cons2__pool_s1]}
# CHECK-DAG: aie.route from @y__prod__dma to [@y__cons2__dma]
# CHECK-NOT: @y__cons3__dma
# CHECK-LABEL: far worker reading twice resourced
# CHECK-DAG: sym_name = "y__cons2__prodlock1"
def far_worker_reading_twice():
    (silu, relu, tanh), (x_in, y, relu_out, tanh_out) = fifos()
    writer = Worker(
        silu_relu_drain,
        fn_args=[
            x_in.cons(),
            y.prod(),
            y.cons(),
            y.cons(),
            relu_out.prod(),
            silu,
            relu,
        ],
        name="writer",
    )
    far = Worker(
        tanh_and_drain,
        fn_args=[y.cons(), y.cons(), tanh_out.prod(), tanh],
        name="far",
    )
    module = build([writer, far], x_in, relu_out, tanh_out)
    print("far worker reading twice")
    print(module)
    PassManager.parse(
        "builtin.module(aie-resource-stages{placer=sequential_placer "
        "load-pdi-to-ctrl-pkt=false})",
        context=module.context,
    ).run(module.operation)
    print("far worker reading twice resourced")
    print(module)


# The runtime draining y too takes it from the same broadcast, through a shim
# end its task names.
# CHECK-LABEL: the runtime
# CHECK-DAG: aie.objectfifo.dma_endpoint @y__prod__dma({{.*}}) drains @y {segments = [@y_s0]}
# CHECK-DAG: aie.route_endpoint @y__cons2__dma(%[[SHIM:[a-z0-9_]+]]) DMA {fifoName = "y"}
# CHECK-DAG: aie.route from @y__prod__dma to [@y__cons2__dma]
# CHECK:     aiex.dma_configure_task_for @y__cons2__dma
# CHECK-LABEL: the runtime resourced
# CHECK-DAG: aie.lock({{.*}}) {init = 2 : i32, sym_name = "y__prodlock0"}
# CHECK-DAG: aiex.dma_configure_task_for @y__shim_alloc
# CHECK-DAG: aie.shim_dma_allocation @y__shim_alloc(%{{.*}}, S2MM, {{[0-9]}})
def the_runtime():
    (silu, relu, _), (x_in, y, relu_out, _) = fifos()
    writer = Worker(
        silu_relu_drain,
        fn_args=[
            x_in.cons(),
            y.prod(),
            y.cons(),
            y.cons(),
            relu_out.prod(),
            silu,
            relu,
        ],
        name="writer",
    )

    def sequence(x, r, z, x_h, r_h, y_h):
        x_h.fill(x)
        r_h.drain(r, wait=True)
        y_h.drain(z, wait=True)

    rt = Runtime(
        sequence,
        [host_type] * 3 + [x_in.prod(), relu_out.cons(), y.cons()],
    )
    module = Program(NPU2Col1(), rt, workers=[writer]).resolve_program()
    print("the runtime")
    print(module)
    PassManager.parse(
        "builtin.module(aie-resource-stages{placer=sequential_placer "
        "load-pdi-to-ctrl-pkt=false})",
        context=module.context,
    ).run(module.operation)
    print("the runtime resourced")
    print(module)


# The fifo's writer reads it twice; anything else reading it, or anything the
# pool on one core cannot carry, is refused, and a documented default given
# explicitly is no request.
# CHECK-LABEL: refusals
# CHECK-NEXT: a link to two readers: NotImplementedError: ObjectFifo 'y' is read 2 times by Worker('writer'), which writes it, so it lowers to a pool on that core's tile, which is not yet built with another end reading it, as {{.*}}ObjectFifoLink{{.*}} does: 'y_far' has 2 consumers
# CHECK-NEXT: to_stream: ValueError: {{.*}}so it lowers to a pool on that core's tile, which takes no to_stream
# CHECK-NEXT: from_stream: ValueError: {{.*}}so it lowers to a pool on that core's tile, which takes no from_stream
# CHECK-NEXT: transport: ValueError: {{.*}}so it lowers to a pool on that core's tile, which takes no transport
# CHECK-NEXT: plio: ValueError: {{.*}}so it lowers to a pool on that core's tile, which takes no plio
# CHECK-NEXT: port: ValueError: {{.*}}so it lowers to a pool on that core's tile, which takes no port
# CHECK-NEXT: delegate_tile: ValueError: {{.*}}so it lowers to a pool on that core's tile, which takes no delegate_tile
# CHECK-NEXT: init_values: ValueError: {{.*}}so it lowers to a pool on that core's tile, which takes no init_values
# CHECK-NEXT: repeat_count: ValueError: {{.*}}so it lowers to a pool on that core's tile, which takes no repeat_count
# CHECK-NEXT: iter_count: ValueError: {{.*}}so it lowers to a pool on that core's tile, which takes no iter_count
# CHECK-NEXT: consumer_obj_type: ValueError: {{.*}}so it lowers to a pool on that core's tile, which takes no consumer_obj_type
# CHECK-NEXT: release_strategy: ValueError: {{.*}}so it lowers to a pool on that core's tile, which takes no release_strategy
# CHECK-NEXT: resident: ValueError: {{.*}}so it lowers to a pool on that core's tile, which takes no resident
# CHECK-NEXT: disable_synchronization: ValueError: {{.*}}so it lowers to a pool on that core's tile, which takes no disable_synchronization
# CHECK-NEXT: pad_value: ValueError: {{.*}}so it lowers to a pool on that core's tile, which takes no pad_value
# CHECK-NEXT: release_strategy cycle_buffers: aie.objectfifo.pool @y
# CHECK-NEXT: delegate_tile the writer's: aie.objectfifo.pool @y
# CHECK-NEXT: delegate_tile at the writer's coordinates: aie.objectfifo.pool @y
def refusals():
    print("refusals")
    walk = TensorAccessPattern((N,), 0, [N], [1])
    cases = [
        ("a link to two readers", {}, {}, {}),
        ("to_stream", {"to_stream": walk}, {}, {}),
        ("from_stream", {}, {}, {"from_stream": walk}),
        ("transport", {"transport": Transport.shared_mem()}, {}, {}),
        ("plio", {"plio": True}, {}, {}),
        ("port", {}, {"port": Port.dma()}, {}),
        ("delegate_tile", {"delegate_tile": Tile(0, 3)}, {}, {}),
        ("init_values", {"init_values": [np.zeros(N, dtype=bfloat16)]}, {}, {}),
        ("repeat_count", {"repeat_count": 2}, {}, {}),
        ("iter_count", {}, {}, {}),
        ("consumer_obj_type", {"consumer_obj_type": half_type}, {}, {}),
        ("release_strategy", {"release_strategy": "push_queue"}, {}, {}),
        ("resident", {"resident": Resident(obj_type, "y_data"), "depth": 1}, {}, {}),
        ("disable_synchronization", {"disable_synchronization": True}, {}, {}),
        ("pad_value", {"pad_value": 1}, {}, {}),
        (
            "release_strategy cycle_buffers",
            {"release_strategy": "cycle_buffers"},
            {},
            {},
        ),
        ("delegate_tile the writer's", {}, {}, {}),
        ("delegate_tile at the writer's coordinates", {}, {}, {}),
    ]
    for label, fifo_args, prod_args, cons_args in cases:
        (silu, relu, tanh), (x_in, _, relu_out, tanh_out) = fifos()
        y = ObjectFifo(obj_type, name="y", **fifo_args)
        if label == "iter_count":
            y.set_iter_count(2)
        workers = [
            Worker(
                silu_relu_tanh,
                fn_args=[
                    x_in.cons(),
                    y.prod(**prod_args),
                    y.cons(**cons_args),
                    y.cons(**cons_args),
                    relu_out.prod(),
                    tanh_out.prod(),
                    silu,
                    relu,
                    tanh,
                ],
                name="writer",
                tile=Tile(0, 2),
            )
        ]
        if label == "delegate_tile the writer's":
            y.delegate_tile = workers[0].tile
        if label == "delegate_tile at the writer's coordinates":
            y.delegate_tile = Tile(0, 2)
        if label == "a link to two readers":
            forwarded = y.cons().forward(name="y_far")
            workers += [
                Worker(drain, fn_args=[forwarded.cons()], name=f"elsewhere{i}")
                for i in range(2)
            ]
        try:
            module = build(workers, x_in, relu_out, tanh_out)
        except (ValueError, NotImplementedError) as e:
            print(f"{label}: {type(e).__name__}: {e}")
            continue
        pool = next(
            line for line in str(module).splitlines() if "objectfifo.pool" in line
        )
        print(f"{label}: {pool.strip()}")


one_worker()
joined_workers()
another_worker()
far_worker_reading_twice()
the_runtime()
refusals()
