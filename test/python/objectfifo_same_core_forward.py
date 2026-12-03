# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

# RUN: %python %s | FileCheck %s

# A Worker writes y and reads it twice on its own core, and a memtile forwards
# y to another core as an out-of-order packet fifo f, which shares that core's
# receiving channel with another out-of-order packet fifo g. The pool on the
# writer's tile broadcasts a whole segment to the memtile's link pool, which
# sends it on as f's; through the resource stages, under either placer, the
# reader's one out-of-order S2MM channel holds f's and g's descriptors.

import numpy as np
from ml_dtypes import bfloat16

from aie.iron import ObjectFifo, Packet, Program, Runtime, Transport, Worker
from aie.iron.controlflow import range_
from aie.iron.dataflow import Port
from aie.iron.dataflow.objectfifo import ObjectFifoLink
from aie.iron.device import NPU2Col1
from aie.passmanager import PassManager

N = 1536
obj_type = np.ndarray[(N,), np.dtype[bfloat16]]
host_type = np.ndarray[(4 * N,), np.dtype[bfloat16]]


def write_and_read_twice(src, y, y_a, y_b):
    for _ in range_(4):
        a, b = src.acquire(1), y.acquire(1)
        src.release(1)
        y.release(1)
        y_a.acquire(1)
        y_a.release(1)
        y_b.acquire(1)
        y_b.release(1)


def read_both(f, g):
    for _ in range_(4):
        f.acquire(1)
        f.release(1)
        g.acquire(1)
        g.release(1)


def design():
    out_of_order = Transport.dma(packet=Packet(), out_of_order=True)
    src = ObjectFifo(obj_type, name="src")
    y = ObjectFifo(obj_type, name="y")
    f = ObjectFifo(obj_type, name="f", transport=out_of_order)
    ObjectFifoLink(y.cons(), f.prod())
    hops = ObjectFifo(obj_type, name="hops")
    g = ObjectFifo(obj_type, name="g", transport=out_of_order)
    ObjectFifoLink(hops.cons(), g.prod())
    writer = Worker(
        write_and_read_twice,
        fn_args=[src.cons(), y.prod(), y.cons(), y.cons()],
        name="writer",
    )
    reader = Worker(
        read_both,
        fn_args=[f.cons(port=Port.dma(0)), g.cons(port=Port.dma(0))],
        name="reader",
    )

    def sequence(a, b, src_h, hops_h):
        src_h.fill(a)
        hops_h.fill(b, wait=True)

    rt = Runtime(sequence, [host_type, host_type, src.prod(), hops.prod()])
    return Program(NPU2Col1(), rt, workers=[writer, reader]).resolve_program()


# CHECK-LABEL: built
# CHECK-DAG: aie.objectfifo.pool @y(%[[CORE:[a-z0-9_]+]]) {depth = 2 : i32} : memref<1536xbf16> {
# CHECK-DAG: aie.objectfifo.dma_endpoint @y__prod__dma(%[[CORE]]) drains @y {segments = [@y_s0]}
# CHECK-DAG: aie.objectfifo.pool @y__cons0__pool(%[[MEM:[a-z0-9_]+]]) {depth = 2 : i32} : memref<1536xbf16>
# CHECK-DAG: aie.objectfifo.dma_endpoint @y__cons0__dma(%[[MEM]]) fills @y__cons0__pool
# CHECK-DAG: aie.objectfifo.dma_endpoint @f__prod__dma(%[[MEM]]) drains @y__cons0__pool {out_of_order, segments = [@y__cons0__pool_s0]}
# CHECK-DAG: aie.objectfifo.pool @f__cons__pool(%[[READER:[a-z0-9_]+]]) {depth = 2 : i32}
# CHECK-DAG: aie.objectfifo.dma_endpoint @f__cons__dma(%[[READER]]) fills @f__cons__pool {channelIndex = 0 : i32, out_of_order, segments = [@f__cons__pool_s0]}
# CHECK-DAG: aie.objectfifo.core_endpoint @f__cons(%[[READER]]) drains @f__cons__pool
# CHECK-DAG: aie.route from @y__prod__dma to [@y__cons0__dma]
# CHECK-DAG: aie.route from @f__prod__dma to [@f__cons__dma] {packet = #aie.packet_info<>}
# CHECK-DAG: aie.objectfifo @g(
# CHECK-NOT: aie.objectfifo @f(
# CHECK-NOT: aie.objectfifo.link [@y]
# CHECK: aie.objectfifo.acquire @f__cons(1)
# CHECK-LABEL: resourced by sequential_placer
# CHECK:       aie.dma_bd(%y__cons0__buf0 {{.*}}out_of_order_id = [[F0:[0-9]+]] : i32}
# CHECK:       aie.dma_start(S2MM, 0, {{.*}}) {out_of_order}
# CHECK:       aie.dma_bd_packet(0, [[G:[0-9]+]])
# CHECK-NEXT:  aie.dma_bd(%g__cons__buf0
# CHECK:       aie.dma_bd_packet(0, [[G]])
# CHECK-NEXT:  aie.dma_bd(%g__cons__buf1
# CHECK:       aie.dma_bd_packet(0, [[F:[0-9]+]])
# CHECK-NEXT:  aie.dma_bd(%f__cons__buf0 {{.*}}{bd_id = [[F0]] : i32
# CHECK:       aie.dma_bd_packet(0, [[F]])
# CHECK-NEXT:  aie.dma_bd(%f__cons__buf1
# CHECK-LABEL: resourced by sa_placer
# CHECK:       aie.dma_bd(%y__cons0__buf0 {{.*}}out_of_order_id = [[F0:[0-9]+]] : i32}
# CHECK:       aie.dma_start(S2MM, 0, {{.*}}) {out_of_order}
# CHECK:       aie.dma_bd_packet(0, [[G:[0-9]+]])
# CHECK-NEXT:  aie.dma_bd(%g__cons__buf0
# CHECK:       aie.dma_bd_packet(0, [[G]])
# CHECK-NEXT:  aie.dma_bd(%g__cons__buf1
# CHECK:       aie.dma_bd_packet(0, [[F:[0-9]+]])
# CHECK-NEXT:  aie.dma_bd(%f__cons__buf0 {{.*}}{bd_id = [[F0]] : i32
# CHECK:       aie.dma_bd_packet(0, [[F]])
# CHECK-NEXT:  aie.dma_bd(%f__cons__buf1
for placer in ("sequential_placer", "sa_placer"):
    module = design()
    if placer == "sequential_placer":
        print("built")
        print(module)
    PassManager.parse(
        f"builtin.module(aie-resource-stages{{placer={placer} "
        "load-pdi-to-ctrl-pkt=true})",
        context=module.context,
    ).run(module.operation)
    print(f"resourced by {placer}")
    print(module)
