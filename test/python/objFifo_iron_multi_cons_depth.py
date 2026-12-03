# Copyright (C) 2022-2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#

# RUN: %python %s | FileCheck %s

# Pins down the IRON-side contract for `aie.objectfifo` depth emission, which
# mirrors the `AIE_ObjectFifoCreateOp` description in AIEOps.td and the
# programming guide section 2a ("Specifying the Object FIFO Depth as an
# Array") / section 2b ("Broadcast with Skip-Connection"):
#
#   * A fifo-level depth (`ObjectFifo(depth=)`, `forward(depth=)`, ...) or
#     none -> emit a single int, the conceptual depth the lowering spreads,
#     each core's end keeping (max_acquire + 1).
#   * A depth given on a handle (`prod(depth=)` / `cons(depth=)`) -> emit an
#     ArrayAttr [prod_depth, *cons_depths], which the lowering takes as each
#     end's pool exactly, equal ends included. An end given none emits 0,
#     spread by its core's acquires as a single depth is; an end with no core
#     (a runtime's or a link's), a depth of 1, an out-of-order end and a
#     producer the init values fill keep the fifo's depth, which is what a
#     single depth gives them.

import numpy as np
from aie.dialects._aie_enum_gen import AIETileType
from aie.iron import ObjectFifo, Program, Runtime, Worker
from aie.iron.controlflow import range_
from aie.iron.device import NPU1Col1, Tile


def produce(p):
    for _ in range_(4):
        p.acquire(1)
        p.release(1)


def consume(c):
    for _ in range_(4):
        c.acquire(1)
        c.release(1)


def broadcast(name, fifo, second_depth):
    """Print a design where `fifo` goes from (0, 2) to (0, 3) and to (0, 4), whose consumer asks for `second_depth`."""
    workers = [
        Worker(produce, fn_args=[fifo.prod()], tile=Tile(0, 2)),
        Worker(consume, fn_args=[fifo.cons()], tile=Tile(0, 3)),
        Worker(consume, fn_args=[fifo.cons(depth=second_depth)], tile=Tile(0, 4)),
    ]
    rt = Runtime(lambda: None, [])
    print(f"// {name}")
    print(Program(NPU1Col1(), rt, workers=workers).resolve_program())


tile_ty = np.ndarray[(16,), np.dtype[np.int32]]


# CHECK-LABEL: // default
# CHECK: aie.objectfifo @of_default({{.*}}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
def test_default_depth_stays_one_int():
    """No depth given: one int the lowering may shrink to each end's acquires."""
    of = ObjectFifo(tile_ty, name="of_default")
    broadcast("default", of, None)


# CHECK-LABEL: // explicit scalar
# CHECK: aie.objectfifo @of_given({{.*}}, 4 : i32) : !aie.objectfifo<memref<16xi32>>
def test_fifo_depth_stays_one_int():
    """ObjectFifo(depth=4): a conceptual depth, which the lowering spreads."""
    of = ObjectFifo(tile_ty, depth=4, name="of_given")
    broadcast("explicit scalar", of, None)


# CHECK-LABEL: // explicit cons
# CHECK: aie.objectfifo @of_cons_given({{.*}}, [0 : i32, 0 : i32, 2 : i32]) : !aie.objectfifo<memref<16xi32>>
def test_cons_depth_reaches_every_end():
    """A cons(depth=2) given, equal to the default: that end's pool, others spread."""
    of = ObjectFifo(tile_ty, name="of_cons_given")
    broadcast("explicit cons", of, 2)


# CHECK-LABEL: // explicit per-end
# CHECK: aie.objectfifo @of_skip({{.*}}, [1 : i32, 1 : i32, 2 : i32]) : !aie.objectfifo<memref<16xi32>>
def test_skip_connection_emits_array():
    """Programming guide section 2b: C's cons(depth=2) is its extra buffer.

    C needs it on the broadcast to avoid back-pressuring A, while B keeps the
    fifo's depth of 1.
    """
    of = ObjectFifo(tile_ty, depth=1, name="of_skip")
    broadcast("explicit per-end", of, 2)


# CHECK-LABEL: // forward
# CHECK-DAG: aie.objectfifo @of_src({{.*}}, [0 : i32, 4 : i32]) : !aie.objectfifo<memref<16xi32>>
# CHECK-DAG: aie.objectfifo @of_inherits({{.*}}, 4 : i32) : !aie.objectfifo<memref<16xi32>>
# CHECK-DAG: aie.objectfifo @of_src2({{.*}}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
# CHECK-DAG: aie.objectfifo @of_fwd_given({{.*}}, 3 : i32) : !aie.objectfifo<memref<16xi32>>
def test_forward_depth_stays_one_int():
    """A forward's depth, inherited or given, is the new fifo's, one int.

    The source's cons(depth=4) is its memtile end's, per end; the forward
    takes it as its own depth, and forward(depth=3) gives 3 likewise.
    """
    of_src = ObjectFifo(tile_ty, name="of_src")
    of_inherits = of_src.cons(depth=4).forward(tile=Tile(0, 1), name="of_inherits")
    of_src2 = ObjectFifo(tile_ty, name="of_src2")
    of_fwd_given = of_src2.cons().forward(tile=Tile(0, 1), depth=3, name="of_fwd_given")
    workers = [
        Worker(produce, fn_args=[of_src.prod()], tile=Tile(0, 2)),
        Worker(consume, fn_args=[of_inherits.cons()], tile=Tile(0, 3)),
        Worker(produce, fn_args=[of_src2.prod()], tile=Tile(0, 4)),
        Worker(consume, fn_args=[of_fwd_given.cons()], tile=Tile(0, 5)),
    ]
    rt = Runtime(lambda: None, [])
    print("// forward")
    print(Program(NPU1Col1(), rt, workers=workers).resolve_program())


# CHECK-LABEL: // runtime end
# CHECK: aie.objectfifo @of_from_host({{.*}}, [4 : i32, 2 : i32, 0 : i32]) : !aie.objectfifo<memref<16xi32>>
def test_an_end_with_no_core_keeps_the_fifo_depth():
    """The runtime's end has no core to spread by: it keeps the fifo's 4."""
    of = ObjectFifo(tile_ty, depth=4, name="of_from_host")
    workers = [
        Worker(consume, fn_args=[of.cons(depth=2)], tile=Tile(0, 2)),
        Worker(consume, fn_args=[of.cons()], tile=Tile(0, 3)),
    ]
    data_ty = np.ndarray[(64,), np.dtype[np.int32]]

    def sequence(data, host_end):
        host_end.fill(data)

    rt = Runtime(sequence, [data_ty, of.prod()])
    print("// runtime end")
    print(Program(NPU1Col1(), rt, workers=workers).resolve_program())


# CHECK-LABEL: // init values
# CHECK: aie.objectfifo @of_init({{.*}}, [2 : i32, 3 : i32])
def test_init_values_keep_the_producer_depth():
    """The init values fill the producer's whole pool: it keeps the fifo's 2."""
    of = ObjectFifo(
        tile_ty,
        depth=2,
        init_values=[np.zeros(16, np.int32), np.ones(16, np.int32)],
        name="of_init",
    )
    workers = [
        Worker(produce, fn_args=[of.prod()], tile=Tile(0, 2)),
        Worker(consume, fn_args=[of.cons(depth=3)], tile=Tile(0, 3)),
    ]
    rt = Runtime(lambda: None, [])
    print("// init values")
    print(Program(NPU1Col1(), rt, workers=workers).resolve_program())


# CHECK-LABEL: // link on a core tile
# CHECK: aie.objectfifo @of_to_link({{.*}}, [3 : i32, 2 : i32])
def test_a_link_end_keeps_the_fifo_depth():
    """A forward on a compute tile has no core acquires: its end keeps the 2."""
    of = ObjectFifo(tile_ty, name="of_to_link")
    forwarded = of.cons().forward(
        tile=Tile(0, 3, tile_type=AIETileType.CoreTile), name="of_from_link"
    )
    workers = [
        Worker(produce, fn_args=[of.prod(depth=3)], tile=Tile(0, 2)),
        Worker(consume, fn_args=[forwarded.cons()], tile=Tile(0, 4)),
    ]
    rt = Runtime(lambda: None, [])
    print("// link on a core tile")
    print(Program(NPU1Col1(), rt, workers=workers).resolve_program())


if __name__ == "__main__":
    test_default_depth_stays_one_int()
    test_fifo_depth_stays_one_int()
    test_cons_depth_reaches_every_end()
    test_skip_connection_emits_array()
    test_forward_depth_stays_one_int()
    test_an_end_with_no_core_keeps_the_fifo_depth()
    test_init_values_keep_the_producer_depth()
    test_a_link_end_keeps_the_fifo_depth()
