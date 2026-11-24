# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

# RUN: %python %s | FileCheck %s

# A Resident lowers to one module-level memref.global, which every Buffer and
# ObjectFifo given it names as `resident`: here a memtile Buffer one
# configuration fills, and an ObjectFifo another configuration's core reads
# from the same memtile, its producer's buffer resident for the same global.

import numpy as np
from aie.dialects._aie_enum_gen import AIETileType, DMAChannelDir
from aie.iron import (
    Bd,
    Buffer,
    DeviceConfiguration,
    DmaChannel,
    Flow,
    ObjectFifo,
    Program,
    Resident,
    Runtime,
    TileDma,
    Worker,
)
from aie.iron.controlflow import range_
from aie.iron.dataflow.endpoint import ObjectFifoEndpoint
from aie.iron.device import NPU2Col1, Tile

Weights = np.ndarray[(64,), np.dtype[np.int32]]


def consume(weights_in):
    for _ in range_(2):
        weights_in.acquire(1)
        weights_in.release(1)


# CHECK: module
# CHECK-COUNT-1: memref.global "private" @weights : memref<64xi32>
# CHECK-NOT: memref.global
# CHECK: aie.device(npu2_1col) @fill
# CHECK: aie.buffer(%{{.*}}) {resident = @weights, sym_name = "stash"} : memref<64xi32>
# CHECK: aie.device(npu2_1col) @read
# CHECK: aie.buffer(%{{.*}}) {resident = @weights, sym_name = "wts_resident"} : memref<64xi32>
# CHECK: aie.objectfifo @wts(%{{.*}}, {%{{.*}}}, 1 : i32) {resident = @weights} : !aie.objectfifo<memref<64xi32>>
def test_resident_names_one_global():
    weights = Resident(Weights, name="weights")
    shim = Tile(0, 0, tile_type=AIETileType.ShimNOCTile)
    memtile = Tile(0, 1, tile_type=AIETileType.MemTile)
    stash = Buffer(Weights, name="stash", tile=memtile, resident=weights)
    into = Flow(shim, memtile, src_channel=0, dst_channel=0)

    def fill_sequence(source):
        into.fill(source, wait=True)

    filling = Runtime(fill_sequence, [Weights], name="sequence")
    filling.add_flow(into)
    filling.add_tile_dma(
        TileDma(
            memtile,
            [DmaChannel(DMAChannelDir.S2MM, into.endpoint(memtile), [Bd(stash)])],
        )
    )
    fill = DeviceConfiguration("fill", NPU2Col1(), runtimes=[filling])

    fifo = ObjectFifo(Weights, depth=1, name="wts", resident=weights)
    fifo.prod().endpoint = ObjectFifoEndpoint(Tile(0, 1))
    worker = Worker(consume, fn_args=[fifo.cons()], tile=Tile(0, 2))
    reading = Runtime(lambda: None, [], name="sequence")
    read = DeviceConfiguration("read", NPU2Col1(), workers=[worker], runtimes=[reading])

    def coordinator(source):
        with fill.configure():
            filling.call(source)
        with read.configure():
            reading.call()

    entry = Runtime(coordinator, [Weights])
    main = DeviceConfiguration("main", NPU2Col1(), runtimes=[entry])
    print(Program.compose([main, fill, read], entry=entry).resolve_program())


# CHECK: refused: Buffer of type {{.*}} cannot be resident for 'weights'
# CHECK: refused: ObjectFifo resident for 'weights' needs its type {{.*}}, a depth of 1 and no init_values.
def test_a_mismatched_resident_is_refused():
    weights = Resident(Weights, name="weights")
    try:
        Buffer(np.ndarray[(32,), np.dtype[np.int32]], resident=weights)
    except ValueError as e:
        print(f"refused: {e}")
    try:
        ObjectFifo(Weights, depth=2, resident=weights)
    except ValueError as e:
        print(f"refused: {e}")


# A configuration holds a Buffer no Worker or TileDma reaches, a resident's
# placeholder keeping its bytes, at the tile it is placed on.
# CHECK-LABEL: aie.device(npu2_1col) @holding
# CHECK: %[[MEM:.*]] = aie.logical_tile<MemTile>(0, 1)
# CHECK: aie.buffer(%[[MEM]]) {resident = @weights, sym_name = "kept"} : memref<64xi32>
def test_a_configuration_holds_a_buffer_nothing_reaches():
    weights = Resident(Weights, name="weights")
    memtile = Tile(0, 1, tile_type=AIETileType.MemTile)
    holding = Runtime(lambda: None, [], name="sequence")
    held = DeviceConfiguration("holding", NPU2Col1(), runtimes=[holding])
    held.add_buffer(Buffer(Weights, name="kept", tile=memtile, resident=weights))

    def coordinator():
        with held.configure():
            holding.call()

    entry = Runtime(coordinator, [])
    main = DeviceConfiguration("main", NPU2Col1(), runtimes=[entry])
    print(Program.compose([main, held], entry=entry).resolve_program())


# A Runtime subclass may keep a `buffers` of its own (amd/IRON's
# OperatorRuntime does); the Buffers a configuration holds are
# `held_buffers`.
# CHECK-LABEL: test_a_runtime_subclass_keeps_its_own_buffers
# CHECK: held [] own ['its own']
def test_a_runtime_subclass_keeps_its_own_buffers():
    print("test_a_runtime_subclass_keeps_its_own_buffers")

    class Owning(Runtime):
        def __init__(self):
            super().__init__(lambda: None, [], name="sequence")
            self.buffers = ["its own"]

    runtime = Owning()
    print("held", runtime.held_buffers, "own", runtime.buffers)


if __name__ == "__main__":
    test_resident_names_one_global()
    test_a_mismatched_resident_is_refused()
    test_a_configuration_holds_a_buffer_nothing_reaches()
    test_a_runtime_subclass_keeps_its_own_buffers()
