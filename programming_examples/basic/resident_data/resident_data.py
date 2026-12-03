#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import argparse

import aie.iron as iron
import numpy as np
from aie.dialects._aie_enum_gen import AIETileType, DMAChannelDir
from aie.iron import (
    Acquire,
    Bd,
    Buffer,
    CompileTime,
    DeviceConfiguration,
    DmaChannel,
    Flow,
    In,
    Lock,
    ObjectFifo,
    Out,
    Program,
    Release,
    Resident,
    Runtime,
    TileDma,
    Worker,
)
from aie.iron.controlflow import range_
from aie.iron.dataflow.endpoint import ObjectFifoEndpoint
from aie.iron.device import NPU2Col1, Tile

N = 64
TILE = 16
Weights = np.ndarray[(N,), np.dtype[np.int32]]
Chunk = np.ndarray[(TILE,), np.dtype[np.int32]]
LOADS = {
    "pdi": dict(expand_load_pdis=False, teardown=False, control_packets=False),
    "expand": dict(expand_load_pdis=True, teardown=False, control_packets=False),
    "expand-teardown": dict(
        expand_load_pdis=True, teardown=True, control_packets=False
    ),
    "control-packets": dict(
        expand_load_pdis=False, teardown=False, control_packets=True
    ),
}


def load_configuration(weights):
    """Copy the weights from the host into a mem tile buffer resident for them.

    The mem tile sends them back too, so the host can check what it loaded.
    """
    shim = Tile(0, 0, tile_type=AIETileType.ShimNOCTile)
    memtile = Tile(0, 1, tile_type=AIETileType.MemTile)
    stash = Buffer(Weights, name="stash", tile=memtile, resident=weights)
    full = Lock(memtile, init=0, name="stash_full")
    empty = Lock(memtile, init=1, name="stash_empty")
    into = Flow(shim, memtile, src_channel=0, dst_channel=0)
    back = Flow(memtile, shim, src_channel=0, dst_channel=0)
    memtile_dma = TileDma(
        memtile,
        [
            DmaChannel(
                DMAChannelDir.S2MM,
                into.endpoint(memtile),
                [Bd(stash, acquires=[Acquire(empty)], releases=[Release(full)])],
            ),
            DmaChannel(
                DMAChannelDir.MM2S,
                back.endpoint(memtile),
                [Bd(stash, acquires=[Acquire(full)], releases=[Release(empty)])],
            ),
        ],
    )

    def sequence(source, echo):
        into.fill(source, wait=True)
        back.drain(echo, wait=True)

    runtime = Runtime(sequence, [Weights, Weights], name="sequence")
    runtime.add_flow(into)
    runtime.add_flow(back)
    runtime.add_tile_dma(memtile_dma)
    return DeviceConfiguration("load", NPU2Col1(), runtimes=[runtime]), runtime


def apply_configuration(weights):
    """Add the resident weights to each call's inputs on a core.

    The ObjectFifo given the Resident starts full on the mem tile, holding what
    the load configuration left there, and sends it to the core on every call.
    """
    resident = ObjectFifo(Weights, depth=1, name="weights", resident=weights)
    resident.prod().endpoint = ObjectFifoEndpoint(Tile(0, 1))
    inputs = ObjectFifo(Chunk, depth=2, name="inputs")
    outputs = ObjectFifo(Chunk, depth=2, name="outputs")

    def core_body(weights_in, inputs_in, outputs_out):
        weight = weights_in.acquire(1)
        for chunk in range_(N // TILE):
            x = inputs_in.acquire(1)
            y = outputs_out.acquire(1)
            for i in range_(TILE):
                y[i] = x[i] + weight[chunk * TILE + i]
            inputs_in.release(1)
            outputs_out.release(1)
        weights_in.release(1)

    worker = Worker(
        core_body,
        fn_args=[resident.cons(), inputs.cons(), outputs.prod()],
        tile=Tile(0, 2),
    )

    def sequence(x, y, inputs_prod, outputs_cons):
        inputs_prod.fill(x)
        outputs_cons.drain(y, wait=True)

    runtime = Runtime(
        sequence, [Weights, Weights, inputs.prod(), outputs.cons()], name="sequence"
    )
    return (
        DeviceConfiguration("apply", NPU2Col1(), workers=[worker], runtimes=[runtime]),
        runtime,
    )


@iron.jit(full_elf=True)
def resident_data(
    source: In,
    echo: Out,
    inputs: In,
    outputs: Out,
    *,
    calls: CompileTime[int],
    expand_load_pdis: CompileTime[bool],
    teardown: CompileTime[bool],
    control_packets: CompileTime[bool],
):
    weights = Resident(Weights, name="weights")
    load, load_sequence = load_configuration(weights)
    apply, apply_sequence = apply_configuration(weights)

    def coordinator(src, ech, ins, outs):
        with load.configure():
            load_sequence.call(src, ech)
        with apply.configure():
            for call in range(calls):
                apply_sequence.call(
                    ins.window(call * N, (N,)), outs.window(call * N, (N,))
                )

    All = np.ndarray[(calls * N,), np.dtype[np.int32]]
    entry = Runtime(coordinator, [Weights, Weights, All, All])
    main = DeviceConfiguration("main", NPU2Col1(), runtimes=[entry])
    return Program.compose(
        [main, load, apply],
        entry=entry,
        expand_load_pdis=expand_load_pdis,
        reconfig_teardown=teardown,
        reconfig_init_entry=teardown,
        load_pdi_to_ctrl_pkt=control_packets,
    ).resolve_program()


def main():
    parser = argparse.ArgumentParser(
        description="Load weights once in one configuration; read them in another."
    )
    parser.add_argument(
        "--load",
        choices=sorted(LOADS),
        default="pdi",
        help="how the configurations are loaded",
    )
    parser.add_argument(
        "--calls",
        type=int,
        default=3,
        help="calls of the apply configuration after one load",
    )
    args = parser.parse_args()

    rng = np.random.default_rng(0)
    weights = rng.integers(-1000, 1000, N, dtype=np.int32)
    xs = rng.integers(-1000, 1000, args.calls * N, dtype=np.int32)
    source = iron.tensor(weights, dtype=np.int32, device="npu")
    echo = iron.zeros(N, dtype=np.int32, device="npu")
    inputs = iron.tensor(xs, dtype=np.int32, device="npu")
    outputs = iron.zeros(args.calls * N, dtype=np.int32, device="npu")

    resident_data(source, echo, inputs, outputs, calls=args.calls, **LOADS[args.load])

    np.testing.assert_array_equal(echo.numpy(), weights)
    np.testing.assert_array_equal(outputs.numpy(), xs + np.tile(weights, args.calls))
    print("PASS!")


if __name__ == "__main__":
    main()
