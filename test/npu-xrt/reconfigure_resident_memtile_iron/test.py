# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

# REQUIRES: ryzen_ai_npu2, xrt_python_bindings, peano
# RUN: %run_on_npu2% %pytest %s

# One configuration fills a memtile buffer resident for `weights` from the host
# and echoes it back; another, loaded after it, reads the same bytes through a
# resident ObjectFifo into a core, which adds them to each call's inputs. No
# shim fill in the second configuration: the memtile sends the weights again
# each call. The weights survive a teardown between the two, and on npu2 a
# resetting load too, a PDI load's or an expanded load's preload, and either
# loaded as control packets (load_pdi_to_ctrl_pkt), torn down or not.

import aie.iron as iron
import numpy as np
import pytest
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
CALLS = 2


def fill_configuration(weights):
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
    return DeviceConfiguration("fill", NPU2Col1(), runtimes=[runtime]), runtime


def read_configuration(weights):
    fifo = ObjectFifo(Weights, depth=1, name="weights", resident=weights)
    fifo.prod().endpoint = ObjectFifoEndpoint(Tile(0, 1))
    inputs = ObjectFifo(Chunk, depth=2, name="inputs")
    outputs = ObjectFifo(Chunk, depth=2, name="outputs")

    def core_body(weights_in, inputs_in, outputs_out):
        weight = weights_in.acquire(1)
        for tile_index in range_(N // TILE):
            input_tile = inputs_in.acquire(1)
            output_tile = outputs_out.acquire(1)
            for element in range_(TILE):
                output_tile[element] = (
                    input_tile[element] + weight[tile_index * TILE + element]
                )
            inputs_in.release(1)
            outputs_out.release(1)
        weights_in.release(1)

    worker = Worker(
        core_body, fn_args=[fifo.cons(), inputs.cons(), outputs.prod()], tile=Tile(0, 2)
    )

    def sequence(a, c, inputs_prod, outputs_cons):
        inputs_prod.fill(a)
        outputs_cons.drain(c, wait=True)

    runtime = Runtime(
        sequence, [Weights, Weights, inputs.prod(), outputs.cons()], name="sequence"
    )
    return (
        DeviceConfiguration("read", NPU2Col1(), workers=[worker], runtimes=[runtime]),
        runtime,
    )


@iron.jit(full_elf=True)
def resident_design(
    source: In,
    echo: Out,
    inputs: In,
    outputs: Out,
    *,
    expand_load_pdis: CompileTime[bool],
    teardown: CompileTime[bool],
    control_packets: CompileTime[bool],
):
    weights = Resident(Weights, name="weights")
    fill, fill_sequence = fill_configuration(weights)
    read, read_sequence = read_configuration(weights)

    def coordinator(src, ech, ins, outs):
        with fill.configure():
            fill_sequence.call(src, ech)
        with read.configure():
            for call in range(CALLS):
                read_sequence.call(
                    ins.window(call * N, (N,)), outs.window(call * N, (N,))
                )

    Both = np.ndarray[(CALLS * N,), np.dtype[np.int32]]
    entry = Runtime(coordinator, [Weights, Weights, Both, Both])
    main = DeviceConfiguration("main", NPU2Col1(), runtimes=[entry])
    return Program.compose(
        [main, fill, read],
        entry=entry,
        expand_load_pdis=expand_load_pdis,
        reconfig_teardown=teardown,
        reconfig_init_entry=teardown,
        load_pdi_to_ctrl_pkt=control_packets,
    ).resolve_program()


@pytest.mark.parametrize(
    "expand_load_pdis,teardown,control_packets",
    [
        (True, True, False),
        (True, False, False),
        (False, False, False),
        (False, True, True),
        (False, False, True),
    ],
    ids=["teardown", "preload", "pdi_load", "ctrl_pkt_teardown", "ctrl_pkt"],
)
def test_resident_weights_reach_each_call(expand_load_pdis, teardown, control_packets):
    rng = np.random.default_rng(7)
    weights = rng.integers(-1000, 1000, N, dtype=np.int32)
    ins = rng.integers(-1000, 1000, CALLS * N, dtype=np.int32)
    source = iron.tensor(weights, dtype=np.int32, device="npu")
    echo = iron.zeros(N, dtype=np.int32, device="npu")
    inputs = iron.tensor(ins, dtype=np.int32, device="npu")
    outputs = iron.zeros(CALLS * N, dtype=np.int32, device="npu")

    resident_design(
        source,
        echo,
        inputs,
        outputs,
        expand_load_pdis=expand_load_pdis,
        teardown=teardown,
        control_packets=control_packets,
    )

    np.testing.assert_array_equal(echo.numpy(), weights)
    np.testing.assert_array_equal(outputs.numpy(), ins + np.tile(weights, CALLS))
