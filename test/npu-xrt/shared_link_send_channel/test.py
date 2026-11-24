# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# REQUIRES: dont_run
# RUN: echo FAIL | FileCheck %s
# CHECK: PASS
#
# A core's lane, written in place into a link on its own tile, is distributed
# in three pieces to three cores. The pieces leave over one sending channel:
# the core's release of each lane object pushes a descriptor of each piece.
import sys

import numpy as np

import aie.iron as iron
from aie.iron import (
    In,
    ObjectFifo,
    Out,
    Packet,
    Port,
    Program,
    Runtime,
    Transport,
    Worker,
)
from aie.iron.dataflow.objectfifo import ObjectFifoLink
from aie.helpers.dialects.scf import _for as range_

PIECE = 16
PIECES = 3
LINES = 4
LANE_TY = np.ndarray[(PIECES * PIECE,), np.dtype[np.int32]]
PIECE_TY = np.ndarray[(PIECE,), np.dtype[np.int32]]


def produce(of_in, of_lane):
    for _ in range_(LINES):
        src = of_in.acquire(1)
        dst = of_lane.acquire(1)
        for i in range_(PIECES * PIECE):
            dst[i] = src[i] + 1
        of_in.release(1)
        of_lane.release(1)


def consume(k):
    def body(of_piece, of_out):
        for _ in range_(LINES):
            src = of_piece.acquire(1)
            dst = of_out.acquire(1)
            for i in range_(PIECE):
                dst[i] = src[i] * (k + 2)
            of_piece.release(1)
            of_out.release(1)

    return body


@iron.jit
def shared_link_send_channel(in_tensor: In, out0: Out, out1: Out, out2: Out):
    in_ty = np.ndarray[(LINES * PIECES * PIECE,), np.dtype[np.int32]]
    out_ty = np.ndarray[(LINES * PIECE,), np.dtype[np.int32]]
    of_in = ObjectFifo(LANE_TY, depth=2, name="in")
    lane = ObjectFifo(LANE_TY, depth=LINES, name="lane")
    # Each piece's pool holds a call, so no piece waits on a full pool
    # while the channel's next piece waits behind it.
    pieces = [
        ObjectFifo(
            PIECE_TY,
            depth=LINES,
            name=f"piece{k}",
            transport=Transport.dma(packet=Packet()),
        )
        for k in range(PIECES)
    ]
    outs = [ObjectFifo(PIECE_TY, depth=2, name=f"out{k}") for k in range(PIECES)]
    source = Worker(produce, fn_args=[of_in.cons(), lane.prod()])
    lane.delegate_tile = source.tile
    ObjectFifoLink(
        lane.cons(),
        [p.prod(port=Port.dma(0)) for p in pieces],
        source.tile,
        [],
        [k * PIECE for k in range(PIECES)],
    )
    workers = [source] + [
        Worker(consume(k), fn_args=[pieces[k].cons(), outs[k].prod()])
        for k in range(PIECES)
    ]

    def sequence(src, d0, d1, d2, h_in, h0, h1, h2):
        h_in.fill(src)
        for h, d in ((h0, d0), (h1, d1), (h2, d2)):
            h.drain(d, wait=True)

    rt = Runtime(
        sequence,
        [in_ty, out_ty, out_ty, out_ty, of_in.prod(), *(o.cons() for o in outs)],
    )
    return Program(
        iron.get_current_device(), rt, workers=workers
    ).resolve_program()


def main():
    rng = np.random.default_rng(0)
    src = rng.integers(-1000, 1000, size=(LINES * PIECES * PIECE,), dtype=np.int32)
    rows = (src + 1).reshape(LINES, PIECES, PIECE)
    refs = [(rows[:, k, :] * (k + 2)).reshape(-1) for k in range(PIECES)]
    src_tensor = iron.tensor(src, dtype=np.int32, device="npu")
    out_tensors = [
        iron.zeros(LINES * PIECE, dtype=np.int32, device="npu") for _ in range(PIECES)
    ]
    shared_link_send_channel(src_tensor, *out_tensors)
    for k, (got, ref) in enumerate(zip(out_tensors, refs)):
        if not np.array_equal(got.numpy(), ref):
            print(f"FAIL: piece {k} mismatch")
            sys.exit(1)
    print("PASS")


if __name__ == "__main__":
    main()
