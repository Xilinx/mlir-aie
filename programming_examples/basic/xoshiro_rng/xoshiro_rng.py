# xoshiro_rng/xoshiro_rng.py -*- Python -*-
#
# Copyright (C) 2026 Denis Ryndine
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""xoshiro128++ on 32 compute tiles of an XDNA 2 NPU, with a bit-exact check.

8 columns x 4 rows of compute tiles each run 128 lanes, one stream per lane:
4,096 streams. In each column the memory tile splits one input object into
the 4 tiles' states and joins their 4 outputs. Each call returns 32 words
per lane and the advanced states, which the host passes into the next call.

    python xoshiro_rng.py [--calls N] [--seed S]
"""

import argparse
import sys
from pathlib import Path

import aie.iron as iron
import numpy as np
import reference as ref
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import In, ObjectFifo, Out, Program, Runtime, Worker
from aie.iron.device import Tile, from_name
from aie.iron.kernel import ExternalFunction
from aie.utils.hostruntime.argparse import add_compile_args
from aie.utils.hostruntime.cli import run_design_cli

_DIR = Path(__file__).parent
COLS, ROWS = 8, 4
TILES = COLS * ROWS
LANES = 128  # streams per tile
WORDS = 32  # words per lane per call
IN_W = 4 * LANES  # per tile: s0..s3
OUT_W = WORDS * LANES + IN_W  # per tile: words, then s0..s3


def _shape(words):
    # A DMA dimension holds at most 1,023 elements.
    for cols in range(1008, 15, -16):
        if words % cols == 0 and words // cols <= 1023:
            return words // cols, cols
    raise ValueError(f"no 2-D shape for {words} words")


def _tap(total, offset, words):
    rows, cols = _shape(words)
    return TensorAccessPattern((1, total), offset, [1, 1, rows, cols], [0, 0, cols, 1])


@iron.jit
def xoshiro_rng(inp: In, out: Out):
    tile_in = np.ndarray[(IN_W,), np.dtype[np.uint32]]
    tile_out = np.ndarray[(OUT_W,), np.dtype[np.uint32]]
    col_in = np.ndarray[(ROWS * IN_W,), np.dtype[np.uint32]]
    col_out = np.ndarray[(ROWS * OUT_W,), np.dtype[np.uint32]]
    host_in = np.ndarray[(TILES * IN_W,), np.dtype[np.uint32]]
    host_out = np.ndarray[(TILES * OUT_W,), np.dtype[np.uint32]]

    kernel = ExternalFunction(
        "xoshiro_rng",
        source_file=str(_DIR / "kernel.cc"),
        arg_types=[tile_in, tile_out],
        include_dirs=[str(_DIR)],
        compile_flags=[f"-DLANES={LANES}", f"-DWORDS={WORDS}"],
    )

    def core_fn(fifo_in, fifo_out, kernel):
        a = fifo_in.acquire(1)
        b = fifo_out.acquire(1)
        kernel(a, b)
        fifo_in.release(1)
        fifo_out.release(1)

    fifos_in, fifos_out, workers = [], [], []
    for c in range(COLS):
        fin = ObjectFifo(col_in, name=f"in{c}")
        tiles_in = fin.cons().split(
            [r * IN_W for r in range(ROWS)],
            tile=Tile(c, 1),
            obj_types=[tile_in] * ROWS,
            names=[f"in{c}_{r}" for r in range(ROWS)],
        )
        fout = ObjectFifo(col_out, name=f"out{c}")
        tiles_out = fout.prod().join(
            [r * OUT_W for r in range(ROWS)],
            tile=Tile(c, 1),
            obj_types=[tile_out] * ROWS,
            names=[f"out{c}_{r}" for r in range(ROWS)],
        )
        for r in range(ROWS):
            workers.append(
                Worker(
                    core_fn,
                    fn_args=[tiles_in[r].cons(), tiles_out[r].prod(), kernel],
                    tile=Tile(c, 2 + r),
                )
            )
        fifos_in.append(fin)
        fifos_out.append(fout)

    def sequence(a, b, ins, outs):
        n_in, n_out = ROWS * IN_W, ROWS * OUT_W
        for c in range(COLS):
            ins[c].fill(a, _tap(TILES * IN_W, c * n_in, n_in))
        for c in range(COLS):
            outs[c].drain(b, _tap(TILES * OUT_W, c * n_out, n_out), wait=True)

    rt = Runtime(
        sequence,
        [
            host_in,
            host_out,
            [f.prod() for f in fifos_in],
            [f.cons() for f in fifos_out],
        ],
    )
    return Program(iron.get_current_device(), rt, workers=workers).resolve_program()


def pack_states(state):
    """Lay out lane states as the design's input.

    Args:
        state: A (4, 4096) uint32 array; column t * 128 + l is lane l of
            tile t, where tile t = 4 * column + row.

    Returns:
        A flat uint32 array: per tile, s0, s1, s2, s3 of its 128 lanes.
    """
    return state.reshape(4, TILES, LANES).transpose(1, 0, 2).ravel()


def unpack_output(flat):
    """Split the design's output into words and states.

    Args:
        flat: The output buffer as a flat uint32 array.

    Returns:
        A tuple (words, state): words is (32, 4096), row k the k-th word
        of every lane; state is (4, 4096) as in pack_states.
    """
    t = flat.reshape(TILES, OUT_W)
    words = t[:, : WORDS * LANES].reshape(TILES, WORDS, LANES)
    state = t[:, WORDS * LANES :].reshape(TILES, 4, LANES)
    return (
        words.transpose(1, 0, 2).reshape(WORDS, TILES * LANES),
        state.transpose(1, 0, 2).reshape(4, TILES * LANES),
    )


def _lane(g):
    return f"lane {g} (tile {g // LANES}, lane {g % LANES})"


def _first_mismatch(row, got, want):
    k, g = np.argwhere(got != want)[0]
    return (
        f"{row}{k} of {_lane(g)}: NPU {got[k, g]:#010x}, "
        f"reference {want[k, g]:#010x}"
    )


class _Npu:
    def __init__(self):
        self.inp = iron.zeros(TILES * IN_W, dtype=np.uint32, device="npu")
        self.out = iron.zeros(TILES * OUT_W, dtype=np.uint32, device="npu")

    def call(self, state):
        with self.inp.overwrite() as buf:
            buf[:] = pack_states(state)
        xoshiro_rng(self.inp, self.out)
        return unpack_output(self.out.numpy())


def run_and_verify(opts):
    """Run the design and check it against the reference; exit 1 on failure.

    Args:
        opts: Parsed arguments with ``seed`` and ``calls``.
    """
    npu = _Npu()
    state = ref.seed_state(opts.seed, TILES, LANES)
    expect = state.copy()
    for i in range(opts.calls):
        words, state = npu.call(state)
        want, expect = ref.generate(expect, WORDS)
        for row, got, w in (("word ", words, want), ("state s", state, expect)):
            if not np.array_equal(got, w):
                sys.exit(f"FAIL: call {i}, {_first_mismatch(row, got, w)}")

    sc = ref.Xoshiro128pp(ref.TEST_STATE)
    if [sc.next() for _ in ref.TEST_OUTPUTS] != ref.TEST_OUTPUTS:
        sys.exit("FAIL: the scalar reference does not give the test vector")
    tv = ref.seed_state(opts.seed, TILES, LANES)
    tv[:, 0] = ref.TEST_STATE
    words, _ = npu.call(tv)
    lane0 = [int(w) for w in words[: len(ref.TEST_OUTPUTS), 0]]
    if lane0 != ref.TEST_OUTPUTS:
        sys.exit(f"FAIL: lane 0 from (1, 2, 3, 4) gave {lane0}")
    want, _ = ref.generate(tv, WORDS)
    if not np.array_equal(words, want):
        sys.exit(f"FAIL: test-vector call, {_first_mismatch('word ', words, want)}")

    n = (opts.calls + 1) * WORDS * TILES * LANES
    print(
        f"PASS: seed {opts.seed}, {opts.calls} calls + 1 test-vector call, "
        f"{n:,} words and {opts.calls:,} x {TILES * LANES:,} states "
        "equal the reference; lane 0 from (1, 2, 3, 4) gives the test vector"
    )


def main():
    p = argparse.ArgumentParser(prog="xoshiro128++ on 32 NPU tiles")
    add_compile_args(p, dev_choices=("npu2",), default_dev="npu2")
    p.add_argument("--calls", type=int, default=64, help="calls (default: 64)")
    p.add_argument("--seed", type=int, default=20261113, help="default: 20261113")
    run_design_cli(
        xoshiro_rng,
        p.parse_args(),
        compile_kwargs={},
        run_and_verify=run_and_verify,
        device=lambda opts: from_name(opts.dev, n_cols=COLS),
    )


if __name__ == "__main__":
    main()
