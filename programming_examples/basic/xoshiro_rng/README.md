<!---//===- README.md -----------------------------------------*- Markdown -*-===//
//
// Copyright (C) 2026 Denis Ryndine
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//-->

# xoshiro128++ Random Number Generator

This IRON design runs the xoshiro128++ 1.0 pseudo-random number generator (Blackman and Vigna, 2019) on 32 compute tiles of the AMD XDNA 2 NPU (npu2); tested on Strix (Ryzen AI 9 HX PRO 370). Each lane of each compute tile runs its own stream, and a CPU reference checks every output word bit for bit.

The example uses the IRON high-level builders (`Worker` / `Runtime` / `Program`) and the `@iron.jit` decorator; the kernel is compiled through `ExternalFunction(source_file=…, compile_flags=[-DLANES=…, -DWORDS=…])` on the first call.

## Source Files

1. [`xoshiro_rng.py`](xoshiro_rng.py) — IRON structural design, the host loop and the self-check.
1. [`kernel.cc`](kernel.cc) — the per-tile kernel: loads the states of its lanes, generates `WORDS` outputs per lane and stores the advanced states.
1. [`xoshiro128pp.h`](xoshiro128pp.h) — the generator on 16-lane `uint32` vectors, built from `aie::add`, `aie::bit_xor` and shifts.
1. [`reference.py`](reference.py) — the CPU reference: seeding, a NumPy xoshiro128++ over all lanes, and a scalar one.

## Design Overview

1. 32 compute tiles: 8 columns x 4 rows.
1. 128 lanes per tile, as 8 vectors of 16 lanes: 4,096 streams in all.
1. In each column the memory tile splits one input object into the 4 tiles' states (`ObjectFifo.split`) and joins their 4 outputs into one output object (`ObjectFifo.join`). The ObjectFifos have depth 2.
1. One call gives 32 words per lane (524,288 bytes in all) and returns the advanced states. No state stays on the tiles between calls: the host passes the returned states into the next call.

Per tile, the input is `s0`, `s1`, `s2`, `s3` of the 128 lanes (2,048 bytes). The output is 32 words per lane, step-major (word `k` of lane `l` at index `k * 128 + l`; 16,384 bytes), then the advanced states in the input's layout (2,048 bytes).

## Seeding

Lane `l` of tile `t` (tile `t = 4 * column + row`) starts SplitMix64 at `(seed << 32) | (t << 16) | l`. Its first two 64-bit outputs `a` and `b` give `s0, s1, s2, s3` = low and high halves of `a`, then of `b`. If all four are zero, the next two outputs are used instead.

## Usage

```shell
python3 xoshiro_rng.py                       # 64 calls, seed 20261113
python3 xoshiro_rng.py --calls 1024 --seed 0
```

The first run compiles the design. The script prints `PASS` or the first mismatch, and exits non-zero on failure. Run `python3 xoshiro_rng.py --help` for the full flag list.

## What the Self-Check Covers

1. Every word of every call and every returned state, compared with the CPU reference.
1. Continuity across calls: the reference runs one unbroken stream per lane from the seed, so call `i` must give that stream's words `32 i` to `32 i + 31`.
1. The published test vector: one more call with lane 0 set to state `(1, 2, 3, 4)`, whose first 10 words must equal the published xoshiro128++ outputs.

The self-check shows the NPU computes xoshiro128++ exactly. The statistical verification of the NPU output (PractRand to 4 TB, TestU01 BigCrush, hwd) is in the report: https://doi.org/10.5281/zenodo.24615832. The standalone version of this example is at https://github.com/ghost-intuit/xdna2-rng.

Written with the help of an AI assistant (Claude, Anthropic); the author directed the work, ran it on the hardware and checked it.
