# kernels/rng.py -*- Python -*-
#
# Copyright (C) 2026 Denis Ryndine
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""Random number kernel factory and its bit-exact host reference."""

from functools import partial

import numpy as np
from aie.iron.kernel import ExternalFunction
from aie.utils.compile.jit.markers import In, Out
from aie.utils.verify import Tolerance

from ._common import KernelContract, Trace, _detect_arch, _kernel_source, _make_extern


def _geometry(lanes, words):
    for name, value in dict(lanes=lanes, words=words).items():
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))
            or value <= 0
        ):
            raise ValueError(f"xoshiro128pp: {name} must be a positive integer")
    if lanes % 16:
        raise ValueError("xoshiro128pp: lanes must be a multiple of 16")
    return int(lanes), int(words)


def _rotl(x, k):
    return (x << k) | (x >> (32 - k))


def xoshiro128pp_ref(state, *, lanes=128, words=32):
    """Run xoshiro128++ 1.0 ``words`` steps on every lane.

    Input has shape ``(..., 4 * lanes)``: ``s0``, ``s1``, ``s2``, ``s3`` of
    the lanes. Output has shape ``(..., (words + 4) * lanes)``: output ``k``
    of lane ``l`` at ``k * lanes + l``, then the advanced state in the
    input's layout.
    """
    lanes, words = _geometry(lanes, words)
    state = np.asarray(state, dtype=np.uint32)
    if state.ndim == 0 or state.shape[-1] != 4 * lanes:
        raise ValueError(f"xoshiro128pp_ref: expected {4 * lanes} words per tile")
    lead = state.shape[:-1]
    s0, s1, s2, s3 = np.moveaxis(state.reshape(*lead, 4, lanes), -2, 0).copy()
    out = np.empty((*lead, words + 4, lanes), dtype=np.uint32)
    for k in range(words):
        out[..., k, :] = _rotl(s0 + s3, 7) + s0
        t = s1 << 9
        s2 ^= s0
        s3 ^= s1
        s1 ^= s2
        s0 ^= s3
        s2 ^= t
        s3 = _rotl(s3, 11)
    out[..., words:, :] = np.stack([s0, s1, s2, s3], axis=-2)
    return out.reshape(*lead, (words + 4) * lanes)


def xoshiro128pp(*, lanes=128, words=32) -> ExternalFunction:
    """AIE2P-only xoshiro128++ 1.0 (Blackman and Vigna), one stream per lane.

    ``lanes`` is a multiple of 16, the lanes of one vector. Each call reads
    the lanes' states, writes ``words`` outputs per lane and then the
    advanced states, so the next call continues every stream. See
    ``xoshiro128pp_ref`` for the input and output layouts.
    """
    lanes, words = _geometry(lanes, words)
    if _detect_arch() != "aie2p":
        raise NotImplementedError("xoshiro128pp() is only available on aie2p.")
    return _make_extern(
        "xoshiro_rng",
        _kernel_source("rng/xoshiro128pp.cc"),
        [
            np.ndarray[(4 * lanes,), np.dtype[np.uint32]],
            np.ndarray[((words + 4) * lanes,), np.dtype[np.uint32]],
        ],
        compile_flags=[f"-DLANES={lanes}", f"-DWORDS={words}"],
        contract=KernelContract(
            trace=Trace.whole_call(),
            roles=(In, Out),
            reference=partial(xoshiro128pp_ref, lanes=lanes, words=words),
            tolerance=Tolerance.exact(
                note="32-bit adds, xors and shifts, word for word"
            ),
            # Per output: two adds, five xors, a shift and two rotates of three.
            ops_per_call=14 * words * lanes,
        ),
    )
