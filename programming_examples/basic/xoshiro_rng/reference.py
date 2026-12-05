# xoshiro_rng/reference.py -*- Python -*-
#
# Copyright (C) 2026 Denis Ryndine
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""CPU reference for the NPU generator: seeding and xoshiro128++.

xoshiro128++ 1.0 (Blackman and Vigna, 2019) keeps four 32-bit state words
per stream and outputs rotl(s0 + s3, 7) + s0. Each lane of each tile is one
stream, seeded from SplitMix64 started at (seed << 32) | (tile << 16) | lane.
"""

import numpy as np

M32 = 0xFFFFFFFF
M64 = 0xFFFFFFFFFFFFFFFF

# The published test vector: the first 10 outputs from state (1, 2, 3, 4).
TEST_STATE = (1, 2, 3, 4)
TEST_OUTPUTS = [
    641,
    1573767,
    3222811527,
    3517856514,
    836907274,
    4247214768,
    3867114732,
    1355841295,
    495546011,
    621204420,
]


def splitmix64(z):
    """Run one SplitMix64 step.

    Args:
        z: The 64-bit SplitMix64 state.

    Returns:
        A tuple (next state, 64-bit output).
    """
    z = (z + 0x9E3779B97F4A7C15) & M64
    r = z
    r = ((r ^ (r >> 30)) * 0xBF58476D1CE4E5B9) & M64
    r = ((r ^ (r >> 27)) * 0x94D049BB133111EB) & M64
    return z, r ^ (r >> 31)


def seed_lane(seed, tile, lane):
    """Return the starting state of one lane.

    SplitMix64's first two outputs a and b give s0, s1, s2, s3 = low and
    high halves of a, then of b. An all-zero state takes the next two.

    Args:
        seed: The global seed, 0 to 2**32 - 1.
        tile: The tile number, 0 to 2**16 - 1.
        lane: The lane number within the tile, 0 to 2**16 - 1.

    Returns:
        The list [s0, s1, s2, s3].
    """
    if not (0 <= seed <= M32 and 0 <= tile < 2**16 and 0 <= lane < 2**16):
        raise ValueError(f"seed {seed}, tile {tile}, lane {lane} out of range")
    z = (seed << 32) | (tile << 16) | lane
    while True:
        z, a = splitmix64(z)
        z, b = splitmix64(z)
        s = [a & M32, a >> 32, b & M32, b >> 32]
        if any(s):
            return s


def seed_state(seed, tiles, lanes):
    """Return the starting states of all lanes of all tiles.

    Args:
        seed: The global seed.
        tiles: The number of tiles.
        lanes: The number of lanes per tile.

    Returns:
        A (4, tiles * lanes) uint32 array: row j is s_j, column
        tile * lanes + lane is one stream.
    """
    rows = [seed_lane(seed, t, i) for t in range(tiles) for i in range(lanes)]
    return np.ascontiguousarray(np.array(rows, dtype=np.uint32).T)


def _rotl(x, k):
    return (x << k) | (x >> (32 - k))


def generate(state, n):
    """Run every lane n steps.

    Args:
        state: A (4, lanes) uint32 array, s0 to s3 of each lane.
        n: The number of outputs per lane.

    Returns:
        A tuple (words, new state): words is an (n, lanes) uint32 array,
        row k the k-th output of every lane.
    """
    s0, s1, s2, s3 = (np.array(s, dtype=np.uint32) for s in state)
    words = np.empty((n, s0.size), dtype=np.uint32)
    for k in range(n):
        words[k] = _rotl(s0 + s3, 7) + s0
        t = s1 << 9
        s2 ^= s0
        s3 ^= s1
        s1 ^= s2
        s0 ^= s3
        s2 ^= t
        s3 = _rotl(s3, 11)
    return words, np.stack([s0, s1, s2, s3])


class Xoshiro128pp:
    """Scalar xoshiro128++ on Python integers.

    Args:
        state: The four state words (s0, s1, s2, s3).
    """

    def __init__(self, state):
        self.s = [int(w) & M32 for w in state]

    def next(self):
        """Return the next output and advance the state."""
        s0, s1, s2, s3 = self.s
        r = (_rotl32((s0 + s3) & M32, 7) + s0) & M32
        t = (s1 << 9) & M32
        s2 ^= s0
        s3 ^= s1
        s1 ^= s2
        s0 ^= s3
        s2 ^= t
        s3 = _rotl32(s3, 11)
        self.s = [s0, s1, s2, s3]
        return r


def _rotl32(x, k):
    return ((x << k) | (x >> (32 - k))) & M32
