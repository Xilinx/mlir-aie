//===- xoshiro128pp.h -------------------------------------------*- C++ -*-===//
//
// Copyright (C) 2026 Denis Ryndine
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// xoshiro128++ 1.0 (Blackman and Vigna) on the 16 lanes of a vector: one
// independent stream per lane.

#pragma once

#include <aie_api/aie.hpp>
#include <stdint.h>

namespace xoshiro {

using vu = aie::vector<uint32, 16>;

static inline vu ld(const uint32_t *p) {
  return aie::load_unaligned_v<16>(p, 1);
}
static inline void st(uint32_t *p, const vu &v) {
  aie::store_unaligned_v(p, v, 1);
}

// Rotate left by a constant: two shifts (logical on uint32) and an or.
template <unsigned K>
static inline vu rotl(const vu &x) {
  return aie::bit_or(aie::upshift(x, K), aie::downshift(x, 32 - K));
}

// Returns the output of each lane and advances the state in place.
static inline vu gen_next(vu &s0, vu &s1, vu &s2, vu &s3) {
  vu r = aie::add(rotl<7>(aie::add(s0, s3)), s0);
  vu t = aie::upshift(s1, 9);
  s2 = aie::bit_xor(s2, s0);
  s3 = aie::bit_xor(s3, s1);
  s1 = aie::bit_xor(s1, s2);
  s0 = aie::bit_xor(s0, s3);
  s2 = aie::bit_xor(s2, t);
  s3 = rotl<11>(s3);
  return r;
}

} // namespace xoshiro
