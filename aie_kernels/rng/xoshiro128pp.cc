//===- xoshiro128pp.cc ------------------------------------------*- C++ -*-===//
//
// Copyright (C) 2026 Denis Ryndine
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "xoshiro128pp.h"

using namespace xoshiro;

extern "C" {

// in: s0..s3, LANES words each; out: output k of lane l at k * LANES + l,
// then the advanced state as in. LANES and WORDS come from -D flags.
void xoshiro_rng(const uint32_t *__restrict in, uint32_t *__restrict out) {
  static_assert(LANES % 16 == 0);
  event0();
  // The shifts in gen_next lower through srs, whose modes are core-global
  // and sticky. Floor and no saturation give the wrapping 32-bit arithmetic
  // the reference models.
  aie::rounding_mode saved_rounding =
      aie::swap_rounding(aie::rounding_mode::floor);
  aie::saturation_mode saved_saturation =
      aie::swap_saturation(aie::saturation_mode::none);
  uint32_t *state = out + WORDS * LANES;
  for (int v = 0; v < LANES; v += 16) {
    vu s0 = ld(in + v), s1 = ld(in + LANES + v), s2 = ld(in + 2 * LANES + v),
       s3 = ld(in + 3 * LANES + v);
    for (int k = 0; k < WORDS; k++)
      st(out + k * LANES + v, gen_next(s0, s1, s2, s3));
    st(state + v, s0);
    st(state + LANES + v, s1);
    st(state + 2 * LANES + v, s2);
    st(state + 3 * LANES + v, s3);
  }
  aie::set_saturation(saved_saturation);
  aie::set_rounding(saved_rounding);
  event1();
}

} // extern "C"
