//===- softmax_aie2p.h ------------------------------------------*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===-------------------------------------------------- --------===//

#include "../aie_kernel_utils.h"
#include <aie_api/aie.hpp>
#include <limits>
#include <stdint.h>

#include "../common/exp2_bf16.h"
#include "../common/f32_split.h"
#include "../common/soft_cap_f32.h"

#define SM_VEC_LEN 32   // 32
#define log2e 1.4453125 // 1.44269504089

// A build's own macros fold a runtime-chosen scale into log2(e): the three
// bf16 limbs (or the single one) of scale * log2(e), host-split the same way
// (python/iron/kernels/datamovement.py's limbs_f32_split) as log2(e) alone
// below. Left undefined, these default to exactly log2(e), so a build that
// asks for no scale keeps today's bits.
#ifndef SOFTMAX_SCALE_LOG2E_HI
#define SOFTMAX_SCALE_LOG2E_HI 0x3fb9
#define SOFTMAX_SCALE_LOG2E_MID 0xbb2c
#define SOFTMAX_SCALE_LOG2E_LO 0x36ec
#endif
#ifndef SOFTMAX_SCALE_LOG2E
#define SOFTMAX_SCALE_LOG2E log2e
#endif

using namespace aie;

// x * scale * log2(e) in f32 (scale 1 unless a build's macros say otherwise,
// above). Under EXP2_BF16_ACCURATE it is three bf16 limbs, to 2^-26, summed
// smallest product first; otherwise it is a single bf16 constant, 1.8e-3 low
// at scale 1. A row's maximum is scaled through this too, so its own exponent
// argument is exactly 0.
static inline aie::accum<accfloat, SM_VEC_LEN>
scale_log2e(aie::vector<bfloat16, SM_VEC_LEN> x) {
#ifdef EXP2_BF16_ACCURATE
  aie::accum<accfloat, SM_VEC_LEN> t =
      aie::mul(x, bf16_splat<SM_VEC_LEN>(SOFTMAX_SCALE_LOG2E_LO));
  t = aie::mac(t, x, bf16_splat<SM_VEC_LEN>(SOFTMAX_SCALE_LOG2E_MID));
  return aie::mac(t, x, bf16_splat<SM_VEC_LEN>(SOFTMAX_SCALE_LOG2E_HI));
#else
  return aie::mul(
      x, aie::broadcast<bfloat16, SM_VEC_LEN>((bfloat16)SOFTMAX_SCALE_LOG2E));
#endif
}

// scale_log2e(x) - m, given neg_m = -m. The single bf16 product is exact in
// f32, so one mac from neg_m rounds exactly as the product then the sum would.
static inline aie::accum<accfloat, SM_VEC_LEN>
exp2_arg(aie::vector<bfloat16, SM_VEC_LEN> x,
         aie::accum<accfloat, SM_VEC_LEN> neg_m) {
#ifdef EXP2_BF16_ACCURATE
  return aie::add(scale_log2e(x), neg_m);
#else
  return aie::mac(neg_m, x, (bfloat16)SOFTMAX_SCALE_LOG2E);
#endif
}

// The lanes of the SM_VEC_LEN elements from base that lie in [lo, hi).
static inline aie::mask<SM_VEC_LEN> span_lanes(int32_t base, int32_t lo,
                                               int32_t hi) {
  auto below = [](int32_t n) -> uint32_t {
    return n <= 0 ? 0u : n >= SM_VEC_LEN ? ~0u : (1u << n) - 1;
  };
  return aie::mask<SM_VEC_LEN>::from_uint32(below(hi - base) &
                                            ~below(lo - base));
}

// With Span, the exponentials outside [lo, hi) are 0 before they are summed
// or stored, whatever the scale makes of those inputs' arguments.
template <bool Span = false>
static inline __attribute__((always_inline)) void
softmax_simple_bf16(bfloat16 *restrict input_vector,
                    bfloat16 *restrict output_vector, const int32_t vector_size,
                    const int32_t lo = 0, const int32_t hi = 0) {
  ::aie::rounding_mode saved_rounding =
      ::aie::swap_rounding(aie::rounding_mode::conv_even);
  const int elem_iters = (uint32_t)vector_size / SM_VEC_LEN;

  // Take the max of the raw input, not of the scaled value. Scaling by log2e
  // is monotonic, so the largest element is the same either way, and a bf16
  // max over bf16 inputs is exact -- rounding the scaled value to bf16 first
  // was not. When that rounding landed below the true maximum, the largest
  // element's exponent argument came out positive instead of zero and exp2
  // ran away with it.
  aie::vector<bfloat16, SM_VEC_LEN> max_accum_vec =
      aie::broadcast<bfloat16, SM_VEC_LEN>(
          std::numeric_limits<bfloat16>::lowest());
  const bfloat16 *__restrict in = input_vector;
  VERSIONED_LOOP(
      4, elem_iters,
      [&]() {
        max_accum_vec = aie::max(max_accum_vec, aie::load_v<SM_VEC_LEN>(in));
        in += SM_VEC_LEN;
      },
      AIE_LOOP_UNROLL(2));
  // Scale the maximum through the same multiply its element takes below, so
  // the subtraction cancels exactly there. That is what the whole
  // formulation rests on: the largest exponent argument is exactly 0 and
  // every other one is negative, so exp2 <= 1, the sum is >= 1, and the
  // reciprocal of the sum cannot overflow.
  const aie::accum<accfloat, SM_VEC_LEN> neg_max =
      aie::sub(aie::zeros<accfloat, SM_VEC_LEN>(),
               scale_log2e(aie::broadcast<bfloat16, SM_VEC_LEN>(
                               aie::reduce_max(max_accum_vec)))
                   .to_vector<float>());

  // The default exp2 is one instruction, so the last pass recomputes the
  // exponentials from the input. Reading them back from the output instead
  // orders each store before the next load, which holds that loop to one
  // vector per load-to-store latency. The accurate exp2 costs far more than
  // that, so it stores them once and scales them in place.
#ifdef EXP2_BF16_ACCURATE
  constexpr bool recompute = false;
#else
  constexpr bool recompute = true;
#endif
  aie::accum<accfloat, SM_VEC_LEN> exp_sum = aie::zeros<accfloat, SM_VEC_LEN>();
  in = input_vector;
  bfloat16 *__restrict out = output_vector;
  [[maybe_unused]] int32_t base = 0;
  auto exp_pass = [&]() {
    auto arg = exp2_arg(aie::load_v<SM_VEC_LEN>(in), neg_max);
    auto e = exp2_bf16(arg.to_vector<float>());
    if constexpr (Span) {
      e = aie::select(aie::zeros<bfloat16, SM_VEC_LEN>(), e,
                      span_lanes(base, lo, hi));
      base += SM_VEC_LEN;
    }
#if AIE_TUNED_AIE2 && defined(EXP2_BF16_ACCURATE)
    exp_sum = aie::add(exp_sum, e);
#else
    exp_sum = aie::mac(exp_sum, e, (bfloat16)1.0f);
#endif
    if constexpr (!recompute)
      aie::store_v(out, e);
    in += SM_VEC_LEN;
    out += SM_VEC_LEN;
  };
  // AIE2 schedules the accurate pass at II 43 as one loop summing by add, and
  // at II 55 versioned, summing by mac.
#if AIE_TUNED_AIE2 && defined(EXP2_BF16_ACCURATE)
  AIE_LOOP_MIN_ITERATION_COUNT(1)
  for (int i = 0; i < elem_iters; i++)
    exp_pass();
#else
  VERSIONED_LOOP(4, elem_iters, exp_pass);
#endif
  const bfloat16 sum_inv =
      (bfloat16)aie::inv(aie::reduce_add(exp_sum.to_vector<float>()));

  using vec_t = aie::vector<bfloat16, SM_VEC_LEN>;
  in = input_vector;
  out = output_vector;
  base = 0;
  VERSIONED_LOOP(4, elem_iters, [&]() {
    vec_t e;
    if constexpr (recompute)
      e = exp2_bf16(
          exp2_arg(aie::load_v<SM_VEC_LEN>(in), neg_max).to_vector<float>());
    else
      e = aie::load_v<SM_VEC_LEN>(out);
    if constexpr (Span && recompute) {
      e = aie::select(aie::zeros<bfloat16, SM_VEC_LEN>(), e,
                      span_lanes(base, lo, hi));
      base += SM_VEC_LEN;
    }
    aie::store_v(out, aie::mul(e, sum_inv).to_vector<bfloat16>());
    in += SM_VEC_LEN;
    out += SM_VEC_LEN;
  });

  ::aie::set_rounding(saved_rounding);
}

// Online (flash-attention) partial softmax over one key-block row.  Unlike
// softmax_simple_bf16 this does NOT normalize: it applies the running-max
// rescale used by streaming attention and stashes the block's new max and
// exp-sum into scale_buffer so the caller (see ../linalg/mha.cc) can combine
// blocks.  scale_buffer layout, indexed by row: [0*num_rows + r] = prev max
// m_{i-1}; [1*num_rows + r] = new max m_i (written here), both unscaled
// scores; [3*num_rows + r] = this block's exp-sum l_i (written here).
// `scale` is the positive log2-domain factor (1/sqrt(d) folded with log2e)
// broadcast in place of the plain log2e.  The row is read W lanes at a time,
// so vector_size is a multiple of W.
template <unsigned W = SM_VEC_LEN>
void partial_softmax_alias_bf16(bfloat16 *restrict input_vector,
                                bfloat16 *restrict output_vector,
                                float *restrict scale_buffer,
                                const int32_t vector_size,
                                const int32_t row_idx, const int32_t num_rows,
                                const bfloat16 scale) {
  ::aie::rounding_mode saved_rounding =
      ::aie::swap_rounding(aie::rounding_mode::conv_even);

  auto it_log_in = aie::cbegin_restrict_vector<W>((bfloat16 *)input_vector);
  auto it_exp_in = aie::cbegin_restrict_vector<W>((bfloat16 *)input_vector);
  auto it_exp_out = aie::begin_restrict_vector<W>((bfloat16 *)output_vector);

  aie::vector<bfloat16, W> in_elems, exp_val, input_bf16, log2e_vec,
      max_val_vec;
  aie::accum<accfloat, W> out_vals, exp_val_accum, scaled_accum, exp_in_accum;

  float accum_exp_val = 0;
  const int elem_iters = (uint32_t)vector_size / W;

  exp_val_accum = aie::zeros<accfloat, W>();

  log2e_vec = aie::broadcast<bfloat16, W>((bfloat16)scale);

  // First pass - the block's largest score, reduced once at the end: a
  // scalar float compare is a libcall. It stays unscaled; see
  // partial_softmax_rows in ../linalg/mha.cc.
  aie::vector<bfloat16, W> max_accum_vec =
      aie::broadcast<bfloat16, W>(std::numeric_limits<bfloat16>::lowest());
  AIE_LOOP_MIN_ITERATION_COUNT(1)
  for (int i = 0; i < elem_iters; i++) {
    max_accum_vec = aie::max(max_accum_vec, *it_log_in++);
  }
  bfloat16 max_val = aie::reduce_max(max_accum_vec);

  // Compute m_{i}: max of this block and the carried-in running max.
  max_val = aie::max(max_val, (bfloat16)scale_buffer[row_idx]);
  scale_buffer[num_rows + row_idx] = (float)max_val;

  max_val_vec = aie::broadcast<bfloat16, W>(max_val);

  // Second pass - unnormalized exponentials, accumulating the block sum.
  AIE_LOOP_MIN_ITERATION_COUNT(1)
  for (int i = 0; i < elem_iters; i++) {
    input_bf16 = *it_exp_in++;
    scaled_accum = aie::mul(input_bf16, log2e_vec);
    exp_in_accum = aie::msc(scaled_accum, max_val_vec, log2e_vec);
    exp_val = exp2_bf16(exp_in_accum.template to_vector<float>());
    exp_val_accum = add(exp_val_accum, exp_val);
    *it_exp_out++ = exp_val;
  }

  aie::vector<float, W> reduce = exp_val_accum.template to_vector<float>();
  accum_exp_val = aie::reduce_add(reduce);

  scale_buffer[3 * num_rows + row_idx] = accum_exp_val;

  ::aie::set_rounding(saved_rounding);

  return;
}

// One row of float32 scores: the max and A - m in float32, then (A - m) * s
// as three bf16 limbs, so the largest argument is exactly 0.
template <unsigned W>
static inline void
partial_softmax_row_f32(const float *__restrict A, bfloat16 *__restrict P,
                        float *__restrict scale_buffer, int32_t n, int32_t row,
                        int32_t num_rows, bfloat16 scale) {
  aie::vector<float, W> top =
      aie::broadcast<float, W>((float)std::numeric_limits<bfloat16>::lowest());
  AIE_LOOP_MIN_ITERATION_COUNT(1)
  for (int32_t c = 0; c < n; c += W)
    top = aie::max(top, aie::load_v<W>(A + c));
  const float m = aie::max(aie::broadcast<float, 16>(aie::reduce_max(top)),
                           aie::broadcast<float, 16>(scale_buffer[row]))
                      .get(0);
  scale_buffer[num_rows + row] = m;

  const auto s = aie::broadcast<bfloat16, W>(scale);
  const auto m_vec = aie::broadcast<float, W>(m);
  aie::accum<accfloat, W> sum = aie::zeros<accfloat, W>();
  AIE_LOOP_MIN_ITERATION_COUNT(1)
  for (int32_t c = 0; c < n; c += W) {
    aie::accum<accfloat, W> d;
    d.from_vector(aie::load_v<W>(A + c));
    const Limbs<W> dl = bf16_limbs(aie::sub(d, m_vec));
    aie::accum<accfloat, W> x = aie::mul(dl.hi, s);
    x = aie::mac(x, dl.mid, s);
    x = aie::mac(x, dl.lo, s);
    const aie::vector<bfloat16, W> p = exp2_bf16(x.template to_vector<float>());
    sum = aie::add(sum, p);
    aie::store_v(P + c, p);
  }
  scale_buffer[3 * num_rows + row] =
      aie::reduce_add(sum.template to_vector<float>());
}

#ifdef SOFTMAX_F32_INPUT
#ifndef EXP2_BF16_ACCURATE
#error "SOFTMAX_F32_INPUT takes 2^x from the accurate exp2: EXP2_BF16_ACCURATE"
#endif
#ifdef SOFTMAX_F32_PLAIN_ROW
#error "SOFTMAX_F32_PLAIN_ROW follows from the cap, addend and mask flags"
#endif
#if !defined(SOFTMAX_SOFT_CAP) && !defined(SOFTMAX_ADDEND) &&                 \
    !defined(SOFTMAX_MASKED)
#define SOFTMAX_F32_PLAIN_ROW
#endif
#ifndef SOFTMAX_SOFT_CAP
#define SOFTMAX_SOFT_CAP 0.0f
#endif

// softmax(cap * tanh((x + addend) / cap) + mask) of one float32 row into
// bf16, with the scaled logits written over x. A mask of lowest or -inf drops
// its element; x + addend must be finite.
static void softmax_f32_row(float *__restrict x, const float *__restrict addend,
                            const bfloat16 *__restrict mask,
                            bfloat16 *__restrict y, const int32_t n) {
  using Acc = aie::accum<accfloat, SM_VEC_LEN>;
  ::aie::rounding_mode saved_rounding =
      ::aie::swap_rounding(aie::rounding_mode::conv_even);
  auto splat = [](float c) {
    return Acc(aie::broadcast<float, SM_VEC_LEN>(c));
  };
  auto bits = [](uint32_t b) {
    return aie::broadcast<uint32_t, SM_VEC_LEN>(b);
  };
  const Limbs<SM_VEC_LEN> log2e_limbs{bf16_splat<SM_VEC_LEN>(0x3fb9),
                                      bf16_splat<SM_VEC_LEN>(0xbb2c),
                                      bf16_splat<SM_VEC_LEN>(0x36ec)};
  constexpr float cap = SOFTMAX_SOFT_CAP;

  // Uncapped, logits are centred on the row's largest before scaling, so no
  // finite input overflows log2(e) or a difference.
  aie::vector<float, SM_VEC_LEN> centre = aie::zeros<float, SM_VEC_LEN>();
  if constexpr (!(cap > 0.0f)) {
    aie::vector<float, SM_VEC_LEN> top =
        aie::broadcast<float, SM_VEC_LEN>(std::numeric_limits<float>::lowest());
    AIE_LOOP_MIN_ITERATION_COUNT(1)
    for (int32_t c = 0; c < n; c += SM_VEC_LEN) {
      Acc s(aie::load_v<SM_VEC_LEN>(x + c));
      if (addend)
        s = aie::add(s, aie::load_v<SM_VEC_LEN>(addend + c));
      if (mask)
        s = aie::add(s, aie::load_v<SM_VEC_LEN>(mask + c));
      top = aie::max(top, s.to_vector<float>());
    }
    centre = aie::broadcast<float, SM_VEC_LEN>(aie::reduce_max(top));
  }
  const auto neg_big = aie::broadcast<float, SM_VEC_LEN>(-0x1p126f);

  AIE_LOOP_MIN_ITERATION_COUNT(1)
  for (int32_t c = 0; c < n; c += SM_VEC_LEN) {
    Acc s(aie::load_v<SM_VEC_LEN>(x + c));
    if (addend)
      s = aie::add(s, aie::load_v<SM_VEC_LEN>(addend + c));
    Acc z;
    if constexpr (cap > 0.0f) {
      z = soft_cap_log2e(s, cap);
      if (mask) {
        const auto m = aie::load_v<SM_VEC_LEN>(mask + c);
        z = aie::mac(z, m, log2e_limbs.hi);
        z = aie::mac(z, m, log2e_limbs.mid);
        z = aie::mac(z, m, log2e_limbs.lo);
      }
    } else {
      // The same s + mask as the pre-pass, so t <= 0; -inf where it
      // overflows is clamped to -2^126 by the bits.
      if (mask)
        s = aie::add(s, aie::load_v<SM_VEC_LEN>(mask + c));
      auto t = aie::sub(s, centre).to_vector<float>();
      t = aie::select(
          t, neg_big,
          aie::gt(t.cast_to<uint32_t>(), neg_big.cast_to<uint32_t>()));
      z = mac_limbs(aie::zeros<accfloat, SM_VEC_LEN>(), bf16_limbs(Acc(t)),
                    log2e_limbs);
    }
    // lowest * log2(e) is -inf, which the limbs would turn into NaN: clamp to
    // lowest, whose 2^x is 0.
    const auto z_bits = z.to_vector<float>().cast_to<uint32_t>();
    aie::store_v(x + c, aie::select(z_bits, bits(0xff7f0000u),
                                    aie::gt(z_bits, bits(0xff7f0000u)))
                            .cast_to<float>());
  }

  alignas(aie::vector_decl_align) float state[4] = {
      (float)std::numeric_limits<bfloat16>::lowest(), 0.0f, 0.0f, 0.0f};
  partial_softmax_row_f32<SM_VEC_LEN>(x, y, state, n, 0, 1, (bfloat16)1.0f);

  const bfloat16 sum_inv = (bfloat16)aie::inv(state[3]);
  auto it_in = aie::cbegin_restrict_vector<SM_VEC_LEN>(y);
  auto it_out = aie::begin_restrict_vector<SM_VEC_LEN>(y);
  AIE_LOOP_MIN_ITERATION_COUNT(1)
  for (int32_t c = 0; c < n; c += SM_VEC_LEN)
    *it_out++ = aie::mul(*it_in++, sum_inv).to_vector<bfloat16>();

  ::aie::set_rounding(saved_rounding);
}

#ifdef SOFTMAX_F32_PLAIN_ROW
// softmax_f32_row's 2^((x - centre) log2(e)) of a plain row: z as bf16 limbs,
// clamped as it clamps, then partial_softmax_row_f32's exp2_bf16 at m = 0
// (the row's largest z is exactly 0) and scale 1.
static inline aie::vector<bfloat16, SM_VEC_LEN>
exp_f32_centred(aie::vector<float, SM_VEC_LEN> v,
                aie::vector<float, SM_VEC_LEN> centre) {
  using Acc = aie::accum<accfloat, SM_VEC_LEN>;
  const Limbs<SM_VEC_LEN> log2e_limbs{bf16_splat<SM_VEC_LEN>(0x3fb9),
                                      bf16_splat<SM_VEC_LEN>(0xbb2c),
                                      bf16_splat<SM_VEC_LEN>(0x36ec)};
  const auto neg_big = aie::broadcast<float, SM_VEC_LEN>(-0x1p126f);
  const auto lowest = aie::broadcast<uint32_t, SM_VEC_LEN>(0xff7f0000u);
  auto t = aie::sub(Acc(v), centre).to_vector<float>();
  t = aie::select(t, neg_big,
                  aie::gt(t.cast_to<uint32_t>(), neg_big.cast_to<uint32_t>()));
  const Acc z = mac_limbs(aie::zeros<accfloat, SM_VEC_LEN>(),
                          bf16_limbs(Acc(t)), log2e_limbs);
  const auto z_bits = z.to_vector<float>().cast_to<uint32_t>();
  Acc d;
  d.from_vector(
      aie::select(z_bits, lowest, aie::gt(z_bits, lowest)).cast_to<float>());
  const Limbs<SM_VEC_LEN> dl =
      bf16_limbs(aie::sub(d, aie::zeros<float, SM_VEC_LEN>()));
  const auto one = aie::broadcast<bfloat16, SM_VEC_LEN>((bfloat16)1.0f);
  Acc e = aie::mul(dl.hi, one);
  e = aie::mac(e, dl.mid, one);
  e = aie::mac(e, dl.lo, one);
  return exp2_bf16(e.to_vector<float>());
}

// The passes of softmax_f32_row over a plain row (no addend, mask or cap)
// split into blocks, one call per block and pass. Between calls
// state[0, SM_VEC_LEN) holds the per-lane exp sums and state[SM_VEC_LEN] the
// row maximum, so every lane sums its elements in the row's order and the
// row rounds exactly as softmax_f32_row would. x is read, not overwritten.
static void softmax_f32_max_block(const float *__restrict x,
                                  float *__restrict state, const int32_t first,
                                  const int32_t n) {
  aie::vector<float, SM_VEC_LEN> top = aie::broadcast<float, SM_VEC_LEN>(
      first ? std::numeric_limits<float>::lowest() : state[SM_VEC_LEN]);
  if (first)
    aie::store_v(state, aie::zeros<float, SM_VEC_LEN>());
  AIE_LOOP_MIN_ITERATION_COUNT(1)
  for (int32_t c = 0; c < n; c += SM_VEC_LEN)
    top = aie::max(top, aie::load_v<SM_VEC_LEN>(x + c));
  state[SM_VEC_LEN] = aie::reduce_max(top);
}

static void softmax_f32_sum_block(const float *__restrict x,
                                  float *__restrict state, const int32_t n) {
  ::aie::rounding_mode saved_rounding =
      ::aie::swap_rounding(aie::rounding_mode::conv_even);
  const auto centre = aie::broadcast<float, SM_VEC_LEN>(state[SM_VEC_LEN]);
  aie::accum<accfloat, SM_VEC_LEN> sum;
  sum.from_vector(aie::load_v<SM_VEC_LEN>(state));
  AIE_LOOP_MIN_ITERATION_COUNT(1)
  for (int32_t c = 0; c < n; c += SM_VEC_LEN)
    sum = aie::add(sum,
                   exp_f32_centred(aie::load_v<SM_VEC_LEN>(x + c), centre));
  aie::store_v(state, sum.to_vector<float>());
  ::aie::set_rounding(saved_rounding);
}

static void softmax_f32_scale_block(const float *__restrict x,
                                    bfloat16 *__restrict y,
                                    const float *__restrict state,
                                    const int32_t n) {
  ::aie::rounding_mode saved_rounding =
      ::aie::swap_rounding(aie::rounding_mode::conv_even);
  const auto centre = aie::broadcast<float, SM_VEC_LEN>(state[SM_VEC_LEN]);
  const bfloat16 sum_inv =
      (bfloat16)aie::inv(aie::reduce_add(aie::load_v<SM_VEC_LEN>(state)));
  auto it_out = aie::begin_restrict_vector<SM_VEC_LEN>(y);
  AIE_LOOP_MIN_ITERATION_COUNT(1)
  for (int32_t c = 0; c < n; c += SM_VEC_LEN)
    *it_out++ =
        aie::mul(exp_f32_centred(aie::load_v<SM_VEC_LEN>(x + c), centre),
                 sum_inv)
            .to_vector<bfloat16>();
  ::aie::set_rounding(saved_rounding);
}
#endif
#endif

// The three passes of softmax_simple_bf16 over a row split into blocks, one
// call per block and pass. Between calls state[0, SM_VEC_LEN) holds the
// per-lane exp sums and state[SM_VEC_LEN] the row maximum, so every lane sums
// its elements in the same order and the row rounds exactly as one call
// would.
void softmax_max_block(bfloat16 *restrict input_vector, float *restrict state,
                       const int32_t first, const int32_t vector_size) {
  auto it_in = aie::cbegin_restrict_vector<SM_VEC_LEN>(input_vector);
  const int elem_iters = (uint32_t)vector_size / SM_VEC_LEN;

  aie::vector<bfloat16, SM_VEC_LEN> max_accum_vec =
      aie::broadcast<bfloat16, SM_VEC_LEN>(
          first ? std::numeric_limits<bfloat16>::lowest()
                : (bfloat16)state[SM_VEC_LEN]);
  if (first)
    aie::store_v(state, aie::zeros<float, SM_VEC_LEN>());

  AIE_LOOP_UNROLL(2)
  AIE_LOOP_MIN_ITERATION_COUNT(1)
  for (int i = 0; i < elem_iters; i++) {
    max_accum_vec = aie::max(max_accum_vec, *it_in++);
  }
  state[SM_VEC_LEN] = (float)aie::reduce_max(max_accum_vec);
}

void softmax_sum_block(bfloat16 *restrict input_vector, float *restrict state,
                       const int32_t vector_size) {
  ::aie::rounding_mode saved_rounding =
      ::aie::swap_rounding(aie::rounding_mode::conv_even);

  auto it_in = aie::cbegin_restrict_vector<SM_VEC_LEN>(input_vector);
  const int elem_iters = (uint32_t)vector_size / SM_VEC_LEN;

  aie::vector<float, SM_VEC_LEN> max_scaled =
      scale_log2e(
          aie::broadcast<bfloat16, SM_VEC_LEN>((bfloat16)state[SM_VEC_LEN]))
          .to_vector<float>();

  aie::accum<accfloat, SM_VEC_LEN> exp_val_accum;
  exp_val_accum.from_vector(aie::load_v<SM_VEC_LEN>(state));

  AIE_LOOP_MIN_ITERATION_COUNT(1)
  for (int i = 0; i < elem_iters; i++) {
    aie::accum<accfloat, SM_VEC_LEN> exp_in_accum =
        aie::sub(scale_log2e(*it_in++), max_scaled);
    aie::vector<bfloat16, SM_VEC_LEN> exp_val =
        exp2_bf16(exp_in_accum.to_vector<float>());
    exp_val_accum = add(exp_val_accum, exp_val);
  }
  aie::store_v(state, exp_val_accum.to_vector<float>());

  ::aie::set_rounding(saved_rounding);
}

void softmax_scale_block(bfloat16 *restrict input_vector,
                         bfloat16 *restrict output_vector,
                         float *restrict state, const int32_t vector_size) {
  ::aie::rounding_mode saved_rounding =
      ::aie::swap_rounding(aie::rounding_mode::conv_even);

  auto it_in = aie::cbegin_restrict_vector<SM_VEC_LEN>(input_vector);
  auto it_out = aie::begin_restrict_vector<SM_VEC_LEN>(output_vector);
  const int elem_iters = (uint32_t)vector_size / SM_VEC_LEN;

  aie::vector<float, SM_VEC_LEN> max_scaled =
      scale_log2e(
          aie::broadcast<bfloat16, SM_VEC_LEN>((bfloat16)state[SM_VEC_LEN]))
          .to_vector<float>();

  aie::vector<float, SM_VEC_LEN> reduce = aie::load_v<SM_VEC_LEN>(state);
  float accum_exp_val = aie::reduce_add(reduce);
  bfloat16 col_sum_inv = (bfloat16)aie::inv(accum_exp_val);

  AIE_LOOP_MIN_ITERATION_COUNT(1)
  for (int i = 0; i < elem_iters; i++) {
    aie::accum<accfloat, SM_VEC_LEN> exp_in_accum =
        aie::sub(scale_log2e(*it_in++), max_scaled);
    aie::vector<bfloat16, SM_VEC_LEN> exp_val =
        exp2_bf16(exp_in_accum.to_vector<float>());
    *it_out++ = aie::mul(exp_val, col_sum_inv).to_vector<bfloat16>();
  }

  ::aie::set_rounding(saved_rounding);
}

extern "C" {

void softmax_bf16(bfloat16 *restrict input, bfloat16 *restrict output,
                  const int32_t input_size) {
  event0();
  softmax_simple_bf16(input, output, input_size);
  event1();
}

void partial_softmax_bf16(bfloat16 *restrict input, bfloat16 *restrict output,
                          float *restrict scale_buffer,
                          const int32_t input_size, const int32_t row_idx,
                          const int32_t num_rows, const bfloat16 scale) {
  // Not in partial_softmax_alias_bf16, so mha.cc can time a whole block.
  event0();
  partial_softmax_alias_bf16(input, output, scale_buffer, input_size, row_idx,
                             num_rows, scale);
  event1();
}

void softmax_max_bf16(bfloat16 *restrict input, float *restrict state,
                      const int32_t first, const int32_t input_size) {
  event0();
  softmax_max_block(input, state, first, input_size);
  event1();
}

void softmax_sum_bf16(bfloat16 *restrict input, float *restrict state,
                      const int32_t input_size) {
  event0();
  softmax_sum_block(input, state, input_size);
  event1();
}

void softmax_scale_bf16(bfloat16 *restrict input, bfloat16 *restrict output,
                        float *restrict state, const int32_t input_size) {
  event0();
  softmax_scale_block(input, output, state, input_size);
  event1();
}

// Fill [unmasked_size, total_size) with -inf so a subsequent softmax drops the
// masked tail (causal / padding mask).
void mask_bf16(bfloat16 *inout, const int32_t unmasked_size,
               const int32_t total_size) {
  for (int32_t i = unmasked_size; i < total_size; i++) {
    inout[i] = std::numeric_limits<bfloat16>::lowest();
  }
}

// Fill [0, valid_from) with -inf: mask_bf16's head, for a sliding window's
// lower edge.
void mask_head_bf16(bfloat16 *inout, const int32_t valid_from) {
  for (int32_t i = 0; i < valid_from; i++) {
    inout[i] = std::numeric_limits<bfloat16>::lowest();
  }
}

// softmax_bf16 over the row's valid span [lo, hi) of input_size elements:
// [0, lo) and [hi, input_size) are masked to lowest first, so the row's
// maximum is the span's, and their exponentials are then zeroed, so they are
// exactly 0 once normalized at any scale (at scale 0 a masked element's
// exponent argument is 0 like every other). The live-region sequencing
// that calls this already trims whole dead vectors from input_size, leaving
// lo and hi each within one vector of 0 and input_size -- a causal row needs
// only hi short of input_size, a sliding window both edges.
void softmax_span_bf16(bfloat16 *restrict input, bfloat16 *restrict output,
                       const int32_t input_size, const int32_t lo,
                       const int32_t hi) {
  event0();
  mask_head_bf16(input, lo);
  mask_bf16(input, hi, input_size);
  softmax_simple_bf16<true>(input, output, input_size, lo, hi);
  event1();
}

// softmax_bf16 over `rows` rows of `row_len` each.
void softmax_rows_bf16(bfloat16 *restrict input, bfloat16 *restrict output,
                       const int32_t rows, const int32_t row_len) {
  event0();
  for (int32_t r = 0; r < rows; r++) {
    softmax_simple_bf16(input + r * row_len, output + r * row_len, row_len);
  }
  event1();
}

// softmax_rows_bf16 under a causal mask, the first row being query row_offset.
void softmax_rows_causal_bf16(bfloat16 *restrict input,
                              bfloat16 *restrict output, const int32_t rows,
                              const int32_t row_len, const int32_t row_offset) {
  event0();
  for (int32_t r = 0; r < rows; r++) {
    mask_bf16(input + r * row_len, row_offset + r + 1, row_len);
    softmax_simple_bf16(input + r * row_len, output + r * row_len, row_len);
  }
  event1();
}

#ifdef SOFTMAX_F32_INPUT
// The row is input_size float32 logits, a multiple of SM_VEC_LEN; input is
// overwritten.
void softmax_f32_bf16(float *restrict input,
#ifdef SOFTMAX_ADDEND
                      float *restrict addend,
#endif
#ifdef SOFTMAX_MASKED
                      bfloat16 *restrict mask,
#endif
                      bfloat16 *restrict output, const int32_t input_size) {
#ifndef SOFTMAX_ADDEND
  constexpr float *addend = nullptr;
#endif
#ifndef SOFTMAX_MASKED
  constexpr bfloat16 *mask = nullptr;
#endif
  event0();
  softmax_f32_row(input, addend, mask, output, input_size);
  event1();
}

#ifdef SOFTMAX_F32_PLAIN_ROW
// softmax_f32_bf16's three passes over a plain row split into blocks: every
// block's max, then every block's sum, then every block's scale, ``state``
// (SM_VEC_LEN + 1 floats, vector-aligned) carried between them; ``first`` on
// the row's first block. A block is a multiple of SM_VEC_LEN elements.
// Bit-identical to softmax_f32_bf16 on the whole row.
void softmax_max_f32(float *restrict input, float *restrict state,
                     const int32_t first, const int32_t input_size) {
  event0();
  softmax_f32_max_block(input, state, first, input_size);
  event1();
}

void softmax_sum_f32(float *restrict input, float *restrict state,
                     const int32_t input_size) {
  event0();
  softmax_f32_sum_block(input, state, input_size);
  event1();
}

void softmax_scale_f32(float *restrict input, bfloat16 *restrict output,
                       float *restrict state, const int32_t input_size) {
  event0();
  softmax_f32_scale_block(input, output, state, input_size);
  event1();
}
#endif

// Query row q's valid columns of a `window`-wide band, gathered the way
// EG2's audio attention does: `j >= max(q % 2, window - 1 - q + q % 2)`
// and `j < window + q % 2` (an odd query's band starts a column later).
// `row_len` is at most SM_VEC_LEN: one vector, no block loop.
static inline void band_mask_row(bfloat16 *restrict band, int32_t q,
                                 int32_t window, int32_t row_len) {
  const int32_t parity = q & 1;
  int32_t lo = window - 1 - q + parity;
  if (lo < parity)
    lo = parity;
  const int32_t hi = window + parity;
  for (int32_t j = 0; j < row_len; j++)
    band[j] = (j >= lo && j < hi) ? (bfloat16)0.0f
                                  : std::numeric_limits<bfloat16>::lowest();
}

// softmax_f32_row over `rows` rows, each row's mask its own band (above),
// not read from memory: query row `(row_offset + r) % period` (`period`
// wraps the band over each of several repeats of the same `period` rows,
// as EG2 tiles one band over every attention head).
void softmax_rows_banded_f32_bf16(float *restrict input, float *restrict addend,
                                  bfloat16 *restrict output, const int32_t rows,
                                  const int32_t row_len, const int32_t window,
                                  const int32_t period,
                                  const int32_t row_offset) {
  event0();
  alignas(aie::vector_decl_align) bfloat16 band[SM_VEC_LEN];
  for (int32_t r = 0; r < rows; r++) {
    const int32_t q = (row_offset + r) % period;
    band_mask_row(band, q, window, row_len);
    softmax_f32_row(input + r * row_len, addend + r * row_len, band,
                    output + r * row_len, row_len);
  }
  event1();
}
#endif

} // extern "C"
