//===- aie4_d3_invalid.cpp -------------------------------------*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The host builders of aie4_d3.mlir must refuse a runtime operand that does
// not fit its BD field, including i64 values that would only fit once
// narrowed to a register word, and must name that field when they do. A d3
// size past its limit also makes the transfer longer than buffer_length; the
// reason shows that the size check refuses it first.
//
//===----------------------------------------------------------------------===//

#include GEN_HDR

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>

namespace {

template <typename Fn, typename T>
bool rejects(const char *what, Fn fn, std::initializer_list<T> values,
             const char *reason) {
  for (T v : values) {
    if (fn(v)) {
      std::fprintf(stderr, "accepted invalid %s %lld\n", what, (long long)v);
      return false;
    }
    const char *why = aie_runtime::txn_refusal;
    if (!why || !std::strstr(why, reason)) {
      std::fprintf(stderr, "refused %s %lld for \"%s\", expected \"%s\"\n",
                   what, (long long)v, why ? why : "", reason);
      return false;
    }
  }
  return true;
}

template <typename Fn, typename T>
bool accepts(const char *what, Fn fn, T v) {
  if (fn(v))
    return true;
  std::fprintf(stderr, "refused valid %s %lld: %s\n", what, (long long)v,
               aie_runtime::txn_refusal ? aie_runtime::txn_refusal : "");
  return false;
}

} // namespace

int main() {
  const int64_t wrap32 = int64_t(1) << 32;
  bool ok = true;
  ok &= rejects("shim d1 stride", generate_txn_main_stride_dynamic,
                {int64_t(0), int64_t(-1), int64_t(4194304), int64_t(134217728),
                 wrap32 + 4},
                "d1 stride must be in [1:4194303]");
  ok &= rejects("shim d1 size", generate_txn_main_size_dynamic,
                {int64_t(0), int64_t(-1), int64_t(4096), wrap32 + 3},
                "d1 size must be in [1:4095]");
  ok &= rejects("shim length", generate_txn_main_length_dynamic, {int32_t(0)},
                "length must be in [1:4294967295] elements");
  ok &= rejects("shim length", generate_txn_main_length_dynamic,
                {int32_t(47), int32_t(-1), int32_t(134217729)},
                "length must equal the d0*d1*d2*d3 extent");

  // d2 has a D2_Wrap field only beside a d3 of size > 1.
  ok &= rejects("shim d2 size", generate_txn_main_d2_wrap,
                {int64_t(0), int64_t(-1), int64_t(4096), wrap32 + 2},
                "d2 size must be in [1:4095]");
  ok &= accepts("shim d2 size", generate_txn_main_d2_wrap, int64_t(4095));
  ok &= rejects("shim d3 size beside a 5000 d2", generate_txn_main_d2_wrap_d3,
                {int64_t(2), int64_t(3)},
                "d2 size must be in [1:4095] when the d3 size is > 1");
  ok &= accepts("shim d3 size beside a 5000 d2", generate_txn_main_d2_wrap_d3,
                int64_t(1));

  ok &= rejects("shim d3 size", generate_txn_main_d3_size_field,
                {int64_t(0), int64_t(-1), wrap32, wrap32 + 2},
                "d3 size must be in [1:4294967295]");
  ok &= accepts("shim d3 size", generate_txn_main_d3_size_field, int64_t(3));
  ok &= rejects("shim d3 stride", generate_txn_main_d3_stride_field,
                {int64_t(0), int64_t(-1), int64_t(4194304), wrap32 + 30},
                "d3 stride must be in [1:4194303]");
  ok &= accepts("shim d3 stride", generate_txn_main_d3_stride_field,
                int64_t(4194303));
  ok &= rejects("mem d3 size", generate_txn_main_mem_size_field,
                {int64_t(0), int64_t(-1), int64_t(8388608), wrap32 + 2},
                "d3 size must be in [1:8388607]");
  ok &= accepts("mem d3 size", generate_txn_main_mem_size_field, int64_t(3));
  ok &= rejects("mem d3 stride", generate_txn_main_mem_stride_field,
                {int64_t(0), int64_t(-1), int64_t(8388608), wrap32 + 30},
                "d3 stride must be in [1:8388607]");
  ok &= accepts("mem d3 stride", generate_txn_main_mem_stride_field,
                int64_t(8388607));

  // 48 i24 elements are 36 granules: d0*d1*d2*d3 must be 48 elements.
  ok &= rejects("i24 d1 size", generate_txn_main_i24_dynamic, {int64_t(4)},
                "length must equal the d0*d1*d2*d3 extent");
  ok &= accepts("i24 d1 size", generate_txn_main_i24_dynamic, int64_t(3));

  // A sum of in-range terms that wraps 64 bits is still out of bounds.
  ok &= rejects("offset", generate_txn_main_bounds_wrap, {int64_t(4294967295)},
                "runs past the end");

  if (generate_txn_main_wide_length(INT32_MAX) ||
      generate_txn_main_wide_stride((int64_t(1) << 31) + 4)) {
    std::fprintf(stderr, "accepted an overflowing wide-element BD\n");
    ok = false;
  }
  if (!generate_txn_main_wide_length(48) || !generate_txn_main_wide_stride(4)) {
    std::fprintf(stderr, "rejected a valid wide-element BD\n");
    ok = false;
  }
  return ok ? 0 : 1;
}
