//===- aie4_linear_channels_invalid.cpp ------------------------*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The host builders of aie4_linear_channels.mlir must refuse a runtime length
// past the 24-bit ControlMM2S buffer_length, a runtime bd_id outside the
// channel's private BD pool, and a runtime d0 that disagrees with the length
// it is folded into, and must give that reason.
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
  bool ok = true;
  ok &= rejects("ControlMM2S length", generate_txn_main_ctrl_len_field,
                {int32_t(0), int32_t(16777216), int32_t(-1)},
                "must be in [1:16777215]");
  ok &= accepts("ControlMM2S length", generate_txn_main_ctrl_len_field,
                int32_t(16777215));
  ok &= rejects("ControlMM2S bd_id", generate_txn_main_ctrl_id_dynamic,
                {int32_t(8), int32_t(-1)},
                "BD id must be in [0:7] for ControlMM2S channel 0");
  ok &= accepts("ControlMM2S bd_id", generate_txn_main_ctrl_id_dynamic,
                int32_t(7));
  ok &= rejects("TraceS2MM bd_id", generate_txn_main_trace_id, {int32_t(4)},
                "BD id must be in [0:3] for TraceS2MM channel 0");
  ok &= accepts("TraceS2MM bd_id", generate_txn_main_trace_id, int32_t(3));
  ok &= rejects("ControlMM2S d0", generate_txn_main_ctrl_d0_len,
                {int64_t(64), int64_t(129)}, "length must equal");
  ok &= accepts("ControlMM2S d0", generate_txn_main_ctrl_d0_len, int64_t(128));
  return ok ? 0 : 1;
}
