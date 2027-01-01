//===- keep_without_expansion.mlir -----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-materialize-runtime-sequences --aie-expand-load-pdi="ctrl-pkt=true teardown=true" --verify-diagnostics %s

// A kept configure left unexpanded (expand_mode none) is a plain PDI load,
// which the firmware skips when the host dispatches the sequence again: the
// pass rejects it as it does under any other expansion but control-packet
// teardown.

module {
  aie.device(npu2_1col) @transport_a {} {aie.is_ctrl_pkt_overlay}
  aie.device(npu2_1col) @a {} {overlay = @transport_a}
  aie.device(npu2_1col) @main {
    aie.runtime_sequence @kept() {
      // expected-error @+1 {{a kept configuration needs control-packet teardown expansion (ctrl-pkt=true teardown=true)}}
      aiex.configure @a {} {keep, expand_mode = 0 : i32}
    }
  }
}
