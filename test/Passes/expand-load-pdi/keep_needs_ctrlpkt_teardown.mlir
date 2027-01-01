//===- keep_needs_ctrlpkt_teardown.mlir ------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-materialize-runtime-sequences --aie-expand-load-pdi="teardown=true" --verify-diagnostics %s
// RUN: aie-opt --aie-materialize-runtime-sequences --aie-expand-load-pdi="ctrl-pkt=true" --verify-diagnostics %s

// A kept configuration outlives its sequence only under control-packet
// teardown. A register-write configuration starts with a reset the firmware
// would skip when the host runs the sequence again, and without teardown a
// control-packet sequence ends by resetting the array.

module {
  aie.device(npu2_1col) @transport_a {} {aie.is_ctrl_pkt_overlay}
  aie.device(npu2_1col) @a {} {overlay = @transport_a}
  aie.device(npu2_1col) @main {
    aie.runtime_sequence @kept() {
      // expected-error @+1 {{a kept configuration needs control-packet teardown expansion (ctrl-pkt=true teardown=true)}}
      aiex.configure @a {} {keep}
    }
  }
}
