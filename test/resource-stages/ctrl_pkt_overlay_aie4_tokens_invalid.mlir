//===- ctrl_pkt_overlay_aie4_tokens_invalid.mlir ---------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// Inputs for ctrl_pkt_overlay_aie4_tokens.mlir.
// RUN: true

// A token route from a Control32 port the overlay routes would contend with
// the overlay's.
module {
  aie.device(npu3_2col) @circuit {
    %s0 = aie.tile(0, 0)
    %s1 = aie.tile(1, 0)
    %c = aie.tile(1, 2)
    // expected-error @+1 {{routes completion tokens from a Control32 port the control overlay routes, other than as the overlay does}}
    aie.flow(%s1, Control32 : 0, %s0, Controller32 : 1)
  }
}

// -----

// The overlay delivers control packets by controller id, so two tiles of a
// column may not share one.
module {
  aie.device(npu3_1col) @duplicate {
    %s0 = aie.tile(0, 0) {controller_id = #aie.packet_info<pkt_id = 15>}
    // expected-error @+1 {{has controller ID 15, as tile (0, 0) in its column does}}
    %c = aie.tile(0, 2) {controller_id = #aie.packet_info<pkt_id = 15>}
  }
}
