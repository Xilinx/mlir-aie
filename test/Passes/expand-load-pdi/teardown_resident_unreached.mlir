//===- teardown_resident_unreached.mlir ------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-expand-load-pdi="ctrl-pkt=true teardown=true" --verify-diagnostics %s

// The teardown of a resident configuration addresses the core at (0, 2), which
// the overlay routes no control packets to: rejected, as a reload would be.

module {
  aie.device(npu2_1col) @transport_a {} {aie.is_ctrl_pkt_overlay}
  aie.device(npu2_1col) @a {
    %t = aie.tile(0, 2)
    %c = aie.core(%t) {
      aie.end
    }
  } {overlay = @transport_a}
  aie.device(npu2_1col) @main {
    aie.runtime_sequence @teardown() {
      // expected-error @+1 {{control packets address tile (0, 2), but @transport_a routes no control packets to it}}
      aiex.npu.write_teardown @a {resident}
    }
  }
}
