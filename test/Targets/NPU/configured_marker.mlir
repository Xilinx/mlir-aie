//===- configured_marker.mlir ----------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-translate --aie-npu-to-binary -aie-output-binary=false --verify-diagnostics %s

// A `configured` load_pdi only marks where control packets configured a device
// for aie-assign-runtime-sequence-bd-ids, which erases it; it loads nothing.
module {
  aie.device(npu2_1col) @two {
    %t = aie.tile(0, 0)
  }
  aie.device(npu2_1col) @main {
    %t = aie.tile(0, 0)
    aie.runtime_sequence @seq(%a: memref<16xi32>) {
      // expected-error @+1 {{only marks where control packets configured @two and loads nothing}}
      aiex.npu.load_pdi {device_ref = @two, expand_mode = 3 : i32}
    }
  }
}
