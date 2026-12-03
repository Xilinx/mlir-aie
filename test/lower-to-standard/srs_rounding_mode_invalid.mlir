//===- srs_rounding_mode_invalid.mlir --------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-standard-lowering --split-input-file --verify-diagnostics %s

// A core has one rounding mode, so its SRS ops cannot ask for two.
module @two_modes {
  aie.device(npu2) {
    %t = aie.tile(0, 2)
    // expected-error@+2 {{'aie.core' op rounds with more than one rounding mode, but a core has one}}
    // expected-error@+1 {{failed to legalize operation 'aie.core' that was explicitly marked illegal}}
    %c = aie.core(%t) {
      %c0 = arith.constant 0 : i32
      %v = arith.constant dense<1.0> : vector<16xf32>
      %a = aievec.srs %v, %c0 {roundingmode = 1 : i32} : vector<16xf32>, i32, vector<16xbf16>
      %b = aievec.srs %v, %c0 {roundingmode = 0 : i32} : vector<16xf32>, i32, vector<16xbf16>
      aie.end
    }
  }
}

