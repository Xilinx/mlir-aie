//===- srs_rounding_mode_aie4.mlir -----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// The AIE4 counterpart of srs_rounding_mode_invalid.mlir: AIE4 cores write
// their entry modes and do not check the rounding the AIE2-family aievec.srs
// asks for, so two different ones lower.
//
// RUN: aie-opt --aie-standard-lowering %s | FileCheck %s

// CHECK-LABEL: func.func @core_0_2()
// CHECK-COUNT-6: call @llvm.aie4.set.ctrl.reg
// CHECK-NOT:     call @llvm.aie4.set.ctrl.reg
// CHECK:         aievec.srs %{{.*}}, %{{.*}} {roundingmode = 1 : i32}
// CHECK-NEXT:    aievec.srs %{{.*}}, %{{.*}} {roundingmode = 0 : i32}
module @two_modes {
  aie.device(npu3) {
    %t = aie.tile(0, 2)
    %c = aie.core(%t) {
      %c0 = arith.constant 0 : i32
      %v = arith.constant dense<1.0> : vector<16xf32>
      %a = aievec.srs %v, %c0 {roundingmode = 1 : i32} : vector<16xf32>, i32, vector<16xbf16>
      %b = aievec.srs %v, %c0 {roundingmode = 0 : i32} : vector<16xf32>, i32, vector<16xbf16>
      aie.end
    }
  }
}
