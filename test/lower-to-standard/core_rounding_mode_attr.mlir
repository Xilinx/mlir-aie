//===- core_rounding_mode_attr.mlir ----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// A core's rounding_mode attribute is the rounding mode it sets at entry, in
// place of the one its ops would choose.
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-standard-lowering="tilecol=0 tilerow=2" %s | FileCheck --check-prefix=FLOOR %s
// RUN: aie-opt --aie-standard-lowering="tilecol=0 tilerow=3" %s | FileCheck --check-prefix=NOOPS %s
// RUN: aie-opt --aie-standard-lowering="tilecol=0 tilerow=4" %s | FileCheck --check-prefix=INT %s
// RUN: aie-opt --aie-standard-lowering="tilecol=0 tilerow=5" %s | FileCheck --check-prefix=NONE %s

// Float SRS would choose conv_even (12); the attribute keeps floor (0).
// FLOOR:  func.func @core_0_2
// FLOOR:    call @llvm.aie2p.set.ctrl.reg(%c9_i32, %c1_i32)
// FLOOR:    %c1_i32_0 = arith.constant 1 : i32
// FLOOR:    %c0_i32 = arith.constant 0 : i32
// FLOOR:    call @llvm.aie2p.set.ctrl.reg(%c1_i32_0, %c0_i32)

// A core with no rounding op still sets the mode it asks for.
// NOOPS:  func.func @core_0_3
// NOOPS:    %c12_i32 = arith.constant 12 : i32
// NOOPS:    call @llvm.aie2p.set.ctrl.reg(%c1_i32_0, %c12_i32)

// Integer SRS would choose positive_inf (9); the attribute sets conv_even.
// INT:  func.func @core_0_4
// INT:    %c12_i32 = arith.constant 12 : i32
// INT:    call @llvm.aie2p.set.ctrl.reg(%c1_i32_0, %c12_i32)

// Without the attribute or a rounding op, the core sets no mode.
// NONE:  func.func @core_0_5
// NONE-NOT: set.ctrl.reg
// NONE:  return

module @test_rounding_mode_attr {
  aie.device(npu2) {
    %t02 = aie.tile(0, 2)
    %core02 = aie.core(%t02) {
      %c0 = arith.constant 0 : i32
      %v = arith.constant dense<1.0> : vector<16xf32>
      %srs = aievec.srs %v, %c0 : vector<16xf32>, i32, vector<16xbf16>
      aie.end
    } {rounding_mode = 0 : i32}

    %t03 = aie.tile(0, 3)
    %core03 = aie.core(%t03) {
      aie.end
    } {rounding_mode = 12 : i32}

    %t04 = aie.tile(0, 4)
    %core04 = aie.core(%t04) {
      %c0 = arith.constant 0 : i32
      %v = arith.constant dense<1> : vector<16xi32>
      %srs = aievec.srs %v, %c0 : vector<16xi32>, i32, vector<16xi16>
      aie.end
    } {rounding_mode = 12 : i32}

    %t05 = aie.tile(0, 5)
    %core05 = aie.core(%t05) {
      aie.end
    }
  }
}
