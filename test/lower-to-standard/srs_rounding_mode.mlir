//===- srs_rounding_mode.mlir ----------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// A core sets the rounding mode its SRS ops ask for (their roundingmode, as
// arith encodes it) at entry, in place of the one the compiler would choose.
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-standard-lowering="tilecol=0 tilerow=2" %s | FileCheck --check-prefix=C02 %s
// RUN: aie-opt --aie-standard-lowering="tilecol=0 tilerow=3" %s | FileCheck --check-prefix=C03 %s
// RUN: aie-opt --aie-standard-lowering="tilecol=0 tilerow=4" %s | FileCheck --check-prefix=C04 %s
// RUN: aie-opt --aie-standard-lowering="tilecol=0 tilerow=5" %s | FileCheck --check-prefix=C05 %s
// RUN: aie-opt --aie-standard-lowering="tilecol=1 tilerow=2" %s | FileCheck --check-prefix=C12 %s
// RUN: aie-opt --aie-standard-lowering="tilecol=1 tilerow=3" %s | FileCheck --check-prefix=C13 %s

// downward: floor (0)
// C02:  func.func @core_0_2
// C02:    %c0_i32 = arith.constant 0 : i32
// C02:    call @llvm.aie2p.set.ctrl.reg(%{{.*}}, %c0_i32)

// upward: ceil (1)
// C03:  func.func @core_0_3
// C03:    %c1_i32 = arith.constant 1 : i32
// C03:    call @llvm.aie2p.set.ctrl.reg(%{{.*}}, %c1_i32)

// toward_zero: symmetric_floor (2)
// C04:  func.func @core_0_4
// C04:    %c2_i32 = arith.constant 2 : i32
// C04:    call @llvm.aie2p.set.ctrl.reg(%{{.*}}, %c2_i32)

// to_nearest_away: symmetric_inf (11)
// C05:  func.func @core_0_5
// C05:    %c11_i32 = arith.constant 11 : i32
// C05:    call @llvm.aie2p.set.ctrl.reg(%{{.*}}, %c11_i32)

// to_nearest_even on an integer SRS: conv_even (12), not the integer default (9)
// C12:  func.func @core_1_2
// C12:    %c12_i32 = arith.constant 12 : i32
// C12:    call @llvm.aie2p.set.ctrl.reg(%{{.*}}, %c12_i32)

// no roundingmode: the default for a float SRS, conv_even (12)
// C13:  func.func @core_1_3
// C13:    %c12_i32 = arith.constant 12 : i32
// C13:    call @llvm.aie2p.set.ctrl.reg(%{{.*}}, %c12_i32)

module @test_srs_rounding_mode {
  aie.device(npu2) {
    %t0_2 = aie.tile(0, 2)
    %core0_2 = aie.core(%t0_2) {
      %c0 = arith.constant 0 : i32
      %v = arith.constant dense<1.0> : vector<16xf32>
      %srs = aievec.srs %v, %c0 {roundingmode = 1 : i32} : vector<16xf32>, i32, vector<16xbf16>
      aie.end
    }

    %t0_3 = aie.tile(0, 3)
    %core0_3 = aie.core(%t0_3) {
      %c0 = arith.constant 0 : i32
      %v = arith.constant dense<1.0> : vector<16xf32>
      %srs = aievec.srs %v, %c0 {roundingmode = 2 : i32} : vector<16xf32>, i32, vector<16xbf16>
      aie.end
    }

    %t0_4 = aie.tile(0, 4)
    %core0_4 = aie.core(%t0_4) {
      %c0 = arith.constant 0 : i32
      %v = arith.constant dense<1.0> : vector<16xf32>
      %srs = aievec.srs %v, %c0 {roundingmode = 3 : i32} : vector<16xf32>, i32, vector<16xbf16>
      aie.end
    }

    %t0_5 = aie.tile(0, 5)
    %core0_5 = aie.core(%t0_5) {
      %c0 = arith.constant 0 : i32
      %v = arith.constant dense<1.0> : vector<16xf32>
      %srs = aievec.srs %v, %c0 {roundingmode = 4 : i32} : vector<16xf32>, i32, vector<16xbf16>
      aie.end
    }

    %t1_2 = aie.tile(1, 2)
    %core1_2 = aie.core(%t1_2) {
      %c0 = arith.constant 0 : i32
      %v = arith.constant dense<1> : vector<16xi32>
      %srs = aievec.srs %v, %c0 {roundingmode = 0 : i32} : vector<16xi32>, i32, vector<16xi16>
      aie.end
    }

    %t1_3 = aie.tile(1, 3)
    %core1_3 = aie.core(%t1_3) {
      %c0 = arith.constant 0 : i32
      %v = arith.constant dense<1.0> : vector<16xf32>
      %srs = aievec.srs %v, %c0 : vector<16xf32>, i32, vector<16xbf16>
      aie.end
    }
  }
}
