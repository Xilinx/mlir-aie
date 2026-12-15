//===- srs_saturation_aie2p.mlir - AIE2P saturation mode tests ------------===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// A core with an aievec.srs marked `saturate` turns saturation on: crSat is
// index 0 on AIE2P. Without one, the core writes index 9 as before, which on
// AIE2P is crPackSize, so its SRS ops wrap around.
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-standard-lowering="tilecol=0 tilerow=2" %s | FileCheck --check-prefix=CHECK-SAT %s
// RUN: aie-opt --aie-standard-lowering="tilecol=0 tilerow=3" %s | FileCheck --check-prefix=CHECK-WRAP %s

// CHECK-SAT:  func.func @core_0_2
// CHECK-SAT:    %[[IDX:.*]] = arith.constant 0 : i32
// CHECK-SAT:    %[[ON:.*]] = arith.constant 1 : i32
// CHECK-SAT:    call @llvm.aie2p.set.ctrl.reg(%[[IDX]], %[[ON]])
// CHECK-SAT:    %[[RND:.*]] = arith.constant 1 : i32
// CHECK-SAT:    %[[MODE:.*]] = arith.constant 9 : i32
// CHECK-SAT:    call @llvm.aie2p.set.ctrl.reg(%[[RND]], %[[MODE]])

// CHECK-WRAP:  func.func @core_0_3
// CHECK-WRAP:    %[[IDX:.*]] = arith.constant 9 : i32
// CHECK-WRAP:    %[[ON:.*]] = arith.constant 1 : i32
// CHECK-WRAP:    call @llvm.aie2p.set.ctrl.reg(%[[IDX]], %[[ON]])
// CHECK-WRAP:    %[[RND:.*]] = arith.constant 1 : i32
// CHECK-WRAP:    %[[MODE:.*]] = arith.constant 9 : i32
// CHECK-WRAP:    call @llvm.aie2p.set.ctrl.reg(%[[RND]], %[[MODE]])

module @test_aie2p_saturation {
  aie.device(npu2) {
    %t02 = aie.tile(0, 2)
    %core02 = aie.core(%t02) {
      %c4 = arith.constant 4 : i32
      %v = arith.constant dense<42> : vector<32xi32>
      %s = aievec.srs %v, %c4 {saturate} : vector<32xi32>, i32, vector<32xi8>
      aie.end
    }

    %t03 = aie.tile(0, 3)
    %core03 = aie.core(%t03) {
      %c4 = arith.constant 4 : i32
      %v = arith.constant dense<42> : vector<32xi32>
      %s = aievec.srs %v, %c4 : vector<32xi32>, i32, vector<32xi8>
      aie.end
    }
  }
}
