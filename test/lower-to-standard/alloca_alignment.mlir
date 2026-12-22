//===- alloca_alignment.mlir -----------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// A stack array that holds a full vector gets the vector alignment (64 bytes
// on AIE2P, 32 on AIE2), in a core and in a function it calls, so the vector
// accesses to it need not be split. A smaller array, a larger alignment
// already given, and an array of unknown size keep theirs.

// RUN: aie-opt --split-input-file --aie-standard-lowering="tilecol=0 tilerow=2" %s | FileCheck %s

// CHECK-LABEL: module @npu2
// CHECK: func.func @helper
// CHECK: memref.alloca() alignment = 64 : memref<16xi32>
// CHECK: func.func @core_0_2
// CHECK: memref.alloca() alignment = 64 : memref<64xi32>
// CHECK: memref.alloca() alignment = 64 : memref<2xvector<16xbf16>>
// CHECK: memref.alloca() : memref<4xi32>
// CHECK: memref.alloca() alignment = 128 : memref<64xi32>
// CHECK: memref.alloca(%{{.*}}) : memref<?xi32>
module @npu2 {
  aie.device(npu2) {
    func.func @helper() {
      %a = memref.alloca() : memref<16xi32>
      %c0 = arith.constant 0 : index
      %v = arith.constant 1 : i32
      memref.store %v, %a[%c0] : memref<16xi32>
      return
    }
    %t = aie.tile(0, 2)
    %c = aie.core(%t) {
      %n = arith.constant 8 : index
      %big = memref.alloca() : memref<64xi32>
      %vec = memref.alloca() : memref<2xvector<16xbf16>>
      %small = memref.alloca() : memref<4xi32>
      %more = memref.alloca() alignment = 128 : memref<64xi32>
      %dyn = memref.alloca(%n) : memref<?xi32>
      func.call @helper() : () -> ()
      aie.end
    }
  }
}

// -----

// CHECK-LABEL: module @npu1
// CHECK: memref.alloca() alignment = 32 : memref<8xi32>
// CHECK: memref.alloca() : memref<4xi32>
module @npu1 {
  aie.device(npu1) {
    %t = aie.tile(0, 2)
    %c = aie.core(%t) {
      %big = memref.alloca() : memref<8xi32>
      %small = memref.alloca() : memref<4xi32>
      aie.end
    }
  }
}
