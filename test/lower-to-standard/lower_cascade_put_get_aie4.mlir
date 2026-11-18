//===- lower_cascade_put_get_aie4.mlir -------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// The AIE4 cascade is 512 bits wide. Both directions take an enable operand,
// as on AIE2, and other 512-bit types are bitcast to the vector<16xi32> the
// intrinsics take.

// RUN: aie-opt --aie-localize-locks --aie-standard-lowering --split-input-file %s | FileCheck %s

// CHECK-LABEL: aie4_put_cascade_bf16
// CHECK: %[[READ:.*]] = vector.transfer_read
// CHECK: %[[CAST:.*]] = vector.bitcast %[[READ]] : vector<32xbf16> to vector<16xi32>
// CHECK: %[[EN:.*]] = arith.constant 1 : i32
// CHECK: call @llvm.aie4.mcd.write.vec(%[[CAST]], %[[EN]]) : (vector<16xi32>, i32) -> ()
// CHECK-NOT: llvm.aie2p.
module @aie4_put_cascade_bf16 {
 aie.device(npu3) {
  %t02 = aie.tile(0, 2)
  %buf = aie.buffer(%t02) { sym_name = "a" } : memref<32xbf16>
  aie.core(%t02) {
    %cst = arith.constant 0.000000e+00 : bf16
    %c0 = arith.constant 0 : index
    %vec = vector.transfer_read %buf[%c0], %cst {in_bounds = [true]} : memref<32xbf16>, vector<32xbf16>
    aie.put_cascade(%vec : vector<32xbf16>)
    aie.end
  }
 }
}

// -----

// CHECK-LABEL: aie4_put_cascade_i32
// CHECK: %[[READ:.*]] = vector.transfer_read
// CHECK-NOT: vector.bitcast
// CHECK: %[[EN:.*]] = arith.constant 1 : i32
// CHECK: call @llvm.aie4.mcd.write.vec(%[[READ]], %[[EN]]) : (vector<16xi32>, i32) -> ()
module @aie4_put_cascade_i32 {
 aie.device(npu3) {
  %t02 = aie.tile(0, 2)
  %buf = aie.buffer(%t02) { sym_name = "b" } : memref<16xi32>
  aie.core(%t02) {
    %c0_i32 = arith.constant 0 : i32
    %c0 = arith.constant 0 : index
    %vec = vector.transfer_read %buf[%c0], %c0_i32 {in_bounds = [true]} : memref<16xi32>, vector<16xi32>
    aie.put_cascade(%vec : vector<16xi32>)
    aie.end
  }
 }
}

// -----

// CHECK-LABEL: aie4_get_cascade_bf16
// CHECK: %[[EN:.*]] = arith.constant 1 : i32
// CHECK: %[[GET:.*]] = call @llvm.aie4.scd.read.vec(%[[EN]]) : (i32) -> vector<16xi32>
// CHECK: %[[CAST:.*]] = vector.bitcast %[[GET]] : vector<16xi32> to vector<32xbf16>
// CHECK: vector.transfer_write %[[CAST]]
// CHECK-NOT: llvm.aie2p.
module @aie4_get_cascade_bf16 {
 aie.device(npu3) {
  %t02 = aie.tile(0, 2)
  %buf = aie.buffer(%t02) { sym_name = "c" } : memref<32xbf16>
  aie.core(%t02) {
    %c0 = arith.constant 0 : index
    %vec = aie.get_cascade() : vector<32xbf16>
    vector.transfer_write %vec, %buf[%c0] {in_bounds = [true]} : vector<32xbf16>, memref<32xbf16>
    aie.end
  }
 }
}

// -----

// CHECK-LABEL: aie4_get_cascade_i32
// CHECK: %[[EN:.*]] = arith.constant 1 : i32
// CHECK: %[[GET:.*]] = call @llvm.aie4.scd.read.vec(%[[EN]]) : (i32) -> vector<16xi32>
// CHECK-NOT: vector.bitcast
// CHECK: vector.transfer_write %[[GET]]
module @aie4_get_cascade_i32 {
 aie.device(npu3) {
  %t02 = aie.tile(0, 2)
  %buf = aie.buffer(%t02) { sym_name = "d" } : memref<16xi32>
  aie.core(%t02) {
    %c0 = arith.constant 0 : index
    %vec = aie.get_cascade() : vector<16xi32>
    vector.transfer_write %vec, %buf[%c0] {in_bounds = [true]} : vector<16xi32>, memref<16xi32>
    aie.end
  }
 }
}
