//===- cpp_split_round_trip_stores.mlir ------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: peano

// An AIE2P core keeps a 1024-bit fp32 accumulator in a buffer across a loop.
// Its load reaches LLVM as two 512-bit loads, and its store as two 512-bit
// stores in the same order. @acc is read and written as a whole; @acc2 is read
// through views of its two halves and written as a whole.

// RUN: %aiecc --get='llvmIR_{0}.ll' --tmpdir=%t --output-dir=%t %s
// RUN: FileCheck %s --input-file=%t/llvmIR_main_core_0_2.ll

// CHECK-NOT: store <32 x float>
// CHECK: load <16 x float>, ptr @acc,
// CHECK: load <16 x float>, ptr getelementptr inbounds{{.*}}(i8, ptr @acc, i64 64)
// CHECK: store <16 x float> %{{.*}}, ptr @acc,
// CHECK: store <16 x float> %{{.*}}, ptr getelementptr inbounds{{.*}}(i8, ptr @acc, i64 64)
// CHECK-NOT: store <32 x float>
// CHECK: store <16 x float> %{{.*}}, ptr getelementptr inbounds{{.*}}(i8, ptr @acc2, i64 128)
// CHECK: store <16 x float> %{{.*}}, ptr getelementptr inbounds{{.*}}(i8, ptr @acc2, i64 192)
// CHECK-NOT: store <32 x float>

module {
  aie.device(npu2) {
    %tile = aie.tile(0, 2)
    %acc = aie.buffer(%tile) {sym_name = "acc"} : memref<32xf32>
    %acc2 = aie.buffer(%tile) {sym_name = "acc2"} : memref<64xf32>
    %x = aie.buffer(%tile) {sym_name = "x"} : memref<32xf32>
    %core = aie.core(%tile) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c32 = arith.constant 32 : index
      %c64 = arith.constant 64 : index
      %cst = arith.constant 0.0 : f32
      %hi = memref.reinterpret_cast %acc2 to offset: [32], sizes: [32], strides: [1] : memref<64xf32> to memref<32xf32, strided<[1], offset: 32>>
      scf.for %i = %c0 to %c64 step %c1 {
        %xv = vector.transfer_read %x[%c0], %cst {in_bounds = [true]} : memref<32xf32>, vector<32xf32>
        %v = vector.transfer_read %acc[%c0], %cst {in_bounds = [true]} : memref<32xf32>, vector<32xf32>
        %w = arith.addf %v, %xv : vector<32xf32>
        vector.transfer_write %w, %acc[%c0] {in_bounds = [true]} : vector<32xf32>, memref<32xf32>
        %v2 = vector.transfer_read %hi[%c0], %cst {in_bounds = [true]} : memref<32xf32, strided<[1], offset: 32>>, vector<32xf32>
        %w2 = arith.addf %v2, %xv : vector<32xf32>
        vector.transfer_write %w2, %acc2[%c32] {in_bounds = [true]} : vector<32xf32>, memref<64xf32>
      }
      aie.end
    }
  }
}
