// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// On AIE4 a contiguous multi-dimensional transfer becomes a 1-D transfer only
// if it fits in one 1024-bit vector. A wider one, such as a matrix MAC tile,
// stays multi-dimensional so that aiecc accesses it one row at a time. AIE2P
// flattens both.

// RUN: aie-opt %s -canonicalize-vector-for-aievec=aie-target=aie4 -split-input-file | FileCheck %s --check-prefixes=CHECK,AIE4
// RUN: aie-opt %s -canonicalize-vector-for-aievec=aie-target=aie2p -split-input-file | FileCheck %s --check-prefixes=CHECK,AIE2P

// 2 x 16 f32 is 1024 bits.
// CHECK-LABEL: func.func @read_one_vector
// CHECK: memref.collapse_shape
// CHECK: vector.transfer_read {{.*}} : memref<32xf32>, vector<32xf32>
func.func @read_one_vector(%m: memref<2x16xf32>) -> vector<2x16xf32> {
  %c0 = arith.constant 0 : index
  %p = arith.constant 0.0 : f32
  %v = vector.transfer_read %m[%c0, %c0], %p {in_bounds = [true, true]} : memref<2x16xf32>, vector<2x16xf32>
  return %v : vector<2x16xf32>
}

// -----

// CHECK-LABEL: func.func @read_mmac_b_tile
// AIE4-NOT: memref.collapse_shape
// AIE4: vector.transfer_read {{.*}} : memref<64x32xbf16>, vector<64x32xbf16>
// AIE2P: memref.collapse_shape
// AIE2P: vector.transfer_read {{.*}} : memref<2048xbf16>, vector<2048xbf16>
func.func @read_mmac_b_tile(%m: memref<64x32xbf16>) -> vector<64x32xbf16> {
  %c0 = arith.constant 0 : index
  %p = arith.constant 0.0 : bf16
  %v = vector.transfer_read %m[%c0, %c0], %p {in_bounds = [true, true]} : memref<64x32xbf16>, vector<64x32xbf16>
  return %v : vector<64x32xbf16>
}

// -----

// CHECK-LABEL: func.func @write_mmac_acc_tile
// AIE4-NOT: memref.collapse_shape
// AIE4: vector.transfer_write {{.*}} : vector<8x64xf32>, memref<8x64xf32>
// AIE2P: memref.collapse_shape
// AIE2P: vector.transfer_write {{.*}} : vector<512xf32>, memref<512xf32>
func.func @write_mmac_acc_tile(%m: memref<8x64xf32>, %v: vector<8x64xf32>) {
  %c0 = arith.constant 0 : index
  vector.transfer_write %v, %m[%c0, %c0] {in_bounds = [true, true]} : vector<8x64xf32>, memref<8x64xf32>
  return
}

// -----

// An index vector has no fixed width. A 2x4 tile of an 8x16 memref is not
// contiguous, so it stays as it is.
// CHECK-LABEL: func.func @read_index_partial_rows
// CHECK-NOT: memref.collapse_shape
// CHECK: vector.transfer_read {{.*}} : memref<8x16xindex>, vector<2x4xindex>
func.func @read_index_partial_rows(%m: memref<8x16xindex>) -> vector<2x4xindex> {
  %c0 = arith.constant 0 : index
  %p = arith.constant 0 : index
  %v = vector.transfer_read %m[%c0, %c0], %p {in_bounds = [true, true]} : memref<8x16xindex>, vector<2x4xindex>
  return %v : vector<2x4xindex>
}
