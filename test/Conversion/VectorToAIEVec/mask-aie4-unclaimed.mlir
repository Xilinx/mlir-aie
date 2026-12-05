// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// RUN: aie-opt %s --aievec-aie4-lower-vector-masks -split-input-file | FileCheck %s
// RUN: aie-opt %s --convert-vector-to-aievec="aie-target=aie4" -split-input-file | FileCheck %s --check-prefix=PIPE

// Masked operations without an AIE4 lowering that accesses only the active
// lanes are left unchanged, for the generic lowering.

// CHECK-LABEL: @masked_outerproduct
// CHECK: vector.mask %{{.*}} { vector.outerproduct
// PIPE-LABEL: @masked_outerproduct
// PIPE: vector.mask %{{.*}} { vector.outerproduct
func.func @masked_outerproduct(%a: vector<32xf32>, %b: f32, %acc: vector<32xf32>, %n: index) -> vector<32xf32> {
  %mask = vector.create_mask %n : vector<32xi1>
  %r = vector.mask %mask { vector.outerproduct %a, %b, %acc {kind = #vector.kind<add>} : vector<32xf32>, f32 } : vector<32xi1> -> vector<32xf32>
  return %r : vector<32xf32>
}

// -----

// CHECK-LABEL: @gather
// CHECK: vector.gather
// PIPE-LABEL: @gather
// PIPE: vector.gather
func.func @gather(%m: memref<1000xf32>, %idx: vector<32xi32>, %mask: vector<32xi1>, %pt: vector<32xf32>) -> vector<32xf32> {
  %c0 = arith.constant 0 : index
  %r = vector.gather %m[%c0] [%idx], %mask, %pt : memref<1000xf32>, vector<32xi32>, vector<32xi1>, vector<32xf32> into vector<32xf32>
  return %r : vector<32xf32>
}

// -----

// CHECK-LABEL: @scatter
// CHECK: vector.scatter
// PIPE-LABEL: @scatter
// PIPE: vector.scatter
func.func @scatter(%m: memref<1000xf32>, %idx: vector<32xi32>, %mask: vector<32xi1>, %v: vector<32xf32>) {
  %c0 = arith.constant 0 : index
  vector.scatter %m[%c0] [%idx], %mask, %v : memref<1000xf32>, vector<32xi32>, vector<32xi1>, vector<32xf32>
  return
}

// -----

// A transfer that is not along the last memref dimension.
// CHECK-LABEL: @read_transposed
// CHECK: vector.mask %{{.*}} { vector.transfer_read
// CHECK-NOT: memref.load
// PIPE-LABEL: @read_transposed
// PIPE: vector.mask %{{.*}} { vector.transfer_read
func.func @read_transposed(%m: memref<32x32xf32>, %n: index) -> vector<32xf32> {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.0 : f32
  %mask = vector.create_mask %n : vector<32xi1>
  %v = vector.mask %mask { vector.transfer_read %m[%c0, %c0], %pad {in_bounds = [true], permutation_map = affine_map<(d0, d1) -> (d0)>} : memref<32x32xf32>, vector<32xf32> } : vector<32xi1> -> vector<32xf32>
  return %v : vector<32xf32>
}

// -----

// Masks wider than 64 lanes, including their create_mask.
// CHECK-LABEL: @read_128
// CHECK: vector.create_mask %{{.*}} : vector<128xi1>
// CHECK: vector.mask %{{.*}} { vector.transfer_read
// PIPE-LABEL: @read_128
// PIPE: vector.create_mask %{{.*}} : vector<128xi1>
// PIPE: vector.mask %{{.*}} { vector.transfer_read
func.func @read_128(%m: memref<256xi8>, %i: index, %n: index) -> vector<128xi8> {
  %pad = arith.constant 0 : i8
  %mask = vector.create_mask %n : vector<128xi1>
  %v = vector.mask %mask { vector.transfer_read %m[%i], %pad {in_bounds = [true]} : memref<256xi8>, vector<128xi8> } : vector<128xi1> -> vector<128xi8>
  return %v : vector<128xi8>
}

// -----

// CHECK-LABEL: @read_tensor
// CHECK: vector.mask %{{.*}} { vector.transfer_read %{{.*}} : tensor<1000xf32>, vector<32xf32>
// PIPE-LABEL: @read_tensor
// PIPE: vector.mask %{{.*}} { vector.transfer_read %{{.*}} : tensor<1000xf32>, vector<32xf32>
func.func @read_tensor(%t: tensor<1000xf32>, %i: index, %n: index) -> vector<32xf32> {
  %pad = arith.constant 0.0 : f32
  %mask = vector.create_mask %n : vector<32xi1>
  %v = vector.mask %mask { vector.transfer_read %t[%i], %pad {in_bounds = [true]} : tensor<1000xf32>, vector<32xf32> } : vector<32xi1> -> vector<32xf32>
  return %v : vector<32xf32>
}

// -----

// CHECK-LABEL: @maskedload_2d
// CHECK: vector.maskedload
// PIPE-LABEL: @maskedload_2d
// PIPE: vector.maskedload
func.func @maskedload_2d(%m: memref<8x32xf32>, %mask: vector<2x32xi1>, %pt: vector<2x32xf32>) -> vector<2x32xf32> {
  %c0 = arith.constant 0 : index
  %v = vector.maskedload %m[%c0, %c0], %mask, %pt : memref<8x32xf32>, vector<2x32xi1>, vector<2x32xf32> into vector<2x32xf32>
  return %v : vector<2x32xf32>
}

// -----

// minnumf/maxnumf would need a NaN identity, which Peano cannot parse as a
// constant.
// CHECK-LABEL: @reduce_maxnumf
// CHECK: vector.mask %{{.*}} { vector.reduction <maxnumf>
// PIPE-LABEL: @reduce_maxnumf
// PIPE: vector.mask %{{.*}} { vector.reduction <maxnumf>
func.func @reduce_maxnumf(%v: vector<32xf32>, %n: index) -> f32 {
  %mask = vector.create_mask %n : vector<32xi1>
  %r = vector.mask %mask { vector.reduction <maxnumf>, %v : vector<32xf32> into f32 } : vector<32xi1> -> f32
  return %r : f32
}

// -----

// CHECK-LABEL: @reduce_minnumf
// CHECK: vector.mask %{{.*}} { vector.reduction <minnumf>
// PIPE-LABEL: @reduce_minnumf
// PIPE: vector.mask %{{.*}} { vector.reduction <minnumf>
func.func @reduce_minnumf(%v: vector<32xf32>, %n: index) -> f32 {
  %mask = vector.create_mask %n : vector<32xi1>
  %r = vector.mask %mask { vector.reduction <minnumf>, %v : vector<32xf32> into f32 } : vector<32xi1> -> f32
  return %r : f32
}

// -----

// CHECK-LABEL: @reduce_index
// CHECK: vector.mask %{{.*}} { vector.reduction <add>
// PIPE-LABEL: @reduce_index
// PIPE: vector.mask %{{.*}} { vector.reduction <add>
func.func @reduce_index(%v: vector<32xindex>, %n: index) -> index {
  %mask = vector.create_mask %n : vector<32xi1>
  %r = vector.mask %mask { vector.reduction <add>, %v : vector<32xindex> into index } : vector<32xi1> -> index
  return %r : index
}
