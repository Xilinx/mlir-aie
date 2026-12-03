//===- test-f32-mul-f32-inputs.mlir ----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// f32 multiplies of f32 inputs become an f32 mul_elem, which the LLVM lowering
// emulates on the bf16 multiplier. AIE2P takes 16 and 32 lanes; AIE2 16.

// RUN: aie-opt %s -split-input-file --convert-vector-to-aievec="aie-target=aie2p" | FileCheck %s --check-prefixes=CHECK,AIE2P
// RUN: aie-opt %s -split-input-file --convert-vector-to-aievec="aie-target=aie2" | FileCheck %s --check-prefixes=CHECK,AIE2

// CHECK-LABEL: func @mulf_32
// CHECK-SAME: (%[[A:.*]]: vector<32xf32>, %[[B:.*]]: vector<32xf32>)
// AIE2P: %[[M:.*]] = aievec.mul_elem %[[A]], %[[B]] : vector<32xf32>, vector<32xf32>, vector<32xf32>
// AIE2P: %[[R:.*]] = aievec.cast %[[M]] {isResAcc = false} : vector<32xf32>, vector<32xf32>
// AIE2P: return %[[R]]
// AIE2: arith.mulf %[[A]], %[[B]] : vector<32xf32>
func.func @mulf_32(%a: vector<32xf32>, %b: vector<32xf32>) -> vector<32xf32> {
  %0 = arith.mulf %a, %b : vector<32xf32>
  return %0 : vector<32xf32>
}

// -----

// CHECK-LABEL: func @mulf_16
// CHECK-SAME: (%[[A:.*]]: vector<16xf32>, %[[B:.*]]: vector<16xf32>)
// CHECK: %[[M:.*]] = aievec.mul_elem %[[A]], %[[B]] : vector<16xf32>, vector<16xf32>, vector<16xf32>
// CHECK: aievec.cast %[[M]] {isResAcc = false} : vector<16xf32>, vector<16xf32>
func.func @mulf_16(%a: vector<16xf32>, %b: vector<16xf32>) -> vector<16xf32> {
  %0 = arith.mulf %a, %b : vector<16xf32>
  return %0 : vector<16xf32>
}

// -----

// A vector times a broadcast scalar.

// CHECK-LABEL: func @mulf_32_scalar
// CHECK-SAME: (%[[A:.*]]: vector<32xf32>, %[[S:.*]]: f32)
// AIE2P: aievec.broadcast_scalar %[[S]]
// AIE2P: aievec.mul_elem %[[A]], %{{.*}} : vector<32xf32>, vector<32xf32>, vector<32xf32>
func.func @mulf_32_scalar(%a: vector<32xf32>, %s: f32) -> vector<32xf32> {
  %v = vector.broadcast %s : f32 to vector<32xf32>
  %0 = arith.mulf %a, %v : vector<32xf32>
  return %0 : vector<32xf32>
}

// -----

// A widened bf16 times an f32: both are multiplied as f32.

// CHECK-LABEL: func @mulf_16_widened
// CHECK-SAME: (%[[A:.*]]: vector<16xbf16>, %[[S:.*]]: f32)
// CHECK: %[[UPS:.*]] = aievec.ups %[[A]] {{.*}} : vector<16xbf16>, vector<16xf32>
// CHECK: %[[AF:.*]] = aievec.cast %[[UPS]]
// CHECK: %[[SV:.*]] = aievec.broadcast_scalar %[[S]]
// CHECK: aievec.mul_elem %[[AF]], %[[SV]] : vector<16xf32>, vector<16xf32>, vector<16xf32>
func.func @mulf_16_widened(%a: vector<16xbf16>, %s: f32) -> vector<16xf32> {
  %e = arith.extf %a : vector<16xbf16> to vector<16xf32>
  %v = vector.broadcast %s : f32 to vector<16xf32>
  %0 = arith.mulf %e, %v : vector<16xf32>
  return %0 : vector<16xf32>
}

// -----

// CHECK-LABEL: func @mulf_32_widened
// CHECK-SAME: (%[[A:.*]]: vector<32xbf16>, %[[B:.*]]: vector<32xf32>)
// AIE2P: %[[UPS:.*]] = aievec.ups %[[A]] {{.*}} : vector<32xbf16>, vector<32xf32>
// AIE2P: %[[AF:.*]] = aievec.cast %[[UPS]]
// AIE2P: aievec.mul_elem %[[AF]], %[[B]] : vector<32xf32>, vector<32xf32>, vector<32xf32>
func.func @mulf_32_widened(%a: vector<32xbf16>, %b: vector<32xf32>) -> vector<32xf32> {
  %e = arith.extf %a : vector<32xbf16> to vector<32xf32>
  %0 = arith.mulf %e, %b : vector<32xf32>
  return %0 : vector<32xf32>
}

// -----

// 64 lanes is not emulated.

// CHECK-LABEL: func @mulf_64
// CHECK: arith.mulf {{.*}} : vector<64xf32>
// CHECK-NOT: aievec.mul_elem
func.func @mulf_64(%a: vector<64xf32>, %b: vector<64xf32>) -> vector<64xf32> {
  %0 = arith.mulf %a, %b : vector<64xf32>
  return %0 : vector<64xf32>
}
