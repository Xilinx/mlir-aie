//===- test-mulf-aie2p.mlir -------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt %s -split-input-file --convert-vector-to-aievec="aie-target=aie2p" | FileCheck %s

// 32 f32 lanes that do not hold bf16 values: one f32 mul_elem.
// CHECK-LABEL: func.func @mulf_f32
// CHECK-SAME: (%[[A:.*]]: vector<32xf32>, %[[B:.*]]: vector<32xf32>)
// CHECK: %[[M:.*]] = aievec.mul_elem %[[A]], %[[B]] : vector<32xf32>, vector<32xf32>, vector<32xf32>
// CHECK: %[[R:.*]] = aievec.cast %[[M]] {isResAcc = false} : vector<32xf32>, vector<32xf32>
// CHECK: return %[[R]]
func.func @mulf_f32(%a: vector<32xf32>, %b: vector<32xf32>) -> vector<32xf32> {
  %0 = arith.mulf %a, %b : vector<32xf32>
  return %0 : vector<32xf32>
}

// -----

// Only one operand holds bf16 values: the other is split into three bf16
// parts by srs and msc, and four bf16 products are added: the bf16 operand's
// rest (zero, or NaN where it is infinite) times the first part, then the
// operand times the third, second and first parts. These are the bits of the
// f32 mul_elem, whose nine products include six signed zeros here.
// CHECK-LABEL: func.func @mulf_f32_one_bf16
// CHECK-SAME: (%[[A:.*]]: vector<32xf32>, %[[B:.*]]: vector<32xbf16>)
// CHECK-DAG: %[[ONE:.*]] = arith.constant dense<1.000000e+00> : vector<32xbf16>
// CHECK-DAG: %[[S:.*]] = arith.constant 0 : i32
// CHECK: %[[BW:.*]] = aievec.ups %[[B]]
// CHECK: %[[BF:.*]] = aievec.cast %[[BW]] {isResAcc = false}
// CHECK: %[[HI:.*]] = aievec.srs %[[A]], %[[S]] : vector<32xf32>, i32, vector<32xbf16>
// CHECK: %[[R1:.*]] = aievec.mac_elem %[[HI]], %[[ONE]], %[[A]] {fmsub = true}
// CHECK: %[[MID:.*]] = aievec.srs %[[R1]], %[[S]]
// CHECK: %[[R2:.*]] = aievec.mac_elem %[[MID]], %[[ONE]], %[[R1]] {fmsub = true}
// CHECK: %[[LO:.*]] = aievec.srs %[[R2]], %[[S]]
// CHECK: %[[BR:.*]] = aievec.mac_elem %[[B]], %[[ONE]], %[[BF]] {fmsub = true}
// CHECK: %[[BRB:.*]] = aievec.srs %[[BR]], %[[S]]
// CHECK: %[[P0:.*]] = aievec.mul_elem %[[BRB]], %[[HI]] : vector<32xbf16>, vector<32xbf16>, vector<32xf32>
// CHECK: %[[P1:.*]] = aievec.mul_elem %[[B]], %[[LO]]
// CHECK: %[[S1:.*]] = aievec.add_elem %[[P0]], %[[P1]] : vector<32xf32>
// CHECK: %[[P2:.*]] = aievec.mul_elem %[[B]], %[[MID]]
// CHECK: %[[S2:.*]] = aievec.add_elem %[[S1]], %[[P2]]
// CHECK: %[[P3:.*]] = aievec.mul_elem %[[B]], %[[HI]]
// CHECK: %[[S3:.*]] = aievec.add_elem %[[S2]], %[[P3]]
// CHECK: %[[R:.*]] = aievec.cast %[[S3]] {isResAcc = false}
// CHECK-NOT: aievec.mul_elem {{.*}} : vector<32xf32>, vector<32xf32>
// CHECK: return %[[R]]
func.func @mulf_f32_one_bf16(%a: vector<32xf32>, %b: vector<32xbf16>) -> vector<32xf32> {
  %0 = arith.extf %b : vector<32xbf16> to vector<32xf32>
  %1 = arith.mulf %a, %0 : vector<32xf32>
  return %1 : vector<32xf32>
}

// -----

// The same for a constant exact in bf16, on the left.
// CHECK-LABEL: func.func @mulf_f32_exact_constant
// CHECK-COUNT-4: aievec.mul_elem {{.*}} : vector<32xbf16>, vector<32xbf16>, vector<32xf32>
// CHECK-NOT: aievec.mul_elem
func.func @mulf_f32_exact_constant(%a: vector<32xf32>) -> vector<32xf32> {
  %c = arith.constant dense<0.125> : vector<32xf32>
  %0 = arith.mulf %c, %a : vector<32xf32>
  return %0 : vector<32xf32>
}

// -----

// 32 bf16 lanes: a multiply into f32 and an srs by 0 back to bf16.
// CHECK-LABEL: func.func @mulf_bf16
// CHECK-SAME: (%[[A:.*]]: vector<32xbf16>, %[[B:.*]]: vector<32xbf16>)
// CHECK: %[[S:.*]] = arith.constant 0 : i32
// CHECK: %[[M:.*]] = aievec.mul_elem %[[A]], %[[B]] : vector<32xbf16>, vector<32xbf16>, vector<32xf32>
// CHECK: %[[R:.*]] = aievec.srs %[[M]], %[[S]] : vector<32xf32>, i32, vector<32xbf16>
// CHECK: return %[[R]]
func.func @mulf_bf16(%a: vector<32xbf16>, %b: vector<32xbf16>) -> vector<32xbf16> {
  %0 = arith.mulf %a, %b : vector<32xbf16>
  return %0 : vector<32xbf16>
}

// -----

// An f32 multiply feeding an add is not fused into it: still the f32
// multiply, then the add.
// CHECK-LABEL: func.func @mulf_f32_into_add
// CHECK-NOT: arith.mulf
// CHECK: aievec.mul_elem {{.*}} : vector<32xf32>, vector<32xf32>, vector<32xf32>
// CHECK: aievec.add_elem
func.func @mulf_f32_into_add(%a: vector<32xf32>, %b: vector<32xf32>, %c: vector<32xf32>) -> vector<32xf32> {
  %0 = arith.mulf %a, %b : vector<32xf32>
  %1 = arith.addf %0, %c : vector<32xf32>
  return %1 : vector<32xf32>
}

// -----

// Scalable vectors: left alone.
// CHECK-LABEL: func.func @mulf_f32_scalable
// CHECK-NOT: aievec.mul_elem
// CHECK: arith.mulf {{.*}} : vector<[32]xf32>
func.func @mulf_f32_scalable(%a: vector<[32]xf32>, %b: vector<[32]xf32>) -> vector<[32]xf32> {
  %0 = arith.mulf %a, %b : vector<[32]xf32>
  return %0 : vector<[32]xf32>
}

// -----

// 16 f32 lanes, one a widened bf16: the same, at 16 lanes.
// CHECK-LABEL: func.func @mulf_f32_16_one_bf16
// CHECK-SAME: (%[[A:.*]]: vector<16xbf16>, %[[S:.*]]: f32)
// CHECK: %[[SV:.*]] = aievec.broadcast_scalar %[[S]]
// CHECK: aievec.srs %[[SV]], %{{.*}} : vector<16xf32>, i32, vector<16xbf16>
// CHECK-COUNT-4: aievec.mul_elem {{.*}} : vector<16xbf16>, vector<16xbf16>, vector<16xf32>
// CHECK-NOT: aievec.mul_elem
func.func @mulf_f32_16_one_bf16(%a: vector<16xbf16>, %s: f32) -> vector<16xf32> {
  %0 = arith.extf %a : vector<16xbf16> to vector<16xf32>
  %1 = vector.broadcast %s : f32 to vector<16xf32>
  %2 = arith.mulf %0, %1 : vector<16xf32>
  return %2 : vector<16xf32>
}

// -----

// Neither operand holds bf16 values at 16 lanes: one f32 mul_elem.
// CHECK-LABEL: func.func @mulf_f32_16
// CHECK: aievec.mul_elem {{.*}} : vector<16xf32>, vector<16xf32>, vector<16xf32>
func.func @mulf_f32_16(%a: vector<16xf32>, %b: vector<16xf32>) -> vector<16xf32> {
  %0 = arith.mulf %a, %b : vector<16xf32>
  return %0 : vector<16xf32>
}
