//===- test-f32-mul-bf16-inputs.mlir ----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// f32 multiplies and fmas whose inputs hold bf16 values. AIE2P lowers 32 lanes
// (and a 64-lane multiply) in one op; AIE2 in two 16-lane halves.

// RUN: aie-opt %s -split-input-file --convert-vector-to-aievec="aie-target=aie2p" | FileCheck %s --check-prefixes=CHECK,AIE2P
// RUN: aie-opt %s -split-input-file --convert-vector-to-aievec="aie-target=aie2" | FileCheck %s --check-prefixes=CHECK,AIE2

// CHECK-LABEL: func @mulf_32
// CHECK-SAME: (%[[A:.*]]: vector<32xbf16>, %[[B:.*]]: vector<32xbf16>)
// AIE2P: %[[M:.*]] = aievec.mul_elem %[[A]], %[[B]] : vector<32xbf16>, vector<32xbf16>, vector<32xf32>
// AIE2P: %[[R:.*]] = aievec.cast %[[M]] {isResAcc = false} : vector<32xf32>, vector<32xf32>
// AIE2P: return %[[R]]
// AIE2-COUNT-2: aievec.mul_elem {{.*}} : vector<16xbf16>, vector<16xbf16>, vector<16xf32>
// AIE2: aievec.concat {{.*}} : vector<16xf32>, vector<32xf32>
func.func @mulf_32(%a: vector<32xbf16>, %b: vector<32xbf16>) -> vector<32xf32> {
  %0 = arith.extf %a : vector<32xbf16> to vector<32xf32>
  %1 = arith.extf %b : vector<32xbf16> to vector<32xf32>
  %2 = arith.mulf %0, %1 : vector<32xf32>
  return %2 : vector<32xf32>
}

// -----

// 64 lanes: one op on AIE2P, left alone on AIE2.
// CHECK-LABEL: func @mulf_64
// AIE2P: aievec.mul_elem {{.*}} : vector<64xbf16>, vector<64xbf16>, vector<64xf32>
// AIE2P-NOT: aievec.concat
// AIE2-NOT: aievec.mul_elem
// AIE2: arith.mulf {{.*}} : vector<64xf32>
func.func @mulf_64(%a: vector<64xbf16>, %b: vector<64xbf16>) -> vector<64xf32> {
  %0 = arith.extf %a : vector<64xbf16> to vector<64xf32>
  %1 = arith.extf %b : vector<64xbf16> to vector<64xf32>
  %2 = arith.mulf %0, %1 : vector<64xf32>
  return %2 : vector<64xf32>
}

// -----

// CHECK-LABEL: func @fma_32
// CHECK-SAME: (%[[A:.*]]: vector<32xbf16>, %[[B:.*]]: vector<32xbf16>, %[[C:.*]]: vector<32xf32>)
// AIE2P: %[[R:.*]] = aievec.mac_elem %[[A]], %[[B]], %[[C]] : vector<32xbf16>, vector<32xbf16>, vector<32xf32>
// AIE2P: return %[[R]]
// AIE2-COUNT-2: aievec.mac_elem {{.*}} : vector<16xbf16>, vector<16xbf16>, vector<16xf32>
// AIE2: aievec.concat {{.*}} : vector<16xf32>, vector<32xf32>
func.func @fma_32(%a: vector<32xbf16>, %b: vector<32xbf16>, %c: vector<32xf32>) -> vector<32xf32> {
  %0 = arith.extf %a : vector<32xbf16> to vector<32xf32>
  %1 = arith.extf %b : vector<32xbf16> to vector<32xf32>
  %2 = vector.fma %0, %1, %c : vector<32xf32>
  return %2 : vector<32xf32>
}

// -----

// A constant that is exact in bf16 is narrowed where it is used.
// CHECK-LABEL: func @mulf_16_constant
// CHECK-SAME: (%[[A:.*]]: vector<16xbf16>)
// CHECK-DAG: %[[C:.*]] = arith.constant dense<5.000000e-01> : vector<16xf32>
// CHECK-DAG: %[[S:.*]] = aievec.srs %[[C]], %{{.*}} : vector<16xf32>, i32, vector<16xbf16>
// CHECK: aievec.mul_elem %[[A]], %[[S]] : vector<16xbf16>, vector<16xbf16>, vector<16xf32>
func.func @mulf_16_constant(%a: vector<16xbf16>) -> vector<16xf32> {
  %c = arith.constant dense<0.5> : vector<16xf32>
  %0 = arith.extf %a : vector<16xbf16> to vector<16xf32>
  %1 = arith.mulf %0, %c : vector<16xf32>
  return %1 : vector<16xf32>
}

// -----

// CHECK-LABEL: func @fma_32_constant
// CHECK-DAG: %[[C:.*]] = arith.constant dense<2.500000e-01> : vector<32xf32>
// CHECK-DAG: %[[S:.*]] = aievec.srs %[[C]], %{{.*}} : vector<32xf32>, i32, vector<32xbf16>
// AIE2P: aievec.mac_elem %{{.*}}, %[[S]], %{{.*}} : vector<32xbf16>, vector<32xbf16>, vector<32xf32>
// AIE2-COUNT-2: aievec.mac_elem
func.func @fma_32_constant(%a: vector<32xbf16>, %acc: vector<32xf32>) -> vector<32xf32> {
  %c = arith.constant dense<0.25> : vector<32xf32>
  %0 = arith.extf %a : vector<32xbf16> to vector<32xf32>
  %1 = vector.fma %0, %c, %acc : vector<32xf32>
  return %1 : vector<32xf32>
}

// -----

// A constant that is not exact in bf16 is not a bf16 input: AIE2P takes the
// f32 product of the other, bf16, operand (four bf16 multiplies), AIE2 leaves
// the multiply as it is.
// CHECK-LABEL: func @mulf_32_inexact_constant
// AIE2P-NOT: aievec.mul_elem {{.*}} : vector<32xf32>, vector<32xf32>
// AIE2P-COUNT-4: aievec.mul_elem {{.*}} : vector<32xbf16>, vector<32xbf16>, vector<32xf32>
// AIE2-NOT: aievec.mul_elem
// AIE2: arith.mulf {{.*}} : vector<32xf32>
func.func @mulf_32_inexact_constant(%a: vector<32xbf16>) -> vector<32xf32> {
  %c = arith.constant dense<0.797884> : vector<32xf32>
  %0 = arith.extf %a : vector<32xbf16> to vector<32xf32>
  %1 = arith.mulf %0, %c : vector<32xf32>
  return %1 : vector<32xf32>
}

// -----

// A multiply with bf16 inputs feeding an add, both allowing contraction: on
// AIE2P one MAC, on AIE2 the multiply on its own.
// CHECK-LABEL: func @mulf_32_into_add
// AIE2P: aievec.mac_elem {{.*}} : vector<32xbf16>, vector<32xbf16>, vector<32xf32>
// AIE2-COUNT-2: aievec.mul_elem {{.*}} : vector<16xbf16>, vector<16xbf16>, vector<16xf32>
// CHECK-NOT: arith.mulf
func.func @mulf_32_into_add(%a: vector<32xbf16>, %b: vector<32xbf16>, %c: vector<32xf32>) -> vector<32xf32> {
  %0 = arith.extf %a : vector<32xbf16> to vector<32xf32>
  %1 = arith.extf %b : vector<32xbf16> to vector<32xf32>
  %2 = arith.mulf %0, %1 fastmath<contract> : vector<32xf32>
  %3 = arith.addf %2, %c fastmath<contract> : vector<32xf32>
  return %3 : vector<32xf32>
}

// -----

// Without contraction allowed the two stay apart: the fused result can differ
// where the product overflows or underflows.
// CHECK-LABEL: func @mulf_32_into_add_strict
// AIE2P: aievec.mul_elem {{.*}} : vector<32xbf16>, vector<32xbf16>, vector<32xf32>
// AIE2P-NOT: aievec.mac_elem
func.func @mulf_32_into_add_strict(%a: vector<32xbf16>, %b: vector<32xbf16>, %c: vector<32xf32>) -> vector<32xf32> {
  %0 = arith.extf %a : vector<32xbf16> to vector<32xf32>
  %1 = arith.extf %b : vector<32xbf16> to vector<32xf32>
  %2 = arith.mulf %0, %1 : vector<32xf32>
  %3 = arith.addf %2, %c : vector<32xf32>
  return %3 : vector<32xf32>
}

// -----

// A multiply whose product has another use stays a multiply.
// CHECK-LABEL: func @mulf_32_into_add_and_out
// AIE2P: aievec.mul_elem {{.*}} : vector<32xbf16>, vector<32xbf16>, vector<32xf32>
// AIE2P-NOT: aievec.mac_elem
// CHECK-NOT: arith.mulf
func.func @mulf_32_into_add_and_out(%a: vector<32xbf16>, %b: vector<32xbf16>, %c: vector<32xf32>) -> (vector<32xf32>, vector<32xf32>) {
  %0 = arith.extf %a : vector<32xbf16> to vector<32xf32>
  %1 = arith.extf %b : vector<32xbf16> to vector<32xf32>
  %2 = arith.mulf %0, %1 fastmath<contract> : vector<32xf32>
  %3 = arith.addf %2, %c fastmath<contract> : vector<32xf32>
  return %2, %3 : vector<32xf32>, vector<32xf32>
}

// -----

// math.fma is lhs * rhs + acc too, the same op on AIE2P; AIE2 leaves it.
// CHECK-LABEL: func @math_fma_32
// CHECK-SAME: (%[[A:.*]]: vector<32xbf16>, %[[B:.*]]: vector<32xbf16>, %[[C:.*]]: vector<32xf32>)
// AIE2P: %[[R:.*]] = aievec.mac_elem %[[A]], %[[B]], %[[C]] : vector<32xbf16>, vector<32xbf16>, vector<32xf32>
// AIE2P: return %[[R]]
// AIE2: math.fma {{.*}} : vector<32xf32>
func.func @math_fma_32(%a: vector<32xbf16>, %b: vector<32xbf16>, %c: vector<32xf32>) -> vector<32xf32> {
  %0 = arith.extf %a : vector<32xbf16> to vector<32xf32>
  %1 = arith.extf %b : vector<32xbf16> to vector<32xf32>
  %2 = math.fma %0, %1, %c : vector<32xf32>
  return %2 : vector<32xf32>
}

// -----

// A 64-lane multiply with bf16 inputs feeding an add is one AIE2P MAC as
// well (64 bf16 lanes into the 2048-bit accumulator).
// CHECK-LABEL: func @mulf_64_into_add
// CHECK-SAME: (%[[A:.*]]: vector<64xbf16>, %[[B:.*]]: vector<64xbf16>, %[[C:.*]]: vector<64xf32>)
// AIE2P-NOT: aievec.mul_elem
// AIE2P: %[[R:.*]] = aievec.mac_elem %[[A]], %[[B]], %[[C]] : vector<64xbf16>, vector<64xbf16>, vector<64xf32>
// AIE2P: return %[[R]]
func.func @mulf_64_into_add(%a: vector<64xbf16>, %b: vector<64xbf16>, %c: vector<64xf32>) -> vector<64xf32> {
  %0 = arith.extf %a : vector<64xbf16> to vector<64xf32>
  %1 = arith.extf %b : vector<64xbf16> to vector<64xf32>
  %2 = arith.mulf %0, %1 fastmath<contract> : vector<64xf32>
  %3 = arith.addf %2, %c fastmath<contract> : vector<64xf32>
  return %3 : vector<64xf32>
}

// -----

// CHECK-LABEL: func @math_fma_64
// CHECK-SAME: (%[[A:.*]]: vector<64xbf16>, %[[B:.*]]: vector<64xbf16>, %[[C:.*]]: vector<64xf32>)
// AIE2P: %[[R:.*]] = aievec.mac_elem %[[A]], %[[B]], %[[C]] : vector<64xbf16>, vector<64xbf16>, vector<64xf32>
// AIE2P: return %[[R]]
// AIE2: math.fma {{.*}} : vector<64xf32>
func.func @math_fma_64(%a: vector<64xbf16>, %b: vector<64xbf16>, %c: vector<64xf32>) -> vector<64xf32> {
  %0 = arith.extf %a : vector<64xbf16> to vector<64xf32>
  %1 = arith.extf %b : vector<64xbf16> to vector<64xf32>
  %2 = math.fma %0, %1, %c : vector<64xf32>
  return %2 : vector<64xf32>
}

// -----

// A multiplicand that does not hold bf16 values: left alone.
// CHECK-LABEL: func @math_fma_32_f32_input
// CHECK-NOT: aievec.mac_elem
// CHECK: math.fma {{.*}} : vector<32xf32>
func.func @math_fma_32_f32_input(%a: vector<32xf32>, %b: vector<32xbf16>, %c: vector<32xf32>) -> vector<32xf32> {
  %1 = arith.extf %b : vector<32xbf16> to vector<32xf32>
  %2 = math.fma %a, %1, %c : vector<32xf32>
  return %2 : vector<32xf32>
}

// -----

// 16 lanes: not one AIE2P op; left alone.
// CHECK-LABEL: func @math_fma_16
// AIE2P-NOT: aievec.mac_elem
// AIE2P: math.fma {{.*}} : vector<16xf32>
func.func @math_fma_16(%a: vector<16xbf16>, %b: vector<16xbf16>, %c: vector<16xf32>) -> vector<16xf32> {
  %0 = arith.extf %a : vector<16xbf16> to vector<16xf32>
  %1 = arith.extf %b : vector<16xbf16> to vector<16xf32>
  %2 = math.fma %0, %1, %c : vector<16xf32>
  return %2 : vector<16xf32>
}

// -----

// Scalable vectors: left alone.
// CHECK-LABEL: func @math_fma_scalable
// CHECK-NOT: aievec.mac_elem
// CHECK: math.fma {{.*}} : vector<[32]xf32>
func.func @math_fma_scalable(%a: vector<[32]xbf16>, %b: vector<[32]xbf16>, %c: vector<[32]xf32>) -> vector<[32]xf32> {
  %0 = arith.extf %a : vector<[32]xbf16> to vector<[32]xf32>
  %1 = arith.extf %b : vector<[32]xbf16> to vector<[32]xf32>
  %2 = math.fma %0, %1, %c : vector<[32]xf32>
  return %2 : vector<[32]xf32>
}
