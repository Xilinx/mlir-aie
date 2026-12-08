//===- test-bf16-chain-rounding.mlir ---------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt %s --convert-vector-to-aievec="aie-target=aie2" | FileCheck %s
// RUN: aie-opt %s --convert-vector-to-aievec="aie-target=aie2p" | FileCheck %s

// A bf16 result consumed by another op is rounded to bf16 first, even when
// the consumer reads it back into the accumulator.

// CHECK-LABEL: func.func @mul_then_extf
// CHECK-SAME: %[[A:.*]]: vector<16xbf16>
// CHECK: %[[MUL:.*]] = aievec.mul_elem %[[A]], %[[A]]
// CHECK: %[[SRS:.*]] = aievec.srs %[[MUL]], %{{.*}} : vector<16xf32>, i32, vector<16xbf16>
// CHECK: %[[UPS:.*]] = aievec.ups %[[SRS]]
// CHECK: aievec.add_elem %[[UPS]],
func.func @mul_then_extf(%a: vector<16xbf16>, %acc: vector<16xf32>) -> vector<16xf32> {
  %m = arith.mulf %a, %a : vector<16xbf16>
  %e = arith.extf %m : vector<16xbf16> to vector<16xf32>
  %s = arith.addf %acc, %e : vector<16xf32>
  return %s : vector<16xf32>
}

// CHECK-LABEL: func.func @sub_then_add
// CHECK: %[[SUB:.*]] = aievec.sub_elem
// CHECK: %[[SRS:.*]] = aievec.srs %[[SUB]], %{{.*}} : vector<16xf32>, i32, vector<16xbf16>
// CHECK: %[[UPS:.*]] = aievec.ups %[[SRS]]
// CHECK: aievec.add_elem %[[UPS]],
func.func @sub_then_add(%a: vector<16xbf16>, %b: vector<16xbf16>, %c: vector<16xbf16>) -> vector<16xbf16> {
  %d = arith.subf %a, %b : vector<16xbf16>
  %s = arith.addf %d, %c : vector<16xbf16>
  return %s : vector<16xbf16>
}

// Widened operands multiply exactly into the accumulator, with nothing to round.

// CHECK-LABEL: func.func @extf_then_mul
// CHECK-SAME: %[[A:.*]]: vector<16xbf16>
// CHECK: %[[MUL:.*]] = aievec.mul_elem %[[A]], %[[A]]
// CHECK-NOT: aievec.srs
// CHECK: aievec.add_elem
func.func @extf_then_mul(%a: vector<16xbf16>, %acc: vector<16xf32>) -> vector<16xf32> {
  %e = arith.extf %a : vector<16xbf16> to vector<16xf32>
  %m = arith.mulf %e, %e : vector<16xf32>
  %s = arith.addf %acc, %m : vector<16xf32>
  return %s : vector<16xf32>
}
