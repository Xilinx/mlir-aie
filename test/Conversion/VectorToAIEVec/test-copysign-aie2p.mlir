//===- test-copysign-aie2p.mlir --------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt %s --convert-vector-to-aievec=aie-target=aie2p -split-input-file | FileCheck %s

// math.copysign of f32 and bf16 vectors, as math.absf: the first operand's
// magnitude bits or'd with the second's sign bits (an asin's polynomial sets
// its sign this way; the backend has no vector copysign), on lanes of the
// other width than the elements', which LLVM does not fold back into a
// copysign: 16 bits for f32, the sign in the upper lane of each element.

// CHECK-LABEL: func.func @copysign_f32
// CHECK-DAG: %[[MAG:.*]] = arith.constant dense<[-1, 32767, -1, 32767,
// CHECK-DAG: %[[SGN:.*]] = arith.constant dense<[0, -32768, 0, -32768,
// CHECK-DAG: %[[A:.*]] = vector.bitcast %arg0 : vector<16xf32> to vector<32xi16>
// CHECK-DAG: %[[B:.*]] = vector.bitcast %arg1 : vector<16xf32> to vector<32xi16>
// CHECK-DAG: %[[M:.*]] = arith.andi %[[A]], %[[MAG]] : vector<32xi16>
// CHECK-DAG: %[[S:.*]] = arith.andi %[[B]], %[[SGN]] : vector<32xi16>
// CHECK: %[[R:.*]] = arith.ori %[[M]], %[[S]] : vector<32xi16>
// CHECK: vector.bitcast %[[R]] : vector<32xi16> to vector<16xf32>
// CHECK-NOT: math.copysign
func.func @copysign_f32(%a: vector<16xf32>, %b: vector<16xf32>) -> vector<16xf32> {
  %r = math.copysign %a, %b : vector<16xf32>
  return %r : vector<16xf32>
}

// -----

// bf16 on 32-bit lanes.
// CHECK-LABEL: func.func @copysign_bf16
// CHECK-DAG: arith.constant dense<2147450879> : vector<16xi32>
// CHECK-DAG: arith.constant dense<-2147450880> : vector<16xi32>
// CHECK: arith.ori %{{.*}}, %{{.*}} : vector<16xi32>
// CHECK-NOT: math.copysign
func.func @copysign_bf16(%a: vector<32xbf16>, %b: vector<32xbf16>) -> vector<32xbf16> {
  %r = math.copysign %a, %b : vector<32xbf16>
  return %r : vector<32xbf16>
}

// -----

// A scalar is left as it is.

// CHECK-LABEL: func.func @copysign_scalar
// CHECK: math.copysign
func.func @copysign_scalar(%a: f32, %b: f32) -> f32 {
  %r = math.copysign %a, %b : f32
  return %r : f32
}
