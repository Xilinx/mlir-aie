//===- test-absf-aie2p.mlir ------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt %s --convert-vector-to-aievec=aie-target=aie2p -split-input-file | FileCheck %s

// math.absf of bf16 and f32 vectors clears the sign bits, with an and on
// 32-bit lanes (on 16-bit ones LLVM would fold it back into an fabs).

// CHECK-LABEL: func.func @absf_bf16
// CHECK-DAG: %[[M:.*]] = arith.constant dense<2147450879> : vector<16xi32>
// CHECK-DAG: %[[B:.*]] = vector.bitcast %{{.*}} : vector<32xbf16> to vector<16xi32>
// CHECK: %[[A:.*]] = arith.andi %[[B]], %[[M]] : vector<16xi32>
// CHECK: vector.bitcast %[[A]] : vector<16xi32> to vector<32xbf16>
// CHECK-NOT: math.absf
// CHECK-NOT: emitc
func.func @absf_bf16(%a: vector<32xbf16>) -> vector<32xbf16> {
  %r = math.absf %a : vector<32xbf16>
  return %r : vector<32xbf16>
}

// -----

// CHECK-LABEL: func.func @absf_bf16_half
// CHECK: arith.andi %{{.*}}, %{{.*}} : vector<8xi32>
// CHECK-NOT: math.absf
func.func @absf_bf16_half(%a: vector<16xbf16>) -> vector<16xbf16> {
  %r = math.absf %a : vector<16xbf16>
  return %r : vector<16xbf16>
}

// -----

// CHECK-LABEL: func.func @absf_f32
// CHECK: %[[M:.*]] = arith.constant dense<2147483647> : vector<32xi32>
// CHECK: arith.andi %{{.*}}, %[[M]] : vector<32xi32>
// CHECK-NOT: math.absf
// CHECK-NOT: emitc
func.func @absf_f32(%a: vector<32xf32>) -> vector<32xf32> {
  %r = math.absf %a : vector<32xf32>
  return %r : vector<32xf32>
}

// -----

// Scalars, and an odd number of bf16 lanes, are left alone.
// CHECK-LABEL: func.func @absf_left
// CHECK: math.absf %{{.*}} : f32
// CHECK: math.absf %{{.*}} : vector<3xbf16>
func.func @absf_left(%a: f32, %b: vector<3xbf16>) -> (f32, vector<3xbf16>) {
  %r = math.absf %a : f32
  %s = math.absf %b : vector<3xbf16>
  return %r, %s : f32, vector<3xbf16>
}
