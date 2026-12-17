//===- broadcast-lane-aie2p.mlir --------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt %s -split-input-file --convert-aievec-to-llvm="aie-target=aie2p" | FileCheck %s
// RUN: aie-opt %s -split-input-file --convert-vector-to-aievec="aie-target=aie2p" --convert-aievec-to-llvm="aie-target=aie2p" | FileCheck %s --check-prefix=VEC

// One lane broadcast to every lane is a splat shufflevector.
// CHECK-LABEL: func @lane5
// CHECK-SAME: %[[V:.*]]: vector<32xbf16>
// CHECK: llvm.shufflevector %[[V]], %[[V]] [5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5] : vector<32xbf16>
func.func @lane5(%v: vector<32xbf16>) -> vector<32xbf16> {
  %0 = aievec.broadcast %v {idx = 5 : i8} : vector<32xbf16>, vector<32xbf16>
  return %0 : vector<32xbf16>
}

// -----

// CHECK-LABEL: func @lane15_f32
// CHECK: llvm.shufflevector %{{.*}}, %{{.*}} [15, 15, {{.*}}, 15] : vector<16xf32>
func.func @lane15_f32(%v: vector<16xf32>) -> vector<16xf32> {
  %0 = aievec.broadcast %v {idx = 15 : i8} : vector<16xf32>, vector<16xf32>
  return %0 : vector<16xf32>
}

// -----

// An element of a vector broadcast in vector form takes the same path.
// VEC-LABEL: func @extract_broadcast
// VEC: llvm.shufflevector %{{.*}}, %{{.*}} [7, 7, {{.*}}, 7] : vector<32xbf16>
// VEC-NOT: aievec.broadcast
func.func @extract_broadcast(%v: vector<32xbf16>) -> vector<32xbf16> {
  %e = vector.extract %v[7] : bf16 from vector<32xbf16>
  %b = vector.broadcast %e : bf16 to vector<32xbf16>
  return %b : vector<32xbf16>
}
