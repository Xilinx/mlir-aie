//===- test-trunci-wraps.mlir ----------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt %s --convert-vector-to-aievec="aie-target=aie2" | FileCheck %s
// RUN: aie-opt %s --convert-vector-to-aievec="aie-target=aie2p" | FileCheck %s

// An arith.trunci wraps its lanes, also when the next op widens them again.

// CHECK-LABEL: func.func @trunci_extsi_i32_i16
// CHECK-SAME: %[[V:.*]]: vector<16xi32>
// CHECK: %[[ACC:.*]] = aievec.cast %[[V]] {isResAcc = true}
// CHECK: %[[SRS:.*]] = aievec.srs %[[ACC]], %{{.*}} : vector<16xi32>, i32, vector<16xi16>
// CHECK: %[[UPS:.*]] = aievec.ups %[[SRS]] {shift = 0 : i8} : vector<16xi16>, vector<16xi32>
// CHECK: %[[RES:.*]] = aievec.cast %[[UPS]] {isResAcc = false}
// CHECK: return %[[RES]]
func.func @trunci_extsi_i32_i16(%v: vector<16xi32>) -> vector<16xi32> {
  %narrow = arith.trunci %v : vector<16xi32> to vector<16xi16>
  %wide = arith.extsi %narrow : vector<16xi16> to vector<16xi32>
  return %wide : vector<16xi32>
}

// CHECK-LABEL: func.func @trunci_extsi_i32_i8
// CHECK: %[[SRS:.*]] = aievec.srs %{{.*}}, %{{.*}} : vector<32xi32>, i32, vector<32xi8>
// CHECK: aievec.ups %[[SRS]] {shift = 0 : i8} : vector<32xi8>, vector<32xi32>
func.func @trunci_extsi_i32_i8(%v: vector<32xi32>) -> vector<32xi32> {
  %narrow = arith.trunci %v : vector<32xi32> to vector<32xi8>
  %wide = arith.extsi %narrow : vector<32xi8> to vector<32xi32>
  return %wide : vector<32xi32>
}

// The i16 lanes go through an i32 accumulator both ways.

// CHECK-LABEL: func.func @trunci_extsi_i16_i8
// CHECK: %[[SRS:.*]] = aievec.srs %{{.*}}, %{{.*}} : vector<32xi32>, i32, vector<32xi8>
// CHECK: %[[UPS:.*]] = aievec.ups %[[SRS]] {shift = 0 : i8} : vector<32xi8>, vector<32xi32>
// CHECK: %[[RES:.*]] = aievec.srs %[[UPS]], %{{.*}} : vector<32xi32>, i32, vector<32xi16>
// CHECK: return %[[RES]]
func.func @trunci_extsi_i16_i8(%v: vector<32xi16>) -> vector<32xi16> {
  %narrow = arith.trunci %v : vector<32xi16> to vector<32xi8>
  %wide = arith.extsi %narrow : vector<32xi8> to vector<32xi16>
  return %wide : vector<32xi16>
}

// The conversion to bf16 widens its i16 lanes with an ups of its own.

// CHECK-LABEL: func.func @trunci_sitofp
// CHECK: %[[SRS:.*]] = aievec.srs %{{.*}}, %{{.*}} : vector<16xi32>, i32, vector<16xi16>
// CHECK: aievec.ups %[[SRS]] {shift = 0 : i8} : vector<16xi16>, vector<16xi32>
func.func @trunci_sitofp(%v: vector<16xi32>) -> vector<16xbf16> {
  %narrow = arith.trunci %v : vector<16xi32> to vector<16xi16>
  %fp = arith.sitofp %narrow : vector<16xi16> to vector<16xbf16>
  return %fp : vector<16xbf16>
}
