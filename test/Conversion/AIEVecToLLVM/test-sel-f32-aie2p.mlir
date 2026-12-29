//===- test-sel-f32-aie2p.mlir -------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt %s -split-input-file --convert-aievec-to-llvm="aie-target=aie2p" | FileCheck %s

// A select of 16 f32 lanes is the 32-bit select on their bits, flattened
// first when the vector has more than one dimension.

// CHECK-LABEL: func.func @sel_v16f32
// CHECK-SAME: (%[[A:.*]]: vector<16xf32>, %[[B:.*]]: vector<16xf32>, %[[M:.*]]: ui32)
// CHECK-DAG: %[[AI:.*]] = llvm.bitcast %[[A]] : vector<16xf32> to vector<16xi32>
// CHECK-DAG: %[[BI:.*]] = llvm.bitcast %[[B]] : vector<16xf32> to vector<16xi32>
// CHECK: %[[S:.*]] = "xllvm.intr.aie2p.vsel32"(%[[AI]], %[[BI]], %{{.*}}) : (vector<16xi32>, vector<16xi32>, i32) -> vector<16xi32>
// CHECK: %[[R:.*]] = llvm.bitcast %[[S]] : vector<16xi32> to vector<16xf32>
// CHECK: return %[[R]] : vector<16xf32>
func.func @sel_v16f32(%a: vector<16xf32>, %b: vector<16xf32>, %m: ui32) -> vector<16xf32> {
  %0 = aievec.sel %a, %b, %m : vector<16xf32>, vector<16xf32>, ui32, vector<16xf32>
  return %0 : vector<16xf32>
}

// -----

// CHECK-LABEL: func.func @sel_v2x8f32
// CHECK: vector.shape_cast %{{.*}} : vector<2x8xf32> to vector<16xf32>
// CHECK: llvm.bitcast %{{.*}} : vector<16xf32> to vector<16xi32>
// CHECK: "xllvm.intr.aie2p.vsel32"
// CHECK: llvm.bitcast %{{.*}} : vector<16xi32> to vector<16xf32>
// CHECK: %[[R:.*]] = vector.shape_cast %{{.*}} : vector<16xf32> to vector<2x8xf32>
// CHECK: return %[[R]] : vector<2x8xf32>
func.func @sel_v2x8f32(%a: vector<2x8xf32>, %b: vector<2x8xf32>, %m: ui32) -> vector<2x8xf32> {
  %0 = aievec.sel %a, %b, %m : vector<2x8xf32>, vector<2x8xf32>, ui32, vector<2x8xf32>
  return %0 : vector<2x8xf32>
}
