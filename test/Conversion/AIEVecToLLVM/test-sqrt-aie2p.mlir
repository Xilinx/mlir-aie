//===- test-sqrt-aie2p.mlir ----------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt %s -split-input-file --convert-aievec-to-llvm="aie-target=aie2p" | FileCheck %s

// An f32 square root is the AIE2P sqrtf instruction, per element of a vector.

// CHECK-LABEL: @scalar_f32_sqrt
// CHECK-SAME: %[[ARG0:.*]]: f32
func.func @scalar_f32_sqrt(%arg0 : f32) -> f32 {
  // CHECK: %[[RES:.*]] = "xllvm.intr.aie2p.sqrtf"(%[[ARG0]]) : (f32) -> f32
  // CHECK: return %[[RES]] : f32
  %0 = math.sqrt %arg0 : f32
  return %0 : f32
}

// -----

// CHECK-LABEL: @vector_2xf32_sqrt
// CHECK-SAME: %[[ARG0:.*]]: vector<2xf32>
func.func @vector_2xf32_sqrt(%arg0 : vector<2xf32>) -> vector<2xf32> {
  // CHECK: %[[POISON:.*]] = llvm.mlir.poison : vector<2xf32>
  // CHECK: %[[C0:.*]] = llvm.mlir.constant(0 : i64) : i64
  // CHECK: %[[E0:.*]] = llvm.extractelement %[[ARG0]][%[[C0]] : i64] : vector<2xf32>
  // CHECK: %[[S0:.*]] = "xllvm.intr.aie2p.sqrtf"(%[[E0]]) : (f32) -> f32
  // CHECK: %[[V0:.*]] = llvm.insertelement %[[S0]], %[[POISON]][%[[C0]] : i64] : vector<2xf32>
  // CHECK: %[[C1:.*]] = llvm.mlir.constant(1 : i64) : i64
  // CHECK: %[[E1:.*]] = llvm.extractelement %[[ARG0]][%[[C1]] : i64] : vector<2xf32>
  // CHECK: %[[S1:.*]] = "xllvm.intr.aie2p.sqrtf"(%[[E1]]) : (f32) -> f32
  // CHECK: %[[V1:.*]] = llvm.insertelement %[[S1]], %[[V0]][%[[C1]] : i64] : vector<2xf32>
  // CHECK: return %[[V1]] : vector<2xf32>
  %0 = math.sqrt %arg0 : vector<2xf32>
  return %0 : vector<2xf32>
}

// -----

// Other element types are left alone.

// CHECK-LABEL: @scalar_f64_sqrt
func.func @scalar_f64_sqrt(%arg0 : f64) -> f64 {
  // CHECK: math.sqrt %{{.*}} : f64
  %0 = math.sqrt %arg0 : f64
  return %0 : f64
}

// -----

// Only fixed rank-1 vectors are taken element by element.

// CHECK-LABEL: @vector_2x2xf32_sqrt
func.func @vector_2x2xf32_sqrt(%arg0 : vector<2x2xf32>, %arg1 : vector<[4]xf32>)
    -> (vector<2x2xf32>, vector<[4]xf32>) {
  // CHECK-NOT: xllvm.intr.aie2p.sqrtf
  // CHECK: math.sqrt %{{.*}} : vector<2x2xf32>
  // CHECK: math.sqrt %{{.*}} : vector<[4]xf32>
  %0 = math.sqrt %arg0 : vector<2x2xf32>
  %1 = math.sqrt %arg1 : vector<[4]xf32>
  return %0, %1 : vector<2x2xf32>, vector<[4]xf32>
}
