// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// A masked contraction is not an MMAC matmul and stays generic; an all-true
// mask folds away and the contraction converts.
//
// RUN: aie-opt %s --lower-vector-to-aievec="aie-target=aie4" | FileCheck %s
// RUN: aie-opt %s --convert-vector-to-aievec="aie-target=aie4" | FileCheck %s

// CHECK-LABEL: func.func @masked_stays_generic(
// CHECK-SAME: %{{.*}}: vector<4x64xi32>, %[[M:.*]]: vector<4x64x64xi1>)
// CHECK-NOT: aievec.aie4.matmul
// CHECK: vector.mask %[[M]] { vector.contract
// CHECK-NOT: aievec.aie4.matmul
// CHECK: return
func.func @masked_stays_generic(%a: vector<4x64xi8>, %b: vector<64x64xi8>, %c: vector<4x64xi32>, %m: vector<4x64x64xi1>) -> vector<4x64xi32> {
  %aw = arith.extsi %a : vector<4x64xi8> to vector<4x64xi32>
  %bw = arith.extsi %b : vector<64x64xi8> to vector<64x64xi32>
  %r = vector.mask %m { vector.contract {indexing_maps = [
                          affine_map<(m, n, k) -> (m, k)>, affine_map<(m, n, k) -> (k, n)>, affine_map<(m, n, k) -> (m, n)>],
                        iterator_types = ["parallel", "parallel", "reduction"],
                        kind = #vector.kind<add>}
       %aw, %bw, %c : vector<4x64xi32>, vector<64x64xi32> into vector<4x64xi32> } : vector<4x64x64xi1> -> vector<4x64xi32>
  return %r : vector<4x64xi32>
}

// CHECK-LABEL: func.func @all_true_mask(
// CHECK-SAME: %[[A:.*]]: vector<4x64xi8>, %[[B:.*]]: vector<64x64xi8>, %[[C:.*]]: vector<4x64xi32>)
// CHECK-NOT: vector.mask
// CHECK: aievec.aie4.matmul %[[A]], %[[B]], %[[C]] {lhs_signed = true, rhs_signed = true}
// CHECK-NOT: vector.contract
func.func @all_true_mask(%a: vector<4x64xi8>, %b: vector<64x64xi8>, %c: vector<4x64xi32>) -> vector<4x64xi32> {
  %m = vector.constant_mask [4, 64, 64] : vector<4x64x64xi1>
  %aw = arith.extsi %a : vector<4x64xi8> to vector<4x64xi32>
  %bw = arith.extsi %b : vector<64x64xi8> to vector<64x64xi32>
  %r = vector.mask %m { vector.contract {indexing_maps = [
                          affine_map<(m, n, k) -> (m, k)>, affine_map<(m, n, k) -> (k, n)>, affine_map<(m, n, k) -> (m, n)>],
                        iterator_types = ["parallel", "parallel", "reduction"],
                        kind = #vector.kind<add>}
       %aw, %bw, %c : vector<4x64xi32>, vector<64x64xi32> into vector<4x64xi32> } : vector<4x64x64xi1> -> vector<4x64xi32>
  return %r : vector<4x64xi32>
}
