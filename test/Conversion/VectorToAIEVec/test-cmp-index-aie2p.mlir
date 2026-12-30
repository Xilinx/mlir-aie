//===- test-cmp-index-aie2p.mlir -------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt %s --convert-vector-to-aievec="aie-target=aie2p" | FileCheck %s

// Vectors of index (lane positions, from a vectorized linalg.index) have no
// AIE vector form: their ops are left as they are.

// CHECK-LABEL: func.func @cmpi_index
// CHECK: arith.remui %{{.*}} : vector<32xindex>
// CHECK: arith.cmpi ne, %{{.*}} : vector<32xindex>
// CHECK: arith.muli %{{.*}} : vector<32xindex>
// CHECK: arith.select %{{.*}} : vector<32xi1>, vector<32xindex>
func.func @cmpi_index(%i: vector<32xindex>, %j: vector<32xindex>) -> (vector<32xi1>, vector<32xindex>) {
  %c2 = arith.constant dense<2> : vector<32xindex>
  %c0 = arith.constant dense<0> : vector<32xindex>
  %r = arith.remui %i, %c2 : vector<32xindex>
  %c = arith.cmpi ne, %r, %c0 : vector<32xindex>
  %m = arith.muli %i, %j : vector<32xindex>
  %s = arith.select %c, %m, %j : vector<32xi1>, vector<32xindex>
  return %c, %s : vector<32xi1>, vector<32xindex>
}
