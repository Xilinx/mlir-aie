//===- test-index-vectors-aie2p.mlir -------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt %s --convert-vector-to-aievec="aie-target=aie2p" | FileCheck %s
// RUN: aie-opt %s --convert-vector-to-aievec="aie-target=aie2" | FileCheck %s --check-prefix=AIE2

// The column indices of a vectorized linalg.index: a broadcast of an index is
// left to the LLVM lowering, which gives index its width, and so is the add
// of a fixed-length vector.step, which becomes a constant (llvm.stepvector,
// which it would otherwise be, does not legalize on the cores).

// CHECK-LABEL: func.func @column_mask
// CHECK-SAME: (%[[OFF:.*]]: index, %[[N:.*]]: vector<16xi32>)
// CHECK-DAG: %[[STEP:.*]] = arith.constant dense<[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]> : vector<16xindex>
// CHECK-DAG: %[[B:.*]] = vector.broadcast %[[OFF]] : index to vector<16xindex>
// CHECK: %[[COLS:.*]] = arith.addi %[[B]], %[[STEP]] : vector<16xindex>
// CHECK: arith.index_cast %[[COLS]] : vector<16xindex> to vector<16xi32>
// CHECK-NOT: vector.step
// AIE2-LABEL: func.func @column_mask
// AIE2: vector.broadcast %{{.*}} : index to vector<16xindex>
func.func @column_mask(%off: index, %n: vector<16xi32>) -> vector<16xi1> {
  %step = vector.step : vector<16xindex>
  %b = vector.broadcast %off : index to vector<16xindex>
  %cols = arith.addi %b, %step : vector<16xindex>
  %c = arith.index_cast %cols : vector<16xindex> to vector<16xi32>
  %m = arith.cmpi slt, %c, %n : vector<16xi32>
  return %m : vector<16xi1>
}
