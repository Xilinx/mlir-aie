//===- test-shrui.mlir -----------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt %s --convert-vector-to-aievec="aie-target=aie2p" -split-input-file | FileCheck %s
// RUN: aie-opt %s --convert-vector-to-aievec="aie-target=aie2" -split-input-file | FileCheck %s
// RUN: aie-opt %s --convert-vector-to-aievec="aie-target=aie2p" --convert-aievec-to-llvm="aie-target=aie2p" -split-input-file | FileCheck %s --check-prefix=LLVM
// RUN: aie-opt %s --convert-vector-to-aievec="aie-target=aie" -split-input-file | FileCheck %s --check-prefix=AIE1

// A vector arith.shrui by a constant is the arith.shrsi of the input with the
// bits the sign fills cleared: the arithmetic shift's SRS, then a mask of the
// low w - s bits. (The exponent of a float, taken from its bits: AIE2P has no
// vector logical shift.)

// CHECK-LABEL: func.func @exponent_bits
// CHECK-SAME: (%[[A:.*]]: vector<16xi32>)
// CHECK-DAG: %[[MASK:.*]] = arith.constant dense<511> : vector<16xi32>
// CHECK: %[[U:.*]] = aievec.ups {{.*}} : vector<16xi32>, vector<16xi64>
// CHECK: %[[R:.*]] = aievec.srs %[[U]], {{.*}} : vector<16xi64>, i32, vector<16xi32>
// CHECK: %[[M:.*]] = arith.andi %[[R]], %[[MASK]] : vector<16xi32>
// CHECK: return %[[M]]
// CHECK-NOT: arith.shrui
// LLVM-LABEL: func.func @exponent_bits
// LLVM: xllvm.intr.aie2p.acc64.v16.I512.ups
// LLVM: xllvm.intr.aie2p.I512.v16.acc64.srs
// LLVM-NOT: arith.shrui
// AIE1 has no lowering of it: it is left as it is.
// AIE1-LABEL: func.func @exponent_bits
// AIE1: arith.shrui
func.func @exponent_bits(%a: vector<16xi32>) -> vector<16xi32> {
  %c = arith.constant dense<23> : vector<16xi32>
  %0 = arith.shrui %a, %c : vector<16xi32>
  return %0 : vector<16xi32>
}

// -----

// A shift that is not a constant splat is left as it is.

// CHECK-LABEL: func.func @shift_not_constant
// CHECK: arith.shrui
// LLVM-LABEL: func.func @shift_not_constant
func.func @shift_not_constant(%a: vector<16xi32>, %s: vector<16xi32>) -> vector<16xi32> {
  %0 = arith.shrui %a, %s : vector<16xi32>
  return %0 : vector<16xi32>
}

// -----

// Nor is a shift of i64 lanes: UPS has no accumulator to widen them into.

// CHECK-LABEL: func.func @lanes_i64
// CHECK: arith.shrui
// LLVM-LABEL: func.func @lanes_i64
func.func @lanes_i64(%a: vector<8xi64>) -> vector<8xi64> {
  %c = arith.constant dense<40> : vector<8xi64>
  %0 = arith.shrui %a, %c : vector<8xi64>
  return %0 : vector<8xi64>
}
