//===- test-shrsi-floor.mlir -----------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt %s --convert-vector-to-aievec="aie-target=aie2p" -split-input-file | FileCheck %s
// RUN: aie-opt %s --convert-vector-to-aievec="aie-target=aie2" -split-input-file | FileCheck %s
// RUN: aie-opt %s --convert-vector-to-aievec="aie-target=aie2p" --convert-aievec-to-llvm="aie-target=aie2p" -split-input-file | FileCheck %s --check-prefix=LLVM
// RUN: aie-opt %s --convert-vector-to-aievec="aie-target=aie2" --convert-aievec-to-llvm="aie-target=aie2" -split-input-file | FileCheck %s --check-prefix=LLVM

// A vector arith.shrsi is an SRS of the upshifted input. SRS rounds by the
// core's rounding mode, so the bits the shift drops are cleared first and the
// result is the floor shrsi defines whatever that mode is.

// A constant splat shift.
// CHECK-LABEL: func.func @splat_i32
// CHECK-SAME: (%[[A:.*]]: vector<16xi32>)
// CHECK-DAG: %[[S:.*]] = arith.constant 3 : i32
// CHECK-DAG: %[[K:.*]] = arith.constant -8 : i32
// CHECK: %[[M:.*]] = aievec.broadcast_scalar %[[K]] : i32, vector<16xi32>
// CHECK: %[[C:.*]] = arith.andi %[[A]], %[[M]] : vector<16xi32>
// CHECK: %[[U:.*]] = aievec.ups %[[C]] {{.*}} : vector<16xi32>, vector<16xi64>
// CHECK: %[[R:.*]] = aievec.srs %[[U]], %[[S]] : vector<16xi64>, i32, vector<16xi32>
// CHECK: return %[[R]]
// CHECK-NOT: arith.shrsi
func.func @splat_i32(%a: vector<16xi32>) -> vector<16xi32> {
  %c = arith.constant dense<3> : vector<16xi32>
  %0 = arith.shrsi %a, %c : vector<16xi32>
  return %0 : vector<16xi32>
}

// -----

// A shift known only at run time, broadcast from a scalar.
// CHECK-LABEL: func.func @scalar_i32
// CHECK-SAME: (%[[A:.*]]: vector<16xi32>, %[[S:.*]]: i32)
// CHECK: %[[ONES:.*]] = arith.constant -1 : i32
// CHECK: %[[K:.*]] = arith.shli %[[ONES]], %[[S]] : i32
// CHECK: %[[M:.*]] = aievec.broadcast_scalar %[[K]] : i32, vector<16xi32>
// CHECK: %[[C:.*]] = arith.andi %[[A]], %[[M]] : vector<16xi32>
// CHECK: %[[U:.*]] = aievec.ups %[[C]] {{.*}} : vector<16xi32>, vector<16xi64>
// CHECK: aievec.srs %[[U]], %[[S]] : vector<16xi64>, i32, vector<16xi32>
// CHECK-NOT: arith.shrsi
func.func @scalar_i32(%a: vector<16xi32>, %s: i32) -> vector<16xi32> {
  %b = vector.broadcast %s : i32 to vector<16xi32>
  %0 = arith.shrsi %a, %b : vector<16xi32>
  return %0 : vector<16xi32>
}

// -----

// The SRS shift is i32 whatever the element width.
// CHECK-LABEL: func.func @splat_i16
// CHECK-SAME: (%[[A:.*]]: vector<32xi16>)
// CHECK-DAG: %[[S:.*]] = arith.constant 2 : i32
// CHECK: %[[C:.*]] = arith.andi %[[A]], %{{.*}} : vector<32xi16>
// CHECK: %[[U:.*]] = aievec.ups %[[C]] {{.*}} : vector<32xi16>, vector<32xi32>
// CHECK: aievec.srs %[[U]], %[[S]] : vector<32xi32>, i32, vector<32xi16>
// LLVM-LABEL: func.func @splat_i16
// LLVM-NOT: llvm.bitcast %{{.*}} : i16 to i32
// LLVM: "xllvm.intr.{{.*}}.v32.acc32.srs"(%{{.*}}, %{{.*}}, %{{.*}}) : (vector<{{.*}}>, i32, i32) -> vector<32xi16>
// CHECK-NOT: arith.shrsi
func.func @splat_i16(%a: vector<32xi16>) -> vector<32xi16> {
  %c = arith.constant dense<2> : vector<32xi16>
  %0 = arith.shrsi %a, %c : vector<32xi16>
  return %0 : vector<32xi16>
}

// -----

// 64 lanes of i8 shift as two halves of 32; the mask covers all 64.
// CHECK-LABEL: func.func @splat_i8
// CHECK-SAME: (%[[A:.*]]: vector<64xi8>)
// CHECK-DAG: %[[S:.*]] = arith.constant 1 : i32
// CHECK: %[[C:.*]] = arith.andi %[[A]], %{{.*}} : vector<64xi8>
// CHECK: aievec.ext %[[C]] {index = 0 : i8}
// CHECK: aievec.ext %[[C]] {index = 1 : i8}
// CHECK-COUNT-2: aievec.srs %{{.*}}, %[[S]] : vector<{{.*}}>, i32, vector<32xi8>
// CHECK: aievec.concat
// CHECK-NOT: arith.shrsi
// LLVM-LABEL: func.func @splat_i8
// LLVM-NOT: llvm.bitcast %{{.*}} : i8 to i32
// LLVM-COUNT-2: "xllvm.intr.{{.*}}.v32.acc32.srs"(%{{.*}}, %{{.*}}, %{{.*}}) : (vector<{{.*}}>, i32, i32) -> vector<32xi8>
func.func @splat_i8(%a: vector<64xi8>) -> vector<64xi8> {
  %c = arith.constant dense<1> : vector<64xi8>
  %0 = arith.shrsi %a, %c : vector<64xi8>
  return %0 : vector<64xi8>
}
