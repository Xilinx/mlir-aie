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
// CHECK: %[[R:.*]] = aievec.srs %[[U]], %[[S]] {exact} : vector<16xi64>, i32, vector<16xi32>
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
// CHECK: aievec.srs %[[U]], %[[S]] {exact} : vector<16xi64>, i32, vector<16xi32>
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
// CHECK: aievec.srs %[[U]], %[[S]] {exact} : vector<32xi32>, i32, vector<32xi16>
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
// CHECK-COUNT-2: aievec.srs %{{.*}}, %[[S]] {exact} : vector<{{.*}}>, i32, vector<32xi8>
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

// -----

// A shift and trunci become one SRS, which also needs the dropped bits cleared.
// CHECK-LABEL: func.func @shift_trunc_i32_i16
// CHECK-SAME: (%[[A:.*]]: vector<16xi32>)
// CHECK-DAG: %[[S:.*]] = arith.constant 3 : i32
// CHECK-DAG: %[[K:.*]] = arith.constant -8 : i32
// CHECK: %[[M:.*]] = aievec.broadcast_scalar %[[K]] : i32, vector<16xi32>
// CHECK: %[[C:.*]] = arith.andi %[[A]], %[[M]] : vector<16xi32>
// CHECK: %[[U:.*]] = aievec.cast %[[C]] {isResAcc = true}
// CHECK: aievec.srs %[[U]], %[[S]] {exact} : vector<16xi32>, i32, vector<16xi16>
// CHECK-NOT: arith.shrsi
func.func @shift_trunc_i32_i16(%a: vector<16xi32>) -> vector<16xi16> {
  %c = arith.constant dense<3> : vector<16xi32>
  %0 = arith.shrsi %a, %c : vector<16xi32>
  %1 = arith.trunci %0 : vector<16xi32> to vector<16xi16>
  return %1 : vector<16xi16>
}

// -----

// The same with a clamp, on 1024 bits: the mask is built for all 32 lanes.
// CHECK-LABEL: func.func @shift_clamp_trunc_v32i32
// CHECK-SAME: (%[[A:.*]]: vector<32xi32>)
// CHECK-DAG: %[[K:.*]] = arith.constant -4 : i32
// CHECK: %[[M:.*]] = aievec.broadcast_scalar %[[K]] : i32, vector<16xi32>
// CHECK: %[[M2:.*]] = aievec.concat %[[M]], %[[M]] : vector<16xi32>, vector<32xi32>
// CHECK: %[[C:.*]] = arith.andi %[[A]], %[[M2]] : vector<32xi32>
// CHECK: %[[U:.*]] = aievec.cast %[[C]] {isResAcc = true}
// CHECK: aievec.srs %[[U]], %{{.*}}vector<32xi32>, i32, vector<32xi16>
// CHECK-NOT: arith.shrsi
func.func @shift_clamp_trunc_v32i32(%a: vector<32xi32>) -> vector<32xi16> {
  %c = arith.constant dense<2> : vector<32xi32>
  %lo = arith.constant dense<-32768> : vector<32xi32>
  %hi = arith.constant dense<32767> : vector<32xi32>
  %0 = arith.shrsi %a, %c : vector<32xi32>
  %1 = arith.maxsi %0, %lo : vector<32xi32>
  %2 = arith.minsi %1, %hi : vector<32xi32>
  %3 = arith.trunci %2 : vector<32xi32> to vector<32xi16>
  return %3 : vector<32xi16>
}

// -----

// The scalar form clears the bits before broadcasting the value.
// CHECK-LABEL: func.func @scalar_shift_trunc
// CHECK-SAME: (%[[A:.*]]: i32)
// CHECK-DAG: %[[K:.*]] = arith.constant -16 : i32
// CHECK: %[[C:.*]] = arith.andi %[[A]], %[[K]] : i32
// CHECK: aievec.broadcast_scalar %[[C]] : i32, vector<16xi32>
// CHECK: aievec.srs
func.func @scalar_shift_trunc(%a: i32) -> i8 {
  %c = arith.constant 4 : i32
  %0 = arith.shrsi %a, %c : i32
  %1 = arith.trunci %0 : i32 to i8
  return %1 : i8
}

// -----

// i64 lanes are wider than the i32 shift and have no broadcast: the mask is a
// constant, applied to the vector as i32 lanes. A shift of 40 clears the low
// half of each lane and the low 8 bits of the high half.
// CHECK-LABEL: func.func @shift_trunc_i64_i32
// CHECK-SAME: (%[[A:.*]]: vector<16xi64>)
// CHECK-DAG: %[[K:.*]] = arith.constant dense<[0, -256, 0, -256, 0, -256, 0, -256, 0, -256, 0, -256, 0, -256, 0, -256, 0, -256, 0, -256, 0, -256, 0, -256, 0, -256, 0, -256, 0, -256, 0, -256]> : vector<32xi32>
// CHECK-DAG: %[[S:.*]] = arith.constant 40 : i32
// CHECK: %[[B:.*]] = vector.bitcast %[[A]] : vector<16xi64> to vector<32xi32>
// CHECK: %[[M:.*]] = arith.andi %[[B]], %[[K]] : vector<32xi32>
// CHECK: %[[C:.*]] = vector.bitcast %[[M]] : vector<32xi32> to vector<16xi64>
// CHECK: %[[U:.*]] = aievec.cast %[[C]] {isResAcc = true}
// CHECK: aievec.srs %[[U]], %[[S]] {exact} : vector<16xi64>, i32, vector<16xi32>
// CHECK-NOT: arith.shrsi
func.func @shift_trunc_i64_i32(%a: vector<16xi64>) -> vector<16xi32> {
  %c = arith.constant dense<40> : vector<16xi64>
  %0 = arith.shrsi %a, %c : vector<16xi64>
  %1 = arith.trunci %0 : vector<16xi64> to vector<16xi32>
  return %1 : vector<16xi32>
}

// -----

// A shift below 32 keeps the high half of each i64 lane whole.
// CHECK-LABEL: func.func @shift_trunc_i64_i32_low
// CHECK-SAME: (%[[A:.*]]: vector<16xi64>)
// CHECK-DAG: %[[K:.*]] = arith.constant dense<[-8, -1, -8, -1, -8, -1, -8, -1, -8, -1, -8, -1, -8, -1, -8, -1, -8, -1, -8, -1, -8, -1, -8, -1, -8, -1, -8, -1, -8, -1, -8, -1]> : vector<32xi32>
// CHECK: %[[B:.*]] = vector.bitcast %[[A]] : vector<16xi64> to vector<32xi32>
// CHECK: %[[M:.*]] = arith.andi %[[B]], %[[K]] : vector<32xi32>
// CHECK: %[[C:.*]] = vector.bitcast %[[M]] : vector<32xi32> to vector<16xi64>
// CHECK: %[[U:.*]] = aievec.cast %[[C]] {isResAcc = true}
// CHECK: aievec.srs %[[U]], %{{.*}} : vector<16xi64>, i32, vector<16xi32>
// CHECK-NOT: arith.shrsi
func.func @shift_trunc_i64_i32_low(%a: vector<16xi64>) -> vector<16xi32> {
  %c = arith.constant dense<3> : vector<16xi64>
  %0 = arith.shrsi %a, %c : vector<16xi64>
  %1 = arith.trunci %0 : vector<16xi64> to vector<16xi32>
  return %1 : vector<16xi32>
}
