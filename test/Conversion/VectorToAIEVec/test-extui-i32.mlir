//===- test-extui-i32.mlir -------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt %s -split-input-file --convert-vector-to-aievec="aie-target=aie2" | FileCheck %s --check-prefixes=CHECK,AIE2
// RUN: aie-opt %s -split-input-file --convert-vector-to-aievec="aie-target=aie2p" | FileCheck %s --check-prefixes=CHECK,AIE2P

// A zero extension of i8 or i16 lanes to i32 is an unsigned ups.

// CHECK-LABEL: func.func @extui_v32i8_v32i32(
// CHECK-SAME: %[[IN:.*]]: vector<32xi8>
// CHECK: %[[UPS:.*]] = aievec.ups %[[IN]] {shift = 0 : i8, sign = 0 : i32} : vector<32xi8>, vector<32xi32>
// CHECK: %[[RES:.*]] = aievec.cast %[[UPS]] {isResAcc = false} : vector<32xi32>, vector<32xi32>
// CHECK: return %[[RES]]
func.func @extui_v32i8_v32i32(%in : vector<32xi8>) -> vector<32xi32> {
  %0 = arith.extui %in : vector<32xi8> to vector<32xi32>
  return %0 : vector<32xi32>
}

// -----

// CHECK-LABEL: func.func @extui_v32i16_v32i32(
// CHECK-SAME: %[[IN:.*]]: vector<32xi16>
// CHECK: %[[UPS:.*]] = aievec.ups %[[IN]] {shift = 0 : i8, sign = 0 : i32} : vector<32xi16>, vector<32xi32>
// CHECK: %[[RES:.*]] = aievec.cast %[[UPS]] {isResAcc = false} : vector<32xi32>, vector<32xi32>
// CHECK: return %[[RES]]
func.func @extui_v32i16_v32i32(%in : vector<32xi16>) -> vector<32xi32> {
  %0 = arith.extui %in : vector<32xi16> to vector<32xi32>
  return %0 : vector<32xi32>
}

// -----

// 16 and 64 lanes on AIE2P only.

// CHECK-LABEL: func.func @extui_v16i8_v16i32(
// AIE2: arith.extui
// AIE2-NOT: aievec.ups
// AIE2P: aievec.ups %{{.*}} {shift = 0 : i8, sign = 0 : i32} : vector<16xi8>, vector<16xi32>
// AIE2P-NOT: arith.extui
func.func @extui_v16i8_v16i32(%in : vector<16xi8>) -> vector<16xi32> {
  %0 = arith.extui %in : vector<16xi8> to vector<16xi32>
  return %0 : vector<16xi32>
}

// -----

// CHECK-LABEL: func.func @extui_v16i16_v16i32(
// AIE2: arith.extui
// AIE2-NOT: aievec.ups
// AIE2P: aievec.ups %{{.*}} {shift = 0 : i8, sign = 0 : i32} : vector<16xi16>, vector<16xi32>
// AIE2P-NOT: arith.extui
func.func @extui_v16i16_v16i32(%in : vector<16xi16>) -> vector<16xi32> {
  %0 = arith.extui %in : vector<16xi16> to vector<16xi32>
  return %0 : vector<16xi32>
}

// -----

// CHECK-LABEL: func.func @extui_v64i8_v64i32(
// AIE2: arith.extui
// AIE2-NOT: aievec.ups
// AIE2P: aievec.ups %{{.*}} {shift = 0 : i8, sign = 0 : i32} : vector<64xi8>, vector<64xi32>
// AIE2P-NOT: arith.extui
func.func @extui_v64i8_v64i32(%in : vector<64xi8>) -> vector<64xi32> {
  %0 = arith.extui %in : vector<64xi8> to vector<64xi32>
  return %0 : vector<64xi32>
}

// -----

// CHECK-LABEL: func.func @extui_v64i16_v64i32(
// AIE2: arith.extui
// AIE2-NOT: aievec.ups
// AIE2P: aievec.ups %{{.*}} {shift = 0 : i8, sign = 0 : i32} : vector<64xi16>, vector<64xi32>
// AIE2P-NOT: arith.extui
func.func @extui_v64i16_v64i32(%in : vector<64xi16>) -> vector<64xi32> {
  %0 = arith.extui %in : vector<64xi16> to vector<64xi32>
  return %0 : vector<64xi32>
}

// -----

// Other zero extensions are not ups: to i64,

// CHECK-LABEL: func.func @extui_v16i32_v16i64(
// CHECK-NOT: aievec.ups
// CHECK: arith.extui
func.func @extui_v16i32_v16i64(%in : vector<16xi32>) -> vector<16xi64> {
  %0 = arith.extui %in : vector<16xi32> to vector<16xi64>
  return %0 : vector<16xi64>
}

// -----

// of another lane count,

// CHECK-LABEL: func.func @extui_v8i8_v8i32(
// CHECK-NOT: aievec.ups
// CHECK: arith.extui
func.func @extui_v8i8_v8i32(%in : vector<8xi8>) -> vector<8xi32> {
  %0 = arith.extui %in : vector<8xi8> to vector<8xi32>
  return %0 : vector<8xi32>
}

// -----

// or of a scalar.

// CHECK-LABEL: func.func @extui_scalar(
// CHECK-NOT: aievec.ups
// CHECK: arith.extui
func.func @extui_scalar(%in : i8) -> i32 {
  %0 = arith.extui %in : i8 to i32
  return %0 : i32
}

// -----

// A sign extension stays a signed ups.

// CHECK-LABEL: func.func @extsi_v32i8_v32i32(
// CHECK: aievec.ups %{{.*}} {shift = 0 : i8} : vector<32xi8>, vector<32xi32>
func.func @extsi_v32i8_v32i32(%in : vector<32xi8>) -> vector<32xi32> {
  %0 = arith.extsi %in : vector<32xi8> to vector<32xi32>
  return %0 : vector<32xi32>
}
