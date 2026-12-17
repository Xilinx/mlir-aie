//===- test-srs-clamp-unshifted.mlir -----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt %s -split-input-file --convert-vector-to-aievec="aie-target=aie2p" | FileCheck %s

// A clamp to the destination's signed range and a trunci, without a shift:
// one saturating srs by 0.
// CHECK-LABEL: func.func @clamp_trunc(
// CHECK-SAME: %[[X:.*]]: vector<32xi32>
// CHECK-NOT: arith.maxsi
// CHECK-NOT: arith.minsi
// CHECK: %[[Z:.*]] = arith.constant 0 : i32
// CHECK: %[[ACC:.*]] = aievec.cast %[[X]] {isResAcc = true} : vector<32xi32>, vector<32xi32>
// CHECK: %[[SRS:.*]] = aievec.srs %[[ACC]], %[[Z]] {saturate} : vector<32xi32>, i32, vector<32xi16>
// CHECK: return %[[SRS]]
func.func @clamp_trunc(%x: vector<32xi32>) -> vector<32xi16> {
  %lo = arith.constant dense<-32768> : vector<32xi32>
  %hi = arith.constant dense<32767> : vector<32xi32>
  %a = arith.maxsi %x, %lo : vector<32xi32>
  %b = arith.minsi %a, %hi : vector<32xi32>
  %t = arith.trunci %b : vector<32xi32> to vector<32xi16>
  return %t : vector<32xi16>
}

// -----

// A left shift of a value widened from the destination type, clamped back
// to it: an ups that shifts, then a saturating srs by 0.
// CHECK-LABEL: func.func @shift_left_clamp_trunc(
// CHECK-SAME: %[[X:.*]]: vector<32xi16>
// CHECK-NOT: arith.shli
// CHECK: %[[Z:.*]] = arith.constant 0 : i32
// CHECK: %[[UPS:.*]] = aievec.ups %[[X]] {shift = 7 : i8} : vector<32xi16>, vector<32xi32>
// CHECK: %[[SRS:.*]] = aievec.srs %[[UPS]], %[[Z]] {saturate} : vector<32xi32>, i32, vector<32xi16>
// CHECK: return %[[SRS]]
func.func @shift_left_clamp_trunc(%x: vector<32xi16>) -> vector<32xi16> {
  %w = arith.extsi %x : vector<32xi16> to vector<32xi32>
  %k = arith.constant dense<7> : vector<32xi32>
  %s = arith.shli %w, %k : vector<32xi32>
  %lo = arith.constant dense<-32768> : vector<32xi32>
  %hi = arith.constant dense<32767> : vector<32xi32>
  %a = arith.maxsi %s, %lo : vector<32xi32>
  %b = arith.minsi %a, %hi : vector<32xi32>
  %t = arith.trunci %b : vector<32xi32> to vector<32xi16>
  return %t : vector<32xi16>
}

// -----

// A clamp narrower than the destination's range is not the srs's saturation:
// the clamp stays.
// CHECK-LABEL: func.func @narrow_clamp_trunc(
// CHECK: arith.maxsi
// CHECK: arith.minsi
func.func @narrow_clamp_trunc(%x: vector<32xi32>) -> vector<32xi16> {
  %lo = arith.constant dense<-128> : vector<32xi32>
  %hi = arith.constant dense<127> : vector<32xi32>
  %a = arith.maxsi %x, %lo : vector<32xi32>
  %b = arith.minsi %a, %hi : vector<32xi32>
  %t = arith.trunci %b : vector<32xi32> to vector<32xi16>
  return %t : vector<32xi16>
}

// -----

// A left shift that can overflow the wide type wraps there, unlike an ups:
// the chain stays.
// CHECK-LABEL: func.func @wide_shift_left_clamp_trunc(
// CHECK: arith.shli
// CHECK: arith.maxsi
// CHECK: arith.minsi
func.func @wide_shift_left_clamp_trunc(%x: vector<32xi16>) -> vector<32xi16> {
  %w = arith.extsi %x : vector<32xi16> to vector<32xi32>
  %k = arith.constant dense<17> : vector<32xi32>
  %s = arith.shli %w, %k : vector<32xi32>
  %lo = arith.constant dense<-32768> : vector<32xi32>
  %hi = arith.constant dense<32767> : vector<32xi32>
  %a = arith.maxsi %s, %lo : vector<32xi32>
  %b = arith.minsi %a, %hi : vector<32xi32>
  %t = arith.trunci %b : vector<32xi32> to vector<32xi16>
  return %t : vector<32xi16>
}

// -----

// A wide type narrower than 32 bits has no accumulator: the chain stays.
// CHECK-LABEL: func.func @narrow_wide_shift_left_clamp_trunc(
// CHECK: arith.shli
// CHECK-NOT: aievec.ups {{.*}} {shift = 3 : i8}
func.func @narrow_wide_shift_left_clamp_trunc(%x: vector<32xi8>) -> vector<32xi8> {
  %w = arith.extsi %x : vector<32xi8> to vector<32xi16>
  %k = arith.constant dense<3> : vector<32xi16>
  %s = arith.shli %w, %k : vector<32xi16>
  %lo = arith.constant dense<-128> : vector<32xi16>
  %hi = arith.constant dense<127> : vector<32xi16>
  %a = arith.maxsi %s, %lo : vector<32xi16>
  %b = arith.minsi %a, %hi : vector<32xi16>
  %t = arith.trunci %b : vector<32xi16> to vector<32xi8>
  return %t : vector<32xi8>
}
