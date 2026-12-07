//===- test-srs-rounding-mode.mlir -----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// The roundingmode of an arith op is carried onto the SRS that rounds its
// result.

// RUN: aie-opt %s -split-input-file --convert-vector-to-aievec="aie-target=aie2p" | FileCheck %s
// RUN: aie-opt %s -split-input-file --convert-vector-to-aievec="aie-target=aie2" | FileCheck %s

// CHECK-LABEL: func @truncf
// CHECK: aievec.srs {{.*}} {roundingmode = 1 : i32} : vector<16xf32>, i32, vector<16xbf16>
func.func @truncf(%x: vector<16xf32>) -> vector<16xbf16> {
  %0 = arith.truncf %x downward : vector<16xf32> to vector<16xbf16>
  return %0 : vector<16xbf16>
}

// -----

// CHECK-LABEL: func @mulf_bf16
// CHECK: aievec.mul_elem
// CHECK: aievec.srs {{.*}} {roundingmode = 1 : i32}
func.func @mulf_bf16(%a: vector<16xbf16>, %b: vector<16xbf16>) -> vector<16xbf16> {
  %0 = arith.mulf %a, %b downward : vector<16xbf16>
  return %0 : vector<16xbf16>
}

// -----

// CHECK-LABEL: func @addf_bf16
// CHECK: aievec.srs {{.*}} {roundingmode = 2 : i32}
func.func @addf_bf16(%a: vector<16xbf16>, %b: vector<16xbf16>) -> vector<16xbf16> {
  %0 = arith.addf %a, %b upward : vector<16xbf16>
  return %0 : vector<16xbf16>
}

// -----

// Each half of a split op carries it.
// CHECK-LABEL: func @mulf_bf16_32
// CHECK-NOT: aievec.srs {{[^{]*}}:
// CHECK: aievec.srs {{.*}} {roundingmode = 3 : i32}
// CHECK-NOT: aievec.srs {{[^{]*}}:
func.func @mulf_bf16_32(%a: vector<32xbf16>, %b: vector<32xbf16>) -> vector<32xbf16> {
  %0 = arith.mulf %a, %b toward_zero : vector<32xbf16>
  return %0 : vector<32xbf16>
}

// -----

// Without a roundingmode the SRS has none.
// CHECK-LABEL: func @truncf_default
// CHECK: aievec.srs
// CHECK-NOT: roundingmode
func.func @truncf_default(%x: vector<16xf32>) -> vector<16xbf16> {
  %0 = arith.truncf %x : vector<16xf32> to vector<16xbf16>
  return %0 : vector<16xbf16>
}
