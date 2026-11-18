//===- test-bf16-emulation-aie4.mlir - bf16 emulation is off on AIE4 -*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// bf16-emulation is a no-op on AIE4: f32 vector add/sub/mul are native and
// there is no bf16 vector adder, so demoting would only lose precision.

// RUN: aie-opt %s -split-input-file --canonicalize-vector-for-aievec="aie-target=aie4b bf16-emulation" | FileCheck %s

// The two ops with no bf16 vector form on AIE4.

// CHECK-LABEL: func @addf_stays_f32
// CHECK: arith.addf %{{.*}}, %{{.*}} : vector<32xf32>
// CHECK-NOT: arith.truncf
// CHECK-NOT: vector<32xbf16>
func.func @addf_stays_f32(%a: vector<32xf32>, %b: vector<32xf32>) -> vector<32xf32> {
  %0 = arith.addf %a, %b : vector<32xf32>
  return %0 : vector<32xf32>
}

// -----

// CHECK-LABEL: func @subf_stays_f32
// CHECK: arith.subf %{{.*}}, %{{.*}} : vector<32xf32>
// CHECK-NOT: vector<32xbf16>
func.func @subf_stays_f32(%a: vector<32xf32>, %b: vector<32xf32>) -> vector<32xf32> {
  %0 = arith.subf %a, %b : vector<32xf32>
  return %0 : vector<32xf32>
}

// -----

// Multiply has a bf16 form but is still left alone; the option is off for the
// whole target.

// CHECK-LABEL: func @mulf_stays_f32
// CHECK: arith.mulf %{{.*}}, %{{.*}} : vector<32xf32>
// CHECK-NOT: vector<32xbf16>
func.func @mulf_stays_f32(%a: vector<32xf32>, %b: vector<32xf32>) -> vector<32xf32> {
  %0 = arith.mulf %a, %b : vector<32xf32>
  return %0 : vector<32xf32>
}

// -----

// CHECK-LABEL: func @maxf_stays_f32
// CHECK: arith.maximumf %{{.*}}, %{{.*}} : vector<32xf32>
// CHECK-NOT: vector<32xbf16>
func.func @maxf_stays_f32(%a: vector<32xf32>, %b: vector<32xf32>) -> vector<32xf32> {
  %0 = arith.maximumf %a, %b : vector<32xf32>
  return %0 : vector<32xf32>
}

// -----

// Already-bf16 ops are untouched too.

// CHECK-LABEL: func @bf16_input_untouched
// CHECK: arith.mulf %{{.*}}, %{{.*}} : vector<32xbf16>
func.func @bf16_input_untouched(%a: vector<32xbf16>, %b: vector<32xbf16>) -> vector<32xbf16> {
  %0 = arith.mulf %a, %b : vector<32xbf16>
  return %0 : vector<32xbf16>
}
