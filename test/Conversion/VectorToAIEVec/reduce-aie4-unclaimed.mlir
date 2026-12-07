// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// RUN: aie-opt %s --canonicalize-vector-for-aievec="aie-target=aie4" --convert-vector-to-aievec="aie-target=aie4" | FileCheck %s --implicit-check-not=aievec.aie4.reduce

// Reductions with no exact native form stay generic: NaN-ignoring minnumf
// and maxnumf (the native float min/max propagate NaNs), unsigned min/max
// (the native integer forms are signed), kinds with no reduce instruction,
// and shapes other than 32 lanes of i32, f32 or bf16.

// CHECK-LABEL: @reduce_minnumf_f32
// CHECK: vector.reduction <minnumf>
func.func @reduce_minnumf_f32(%a: vector<32xf32>) -> f32 {
  %0 = vector.reduction <minnumf>, %a : vector<32xf32> into f32
  return %0 : f32
}

// CHECK-LABEL: @reduce_maxnumf_f32
// CHECK: vector.reduction <maxnumf>
func.func @reduce_maxnumf_f32(%a: vector<32xf32>) -> f32 {
  %0 = vector.reduction <maxnumf>, %a : vector<32xf32> into f32
  return %0 : f32
}

// CHECK-LABEL: @reduce_maxnumf_bf16
// CHECK: vector.reduction <maxnumf>
func.func @reduce_maxnumf_bf16(%a: vector<32xbf16>) -> bf16 {
  %0 = vector.reduction <maxnumf>, %a : vector<32xbf16> into bf16
  return %0 : bf16
}

// CHECK-LABEL: @reduce_minui_i32
// CHECK: vector.reduction <minui>
func.func @reduce_minui_i32(%a: vector<32xi32>) -> i32 {
  %0 = vector.reduction <minui>, %a : vector<32xi32> into i32
  return %0 : i32
}

// CHECK-LABEL: @reduce_maxui_i32
// CHECK: vector.reduction <maxui>
func.func @reduce_maxui_i32(%a: vector<32xi32>) -> i32 {
  %0 = vector.reduction <maxui>, %a : vector<32xi32> into i32
  return %0 : i32
}

// CHECK-LABEL: @reduce_mul_i32
// CHECK: vector.reduction <mul>
func.func @reduce_mul_i32(%a: vector<32xi32>) -> i32 {
  %0 = vector.reduction <mul>, %a : vector<32xi32> into i32
  return %0 : i32
}

// CHECK-LABEL: @reduce_and_i32
// CHECK: vector.reduction <and>
func.func @reduce_and_i32(%a: vector<32xi32>) -> i32 {
  %0 = vector.reduction <and>, %a : vector<32xi32> into i32
  return %0 : i32
}

// CHECK-LABEL: @reduce_or_i32
// CHECK: vector.reduction <or>
func.func @reduce_or_i32(%a: vector<32xi32>) -> i32 {
  %0 = vector.reduction <or>, %a : vector<32xi32> into i32
  return %0 : i32
}

// CHECK-LABEL: @reduce_xor_i32
// CHECK: vector.reduction <xor>
func.func @reduce_xor_i32(%a: vector<32xi32>) -> i32 {
  %0 = vector.reduction <xor>, %a : vector<32xi32> into i32
  return %0 : i32
}

// CHECK-LABEL: @reduce_minsi_scalable
// CHECK: vector.reduction <minsi>
func.func @reduce_minsi_scalable(%a: vector<[32]xi32>) -> i32 {
  %0 = vector.reduction <minsi>, %a : vector<[32]xi32> into i32
  return %0 : i32
}

// CHECK-LABEL: @reduce_minsi_16xi32
// CHECK: vector.reduction <minsi>
func.func @reduce_minsi_16xi32(%a: vector<16xi32>) -> i32 {
  %0 = vector.reduction <minsi>, %a : vector<16xi32> into i32
  return %0 : i32
}

// CHECK-LABEL: @reduce_minsi_64xi16
// CHECK: vector.reduction <minsi>
func.func @reduce_minsi_64xi16(%a: vector<64xi16>) -> i16 {
  %0 = vector.reduction <minsi>, %a : vector<64xi16> into i16
  return %0 : i16
}

// CHECK-LABEL: @reduce_maximumf_16xbf16
// CHECK: vector.reduction <maximumf>
func.func @reduce_maximumf_16xbf16(%a: vector<16xbf16>) -> bf16 {
  %0 = vector.reduction <maximumf>, %a : vector<16xbf16> into bf16
  return %0 : bf16
}

// CHECK-LABEL: @reduce_maximumf_64xbf16
// CHECK: vector.reduction <maximumf>
func.func @reduce_maximumf_64xbf16(%a: vector<64xbf16>) -> bf16 {
  %0 = vector.reduction <maximumf>, %a : vector<64xbf16> into bf16
  return %0 : bf16
}

// CHECK-LABEL: @reduce_minimumf_16xf32
// CHECK: vector.reduction <minimumf>
func.func @reduce_minimumf_16xf32(%a: vector<16xf32>) -> f32 {
  %0 = vector.reduction <minimumf>, %a : vector<16xf32> into f32
  return %0 : f32
}
