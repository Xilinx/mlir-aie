// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// RUN: aie-opt %s --convert-vector-to-aievec="aie-target=aie4 aie4-flush-subnormals" -split-input-file | FileCheck %s
// RUN: aie-opt %s --convert-vector-to-aievec="aie-target=aie4" -split-input-file | FileCheck %s --check-prefix=KEEP

// With afn and aie4-flush-subnormals, erf(x) ~= tanh(x * (a + b * x^2)), the
// argument formed in f32. Without either, erf stays generic: the native
// multiplies would read a subnormal x as zero.
// KEEP-NOT: aievec

// CHECK-LABEL: @erf_f32
// CHECK-SAME: (%[[X:.*]]: vector<32xf32>)
// CHECK-DAG: %[[A:.*]] = arith.constant dense<1.12837923> : vector<32xf32>
// CHECK-DAG: %[[B:.*]] = arith.constant dense<0.100910924> : vector<32xf32>
// CHECK: %[[X2:.*]] = aievec.aie4.mul_ewise_f32 %[[X]], %[[X]] : vector<32xf32>
// CHECK: %[[P:.*]] = aievec.aie4.mac_ewise_f32 %[[X2]], %[[B]], %[[A]] : vector<32xf32>
// CHECK: %[[ARG:.*]] = aievec.aie4.mul_ewise_f32 %[[X]], %[[P]] : vector<32xf32>
// CHECK: %[[T:.*]] = aievec.aie4.tanh %[[ARG]] : vector<32xf32>, vector<32xbf16>
// CHECK: %[[R:.*]] = aievec.aie4.conv_bf16_f32 %[[T]] : vector<32xbf16>, vector<32xf32>
// CHECK: return %[[R]] : vector<32xf32>
// KEEP-LABEL: @erf_f32
// KEEP: math.erf %{{.*}} fastmath<afn> : vector<32xf32>
func.func @erf_f32(%x: vector<32xf32>) -> vector<32xf32> {
  %0 = math.erf %x fastmath<afn> : vector<32xf32>
  return %0 : vector<32xf32>
}

// -----

// CHECK-LABEL: @erf_bf16
// CHECK-SAME: (%[[X:.*]]: vector<32xbf16>)
// CHECK: %[[W:.*]] = aievec.aie4.conv_bf16_f32 %[[X]] : vector<32xbf16>, vector<32xf32>
// CHECK: aievec.aie4.mul_ewise_f32 %[[W]], %[[W]] : vector<32xf32>
// CHECK: %[[T:.*]] = aievec.aie4.tanh %{{.*}} : vector<32xf32>, vector<32xbf16>
// CHECK: return %[[T]] : vector<32xbf16>
func.func @erf_bf16(%x: vector<32xbf16>) -> vector<32xbf16> {
  %0 = math.erf %x fastmath<afn> : vector<32xbf16>
  return %0 : vector<32xbf16>
}

// -----

// Wider vectors split into 32-lane chunks.
// CHECK-LABEL: @erf_f32_64
// CHECK-COUNT-2: aievec.aie4.tanh
func.func @erf_f32_64(%x: vector<64xf32>) -> vector<64xf32> {
  %0 = math.erf %x fastmath<afn> : vector<64xf32>
  return %0 : vector<64xf32>
}

// -----

// CHECK-LABEL: @erf_strict
// CHECK-NOT: aievec
// CHECK: math.erf %{{.*}} : vector<32xf32>
func.func @erf_strict(%x: vector<32xf32>) -> vector<32xf32> {
  %0 = math.erf %x : vector<32xf32>
  return %0 : vector<32xf32>
}
