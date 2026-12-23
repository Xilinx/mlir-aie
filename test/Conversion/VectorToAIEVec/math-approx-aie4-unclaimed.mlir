// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// RUN: aie-opt %s --canonicalize-vector-for-aievec="aie-target=aie4" --convert-vector-to-aievec="aie-target=aie4" | FileCheck %s
// RUN: aie-opt %s --canonicalize-vector-for-aievec="aie-target=aie4" --convert-vector-to-aievec="aie-target=aie4" | FileCheck %s --check-prefix=NONE

// exp2, tanh and erf without afn, or with a shape the 32-lane instructions do not
// cover, are not claimed and stay generic.
// NONE-NOT: aievec

// CHECK-LABEL: @exp2_strict
// CHECK: math.exp2 %{{.*}} : vector<32xf32>
func.func @exp2_strict(%x: vector<32xf32>) -> vector<32xf32> {
  %0 = math.exp2 %x : vector<32xf32>
  return %0 : vector<32xf32>
}

// CHECK-LABEL: @tanh_strict
// CHECK: math.tanh %{{.*}} : vector<32xf32>
func.func @tanh_strict(%x: vector<32xf32>) -> vector<32xf32> {
  %0 = math.tanh %x : vector<32xf32>
  return %0 : vector<32xf32>
}

// CHECK-LABEL: @erf_strict
// CHECK: math.erf %{{.*}} : vector<32xf32>
func.func @erf_strict(%x: vector<32xf32>) -> vector<32xf32> {
  %0 = math.erf %x : vector<32xf32>
  return %0 : vector<32xf32>
}

// CHECK-LABEL: @exp2_strict_bf16
// CHECK: math.exp2 %{{.*}} : vector<32xbf16>
func.func @exp2_strict_bf16(%x: vector<32xbf16>) -> vector<32xbf16> {
  %0 = math.exp2 %x : vector<32xbf16>
  return %0 : vector<32xbf16>
}

// Other fast-math flags do not grant approximation.
// CHECK-LABEL: @exp2_no_afn
// CHECK: math.exp2 %{{.*}} fastmath<reassoc,nnan,ninf,nsz,arcp,contract> : vector<32xf32>
func.func @exp2_no_afn(%x: vector<32xf32>) -> vector<32xf32> {
  %0 = math.exp2 %x fastmath<reassoc,nnan,ninf,nsz,arcp,contract> : vector<32xf32>
  return %0 : vector<32xf32>
}

// CHECK-LABEL: @tanh_no_afn
// CHECK: math.tanh %{{.*}} fastmath<nnan,ninf> : vector<32xbf16>
func.func @tanh_no_afn(%x: vector<32xbf16>) -> vector<32xbf16> {
  %0 = math.tanh %x fastmath<nnan,ninf> : vector<32xbf16>
  return %0 : vector<32xbf16>
}

// CHECK-LABEL: @exp2_scalar
// CHECK: math.exp2 %{{.*}} fastmath<afn> : f32
func.func @exp2_scalar(%x: f32) -> f32 {
  %0 = math.exp2 %x fastmath<afn> : f32
  return %0 : f32
}

// CHECK-LABEL: @tanh_16_lanes
// CHECK: math.tanh %{{.*}} fastmath<afn> : vector<16xf32>
func.func @tanh_16_lanes(%x: vector<16xf32>) -> vector<16xf32> {
  %0 = math.tanh %x fastmath<afn> : vector<16xf32>
  return %0 : vector<16xf32>
}

// CHECK-LABEL: @exp2_48_lanes
// CHECK: math.exp2 %{{.*}} fastmath<afn> : vector<48xbf16>
func.func @exp2_48_lanes(%x: vector<48xbf16>) -> vector<48xbf16> {
  %0 = math.exp2 %x fastmath<afn> : vector<48xbf16>
  return %0 : vector<48xbf16>
}

// CHECK-LABEL: @exp2_scalable
// CHECK: math.exp2 %{{.*}} fastmath<afn> : vector<[32]xf32>
func.func @exp2_scalable(%x: vector<[32]xf32>) -> vector<[32]xf32> {
  %0 = math.exp2 %x fastmath<afn> : vector<[32]xf32>
  return %0 : vector<[32]xf32>
}

// CHECK-LABEL: @tanh_rank2
// CHECK: math.tanh %{{.*}} fastmath<afn> : vector<2x32xf32>
func.func @tanh_rank2(%x: vector<2x32xf32>) -> vector<2x32xf32> {
  %0 = math.tanh %x fastmath<afn> : vector<2x32xf32>
  return %0 : vector<2x32xf32>
}

// CHECK-LABEL: @exp2_f16
// CHECK: math.exp2 %{{.*}} fastmath<afn> : vector<32xf16>
func.func @exp2_f16(%x: vector<32xf16>) -> vector<32xf16> {
  %0 = math.exp2 %x fastmath<afn> : vector<32xf16>
  return %0 : vector<32xf16>
}
