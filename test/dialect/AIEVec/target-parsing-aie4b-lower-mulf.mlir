//
// target-parsing-aie4b-lower-mulf.mlir
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// With subnormal flushing accepted, only arith.mulf on vector<32xf32> becomes
// aievec.aie4.mul_ewise_f32; every other mulf stays on the generic path.
//
// RUN: aie-opt %s --lower-vector-to-aievec="aie-target=aie4b aie4-flush-subnormals" | FileCheck %s
// RUN: aie-opt %s --convert-vector-to-aievec="aie-target=aie4b aie4-flush-subnormals" | FileCheck %s

// CHECK-LABEL: func.func @mulf_v32f32
// CHECK: aievec.aie4.mul_ewise_f32 %arg0, %arg1 : vector<32xf32>
// CHECK-NOT: arith.mulf
func.func @mulf_v32f32(%a : vector<32xf32>, %b : vector<32xf32>) -> vector<32xf32> {
  %0 = arith.mulf %a, %b : vector<32xf32>
  return %0 : vector<32xf32>
}

// -----

// No 16-lane intrinsic: computed on 32 lanes.
// CHECK-LABEL: func.func @mulf_v16f32
// CHECK: %[[M:.*]] = aievec.aie4.mul_ewise_f32 %{{.*}}, %{{.*}} : vector<32xf32>
// CHECK: vector.extract_strided_slice %[[M]] offsets = [0], sizes = [16], strides = [1] : vector<32xf32> to vector<16xf32>
// CHECK-NOT: arith.mulf
func.func @mulf_v16f32(%a : vector<16xf32>, %b : vector<16xf32>) -> vector<16xf32> {
  %0 = arith.mulf %a, %b : vector<16xf32>
  return %0 : vector<16xf32>
}

// -----

// A bf16 product is the bf16 multiply into f32, narrowed.
// CHECK-LABEL: func.func @mulf_v32bf16
// CHECK: %[[P:.*]] = aievec.aie4.mul_ewise_bf16_f32 %{{.*}}, %{{.*}} : vector<32xbf16>, vector<32xf32>
// CHECK: arith.truncf %[[P]] : vector<32xf32> to vector<32xbf16>
// CHECK-NOT: arith.mulf
func.func @mulf_v32bf16(%a : vector<32xbf16>, %b : vector<32xbf16>) -> vector<32xbf16> {
  %0 = arith.mulf %a, %b : vector<32xbf16>
  return %0 : vector<32xbf16>
}

// -----

// CHECK-LABEL: func.func @mulf_scalar
// CHECK: arith.mulf
// CHECK-NOT: aievec.aie4.mul_ewise_f32
func.func @mulf_scalar(%a : f32, %b : f32) -> f32 {
  %0 = arith.mulf %a, %b : f32
  return %0 : f32
}

// -----

// A scalable vector has a minimum of 32 lanes, not a fixed 1024-bit size.
// CHECK-LABEL: func.func @mulf_scalable
// CHECK: arith.mulf %arg0, %arg1 : vector<[32]xf32>
// CHECK-NOT: aievec.aie4.mul_ewise_f32
func.func @mulf_scalable(%a : vector<[32]xf32>, %b : vector<[32]xf32>) -> vector<[32]xf32> {
  %0 = arith.mulf %a, %b : vector<[32]xf32>
  return %0 : vector<[32]xf32>
}

// -----

// Having 32 elements is insufficient: the intrinsic requires rank one.
// CHECK-LABEL: func.func @mulf_rank_two
// CHECK: arith.mulf %arg0, %arg1 : vector<4x8xf32>
// CHECK-NOT: aievec.aie4.mul_ewise_f32
func.func @mulf_rank_two(%a : vector<4x8xf32>, %b : vector<4x8xf32>) -> vector<4x8xf32> {
  %0 = arith.mulf %a, %b : vector<4x8xf32>
  return %0 : vector<4x8xf32>
}
