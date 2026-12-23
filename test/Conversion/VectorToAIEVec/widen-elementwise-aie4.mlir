// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// RUN: aie-opt %s -split-input-file --convert-vector-to-aievec="aie-target=aie4 aie4-flush-subnormals" | FileCheck %s
// RUN: aie-opt %s -split-input-file --convert-vector-to-aievec="aie-target=aie4 aie4-flush-subnormals" | FileCheck %s --check-prefix=NOI1
// RUN: aie-opt %s -split-input-file --convert-vector-to-aievec="aie-target=aie2p" | FileCheck %s --check-prefix=AIE2P

// On AIE4 a floating-point elementwise op on fewer than 32 lanes (a divisor of
// 32, more than one) that no AIE4 rule claims at its width is computed on 32
// lanes: its operands repeated, its result's first lanes kept. Between two
// such ops nothing is narrowed and repeated again.

// CHECK-LABEL: func.func @mulf_f32_16(
// CHECK-SAME: %[[A:.*]]: vector<16xf32>, %[[B:.*]]: vector<16xf32>)
// CHECK: %[[WA:.*]] = vector.shuffle %[[A]], %[[A]] [0, 1, {{.*}}, 30, 31] : vector<16xf32>, vector<16xf32>
// CHECK: %[[WB:.*]] = vector.shuffle %[[B]], %[[B]] [0, 1, {{.*}}, 30, 31] : vector<16xf32>, vector<16xf32>
// CHECK: %[[M:.*]] = aievec.aie4.mul_ewise_f32 %[[WA]], %[[WB]] : vector<32xf32>
// CHECK: %[[R:.*]] = vector.extract_strided_slice %[[M]] offsets = [0], sizes = [16], strides = [1] : vector<32xf32> to vector<16xf32>
// CHECK: return %[[R]] : vector<16xf32>
// AIE2P-LABEL: func.func @mulf_f32_16(
// AIE2P-NOT: vector.shuffle
// AIE2P-NOT: vector.extract_strided_slice
// AIE2P: return
func.func @mulf_f32_16(%a: vector<16xf32>, %b: vector<16xf32>) -> vector<16xf32> {
  %r = arith.mulf %a, %b : vector<16xf32>
  return %r : vector<16xf32>
}

// -----

// CHECK-LABEL: func.func @chain_bf16_16(
// CHECK: %[[M:.*]] = aievec.aie4.mul_ewise_bf16_f32 %{{.*}}, %{{.*}} : vector<32xbf16>, vector<32xf32>
// CHECK: %[[T:.*]] = arith.truncf %[[M]] : vector<32xf32> to vector<32xbf16>
// CHECK-NOT: vector.extract_strided_slice
// CHECK: aievec.aie4.conv_bf16_f32 %[[T]] : vector<32xbf16>, vector<32xf32>
// CHECK: %[[S:.*]] = arith.addf %{{.*}}, %{{.*}} : vector<32xf32>
// CHECK: %[[N:.*]] = arith.truncf %[[S]] : vector<32xf32> to vector<32xbf16>
// CHECK: vector.extract_strided_slice %[[N]] offsets = [0], sizes = [16], strides = [1] : vector<32xbf16> to vector<16xbf16>
func.func @chain_bf16_16(%x: vector<16xbf16>, %y: vector<16xbf16>) -> vector<16xbf16> {
  %m = arith.mulf %x, %x : vector<16xbf16>
  %s = arith.addf %m, %y : vector<16xbf16>
  return %s : vector<16xbf16>
}

// -----

// The compare's mask feeds the select on 32 lanes; no i1 vector is narrowed
// or repeated.
// CHECK-LABEL: func.func @select_bf16_16(
// CHECK: aievec.aie4.cmp {{.*}} : vector<32xi16>, ui32
// CHECK: aievec.aie4.sel {{.*}} : vector<32xi16>, ui32, vector<32xi16>
// CHECK: %[[B:.*]] = vector.bitcast %{{.*}} : vector<32xi16> to vector<32xbf16>
// CHECK-NEXT: vector.extract_strided_slice %[[B]] offsets = [0], sizes = [16], strides = [1] : vector<32xbf16> to vector<16xbf16>
// NOI1-NOT: xi1>
func.func @select_bf16_16(%x: vector<16xbf16>, %y: vector<16xbf16>) -> vector<16xbf16> {
  %c = arith.cmpf oge, %x, %y : vector<16xbf16>
  %r = arith.select %c, %x, %y : vector<16xi1>, vector<16xbf16>
  return %r : vector<16xbf16>
}

// -----

// Eight lanes repeat four times; a splat constant becomes a 32-lane splat.
// CHECK-LABEL: func.func @splat_f32_8(
// CHECK: %[[C:.*]] = arith.constant dense<2.000000e+00> : vector<32xf32>
// CHECK: %[[W:.*]] = vector.shuffle %{{.*}}, %{{.*}} [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] : vector<8xf32>, vector<8xf32>
// CHECK: %[[M:.*]] = aievec.aie4.mul_ewise_f32 %[[W]], %[[C]] : vector<32xf32>
// CHECK: vector.extract_strided_slice %[[M]] offsets = [0], sizes = [8], strides = [1] : vector<32xf32> to vector<8xf32>
func.func @splat_f32_8(%a: vector<8xf32>) -> vector<8xf32> {
  %c = arith.constant dense<2.0> : vector<8xf32>
  %r = arith.mulf %a, %c : vector<8xf32>
  return %r : vector<8xf32>
}

// -----

// A shape AIE4 claims at its own width is left to that rule: 16-lane f32
// minimumf is native.
// CHECK-LABEL: func.func @claimed_f32_16(
// CHECK-NOT: vector.shuffle
// CHECK: aievec.aie4.sel {{.*}} : vector<16xi32>, ui32, vector<16xi32>
func.func @claimed_f32_16(%a: vector<16xf32>, %b: vector<16xf32>) -> vector<16xf32> {
  %r = arith.minimumf %a, %b : vector<16xf32>
  return %r : vector<16xf32>
}

// -----

// Integer ops, one lane, 32 lanes or more, and lane counts that do not divide
// 32 stay. So do ops computed one lane at a time.
// CHECK-LABEL: func.func @unchanged(
// CHECK-NOT: vector.shuffle
// CHECK: arith.addi %{{.*}}, %{{.*}} : vector<16xi32>
// CHECK: arith.addf %{{.*}}, %{{.*}} : vector<1xf32>
// CHECK: arith.addf %{{.*}}, %{{.*}} : vector<64xbf16>
// CHECK: arith.addf %{{.*}}, %{{.*}} : vector<24xf32>
// CHECK: arith.divf %{{.*}}, %{{.*}} : vector<4xf32>
// CHECK: math.rsqrt %{{.*}} fastmath<afn> : vector<4xf32>
// CHECK: math.absf %{{.*}} : vector<16xf32>
func.func @unchanged(%i: vector<16xi32>, %s: vector<1xf32>, %w: vector<64xbf16>, %o: vector<24xf32>, %q: vector<4xf32>, %h: vector<16xf32>) -> (vector<16xi32>, vector<1xf32>, vector<64xbf16>, vector<24xf32>, vector<4xf32>, vector<4xf32>, vector<16xf32>) {
  %0 = arith.addi %i, %i : vector<16xi32>
  %1 = arith.addf %s, %s : vector<1xf32>
  %2 = arith.addf %w, %w : vector<64xbf16>
  %3 = arith.addf %o, %o : vector<24xf32>
  %4 = arith.divf %q, %q : vector<4xf32>
  %5 = math.rsqrt %q fastmath<afn> : vector<4xf32>
  %6 = math.absf %h : vector<16xf32>
  return %0, %1, %2, %3, %4, %5, %6 : vector<16xi32>, vector<1xf32>, vector<64xbf16>, vector<24xf32>, vector<4xf32>, vector<4xf32>, vector<16xf32>
}
