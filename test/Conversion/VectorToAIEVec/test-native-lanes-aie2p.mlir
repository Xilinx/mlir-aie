//===- test-native-lanes-aie2p.mlir ----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt %s --convert-vector-to-aievec="aie-target=aie2p" -split-input-file | FileCheck %s
// RUN: aie-opt %s --convert-vector-to-aievec="aie-target=aie2" -split-input-file | FileCheck %s --check-prefix=AIE2

// On AIE2P, an elementwise op whose lane count its lowering does not take is
// rewritten to lane counts it does take: the vector is split into equal parts
// of the widest native width that divides it or, if none does, repeated to
// the narrowest native width that holds a whole number of copies, and the low
// lanes are kept. AIE2 is left as it was.

// f32 add and sub: 16, 32 and 64 lanes (the 2048-bit accumulator).

// CHECK-LABEL: func.func @addf_v8f32
// CHECK-SAME: (%[[A:.*]]: vector<8xf32>, %[[B:.*]]: vector<8xf32>)
// CHECK-DAG: %[[WA:.*]] = aievec.concat %[[A]], %[[A]] : vector<8xf32>, vector<16xf32>
// CHECK-DAG: %[[WB:.*]] = aievec.concat %[[B]], %[[B]] : vector<8xf32>, vector<16xf32>
// CHECK-DAG: %[[CA:.*]] = aievec.cast %[[WA]] {isResAcc = true} : vector<16xf32>, vector<16xf32>
// CHECK-DAG: %[[CB:.*]] = aievec.cast %[[WB]] {isResAcc = true} : vector<16xf32>, vector<16xf32>
// CHECK: %[[S:.*]] = aievec.add_elem %[[CA]], %[[CB]] : vector<16xf32>
// CHECK: %[[R:.*]] = aievec.cast %[[S]] {isResAcc = false} : vector<16xf32>, vector<16xf32>
// CHECK: %[[E:.*]] = aievec.ext %[[R]] {index = 0 : i8} : vector<16xf32>, vector<8xf32>
// CHECK: return %[[E]] : vector<8xf32>
// AIE2-LABEL: func.func @addf_v8f32
// AIE2-NOT: aievec
// AIE2: arith.addf %{{.*}}, %{{.*}} : vector<8xf32>
func.func @addf_v8f32(%a: vector<8xf32>, %b: vector<8xf32>) -> vector<8xf32> {
  %0 = arith.addf %a, %b : vector<8xf32>
  return %0 : vector<8xf32>
}

// -----

// CHECK-LABEL: func.func @subf_v4f32
// CHECK-SAME: (%[[A:.*]]: vector<4xf32>, %[[B:.*]]: vector<4xf32>)
// CHECK-DAG: aievec.concat %[[A]], %[[A]], %[[A]], %[[A]] : vector<4xf32>, vector<16xf32>
// CHECK-DAG: aievec.concat %[[B]], %[[B]], %[[B]], %[[B]] : vector<4xf32>, vector<16xf32>
// CHECK: %[[S:.*]] = aievec.sub_elem %{{.*}}, %{{.*}} : vector<16xf32>
// CHECK: %[[R:.*]] = aievec.cast %[[S]] {isResAcc = false} : vector<16xf32>, vector<16xf32>
// CHECK: aievec.ext %[[R]] {index = 0 : i8} : vector<16xf32>, vector<4xf32>
func.func @subf_v4f32(%a: vector<4xf32>, %b: vector<4xf32>) -> vector<4xf32> {
  %0 = arith.subf %a, %b : vector<4xf32>
  return %0 : vector<4xf32>
}

// -----

// CHECK-LABEL: func.func @addf_v64f32
// CHECK-SAME: (%[[A:.*]]: vector<64xf32>, %[[B:.*]]: vector<64xf32>)
// CHECK-NOT: aievec.ext
// CHECK-DAG: %[[CA:.*]] = aievec.cast %[[A]] {isResAcc = true} : vector<64xf32>, vector<64xf32>
// CHECK-DAG: %[[CB:.*]] = aievec.cast %[[B]] {isResAcc = true} : vector<64xf32>, vector<64xf32>
// CHECK: %[[S:.*]] = aievec.add_elem %[[CA]], %[[CB]] : vector<64xf32>
// CHECK: %[[R:.*]] = aievec.cast %[[S]] {isResAcc = false} : vector<64xf32>, vector<64xf32>
// CHECK: return %[[R]] : vector<64xf32>
// AIE2-LABEL: func.func @addf_v64f32
// AIE2-NOT: aievec
// AIE2: arith.addf %{{.*}}, %{{.*}} : vector<64xf32>
func.func @addf_v64f32(%a: vector<64xf32>, %b: vector<64xf32>) -> vector<64xf32> {
  %0 = arith.addf %a, %b : vector<64xf32>
  return %0 : vector<64xf32>
}

// -----

// CHECK-LABEL: func.func @subf_v128f32
// CHECK-SAME: (%[[A:.*]]: vector<128xf32>, %[[B:.*]]: vector<128xf32>)
// CHECK-DAG: aievec.ext %[[A]] {index = 0 : i8} : vector<128xf32>, vector<64xf32>
// CHECK-DAG: aievec.ext %[[B]] {index = 0 : i8} : vector<128xf32>, vector<64xf32>
// CHECK: aievec.sub_elem %{{.*}}, %{{.*}} : vector<64xf32>
// CHECK: %[[R0:.*]] = aievec.cast %{{.*}} {isResAcc = false} : vector<64xf32>, vector<64xf32>
// CHECK-DAG: aievec.ext %[[A]] {index = 1 : i8} : vector<128xf32>, vector<64xf32>
// CHECK-DAG: aievec.ext %[[B]] {index = 1 : i8} : vector<128xf32>, vector<64xf32>
// CHECK: aievec.sub_elem %{{.*}}, %{{.*}} : vector<64xf32>
// CHECK: %[[R1:.*]] = aievec.cast %{{.*}} {isResAcc = false} : vector<64xf32>, vector<64xf32>
// CHECK: %[[R:.*]] = aievec.concat %[[R0]], %[[R1]] : vector<64xf32>, vector<128xf32>
// CHECK: return %[[R]] : vector<128xf32>
func.func @subf_v128f32(%a: vector<128xf32>, %b: vector<128xf32>) -> vector<128xf32> {
  %0 = arith.subf %a, %b : vector<128xf32>
  return %0 : vector<128xf32>
}

// -----

// 96 lanes: three parts of 32, the widest native width that divides 96.
// CHECK-LABEL: func.func @addf_v96f32
// CHECK-SAME: (%[[A:.*]]: vector<96xf32>, %[[B:.*]]: vector<96xf32>)
// CHECK-DAG: aievec.ext %[[A]] {index = 0 : i8} : vector<96xf32>, vector<32xf32>
// CHECK-DAG: aievec.ext %[[A]] {index = 1 : i8} : vector<96xf32>, vector<32xf32>
// CHECK-DAG: aievec.ext %[[A]] {index = 2 : i8} : vector<96xf32>, vector<32xf32>
// CHECK: %[[R:.*]] = aievec.concat %{{.*}}, %{{.*}}, %{{.*}} : vector<32xf32>, vector<96xf32>
// CHECK: return %[[R]] : vector<96xf32>
func.func @addf_v96f32(%a: vector<96xf32>, %b: vector<96xf32>) -> vector<96xf32> {
  %0 = arith.addf %a, %b : vector<96xf32>
  return %0 : vector<96xf32>
}

// -----

// 48 lanes: no native width is a multiple of 48, so the 48 lanes are split
// into three parts of 16.
// CHECK-LABEL: func.func @addf_v48f32
// CHECK-SAME: (%[[A:.*]]: vector<48xf32>, %[[B:.*]]: vector<48xf32>)
// CHECK: aievec.ext %[[A]] {index = 0 : i8} : vector<48xf32>, vector<16xf32>
// CHECK: aievec.add_elem %{{.*}}, %{{.*}} : vector<16xf32>
// CHECK: aievec.ext %[[A]] {index = 1 : i8} : vector<48xf32>, vector<16xf32>
// CHECK: aievec.add_elem %{{.*}}, %{{.*}} : vector<16xf32>
// CHECK: aievec.ext %[[A]] {index = 2 : i8} : vector<48xf32>, vector<16xf32>
// CHECK: aievec.add_elem %{{.*}}, %{{.*}} : vector<16xf32>
// CHECK: %[[R:.*]] = aievec.concat %{{.*}}, %{{.*}}, %{{.*}} : vector<16xf32>, vector<48xf32>
// CHECK: return %[[R]] : vector<48xf32>
func.func @addf_v48f32(%a: vector<48xf32>, %b: vector<48xf32>) -> vector<48xf32> {
  %0 = arith.addf %a, %b : vector<48xf32>
  return %0 : vector<48xf32>
}

// -----

// CHECK-LABEL: func.func @subf_v48f32
// CHECK-COUNT-3: aievec.sub_elem %{{.*}}, %{{.*}} : vector<16xf32>
// CHECK: aievec.concat %{{.*}}, %{{.*}}, %{{.*}} : vector<16xf32>, vector<48xf32>
func.func @subf_v48f32(%a: vector<48xf32>, %b: vector<48xf32>) -> vector<48xf32> {
  %0 = arith.subf %a, %b : vector<48xf32>
  return %0 : vector<48xf32>
}

// -----

// 80 and 112 lanes: parts of 16.
// CHECK-LABEL: func.func @addf_v80f32_v112f32
// CHECK-COUNT-5: aievec.add_elem %{{.*}}, %{{.*}} : vector<16xf32>
// CHECK: aievec.concat {{.*}} : vector<16xf32>, vector<80xf32>
// CHECK-COUNT-7: aievec.sub_elem %{{.*}}, %{{.*}} : vector<16xf32>
// CHECK: aievec.concat {{.*}} : vector<16xf32>, vector<112xf32>
func.func @addf_v80f32_v112f32(%a: vector<80xf32>, %b: vector<80xf32>,
                               %c: vector<112xf32>, %d: vector<112xf32>)
    -> (vector<80xf32>, vector<112xf32>) {
  %0 = arith.addf %a, %b : vector<80xf32>
  %1 = arith.subf %c, %d : vector<112xf32>
  return %0, %1 : vector<80xf32>, vector<112xf32>
}

// -----

// bf16 add and sub: 16 and 32 lanes.

// CHECK-LABEL: func.func @addf_v8bf16
// CHECK-SAME: (%[[A:.*]]: vector<8xbf16>, %[[B:.*]]: vector<8xbf16>)
// CHECK-DAG: %[[WA:.*]] = aievec.concat %[[A]], %[[A]] : vector<8xbf16>, vector<16xbf16>
// CHECK-DAG: %[[WB:.*]] = aievec.concat %[[B]], %[[B]] : vector<8xbf16>, vector<16xbf16>
// CHECK-DAG: %[[UA:.*]] = aievec.ups %[[WA]] {shift = 0 : i8} : vector<16xbf16>, vector<16xf32>
// CHECK-DAG: %[[UB:.*]] = aievec.ups %[[WB]] {shift = 0 : i8} : vector<16xbf16>, vector<16xf32>
// CHECK: %[[S:.*]] = aievec.add_elem %[[UA]], %[[UB]] : vector<16xf32>
// CHECK: %[[R:.*]] = aievec.srs %[[S]], %{{.*}} : vector<16xf32>, i32, vector<16xbf16>
// CHECK: %[[E:.*]] = aievec.ext %[[R]] {index = 0 : i8} : vector<16xbf16>, vector<8xbf16>
// CHECK: return %[[E]] : vector<8xbf16>
func.func @addf_v8bf16(%a: vector<8xbf16>, %b: vector<8xbf16>) -> vector<8xbf16> {
  %0 = arith.addf %a, %b : vector<8xbf16>
  return %0 : vector<8xbf16>
}

// -----

// CHECK-LABEL: func.func @subf_v64bf16
// CHECK-SAME: (%[[A:.*]]: vector<64xbf16>, %[[B:.*]]: vector<64xbf16>)
// CHECK: aievec.ext %[[A]] {index = 0 : i8} : vector<64xbf16>, vector<32xbf16>
// CHECK-COUNT-2: aievec.sub_elem %{{.*}}, %{{.*}} : vector<16xf32>
// CHECK: aievec.ext %[[A]] {index = 1 : i8} : vector<64xbf16>, vector<32xbf16>
// CHECK-COUNT-2: aievec.sub_elem %{{.*}}, %{{.*}} : vector<16xf32>
// CHECK: %[[R:.*]] = aievec.concat %{{.*}}, %{{.*}} : vector<32xbf16>, vector<64xbf16>
// CHECK: return %[[R]] : vector<64xbf16>
func.func @subf_v64bf16(%a: vector<64xbf16>, %b: vector<64xbf16>) -> vector<64xbf16> {
  %0 = arith.subf %a, %b : vector<64xbf16>
  return %0 : vector<64xbf16>
}

// -----

// 48 lanes: three parts of 16.
// CHECK-LABEL: func.func @addf_v48bf16
// CHECK-SAME: (%[[A:.*]]: vector<48xbf16>, %[[B:.*]]: vector<48xbf16>)
// CHECK: aievec.ext %[[A]] {index = 0 : i8} : vector<48xbf16>, vector<16xbf16>
// CHECK: aievec.add_elem %{{.*}}, %{{.*}} : vector<16xf32>
// CHECK: aievec.ext %[[A]] {index = 1 : i8} : vector<48xbf16>, vector<16xbf16>
// CHECK: aievec.add_elem %{{.*}}, %{{.*}} : vector<16xf32>
// CHECK: aievec.ext %[[A]] {index = 2 : i8} : vector<48xbf16>, vector<16xbf16>
// CHECK: aievec.add_elem %{{.*}}, %{{.*}} : vector<16xf32>
// CHECK: %[[R:.*]] = aievec.concat %{{.*}}, %{{.*}}, %{{.*}} : vector<16xbf16>, vector<48xbf16>
// CHECK: return %[[R]] : vector<48xbf16>
func.func @addf_v48bf16(%a: vector<48xbf16>, %b: vector<48xbf16>) -> vector<48xbf16> {
  %0 = arith.addf %a, %b : vector<48xbf16>
  return %0 : vector<48xbf16>
}

// -----

// CHECK-LABEL: func.func @addf_v80bf16_v112bf16
// CHECK: aievec.ext %{{.*}} {index = 4 : i8} : vector<80xbf16>, vector<16xbf16>
// CHECK: aievec.concat {{.*}} : vector<16xbf16>, vector<80xbf16>
// CHECK: aievec.ext %{{.*}} {index = 6 : i8} : vector<112xbf16>, vector<16xbf16>
// CHECK: aievec.concat {{.*}} : vector<16xbf16>, vector<112xbf16>
func.func @addf_v80bf16_v112bf16(%a: vector<80xbf16>, %b: vector<80xbf16>,
                                 %c: vector<112xbf16>, %d: vector<112xbf16>)
    -> (vector<80xbf16>, vector<112xbf16>) {
  %0 = arith.addf %a, %b : vector<80xbf16>
  %1 = arith.subf %c, %d : vector<112xbf16>
  return %0, %1 : vector<80xbf16>, vector<112xbf16>
}

// -----

// bf16 max and min: one 512-bit register, 32 lanes.

// CHECK-LABEL: func.func @maximumf_v8bf16
// CHECK-SAME: (%[[A:.*]]: vector<8xbf16>, %[[B:.*]]: vector<8xbf16>)
// CHECK-DAG: %[[WA:.*]] = aievec.concat %[[A]], %[[A]], %[[A]], %[[A]] : vector<8xbf16>, vector<32xbf16>
// CHECK-DAG: %[[WB:.*]] = aievec.concat %[[B]], %[[B]], %[[B]], %[[B]] : vector<8xbf16>, vector<32xbf16>
// CHECK: %[[M:.*]] = aievec.max %[[WA]], %[[WB]] : vector<32xbf16>
// CHECK: %[[E:.*]] = aievec.ext %[[M]] {index = 0 : i8} : vector<32xbf16>, vector<8xbf16>
// CHECK: return %[[E]] : vector<8xbf16>
// AIE2-LABEL: func.func @maximumf_v8bf16
// AIE2-NOT: aievec
// AIE2: arith.maximumf %{{.*}}, %{{.*}} : vector<8xbf16>
func.func @maximumf_v8bf16(%a: vector<8xbf16>, %b: vector<8xbf16>) -> vector<8xbf16> {
  %0 = arith.maximumf %a, %b : vector<8xbf16>
  return %0 : vector<8xbf16>
}

// -----

// CHECK-LABEL: func.func @maxnumf_v16bf16
// CHECK-SAME: (%[[A:.*]]: vector<16xbf16>, %[[B:.*]]: vector<16xbf16>)
// CHECK-DAG: %[[WA:.*]] = aievec.concat %[[A]], %[[A]] : vector<16xbf16>, vector<32xbf16>
// CHECK-DAG: %[[WB:.*]] = aievec.concat %[[B]], %[[B]] : vector<16xbf16>, vector<32xbf16>
// CHECK: %[[M:.*]] = aievec.max %[[WA]], %[[WB]] : vector<32xbf16>
// CHECK: %[[E:.*]] = aievec.ext %[[M]] {index = 0 : i8} : vector<32xbf16>, vector<16xbf16>
// CHECK: return %[[E]] : vector<16xbf16>
// AIE2-LABEL: func.func @maxnumf_v16bf16
// AIE2: %[[Z:.*]] = arith.constant dense<0.000000e+00> : vector<16xbf16>
// AIE2: aievec.concat %{{.*}}, %[[Z]] : vector<16xbf16>, vector<32xbf16>
// AIE2: aievec.max %{{.*}}, %{{.*}} : vector<32xbf16>
func.func @maxnumf_v16bf16(%a: vector<16xbf16>, %b: vector<16xbf16>) -> vector<16xbf16> {
  %0 = arith.maxnumf %a, %b : vector<16xbf16>
  return %0 : vector<16xbf16>
}

// -----

// CHECK-LABEL: func.func @minimumf_v32bf16
// CHECK-SAME: (%[[A:.*]]: vector<32xbf16>, %[[B:.*]]: vector<32xbf16>)
// CHECK-NOT: aievec.concat
// CHECK: %[[M:.*]] = aievec.min %[[A]], %[[B]] : vector<32xbf16>
// CHECK: return %[[M]] : vector<32xbf16>
func.func @minimumf_v32bf16(%a: vector<32xbf16>, %b: vector<32xbf16>) -> vector<32xbf16> {
  %0 = arith.minimumf %a, %b : vector<32xbf16>
  return %0 : vector<32xbf16>
}

// -----

// CHECK-LABEL: func.func @maximumf_v128bf16
// CHECK-SAME: (%[[A:.*]]: vector<128xbf16>, %[[B:.*]]: vector<128xbf16>)
// CHECK-DAG: %[[A0:.*]] = aievec.ext %[[A]] {index = 0 : i8} : vector<128xbf16>, vector<32xbf16>
// CHECK-DAG: %[[B0:.*]] = aievec.ext %[[B]] {index = 0 : i8} : vector<128xbf16>, vector<32xbf16>
// CHECK-DAG: %[[A3:.*]] = aievec.ext %[[A]] {index = 3 : i8} : vector<128xbf16>, vector<32xbf16>
// CHECK-DAG: %[[B3:.*]] = aievec.ext %[[B]] {index = 3 : i8} : vector<128xbf16>, vector<32xbf16>
// CHECK-DAG: %[[M0:.*]] = aievec.max %[[A0]], %[[B0]] : vector<32xbf16>
// CHECK-DAG: %[[M3:.*]] = aievec.max %[[A3]], %[[B3]] : vector<32xbf16>
// CHECK: %[[R:.*]] = aievec.concat %[[M0]], %{{.*}}, %{{.*}}, %[[M3]] : vector<32xbf16>, vector<128xbf16>
// CHECK: return %[[R]] : vector<128xbf16>
// AIE2-LABEL: func.func @maximumf_v128bf16
// AIE2-NOT: aievec
// AIE2: arith.maximumf %{{.*}}, %{{.*}} : vector<128xbf16>
func.func @maximumf_v128bf16(%a: vector<128xbf16>, %b: vector<128xbf16>) -> vector<128xbf16> {
  %0 = arith.maximumf %a, %b : vector<128xbf16>
  return %0 : vector<128xbf16>
}

// -----

// CHECK-LABEL: func.func @minimumf_v96bf16
// CHECK-COUNT-3: aievec.min %{{.*}}, %{{.*}} : vector<32xbf16>
// CHECK: aievec.concat %{{.*}}, %{{.*}}, %{{.*}} : vector<32xbf16>, vector<96xbf16>
func.func @minimumf_v96bf16(%a: vector<96xbf16>, %b: vector<96xbf16>) -> vector<96xbf16> {
  %0 = arith.minimumf %a, %b : vector<96xbf16>
  return %0 : vector<96xbf16>
}

// -----

// Rank 2: flattened first, then split.
// CHECK-LABEL: func.func @maxnumf_2x32bf16
// CHECK-SAME: (%[[A:.*]]: vector<2x32xbf16>, %[[B:.*]]: vector<2x32xbf16>)
// CHECK-DAG: %[[FA:.*]] = vector.shape_cast %[[A]] : vector<2x32xbf16> to vector<64xbf16>
// CHECK-DAG: %[[FB:.*]] = vector.shape_cast %[[B]] : vector<2x32xbf16> to vector<64xbf16>
// CHECK-DAG: %[[A0:.*]] = aievec.ext %[[FA]] {index = 0 : i8} : vector<64xbf16>, vector<32xbf16>
// CHECK-DAG: %[[B0:.*]] = aievec.ext %[[FB]] {index = 0 : i8} : vector<64xbf16>, vector<32xbf16>
// CHECK-DAG: %[[A1:.*]] = aievec.ext %[[FA]] {index = 1 : i8} : vector<64xbf16>, vector<32xbf16>
// CHECK-DAG: %[[B1:.*]] = aievec.ext %[[FB]] {index = 1 : i8} : vector<64xbf16>, vector<32xbf16>
// CHECK-DAG: %[[M0:.*]] = aievec.max %[[A0]], %[[B0]] : vector<32xbf16>
// CHECK-DAG: %[[M1:.*]] = aievec.max %[[A1]], %[[B1]] : vector<32xbf16>
// CHECK: %[[C:.*]] = aievec.concat %[[M0]], %[[M1]] : vector<32xbf16>, vector<64xbf16>
// CHECK: %[[R:.*]] = vector.shape_cast %[[C]] : vector<64xbf16> to vector<2x32xbf16>
// CHECK: return %[[R]] : vector<2x32xbf16>
func.func @maxnumf_2x32bf16(%a: vector<2x32xbf16>, %b: vector<2x32xbf16>) -> vector<2x32xbf16> {
  %0 = arith.maxnumf %a, %b : vector<2x32xbf16>
  return %0 : vector<2x32xbf16>
}

// -----

// A splat operand is built again at the width of a part instead of being
// extracted from.
// CHECK-LABEL: func.func @maximumf_splat_v64bf16
// CHECK-SAME: (%[[A:.*]]: vector<64xbf16>)
// CHECK: %[[Z:.*]] = arith.constant dense<0.000000e+00> : vector<32xbf16>
// CHECK: %[[A0:.*]] = aievec.ext %[[A]] {index = 0 : i8} : vector<64xbf16>, vector<32xbf16>
// CHECK: aievec.max %[[A0]], %[[Z]] : vector<32xbf16>
// CHECK: %[[A1:.*]] = aievec.ext %[[A]] {index = 1 : i8} : vector<64xbf16>, vector<32xbf16>
// CHECK: aievec.max %[[A1]], %[[Z]] : vector<32xbf16>
func.func @maximumf_splat_v64bf16(%a: vector<64xbf16>) -> vector<64xbf16> {
  %z = arith.constant dense<0.0> : vector<64xbf16>
  %0 = arith.maximumf %a, %z : vector<64xbf16>
  return %0 : vector<64xbf16>
}

// -----

// tanh and erf: 16 and 32 lanes.

// CHECK-LABEL: func.func @tanh_v8f32
// CHECK-SAME: (%[[A:.*]]: vector<8xf32>)
// CHECK: %[[W:.*]] = aievec.concat %[[A]], %[[A]] : vector<8xf32>, vector<16xf32>
// CHECK: %[[T:.*]] = aievec.tanh %[[W]] : vector<16xf32>
// CHECK: %[[E:.*]] = aievec.ext %[[T]] {index = 0 : i8} : vector<16xf32>, vector<8xf32>
// CHECK: return %[[E]] : vector<8xf32>
func.func @tanh_v8f32(%a: vector<8xf32>) -> vector<8xf32> {
  %0 = math.tanh %a : vector<8xf32>
  return %0 : vector<8xf32>
}

// -----

// CHECK-LABEL: func.func @tanh_v96bf16
// CHECK-SAME: (%[[A:.*]]: vector<96xbf16>)
// CHECK: %[[A0:.*]] = aievec.ext %[[A]] {index = 0 : i8} : vector<96xbf16>, vector<32xbf16>
// CHECK: %[[T0:.*]] = aievec.tanh %[[A0]] : vector<32xbf16>
// CHECK: %[[A1:.*]] = aievec.ext %[[A]] {index = 1 : i8} : vector<96xbf16>, vector<32xbf16>
// CHECK: %[[T1:.*]] = aievec.tanh %[[A1]] : vector<32xbf16>
// CHECK: %[[A2:.*]] = aievec.ext %[[A]] {index = 2 : i8} : vector<96xbf16>, vector<32xbf16>
// CHECK: %[[T2:.*]] = aievec.tanh %[[A2]] : vector<32xbf16>
// CHECK: %[[R:.*]] = aievec.concat %[[T0]], %[[T1]], %[[T2]] : vector<32xbf16>, vector<96xbf16>
// CHECK: return %[[R]] : vector<96xbf16>
// AIE2-LABEL: func.func @tanh_v96bf16
// AIE2-NOT: aievec
// AIE2: math.tanh %{{.*}} : vector<96xbf16>
func.func @tanh_v96bf16(%a: vector<96xbf16>) -> vector<96xbf16> {
  %0 = math.tanh %a : vector<96xbf16>
  return %0 : vector<96xbf16>
}

// -----

// CHECK-LABEL: func.func @tanh_v48f32_v80bf16
// CHECK-COUNT-3: aievec.tanh %{{.*}} : vector<16xf32>
// CHECK: aievec.concat {{.*}} : vector<16xf32>, vector<48xf32>
// CHECK-COUNT-5: aievec.tanh %{{.*}} : vector<16xbf16>
// CHECK: aievec.concat {{.*}} : vector<16xbf16>, vector<80xbf16>
func.func @tanh_v48f32_v80bf16(%a: vector<48xf32>, %b: vector<80xbf16>)
    -> (vector<48xf32>, vector<80xbf16>) {
  %0 = math.tanh %a : vector<48xf32>
  %1 = math.tanh %b : vector<80xbf16>
  return %0, %1 : vector<48xf32>, vector<80xbf16>
}

// -----

// CHECK-LABEL: func.func @erf_v64f32
// CHECK-SAME: (%[[A:.*]]: vector<64xf32>)
// CHECK: aievec.ext %[[A]] {index = 0 : i8} : vector<64xf32>, vector<32xf32>
// CHECK: aievec.tanh %{{.*}} : vector<32xf32>
// CHECK: aievec.ext %[[A]] {index = 1 : i8} : vector<64xf32>, vector<32xf32>
// CHECK: aievec.tanh %{{.*}} : vector<32xf32>
// CHECK: aievec.concat %{{.*}}, %{{.*}} : vector<32xf32>, vector<64xf32>
func.func @erf_v64f32(%a: vector<64xf32>) -> vector<64xf32> {
  %0 = math.erf %a : vector<64xf32>
  return %0 : vector<64xf32>
}

// -----

// A compare is split together with the select that uses it. The parts are as
// wide as both take: 16 lanes for an i32 compare.

// CHECK-LABEL: func.func @cmpi_select_v64i32
// CHECK-SAME: (%[[A:.*]]: vector<64xi32>, %[[B:.*]]: vector<64xi32>, %[[X:.*]]: vector<64xi32>, %[[Y:.*]]: vector<64xi32>)
// CHECK: %[[A0:.*]] = aievec.ext %[[A]] {index = 0 : i8} : vector<64xi32>, vector<16xi32>
// CHECK: %[[B0:.*]] = aievec.ext %[[B]] {index = 0 : i8} : vector<64xi32>, vector<16xi32>
// CHECK: %[[C0:.*]] = aievec.cmp %[[A0]], %[[B0]] {pred = "slt"} : vector<16xi32>, vector<16xi32>, ui32
// CHECK: %[[X0:.*]] = aievec.ext %[[X]] {index = 0 : i8} : vector<64xi32>, vector<16xi32>
// CHECK: %[[Y0:.*]] = aievec.ext %[[Y]] {index = 0 : i8} : vector<64xi32>, vector<16xi32>
// CHECK: %[[S0:.*]] = aievec.sel %[[Y0]], %[[X0]], %[[C0]] : vector<16xi32>, vector<16xi32>, ui32, vector<16xi32>
// CHECK-COUNT-3: aievec.sel
// CHECK: %[[R:.*]] = aievec.concat %[[S0]], %{{.*}}, %{{.*}}, %{{.*}} : vector<16xi32>, vector<64xi32>
// CHECK: return %[[R]] : vector<64xi32>
// AIE2-LABEL: func.func @cmpi_select_v64i32
// AIE2-NOT: aievec
// AIE2: arith.cmpi slt, %{{.*}}, %{{.*}} : vector<64xi32>
// AIE2: arith.select %{{.*}}, %{{.*}}, %{{.*}} : vector<64xi1>, vector<64xi32>
func.func @cmpi_select_v64i32(%a: vector<64xi32>, %b: vector<64xi32>,
                              %x: vector<64xi32>, %y: vector<64xi32>) -> vector<64xi32> {
  %c = arith.cmpi slt, %a, %b : vector<64xi32>
  %0 = arith.select %c, %x, %y : vector<64xi1>, vector<64xi32>
  return %0 : vector<64xi32>
}

// -----

// An i32 compare selecting bf16: parts of 16 lanes, the i32 compare's width.
// CHECK-LABEL: func.func @cmpi_select_v64bf16
// CHECK-COUNT-4: aievec.cmp %{{.*}}, %{{.*}} {pred = "slt"} : vector<16xi32>, vector<16xi32>, ui32
// CHECK: aievec.concat %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : vector<16xbf16>, vector<64xbf16>
func.func @cmpi_select_v64bf16(%a: vector<64xi32>, %b: vector<64xi32>,
                               %x: vector<64xbf16>, %y: vector<64xbf16>) -> vector<64xbf16> {
  %c = arith.cmpi slt, %a, %b : vector<64xi32>
  %0 = arith.select %c, %x, %y : vector<64xi1>, vector<64xbf16>
  return %0 : vector<64xbf16>
}

// -----

// Unsigned compares are split like signed ones and keep their predicate.
// CHECK-LABEL: func.func @cmpi_unsigned_select_v64
// CHECK-COUNT-4: aievec.cmp %{{.*}}, %{{.*}} {pred = "ult"} : vector<16xi32>, vector<16xi32>, ui32
// CHECK-COUNT-4: aievec.cmp %{{.*}}, %{{.*}} {pred = "ule"} : vector<16xi32>, vector<16xi32>, ui32
// CHECK-COUNT-2: aievec.cmp %{{.*}}, %{{.*}} {pred = "ugt"} : vector<32xi16>, vector<32xi16>, ui32
// CHECK-COUNT-2: aievec.cmp %{{.*}}, %{{.*}} {pred = "uge"} : vector<32xi16>, vector<32xi16>, ui32
// CHECK-NOT: arith.cmpi
func.func @cmpi_unsigned_select_v64(%a: vector<64xi32>, %b: vector<64xi32>,
                                    %c: vector<64xi16>, %d: vector<64xi16>,
                                    %x: vector<64xi32>, %y: vector<64xi32>,
                                    %s: vector<64xi16>, %t: vector<64xi16>)
    -> (vector<64xi32>, vector<64xi32>, vector<64xi16>, vector<64xi16>) {
  %m0 = arith.cmpi ult, %a, %b : vector<64xi32>
  %0 = arith.select %m0, %x, %y : vector<64xi1>, vector<64xi32>
  %m1 = arith.cmpi ule, %a, %b : vector<64xi32>
  %1 = arith.select %m1, %x, %y : vector<64xi1>, vector<64xi32>
  %m2 = arith.cmpi ugt, %c, %d : vector<64xi16>
  %2 = arith.select %m2, %s, %t : vector<64xi1>, vector<64xi16>
  %m3 = arith.cmpi uge, %c, %d : vector<64xi16>
  %3 = arith.select %m3, %s, %t : vector<64xi1>, vector<64xi16>
  return %0, %1, %2, %3 : vector<64xi32>, vector<64xi32>, vector<64xi16>, vector<64xi16>
}

// -----

// Rank 2 bf16: 32-lane parts.
// CHECK-LABEL: func.func @cmpf_select_2x32bf16
// CHECK-COUNT-2: aievec.cmp %{{.*}}, %{{.*}} {pred = "sgt"} : vector<32xbf16>, vector<32xbf16>, ui32
// CHECK: %[[C:.*]] = aievec.concat %{{.*}}, %{{.*}} : vector<32xbf16>, vector<64xbf16>
// CHECK: vector.shape_cast %[[C]] : vector<64xbf16> to vector<2x32xbf16>
func.func @cmpf_select_2x32bf16(%a: vector<2x32xbf16>, %b: vector<2x32xbf16>,
                                %x: vector<2x32xbf16>, %y: vector<2x32xbf16>) -> vector<2x32xbf16> {
  %c = arith.cmpf ogt, %a, %b : vector<2x32xbf16>
  %0 = arith.select %c, %x, %y : vector<2x32xi1>, vector<2x32xbf16>
  return %0 : vector<2x32xbf16>
}

// -----

// Every ordered predicate is split with its select.
// CHECK-LABEL: func.func @cmpf_ordered_select_v64bf16
// CHECK-COUNT-2: aievec.cmp %{{.*}}, %{{.*}} {pred = "eq"} : vector<32xbf16>, vector<32xbf16>, ui32
// CHECK-COUNT-2: aievec.cmp %{{.*}}, %{{.*}} {pred = "ne"} : vector<32xbf16>, vector<32xbf16>, ui32
// CHECK-COUNT-2: aievec.cmp %{{.*}}, %{{.*}} {pred = "slt"} : vector<32xbf16>, vector<32xbf16>, ui32
// CHECK-COUNT-2: aievec.cmp %{{.*}}, %{{.*}} {pred = "sle"} : vector<32xbf16>, vector<32xbf16>, ui32
// CHECK-COUNT-2: aievec.cmp %{{.*}}, %{{.*}} {pred = "sgt"} : vector<32xbf16>, vector<32xbf16>, ui32
// CHECK-COUNT-2: aievec.cmp %{{.*}}, %{{.*}} {pred = "sge"} : vector<32xbf16>, vector<32xbf16>, ui32
// CHECK-NOT: vector<64xi1>
// CHECK: return
func.func @cmpf_ordered_select_v64bf16(%a: vector<64xbf16>, %b: vector<64xbf16>,
                                       %x: vector<64xbf16>, %y: vector<64xbf16>)
    -> (vector<64xbf16>, vector<64xbf16>, vector<64xbf16>, vector<64xbf16>,
        vector<64xbf16>, vector<64xbf16>) {
  %c0 = arith.cmpf oeq, %a, %b : vector<64xbf16>
  %0 = arith.select %c0, %x, %y : vector<64xi1>, vector<64xbf16>
  %c1 = arith.cmpf one, %a, %b : vector<64xbf16>
  %1 = arith.select %c1, %x, %y : vector<64xi1>, vector<64xbf16>
  %c2 = arith.cmpf olt, %a, %b : vector<64xbf16>
  %2 = arith.select %c2, %x, %y : vector<64xi1>, vector<64xbf16>
  %c3 = arith.cmpf ole, %a, %b : vector<64xbf16>
  %3 = arith.select %c3, %x, %y : vector<64xi1>, vector<64xbf16>
  %c4 = arith.cmpf ogt, %a, %b : vector<64xbf16>
  %4 = arith.select %c4, %x, %y : vector<64xi1>, vector<64xbf16>
  %c5 = arith.cmpf oge, %a, %b : vector<64xbf16>
  %5 = arith.select %c5, %x, %y : vector<64xi1>, vector<64xbf16>
  return %0, %1, %2, %3, %4, %5 : vector<64xbf16>, vector<64xbf16>, vector<64xbf16>,
                                  vector<64xbf16>, vector<64xbf16>, vector<64xbf16>
}
// -----

// A 32-lane bf16 compare is one the lowering takes, but the i32 select on it
// is not: both are split into 16-lane parts, each compare built again from
// the compare's operands.
// CHECK-LABEL: func.func @cmpf_v32bf16_select_v32i32
// CHECK-SAME: (%[[A:.*]]: vector<32xbf16>, %[[B:.*]]: vector<32xbf16>, %[[X:.*]]: vector<32xi32>, %[[Y:.*]]: vector<32xi32>)
// CHECK: %[[A0:.*]] = aievec.ext %[[A]] {index = 0 : i8} : vector<32xbf16>, vector<16xbf16>
// CHECK: %[[B0:.*]] = aievec.ext %[[B]] {index = 0 : i8} : vector<32xbf16>, vector<16xbf16>
// CHECK: aievec.cmp %{{.*}}, %{{.*}} {pred = "slt"} : vector<32xbf16>, vector<32xbf16>, ui32
// CHECK: aievec.sel %{{.*}}, %{{.*}}, %{{.*}} : vector<16xi32>, vector<16xi32>, ui32, vector<16xi32>
// CHECK: %[[A1:.*]] = aievec.ext %[[A]] {index = 1 : i8} : vector<32xbf16>, vector<16xbf16>
// CHECK: aievec.cmp %{{.*}}, %{{.*}} {pred = "slt"} : vector<32xbf16>, vector<32xbf16>, ui32
// CHECK: aievec.sel %{{.*}}, %{{.*}}, %{{.*}} : vector<16xi32>, vector<16xi32>, ui32, vector<16xi32>
// CHECK: %[[R:.*]] = aievec.concat %{{.*}}, %{{.*}} : vector<16xi32>, vector<32xi32>
// CHECK: return %[[R]] : vector<32xi32>
func.func @cmpf_v32bf16_select_v32i32(%a: vector<32xbf16>, %b: vector<32xbf16>,
                                      %x: vector<32xi32>, %y: vector<32xi32>) -> vector<32xi32> {
  %c = arith.cmpf olt, %a, %b : vector<32xbf16>
  %0 = arith.select %c, %x, %y : vector<32xi1>, vector<32xi32>
  return %0 : vector<32xi32>
}

// -----

// An i16 compare selecting i32: 16-lane parts, which the i32 select takes and
// the i16 compare pads to 32 lanes.
// CHECK-LABEL: func.func @cmpi_v64i16_select_v64i32
// CHECK-COUNT-4: aievec.cmp %{{.*}}, %{{.*}} {pred = "sgt"} : vector<32xi16>, vector<32xi16>, ui32
// CHECK: aievec.concat %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : vector<16xi32>, vector<64xi32>
func.func @cmpi_v64i16_select_v64i32(%a: vector<64xi16>, %b: vector<64xi16>,
                                     %x: vector<64xi32>, %y: vector<64xi32>) -> vector<64xi32> {
  %c = arith.cmpi sgt, %a, %b : vector<64xi16>
  %0 = arith.select %c, %x, %y : vector<64xi1>, vector<64xi32>
  return %0 : vector<64xi32>
}

// -----

// More than nine parts: aievec.ext indices run up to 15.
// CHECK-LABEL: func.func @maximumf_v512bf16
// CHECK-SAME: (%[[A:.*]]: vector<512xbf16>, %[[B:.*]]: vector<512xbf16>)
// CHECK-COUNT-15: aievec.max
// CHECK: aievec.ext %[[A]] {index = 15 : i8} : vector<512xbf16>, vector<32xbf16>
// CHECK: aievec.max
// CHECK: aievec.concat
// CHECK-SAME: vector<32xbf16>, vector<512xbf16>
func.func @maximumf_v512bf16(%a: vector<512xbf16>, %b: vector<512xbf16>) -> vector<512xbf16> {
  %0 = arith.maximumf %a, %b : vector<512xbf16>
  return %0 : vector<512xbf16>
}

// -----

// Integer add and sub are left to LLVM, which takes one 512-bit register;
// wider ones are split into registers.

// CHECK-LABEL: func.func @addi_v64i32
// CHECK-SAME: (%[[A:.*]]: vector<64xi32>, %[[B:.*]]: vector<64xi32>)
// CHECK: %[[A0:.*]] = aievec.ext %[[A]] {index = 0 : i8} : vector<64xi32>, vector<16xi32>
// CHECK: %[[B0:.*]] = aievec.ext %[[B]] {index = 0 : i8} : vector<64xi32>, vector<16xi32>
// CHECK: %[[S0:.*]] = arith.addi %[[A0]], %[[B0]] : vector<16xi32>
// CHECK-COUNT-3: arith.addi %{{.*}}, %{{.*}} : vector<16xi32>
// CHECK: %[[R:.*]] = aievec.concat %[[S0]], %{{.*}}, %{{.*}}, %{{.*}} : vector<16xi32>, vector<64xi32>
// CHECK: return %[[R]] : vector<64xi32>
// AIE2-LABEL: func.func @addi_v64i32
// AIE2-NOT: aievec
// AIE2: arith.addi %{{.*}}, %{{.*}} : vector<64xi32>
func.func @addi_v64i32(%a: vector<64xi32>, %b: vector<64xi32>) -> vector<64xi32> {
  %0 = arith.addi %a, %b : vector<64xi32>
  return %0 : vector<64xi32>
}

// -----

// Wider than a register and not a multiple of it: parts of the widest power
// of two that divides the lane count.
// CHECK-LABEL: func.func @addi_v24i32_v48i16_v96i8
// CHECK-COUNT-3: arith.addi %{{.*}}, %{{.*}} : vector<8xi32>
// CHECK: aievec.concat {{.*}} : vector<8xi32>, vector<24xi32>
// CHECK-COUNT-3: arith.addi %{{.*}}, %{{.*}} : vector<16xi16>
// CHECK: aievec.concat {{.*}} : vector<16xi16>, vector<48xi16>
// CHECK-COUNT-3: arith.subi %{{.*}}, %{{.*}} : vector<32xi8>
// CHECK: aievec.concat {{.*}} : vector<32xi8>, vector<96xi8>
func.func @addi_v24i32_v48i16_v96i8(%a: vector<24xi32>, %b: vector<48xi16>,
                                    %c: vector<96xi8>, %d: vector<96xi8>)
    -> (vector<24xi32>, vector<48xi16>, vector<96xi8>) {
  %0 = arith.addi %a, %a : vector<24xi32>
  %1 = arith.addi %b, %b : vector<48xi16>
  %2 = arith.subi %c, %d : vector<96xi8>
  return %0, %1, %2 : vector<24xi32>, vector<48xi16>, vector<96xi8>
}

// -----

// CHECK-LABEL: func.func @subi_8x16xi8
// CHECK-SAME: (%[[A:.*]]: vector<8x16xi8>, %[[B:.*]]: vector<8x16xi8>)
// CHECK-DAG: %[[FA:.*]] = vector.shape_cast %[[A]] : vector<8x16xi8> to vector<128xi8>
// CHECK-DAG: %[[FB:.*]] = vector.shape_cast %[[B]] : vector<8x16xi8> to vector<128xi8>
// CHECK: arith.subi %{{.*}}, %{{.*}} : vector<64xi8>
// CHECK: arith.subi %{{.*}}, %{{.*}} : vector<64xi8>
// CHECK: %[[C:.*]] = aievec.concat %{{.*}}, %{{.*}} : vector<64xi8>, vector<128xi8>
// CHECK: vector.shape_cast %[[C]] : vector<128xi8> to vector<8x16xi8>
func.func @subi_8x16xi8(%a: vector<8x16xi8>, %b: vector<8x16xi8>) -> vector<8x16xi8> {
  %0 = arith.subi %a, %b : vector<8x16xi8>
  return %0 : vector<8x16xi8>
}

// -----

// The parts of an integer add feed the parts of a compare split with its
// select directly; a broadcast operand is built again at the part width.
// CHECK-LABEL: func.func @addi_cmpi_select_v64i32
// CHECK-SAME: (%[[A:.*]]: vector<64xi32>, %[[N:.*]]: i32, %[[X:.*]]: vector<64xi32>, %[[Y:.*]]: vector<64xi32>)
// CHECK: %[[A0:.*]] = aievec.ext %[[A]] {index = 0 : i8} : vector<64xi32>, vector<16xi32>
// CHECK: %[[NB:.*]] = aievec.broadcast_scalar %[[N]] : i32, vector<16xi32>
// CHECK: %[[S0:.*]] = arith.addi %[[A0]], %[[NB]] : vector<16xi32>
// CHECK-COUNT-3: arith.addi %{{.*}}, %[[NB]] : vector<16xi32>
// CHECK-NOT: aievec.concat
// CHECK: %[[X0:.*]] = aievec.ext %[[X]] {index = 0 : i8} : vector<64xi32>, vector<16xi32>
// CHECK: aievec.cmp %[[S0]], %[[X0]] {pred = "slt"} : vector<16xi32>, vector<16xi32>, ui32
// CHECK-NOT: vector<64xi1>
// CHECK: return
func.func @addi_cmpi_select_v64i32(%a: vector<64xi32>, %n: i32,
                                   %x: vector<64xi32>, %y: vector<64xi32>) -> vector<64xi32> {
  %nb = vector.broadcast %n : i32 to vector<64xi32>
  %s = arith.addi %a, %nb : vector<64xi32>
  %c = arith.cmpi slt, %s, %x : vector<64xi32>
  %0 = arith.select %c, %x, %y : vector<64xi1>, vector<64xi32>
  return %0 : vector<64xi32>
}

// -----

// Rank 2, with an integer subtract feeding the compare and a splat selected:
// all of it is split into 16-lane parts.
// CHECK-LABEL: func.func @subi_cmpi_select_8x8
// CHECK-NOT: vector<64xi1>
// CHECK-COUNT-4: aievec.sel %{{.*}}, %{{.*}}, %{{.*}} : vector<32xbf16>, vector<32xbf16>, ui32, vector<32xbf16>
// CHECK: %[[C:.*]] = aievec.concat %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : vector<16xbf16>, vector<64xbf16>
// CHECK: vector.shape_cast %[[C]] : vector<64xbf16> to vector<8x8xbf16>
func.func @subi_cmpi_select_8x8(%r: vector<8x8xi32>, %c: vector<8x8xi32>,
                                %s: vector<8x8xbf16>) -> vector<8x8xbf16> {
  %k = arith.constant dense<512> : vector<8x8xi32>
  %ninf = arith.constant dense<0xFF80> : vector<8x8xbf16>
  %d = arith.subi %r, %c : vector<8x8xi32>
  %m = arith.cmpi slt, %d, %k : vector<8x8xi32>
  %o = arith.select %m, %s, %ninf : vector<8x8xi1>, vector<8x8xbf16>
  return %o : vector<8x8xbf16>
}

// -----

// A compare with another user stays for that user; the select is split with
// compares of its own.
// CHECK-LABEL: func.func @cmpi_two_users
// CHECK: %[[M:.*]] = arith.cmpi slt, %{{.*}}, %{{.*}} : vector<64xi32>
// CHECK-COUNT-4: aievec.cmp %{{.*}}, %{{.*}} {pred = "slt"} : vector<16xi32>, vector<16xi32>, ui32
// CHECK: %[[O:.*]] = aievec.concat %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : vector<16xbf16>, vector<64xbf16>
// CHECK: return %[[O]], %[[M]]
func.func @cmpi_two_users(%d: vector<64xi32>, %k: vector<64xi32>, %s: vector<64xbf16>,
                          %t: vector<64xbf16>) -> (vector<64xbf16>, vector<64xi1>) {
  %m = arith.cmpi slt, %d, %k : vector<64xi32>
  %o = arith.select %m, %s, %t : vector<64xi1>, vector<64xbf16>
  return %o, %m : vector<64xbf16>, vector<64xi1>
}

// -----

// Signed i16 min and max take one 512-bit register (32 lanes): a 64-lane one
// is two. AIE2 leaves them.
// CHECK-LABEL: func.func @minmax_v64i16
// CHECK-SAME: (%[[A:.*]]: vector<64xi16>, %[[B:.*]]: vector<64xi16>)
// CHECK-DAG: %[[A0:.*]] = aievec.ext %[[A]] {index = 0 : i8} : vector<64xi16>, vector<32xi16>
// CHECK-DAG: %[[A1:.*]] = aievec.ext %[[A]] {index = 1 : i8} : vector<64xi16>, vector<32xi16>
// CHECK-DAG: %[[B0:.*]] = aievec.ext %[[B]] {index = 0 : i8} : vector<64xi16>, vector<32xi16>
// CHECK-DAG: %[[B1:.*]] = aievec.ext %[[B]] {index = 1 : i8} : vector<64xi16>, vector<32xi16>
// CHECK-DAG: %[[N0:.*]] = aievec.min %[[A0]], %[[B0]] : vector<32xi16>
// CHECK-DAG: %[[N1:.*]] = aievec.min %[[A1]], %[[B1]] : vector<32xi16>
// CHECK-DAG: %[[X0:.*]] = aievec.max %[[A0]], %[[B0]] : vector<32xi16>
// CHECK-DAG: %[[X1:.*]] = aievec.max %[[A1]], %[[B1]] : vector<32xi16>
// CHECK-DAG: %[[N:.*]] = aievec.concat %[[N0]], %[[N1]] : vector<32xi16>, vector<64xi16>
// CHECK-DAG: %[[X:.*]] = aievec.concat %[[X0]], %[[X1]] : vector<32xi16>, vector<64xi16>
// CHECK: return %[[N]], %[[X]]
// AIE2-LABEL: func.func @minmax_v64i16
// AIE2: arith.minsi %{{.*}}, %{{.*}} : vector<64xi16>
// AIE2: arith.maxsi %{{.*}}, %{{.*}} : vector<64xi16>
func.func @minmax_v64i16(%a: vector<64xi16>, %b: vector<64xi16>) -> (vector<64xi16>, vector<64xi16>) {
  %0 = arith.minsi %a, %b : vector<64xi16>
  %1 = arith.maxsi %a, %b : vector<64xi16>
  return %0, %1 : vector<64xi16>, vector<64xi16>
}

// -----

// A float multiply below 16 lanes is done in 16.
// CHECK-LABEL: func.func @mulf_v8f32
// CHECK-SAME: (%[[A:.*]]: vector<8xf32>, %[[B:.*]]: vector<8xf32>)
// CHECK-DAG: %[[WA:.*]] = aievec.concat %[[A]], %[[A]] : vector<8xf32>, vector<16xf32>
// CHECK-DAG: %[[WB:.*]] = aievec.concat %[[B]], %[[B]] : vector<8xf32>, vector<16xf32>
// CHECK: %[[M:.*]] = aievec.mul_elem %[[WA]], %[[WB]] : vector<16xf32>, vector<16xf32>, vector<16xf32>
// CHECK: %[[R:.*]] = aievec.cast %[[M]] {isResAcc = false} : vector<16xf32>, vector<16xf32>
// CHECK: %[[E:.*]] = aievec.ext %[[R]] {index = 0 : i8} : vector<16xf32>, vector<8xf32>
// CHECK: return %[[E]] : vector<8xf32>
// AIE2-LABEL: func.func @mulf_v8f32
// AIE2-NOT: aievec
func.func @mulf_v8f32(%a: vector<8xf32>, %b: vector<8xf32>) -> vector<8xf32> {
  %0 = arith.mulf %a, %b : vector<8xf32>
  return %0 : vector<8xf32>
}

// -----

// A 64-lane i16 multiply: one 64-lane mul_elem into acc32, then shuffles for
// the low 16 bits; lowered whatever its users (AIE2P has no 64-lane i16 MAC to fuse into).
// CHECK-LABEL: func.func @muli_v64i16
// CHECK-SAME: (%[[A:.*]]: vector<64xi16>, %[[B:.*]]: vector<64xi16>, %[[C:.*]]: vector<64xi16>)
// CHECK: %[[P:.*]] = aievec.mul_elem %[[A]], %[[B]] : vector<64xi16>, vector<64xi16>, vector<64xi32>
// CHECK: %[[V:.*]] = aievec.cast %[[P]] {isResAcc = false} : vector<64xi32>, vector<64xi32>
// CHECK: %[[S0:.*]] = aievec.shuffle %{{.*}}, %{{.*}} [t16_32x2_lo] : vector<32xi16>
// CHECK: %[[S1:.*]] = aievec.shuffle %{{.*}}, %{{.*}} [t16_32x2_lo] : vector<32xi16>
// CHECK: aievec.concat %[[S0]], %[[S1]] : vector<32xi16>, vector<64xi16>
// CHECK: %[[Q:.*]] = aievec.mul_elem %[[A]], %[[C]] : vector<64xi16>, vector<64xi16>, vector<64xi32>
// CHECK-COUNT-2: aievec.shuffle %{{.*}}, %{{.*}} [t16_32x2_lo] : vector<32xi16>
// CHECK-NOT: arith.muli
// AIE2-LABEL: func.func @muli_v64i16
// AIE2-COUNT-2: arith.muli
func.func @muli_v64i16(%a: vector<64xi16>, %b: vector<64xi16>, %c: vector<64xi16>) -> (vector<64xi16>, vector<64xi16>) {
  %0 = arith.muli %a, %b : vector<64xi16>
  %1 = arith.muli %a, %c : vector<64xi16>
  %2 = arith.addi %1, %b : vector<64xi16>
  return %0, %2 : vector<64xi16>, vector<64xi16>
}

// -----

// bf16 <-> f32 conversions below 16 lanes are done in 16.
// CHECK-LABEL: func.func @extf_v8bf16
// CHECK-SAME: (%[[A:.*]]: vector<8xbf16>)
// CHECK: %[[W:.*]] = aievec.concat %[[A]], %[[A]] : vector<8xbf16>, vector<16xbf16>
// CHECK: %[[U:.*]] = aievec.ups %[[W]] {shift = 0 : i8} : vector<16xbf16>, vector<16xf32>
// CHECK: %[[R:.*]] = aievec.cast %[[U]] {isResAcc = false} : vector<16xf32>, vector<16xf32>
// CHECK: %[[E:.*]] = aievec.ext %[[R]] {index = 0 : i8} : vector<16xf32>, vector<8xf32>
// CHECK: return %[[E]] : vector<8xf32>
func.func @extf_v8bf16(%a: vector<8xbf16>) -> vector<8xf32> {
  %0 = arith.extf %a : vector<8xbf16> to vector<8xf32>
  return %0 : vector<8xf32>
}

// -----

// A clamp into a trunci that is not an SRS chain (bounds not constant, no
// shift) is split like any other i16 min and max.
// CHECK-LABEL: func.func @clamp_v64i16_not_srs
// CHECK-COUNT-2: aievec.max {{.*}} : vector<32xi16>
// CHECK-COUNT-2: aievec.min {{.*}} : vector<32xi16>
// CHECK-NOT: arith.maxsi
// CHECK-NOT: arith.minsi
func.func @clamp_v64i16_not_srs(%a: vector<64xi16>, %lo: vector<64xi16>, %hi: vector<64xi16>) -> vector<64xi8> {
  %0 = arith.maxsi %a, %lo : vector<64xi16>
  %1 = arith.minsi %0, %hi : vector<64xi16>
  %2 = arith.trunci %1 : vector<64xi16> to vector<64xi8>
  return %2 : vector<64xi8>
}

// -----

// CHECK-LABEL: func.func @truncf_v8f32
// CHECK-SAME: (%[[A:.*]]: vector<8xf32>)
// CHECK: %[[W:.*]] = aievec.concat %[[A]], %[[A]] : vector<8xf32>, vector<16xf32>
// CHECK: %[[C:.*]] = aievec.cast %[[W]] {isResAcc = true} : vector<16xf32>, vector<16xf32>
// CHECK: %[[S:.*]] = aievec.srs %[[C]], %{{.*}} : vector<16xf32>, i32, vector<16xbf16>
// CHECK: %[[E:.*]] = aievec.ext %[[S]] {index = 0 : i8} : vector<16xbf16>, vector<8xbf16>
// CHECK: return %[[E]] : vector<8xbf16>
func.func @truncf_v8f32(%a: vector<8xf32>) -> vector<8xbf16> {
  %0 = arith.truncf %a : vector<8xf32> to vector<8xbf16>
  return %0 : vector<8xbf16>
}

// -----

// The operands of a 64-lane i16 multiply stay i16 when they are widened from
// i8: there is no 64-lane i8 multiply.
// CHECK-LABEL: func.func @muli_v64i16_widened
// CHECK: aievec.mul_elem %{{.*}}, %{{.*}} : vector<64xi16>, vector<64xi16>, vector<64xi32>
// CHECK-NOT: arith.muli
func.func @muli_v64i16_widened(%a: vector<64xi8>, %b: vector<64xi8>) -> vector<64xi16> {
  %0 = arith.extsi %a : vector<64xi8> to vector<64xi16>
  %1 = arith.extsi %b : vector<64xi8> to vector<64xi16>
  %2 = arith.muli %0, %1 : vector<64xi16>
  return %2 : vector<64xi16>
}

// -----

// A select below its native width is repeated, with its compare, to that
// width.
// CHECK-LABEL: func.func @cmpf_select_v8bf16
// CHECK-SAME: (%[[A:.*]]: vector<8xbf16>, %[[B:.*]]: vector<8xbf16>)
// CHECK-DAG: aievec.concat %[[A]], %[[A]] : vector<8xbf16>, vector<16xbf16>
// CHECK-DAG: aievec.concat %[[B]], %[[B]] : vector<8xbf16>, vector<16xbf16>
// CHECK: %[[M:.*]] = aievec.cmp %{{.*}}, %{{.*}} {pred = "slt"} : vector<32xbf16>, vector<32xbf16>, ui32
// CHECK: %[[S:.*]] = aievec.sel %{{.*}}, %{{.*}}, %[[M]] : vector<32xbf16>, vector<32xbf16>, ui32, vector<32xbf16>
// CHECK: %[[H:.*]] = aievec.ext %[[S]] {index = 0 : i8} : vector<32xbf16>, vector<16xbf16>
// CHECK: %[[E:.*]] = aievec.ext %[[H]] {index = 0 : i8} : vector<16xbf16>, vector<8xbf16>
// CHECK: return %[[E]] : vector<8xbf16>
func.func @cmpf_select_v8bf16(%a: vector<8xbf16>, %b: vector<8xbf16>) -> vector<8xbf16> {
  %c = arith.cmpf olt, %a, %b : vector<8xbf16>
  %0 = arith.select %c, %a, %b : vector<8xi1>, vector<8xbf16>
  return %0 : vector<8xbf16>
}

// -----

// A float reduction below 16 lanes is padded to one register (16 f32 or 32
// bf16 lanes); an add with -0.
// CHECK-LABEL: func.func @reduce_add_v8f32
// CHECK-SAME: (%[[A:.*]]: vector<8xf32>, %[[ACC:.*]]: f32)
// CHECK: %[[I:.*]] = arith.constant dense<-0.000000e+00> : vector<8xf32>
// CHECK: %[[P:.*]] = aievec.concat %[[A]], %[[I]] : vector<8xf32>, vector<16xf32>
// CHECK: aievec.shift %[[P]], %[[P]]
// CHECK: %[[X:.*]] = aievec.ext_elem %{{.*}}, %{{.*}} : vector<16xf32>, i32, f32
// CHECK: arith.addf %[[X]], %[[ACC]] : f32
func.func @reduce_add_v8f32(%a: vector<8xf32>, %acc: f32) -> f32 {
  %0 = vector.reduction <add>, %a, %acc : vector<8xf32> into f32
  return %0 : f32
}

// -----

// A max or min is padded with copies of its own lanes.
// CHECK-LABEL: func.func @reduce_max_v8bf16
// CHECK-SAME: (%[[A:.*]]: vector<8xbf16>)
// CHECK: %[[P:.*]] = aievec.concat %[[A]], %[[A]], %[[A]], %[[A]] : vector<8xbf16>, vector<32xbf16>
// CHECK: aievec.max %[[P]], %{{.*}} : vector<32xbf16>
// CHECK: aievec.ext_elem %{{.*}}, %{{.*}} : vector<32xbf16>, i32, bf16
func.func @reduce_max_v8bf16(%a: vector<8xbf16>) -> bf16 {
  %0 = vector.reduction <maximumf>, %a : vector<8xbf16> into bf16
  return %0 : bf16
}

// -----

// CHECK-LABEL: func.func @mulf_v8bf16
// CHECK-SAME: (%[[A:.*]]: vector<8xbf16>, %[[B:.*]]: vector<8xbf16>)
// CHECK-DAG: %[[WA:.*]] = aievec.concat %[[A]], %[[A]] : vector<8xbf16>, vector<16xbf16>
// CHECK-DAG: %[[WB:.*]] = aievec.concat %[[B]], %[[B]] : vector<8xbf16>, vector<16xbf16>
// CHECK: %[[M:.*]] = aievec.mul_elem %[[WA]], %[[WB]] : vector<16xbf16>, vector<16xbf16>, vector<16xf32>
// CHECK: %[[S:.*]] = aievec.srs %[[M]], %{{.*}} : vector<16xf32>, i32, vector<16xbf16>
// CHECK: %[[E:.*]] = aievec.ext %[[S]] {index = 0 : i8} : vector<16xbf16>, vector<8xbf16>
// CHECK: return %[[E]] : vector<8xbf16>
func.func @mulf_v8bf16(%a: vector<8xbf16>, %b: vector<8xbf16>) -> vector<8xbf16> {
  %0 = arith.mulf %a, %b : vector<8xbf16>
  return %0 : vector<8xbf16>
}

// -----

// CHECK-LABEL: func.func @mulf_v4f32
// CHECK-SAME: (%[[A:.*]]: vector<4xf32>, %[[B:.*]]: vector<4xf32>)
// CHECK-DAG: %[[WA:.*]] = aievec.concat %[[A]], %[[A]], %[[A]], %[[A]] : vector<4xf32>, vector<16xf32>
// CHECK-DAG: %[[WB:.*]] = aievec.concat %[[B]], %[[B]], %[[B]], %[[B]] : vector<4xf32>, vector<16xf32>
// CHECK: %[[M:.*]] = aievec.mul_elem %[[WA]], %[[WB]] : vector<16xf32>, vector<16xf32>, vector<16xf32>
// CHECK: %[[R:.*]] = aievec.cast %[[M]] {isResAcc = false} : vector<16xf32>, vector<16xf32>
// CHECK: %[[E:.*]] = aievec.ext %[[R]] {index = 0 : i8} : vector<16xf32>, vector<4xf32>
// CHECK: return %[[E]] : vector<4xf32>
func.func @mulf_v4f32(%a: vector<4xf32>, %b: vector<4xf32>) -> vector<4xf32> {
  %0 = arith.mulf %a, %b : vector<4xf32>
  return %0 : vector<4xf32>
}

// -----

// Padding with an infinity would make an all-NaN maxnumf return -inf; copies
// of the lanes keep it NaN.
// CHECK-LABEL: func.func @reduce_maxnumf_v8bf16
// CHECK-SAME: (%[[A:.*]]: vector<8xbf16>)
// CHECK-NOT: arith.constant dense
// CHECK: %[[P:.*]] = aievec.concat %[[A]], %[[A]], %[[A]], %[[A]] : vector<8xbf16>, vector<32xbf16>
// CHECK: aievec.max %[[P]], %{{.*}} : vector<32xbf16>
func.func @reduce_maxnumf_v8bf16(%a: vector<8xbf16>) -> bf16 {
  %0 = vector.reduction <maxnumf>, %a : vector<8xbf16> into bf16
  return %0 : bf16
}

// -----

// CHECK-LABEL: func.func @reduce_add_v8bf16
// CHECK-SAME: (%[[A:.*]]: vector<8xbf16>, %[[ACC:.*]]: bf16)
// CHECK: %[[I:.*]] = arith.constant dense<-0.000000e+00> : vector<8xbf16>
// CHECK: aievec.concat %[[A]], %[[I]], %[[I]], %[[I]] : vector<8xbf16>, vector<32xbf16>
func.func @reduce_add_v8bf16(%a: vector<8xbf16>, %acc: bf16) -> bf16 {
  %0 = vector.reduction <add>, %a, %acc : vector<8xbf16> into bf16
  return %0 : bf16
}

// -----

// Not padded: f32 max and min, which AIE2P does not lower at a full register
// either, and element types other than bf16 and f32.
// CHECK-LABEL: func.func @reduce_minimumf_v8f32
// CHECK: vector.reduction <minimumf>, %{{.*}}, %{{.*}} : vector<8xf32> into f32
// CHECK-NOT: aievec.concat
// CHECK-LABEL: func.func @reduce_add_v4f64
// CHECK: vector.reduction <add>, %{{.*}}, %{{.*}} : vector<4xf64> into f64
// CHECK-NOT: aievec.concat
func.func @reduce_minimumf_v8f32(%a: vector<8xf32>, %acc: f32) -> f32 {
  %0 = vector.reduction <minimumf>, %a, %acc : vector<8xf32> into f32
  return %0 : f32
}
func.func @reduce_add_v4f64(%a: vector<4xf64>, %acc: f64) -> f64 {
  %0 = vector.reduction <add>, %a, %acc : vector<4xf64> into f64
  return %0 : f64
}

// -----

// Not padded: a kind AIE2P does not lower, and lanes that do not divide a
// register.
// CHECK-LABEL: func.func @reduce_mul_v8f32
// CHECK: vector.reduction <mul>, %{{.*}}, %{{.*}} : vector<8xf32> into f32
// CHECK-NOT: aievec.concat
// CHECK-LABEL: func.func @reduce_add_v12f32
// CHECK: vector.reduction <add>, %{{.*}}, %{{.*}} : vector<12xf32> into f32
// CHECK-NOT: aievec.concat
func.func @reduce_mul_v8f32(%a: vector<8xf32>, %acc: f32) -> f32 {
  %0 = vector.reduction <mul>, %a, %acc : vector<8xf32> into f32
  return %0 : f32
}
func.func @reduce_add_v12f32(%a: vector<12xf32>, %acc: f32) -> f32 {
  %0 = vector.reduction <add>, %a, %acc : vector<12xf32> into f32
  return %0 : f32
}
