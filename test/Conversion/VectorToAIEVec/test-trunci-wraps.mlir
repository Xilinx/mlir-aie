//===- test-trunci-wraps.mlir ----------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt %s --convert-vector-to-aievec="aie-target=aie2" | FileCheck %s
// RUN: aie-opt %s --convert-vector-to-aievec="aie-target=aie2p" | FileCheck %s
// RUN: aie-opt %s --convert-vector-to-aievec="aie-target=aie2" --convert-aievec-to-llvm="aie-target=aie2" | FileCheck %s --check-prefixes=LLVM,AIE2
// RUN: aie-opt %s --convert-vector-to-aievec="aie-target=aie2p" --convert-aievec-to-llvm="aie-target=aie2p" | FileCheck %s --check-prefixes=LLVM,AIE2P

// An arith.trunci wraps its lanes, also when the next op widens them again and
// when the core saturates: an i32 lane of 200000 is 3392 as i16. So it takes the
// low bits with shuffles, which no mode of the core changes, and not with an
// SRS, which clamps to 32767 when saturation is on.

// CHECK-LABEL: func.func @trunci_extsi_i32_i16
// CHECK-SAME: %[[V:.*]]: vector<16xi32>
// CHECK-NOT: aievec.srs
// CHECK: %[[B:.*]] = vector.bitcast %[[V]] : vector<16xi32> to vector<32xi16>
// CHECK: %[[S:.*]] = aievec.shuffle %[[B]], %[[B]] [t16_32x2_lo] : vector<32xi16>
// CHECK: %[[N:.*]] = aievec.ext %[[S]] {index = 0 : i8} : vector<32xi16>, vector<16xi16>
// CHECK: %[[UPS:.*]] = aievec.ups %[[N]] {shift = 0 : i8} : vector<16xi16>, vector<16xi32>
// CHECK: %[[RES:.*]] = aievec.cast %[[UPS]] {isResAcc = false}
// CHECK: return %[[RES]]
func.func @trunci_extsi_i32_i16(%v: vector<16xi32>) -> vector<16xi32> {
  %narrow = arith.trunci %v : vector<16xi32> to vector<16xi16>
  %wide = arith.extsi %narrow : vector<16xi16> to vector<16xi32>
  return %wide : vector<16xi32>
}

// 16 lanes of i8, which no SRS of AIE2 gives.

// CHECK-LABEL: func.func @trunci_extsi_i32_i8_16
// CHECK-SAME: %[[V:.*]]: vector<16xi32>
// CHECK-NOT: aievec.srs
// CHECK: %[[B:.*]] = vector.bitcast %[[V]] : vector<16xi32> to vector<64xi8>
// CHECK: %[[S:.*]] = aievec.shuffle %[[B]] [t8_16x4] : vector<64xi8>
// CHECK: %[[N:.*]] = aievec.ext %[[S]] {index = 0 : i8} : vector<64xi8>, vector<16xi8>
// CHECK: aievec.ups %[[N]] {shift = 0 : i8} : vector<16xi8>, vector<16xi32>
// LLVM-LABEL: @trunci_extsi_i32_i8_16
// LLVM-NOT: aievec.
// LLVM-NOT: srs
// LLVM: %[[MODE:.*]] = llvm.mlir.constant(36 : i32) : i32
// AIE2: "xllvm.intr.aie2.vshuffle"(%{{.*}}, %{{.*}}, %[[MODE]])
// AIE2P: "xllvm.intr.aie2p.vshuffle"(%{{.*}}, %{{.*}}, %[[MODE]])
// LLVM-NOT: aievec.
// LLVM: return
func.func @trunci_extsi_i32_i8_16(%v: vector<16xi32>) -> vector<16xi32> {
  %narrow = arith.trunci %v : vector<16xi32> to vector<16xi8>
  %wide = arith.extsi %narrow : vector<16xi8> to vector<16xi32>
  return %wide : vector<16xi32>
}

// CHECK-LABEL: func.func @trunci_extsi_i32_i8
// CHECK-SAME: %[[V:.*]]: vector<32xi32>
// CHECK-NOT: aievec.srs
// CHECK-DAG: %[[LO:.*]] = aievec.ext %[[V]] {index = 0 : i8} : vector<32xi32>, vector<16xi32>
// CHECK-DAG: %[[HI:.*]] = aievec.ext %[[V]] {index = 1 : i8} : vector<32xi32>, vector<16xi32>
// CHECK-DAG: %[[BLO:.*]] = vector.bitcast %[[LO]]
// CHECK-DAG: %[[BHI:.*]] = vector.bitcast %[[HI]]
// CHECK: %[[S16:.*]] = aievec.shuffle %[[BLO]], %[[BHI]] [t16_32x2_lo] : vector<32xi16>
// CHECK: %[[B8:.*]] = vector.bitcast %[[S16]] : vector<32xi16> to vector<64xi8>
// CHECK: %[[S8:.*]] = aievec.shuffle %[[B8]], %[[B8]] [t8_64x2_lo] : vector<64xi8>
// CHECK: %[[N:.*]] = aievec.ext %[[S8]] {index = 0 : i8} : vector<64xi8>, vector<32xi8>
// CHECK: aievec.ups %[[N]] {shift = 0 : i8} : vector<32xi8>, vector<32xi32>
func.func @trunci_extsi_i32_i8(%v: vector<32xi32>) -> vector<32xi32> {
  %narrow = arith.trunci %v : vector<32xi32> to vector<32xi8>
  %wide = arith.extsi %narrow : vector<32xi8> to vector<32xi32>
  return %wide : vector<32xi32>
}

// The widening back to i16 goes through an i32 accumulator.

// CHECK-LABEL: func.func @trunci_extsi_i16_i8
// CHECK-NOT: aievec.srs
// CHECK: %[[S:.*]] = aievec.shuffle %{{.*}}, %{{.*}} [t8_64x2_lo] : vector<64xi8>
// CHECK: %[[N:.*]] = aievec.ext %[[S]] {index = 0 : i8} : vector<64xi8>, vector<32xi8>
// CHECK: %[[UPS:.*]] = aievec.ups %[[N]] {shift = 0 : i8} : vector<32xi8>, vector<32xi32>
// CHECK: %[[RES:.*]] = aievec.srs %[[UPS]], %{{.*}} : vector<32xi32>, i32, vector<32xi16>
// CHECK: return %[[RES]]
func.func @trunci_extsi_i16_i8(%v: vector<32xi16>) -> vector<32xi16> {
  %narrow = arith.trunci %v : vector<32xi16> to vector<32xi8>
  %wide = arith.extsi %narrow : vector<32xi8> to vector<32xi16>
  return %wide : vector<32xi16>
}

// A source of 256 bits is doubled for the shuffle.

// CHECK-LABEL: func.func @trunci_i16_i8_16
// CHECK-SAME: %[[V:.*]]: vector<16xi16>
// CHECK: %[[C:.*]] = aievec.concat %[[V]], %[[V]] : vector<16xi16>, vector<32xi16>
// CHECK: %[[B:.*]] = vector.bitcast %[[C]] : vector<32xi16> to vector<64xi8>
// CHECK: %[[S:.*]] = aievec.shuffle %[[B]], %[[B]] [t8_64x2_lo] : vector<64xi8>
// CHECK: %[[N:.*]] = aievec.ext %[[S]] {index = 0 : i8} : vector<64xi8>, vector<16xi8>
// CHECK: return %[[N]]
func.func @trunci_i16_i8_16(%v: vector<16xi16>) -> vector<16xi8> {
  %narrow = arith.trunci %v : vector<16xi16> to vector<16xi8>
  return %narrow : vector<16xi8>
}

// The conversion to bf16 widens its i16 lanes with an ups of its own.

// CHECK-LABEL: func.func @trunci_sitofp
// CHECK-NOT: aievec.srs
// CHECK: aievec.shuffle %{{.*}}, %{{.*}} [t16_32x2_lo] : vector<32xi16>
// CHECK: %[[N:.*]] = aievec.ext %{{.*}} {index = 0 : i8} : vector<32xi16>, vector<16xi16>
// CHECK: aievec.ups %[[N]] {shift = 0 : i8} : vector<16xi16>, vector<16xi32>
func.func @trunci_sitofp(%v: vector<16xi32>) -> vector<16xbf16> {
  %narrow = arith.trunci %v : vector<16xi32> to vector<16xi16>
  %fp = arith.sitofp %narrow : vector<16xi16> to vector<16xbf16>
  return %fp : vector<16xbf16>
}
