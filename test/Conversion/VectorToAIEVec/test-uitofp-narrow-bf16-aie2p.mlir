//===- test-uitofp-narrow-bf16-aie2p.mlir ----------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt %s -split-input-file --convert-vector-to-aievec='aie-target=aie2p' -cse | FileCheck %s

// i8 lanes are zero-extended by the byte interleave, then take the signed
// magic-number sequence: no flip, and the bf16 magic constant subtracted.
// CHECK-LABEL: func @u8_32
// CHECK-SAME: %[[A:.*]]: vector<32xi8>
// CHECK: %[[Z:.*]] = arith.constant dense<0> : vector<64xi8>
// CHECK: %[[P:.*]] = vector.shuffle %[[A]], %{{.*}} [0, 1, {{.*}}, 31, -1, {{.*}}, -1] : vector<32xi8>, vector<32xi8>
// CHECK: %[[S:.*]] = aievec.shuffle %[[P]], %[[Z]] [t8_2x64_lo] : vector<64xi8>
// CHECK: %[[W:.*]] = vector.bitcast %[[S]] : vector<64xi8> to vector<32xi16>
// CHECK: %[[MF:.*]] = aievec.ups %{{.*}} : vector<32xbf16>, vector<32xf32>
// CHECK: %[[MI:.*]] = aievec.cast %[[MF]] {isResAcc = true} : vector<32xf32>, vector<32xi32>
// CHECK: %[[U:.*]] = aievec.ups %[[W]] {{.*}} : vector<32xi16>, vector<32xi32>
// CHECK: %[[SUM:.*]] = aievec.add_elem %[[U]], %[[MI]] : vector<32xi32>
// CHECK: %[[F:.*]] = aievec.cast %[[SUM]] {isResAcc = true} : vector<32xi32>, vector<32xf32>
// CHECK: %[[D:.*]] = aievec.sub_elem %[[F]], %[[MF]] : vector<32xf32>
// CHECK: aievec.srs %[[D]], %{{.*}} : vector<32xf32>, i32, vector<32xbf16>
// CHECK-NOT: arith.xori
func.func @u8_32(%a: vector<32xi8>) -> vector<32xbf16> {
  %0 = arith.uitofp %a : vector<32xi8> to vector<32xbf16>
  return %0 : vector<32xbf16>
}

// -----

// 64 lanes: both halves of the interleave, then the two 32-lane sequences.
// CHECK-LABEL: func @u8_64
// CHECK: aievec.shuffle %{{.*}}, %{{.*}} [t8_2x64_lo] : vector<64xi8>
// CHECK: aievec.shuffle %{{.*}}, %{{.*}} [t8_2x64_hi] : vector<64xi8>
// CHECK-COUNT-2: aievec.srs %{{.*}} : vector<32xf32>, i32, vector<32xbf16>
// CHECK-NOT: arith.xori
func.func @u8_64(%a: vector<64xi8>) -> vector<64xbf16> {
  %0 = arith.uitofp %a : vector<64xi8> to vector<64xbf16>
  return %0 : vector<64xbf16>
}

// -----

// Nibbles of a bitcast are unpacked to bytes first; 32 of them fill the low
// half of the unpack's operand.
// CHECK-LABEL: func @u4_32
// CHECK-SAME: %[[A:.*]]: vector<8xbf16>
// CHECK: %[[B:.*]] = vector.bitcast %[[A]] : vector<8xbf16> to vector<16xi8>
// CHECK: %[[P:.*]] = vector.shuffle %[[B]], %{{.*}} [0, 1, {{.*}}, 15, -1, {{.*}}, -1] : vector<16xi8>, vector<16xi8>
// CHECK: %[[N:.*]] = aievec.unpack %[[P]] : vector<32xi8>, vector<64xi8>
// CHECK: aievec.shuffle %[[N]], %{{.*}} [t8_2x64_lo] : vector<64xi8>
// CHECK: aievec.srs %{{.*}} : vector<32xf32>, i32, vector<32xbf16>
// CHECK-NOT: arith.xori
func.func @u4_32(%a: vector<8xbf16>) -> vector<32xbf16> {
  %n = vector.bitcast %a : vector<8xbf16> to vector<32xi4>
  %0 = arith.uitofp %n : vector<32xi4> to vector<32xbf16>
  return %0 : vector<32xbf16>
}

// -----

// CHECK-LABEL: func @u4_64
// CHECK-SAME: %[[A:.*]]: vector<32xi8>
// CHECK: %[[N:.*]] = aievec.unpack %[[A]] : vector<32xi8>, vector<64xi8>
// CHECK: aievec.shuffle %[[N]], %{{.*}} [t8_2x64_lo] : vector<64xi8>
// CHECK: aievec.shuffle %[[N]], %{{.*}} [t8_2x64_hi] : vector<64xi8>
// CHECK-COUNT-2: aievec.srs %{{.*}} : vector<32xf32>, i32, vector<32xbf16>
func.func @u4_64(%a: vector<32xi8>) -> vector<64xbf16> {
  %n = vector.bitcast %a : vector<32xi8> to vector<64xi4>
  %0 = arith.uitofp %n : vector<64xi4> to vector<64xbf16>
  return %0 : vector<64xbf16>
}

// -----

// A signed conversion of i8 cannot be zero-extended, and nibbles that are not
// a bitcast have no unpack: both are left to the scalar fallback.
// CHECK-LABEL: func @not_matched
// CHECK-NOT: aievec.ups
// CHECK: arith.sitofp %{{.*}} : i8 to bf16
// CHECK: arith.uitofp %{{.*}} : i4 to bf16
func.func @not_matched(%a: vector<32xi8>, %b: vector<32xi4>) -> (vector<32xbf16>, vector<32xbf16>) {
  %0 = arith.sitofp %a : vector<32xi8> to vector<32xbf16>
  %1 = arith.uitofp %b : vector<32xi4> to vector<32xbf16>
  return %0, %1 : vector<32xbf16>, vector<32xbf16>
}

// -----

// i16 keeps the unsigned form: the flip, and the smaller magic constant.
// CHECK-LABEL: func @u16_32
// CHECK: arith.xori %{{.*}}, %{{.*}} : vector<32xi16>
// CHECK: aievec.sub_elem %{{.*}}, %{{.*}} : vector<32xf32>
func.func @u16_32(%a: vector<32xi16>) -> vector<32xbf16> {
  %0 = arith.uitofp %a : vector<32xi16> to vector<32xbf16>
  return %0 : vector<32xbf16>
}
