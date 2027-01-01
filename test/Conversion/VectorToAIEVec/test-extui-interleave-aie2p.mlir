//===- test-extui-interleave-aie2p.mlir ------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt %s -split-input-file --convert-vector-to-aievec="aie-target=aie2p" | FileCheck %s

// A zero extension from i8 to i16 interleaves the bytes with zero bytes.
// CHECK-LABEL: func @zext32
// CHECK-SAME: %[[A:.*]]: vector<32xi8>
// CHECK: %[[Z:.*]] = arith.constant dense<0> : vector<64xi8>
// CHECK: %[[P:.*]] = vector.shuffle %[[A]], %{{.*}} [0, 1, {{.*}}, 31, -1, {{.*}}, -1] : vector<32xi8>, vector<32xi8>
// CHECK: %[[S:.*]] = aievec.shuffle %[[P]], %[[Z]] [t8_2x64_lo] : vector<64xi8>
// CHECK: %[[R:.*]] = vector.bitcast %[[S]] : vector<64xi8> to vector<32xi16>
// CHECK: return %[[R]]
func.func @zext32(%a: vector<32xi8>) -> vector<32xi16> {
  %0 = arith.extui %a : vector<32xi8> to vector<32xi16>
  return %0 : vector<32xi16>
}

// -----

// 16 lanes are an unpack.
// CHECK-LABEL: func @zext16
// CHECK-SAME: %[[A:.*]]: vector<16xi8>
// CHECK: %[[R:.*]] = aievec.unpack %[[A]] : vector<16xi8>, vector<16xi16>
// CHECK: return %[[R]] : vector<16xi16>
func.func @zext16(%a: vector<16xi8>) -> vector<16xi16> {
  %0 = arith.extui %a : vector<16xi8> to vector<16xi16>
  return %0 : vector<16xi16>
}

// -----

// 64 lanes take both halves of the interleave.
// CHECK-LABEL: func @zext64
// CHECK-SAME: %[[A:.*]]: vector<64xi8>
// CHECK: %[[Z:.*]] = arith.constant dense<0> : vector<64xi8>
// CHECK: %[[LO:.*]] = aievec.shuffle %[[A]], %[[Z]] [t8_2x64_lo] : vector<64xi8>
// CHECK: %[[L:.*]] = vector.bitcast %[[LO]] : vector<64xi8> to vector<32xi16>
// CHECK: %[[HI:.*]] = aievec.shuffle %[[A]], %[[Z]] [t8_2x64_hi] : vector<64xi8>
// CHECK: %[[H:.*]] = vector.bitcast %[[HI]] : vector<64xi8> to vector<32xi16>
// CHECK: vector.shuffle %[[L]], %[[H]] [0, 1, {{.*}}, 63] : vector<32xi16>, vector<32xi16>
func.func @zext64(%a: vector<64xi8>) -> vector<64xi16> {
  %0 = arith.extui %a : vector<64xi8> to vector<64xi16>
  return %0 : vector<64xi16>
}

// -----

// An ori with a splat whose low byte is zero sets the upper bytes: the same
// interleave, with the splat's upper byte. 0x4300 | q is the bf16 128 + q.
// CHECK-LABEL: func @bf16_bits
// CHECK: %[[U:.*]] = arith.constant dense<67> : vector<64xi8>
// CHECK: aievec.shuffle %{{.*}}, %[[U]] [t8_2x64_lo] : vector<64xi8>
// CHECK-NOT: arith.ori
func.func @bf16_bits(%a: vector<32xi8>) -> vector<32xi16> {
  %c = arith.constant dense<17152> : vector<32xi16>
  %0 = arith.extui %a : vector<32xi8> to vector<32xi16>
  %1 = arith.ori %0, %c : vector<32xi16>
  return %1 : vector<32xi16>
}

// -----

// Nibbles of a bitcast from i8 unpack to bytes first; the ori may come first.
// CHECK-LABEL: func @nibbles
// CHECK-SAME: %[[A:.*]]: vector<32xi8>
// CHECK: %[[U:.*]] = arith.constant dense<67> : vector<64xi8>
// CHECK: %[[B:.*]] = aievec.unpack %[[A]] : vector<32xi8>, vector<64xi8>
// CHECK: aievec.shuffle %[[B]], %[[U]] [t8_2x64_lo] : vector<64xi8>
// CHECK: aievec.shuffle %[[B]], %[[U]] [t8_2x64_hi] : vector<64xi8>
// CHECK-NOT: arith.ori
func.func @nibbles(%a: vector<32xi8>) -> vector<64xi16> {
  %c = arith.constant dense<17152> : vector<64xi16>
  %n = vector.bitcast %a : vector<32xi8> to vector<64xi4>
  %0 = arith.extui %n : vector<64xi4> to vector<64xi16>
  %1 = arith.ori %c, %0 : vector<64xi16>
  return %1 : vector<64xi16>
}

// -----

// A splat with low bits set keeps its ori.
// CHECK-LABEL: func @low_byte_set
// CHECK: aievec.shuffle %{{.*}}, %{{.*}} [t8_2x64_lo] : vector<64xi8>
// CHECK: arith.ori %{{.*}}, %{{.*}} : vector<32xi16>
func.func @low_byte_set(%a: vector<32xi8>) -> vector<32xi16> {
  %c = arith.constant dense<17153> : vector<32xi16>
  %0 = arith.extui %a : vector<32xi8> to vector<32xi16>
  %1 = arith.ori %0, %c : vector<32xi16>
  return %1 : vector<32xi16>
}

// -----

// Nibbles loaded as another type are the same bytes.
// CHECK-LABEL: func @nibbles_of_bf16
// CHECK-SAME: %[[A:.*]]: vector<16xbf16>
// CHECK: %[[B:.*]] = vector.bitcast %[[A]] : vector<16xbf16> to vector<32xi8>
// CHECK: aievec.unpack %[[B]] : vector<32xi8>, vector<64xi8>
func.func @nibbles_of_bf16(%a: vector<16xbf16>) -> vector<64xi16> {
  %n = vector.bitcast %a : vector<16xbf16> to vector<64xi4>
  %0 = arith.extui %n : vector<64xi4> to vector<64xi16>
  return %0 : vector<64xi16>
}

// -----

// CHECK-LABEL: func @unpack_of_bf16
// CHECK: %[[B:.*]] = vector.bitcast %{{.*}} : vector<16xbf16> to vector<32xi8>
// CHECK: aievec.unpack %[[B]] : vector<32xi8>, vector<64xi8>
func.func @unpack_of_bf16(%a: vector<16xbf16>) -> vector<64xi8> {
  %n = vector.bitcast %a : vector<16xbf16> to vector<64xi4>
  %0 = arith.extui %n : vector<64xi4> to vector<64xi8>
  return %0 : vector<64xi8>
}

// -----

// 32 nibbles of 16 bytes fill the low half of the unpack's 256-bit operand.
// CHECK-LABEL: func @nibbles32
// CHECK-SAME: %[[A:.*]]: vector<8xbf16>
// CHECK: %[[U:.*]] = arith.constant dense<67> : vector<64xi8>
// CHECK: %[[B:.*]] = vector.bitcast %[[A]] : vector<8xbf16> to vector<16xi8>
// CHECK: %[[P:.*]] = vector.shuffle %[[B]], %{{.*}} [0, 1, {{.*}}, 15, -1, {{.*}}, -1] : vector<16xi8>, vector<16xi8>
// CHECK: %[[N:.*]] = aievec.unpack %[[P]] : vector<32xi8>, vector<64xi8>
// CHECK: aievec.shuffle %[[N]], %[[U]] [t8_2x64_lo] : vector<64xi8>
// CHECK-NOT: t8_2x64_hi
func.func @nibbles32(%a: vector<8xbf16>) -> vector<32xi16> {
  %c = arith.constant dense<17152> : vector<32xi16>
  %n = vector.bitcast %a : vector<8xbf16> to vector<32xi4>
  %0 = arith.extui %n : vector<32xi4> to vector<32xi16>
  %1 = arith.ori %0, %c : vector<32xi16>
  return %1 : vector<32xi16>
}

// -----

// Halves of one 256-bit run unpack it once; the low half takes the low
// interleave and the high half the high one.
// CHECK-LABEL: func @nibble_halves
// CHECK-SAME: %[[A:.*]]: vector<16xbf16>
// CHECK: %[[U:.*]] = arith.constant dense<67> : vector<64xi8>
// CHECK: %[[B:.*]] = vector.bitcast %[[A]] : vector<16xbf16> to vector<32xi8>
// CHECK: %[[N:.*]] = aievec.unpack %[[B]] : vector<32xi8>, vector<64xi8>
// CHECK: aievec.shuffle %[[N]], %[[U]] [t8_2x64_lo] : vector<64xi8>
// CHECK: aievec.shuffle %[[N]], %[[U]] [t8_2x64_hi] : vector<64xi8>
// CHECK-NOT: aievec.unpack
func.func @nibble_halves(%a: vector<16xbf16>) -> (vector<32xi16>, vector<32xi16>) {
  %c = arith.constant dense<17152> : vector<32xi16>
  %lo = vector.shuffle %a, %a [0, 1, 2, 3, 4, 5, 6, 7] : vector<16xbf16>, vector<16xbf16>
  %hi = vector.shuffle %a, %a [8, 9, 10, 11, 12, 13, 14, 15] : vector<16xbf16>, vector<16xbf16>
  %nl = vector.bitcast %lo : vector<8xbf16> to vector<32xi4>
  %nh = vector.bitcast %hi : vector<8xbf16> to vector<32xi4>
  %el = arith.extui %nl : vector<32xi4> to vector<32xi16>
  %eh = arith.extui %nh : vector<32xi4> to vector<32xi16>
  %ol = arith.ori %el, %c : vector<32xi16>
  %oh = arith.ori %eh, %c : vector<32xi16>
  return %ol, %oh : vector<32xi16>, vector<32xi16>
}

// -----

// i8 lanes that are a half of 64 interleave from the 64 with that half's mode.
// CHECK-LABEL: func @byte_half
// CHECK-SAME: %[[A:.*]]: vector<64xi8>
// CHECK: aievec.shuffle %[[A]], %{{.*}} [t8_2x64_hi] : vector<64xi8>
// CHECK-NOT: t8_2x64_lo
func.func @byte_half(%a: vector<64xi8>) -> vector<32xi16> {
  %h = vector.shuffle %a, %a [32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63] : vector<64xi8>, vector<64xi8>
  %0 = arith.extui %h : vector<32xi8> to vector<32xi16>
  return %0 : vector<32xi16>
}

// -----

// Nibbles that are not a half of a 256-bit run are padded on their own.
// CHECK-LABEL: func @nibbles_off_half
// CHECK: %[[S:.*]] = vector.shuffle %{{.*}}, %{{.*}} [4, 5, 6, 7, 8, 9, 10, 11] : vector<16xbf16>, vector<16xbf16>
// CHECK: %[[B:.*]] = vector.bitcast %[[S]] : vector<8xbf16> to vector<16xi8>
// CHECK: %[[P:.*]] = vector.shuffle %[[B]], %{{.*}} [0, 1, {{.*}}, 15, -1, {{.*}}, -1] : vector<16xi8>, vector<16xi8>
// CHECK: aievec.unpack %[[P]] : vector<32xi8>, vector<64xi8>
// CHECK: [t8_2x64_lo]
func.func @nibbles_off_half(%a: vector<16xbf16>) -> vector<32xi16> {
  %s = vector.shuffle %a, %a [4, 5, 6, 7, 8, 9, 10, 11] : vector<16xbf16>, vector<16xbf16>
  %n = vector.bitcast %s : vector<8xbf16> to vector<32xi4>
  %0 = arith.extui %n : vector<32xi4> to vector<32xi16>
  return %0 : vector<32xi16>
}

// -----

// Other lane counts are left alone; an ori with a non-constant keeps the
// ori over the interleave.
// CHECK-LABEL: func @not_matched
// CHECK: arith.extui %{{.*}} : vector<8xi8> to vector<8xi16>
// CHECK: [t8_2x64_lo]
// CHECK: arith.ori %{{.*}}, %{{.*}} : vector<32xi16>
func.func @not_matched(%a: vector<8xi8>, %b: vector<32xi8>, %c: vector<32xi16>) -> (vector<8xi16>, vector<32xi16>) {
  %0 = arith.extui %a : vector<8xi8> to vector<8xi16>
  %1 = arith.extui %b : vector<32xi8> to vector<32xi16>
  %2 = arith.ori %1, %c : vector<32xi16>
  return %0, %2 : vector<8xi16>, vector<32xi16>
}

// -----

// Scalable vectors are left alone.
// CHECK-LABEL: func @scalable
// CHECK: arith.extui %{{.*}} : vector<[32]xi8> to vector<[32]xi16>
// CHECK-NOT: aievec.shuffle
func.func @scalable(%a: vector<[32]xi8>) -> vector<[32]xi16> {
  %0 = arith.extui %a : vector<[32]xi8> to vector<[32]xi16>
  return %0 : vector<[32]xi16>
}
