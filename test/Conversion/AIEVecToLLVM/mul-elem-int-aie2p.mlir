//===- mul-elem-int-aie2p.mlir ---------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt %s -split-input-file -convert-aievec-to-llvm="aie-target=aie2p" | FileCheck %s

// The integer aievec.mul_elem of AIE2P besides the 64-lane i16 one, which is in
// mul-elem-i16-aie2p.mlir.

// 32 lanes of i8 use the lower half of the 64-lane multiply.
// CHECK-LABEL: func.func @mul_i8_32
// CHECK-SAME: (%[[A:.*]]: vector<32xi8>, %[[B:.*]]: vector<32xi8>)
// CHECK-DAG: %[[CONF:.*]] = llvm.mlir.constant(809 : i32) : i32
// CHECK-DAG: %[[Z:.*]] = llvm.mlir.constant(dense<0> : vector<32xi64>) : vector<32xi64>
// CHECK-DAG: %[[AP:.*]] = vector.shuffle %[[A]], %[[A]] [0, 1, {{.*}}, 31, -1, {{.*}}] : vector<32xi8>, vector<32xi8>
// CHECK-DAG: %[[BP:.*]] = vector.shuffle %[[B]], %[[B]] [0, 1, {{.*}}, 31, -1, {{.*}}] : vector<32xi8>, vector<32xi8>
// CHECK-DAG: %[[AC:.*]] = llvm.bitcast %[[AP]] : vector<64xi8> to vector<16xi32>
// CHECK-DAG: %[[BC:.*]] = llvm.bitcast %[[BP]] : vector<64xi8> to vector<32xi16>
// CHECK: %[[P:.*]] = "xllvm.intr.aie2p.I512.I512.ACC2048.mac.conf"(%[[AC]], %[[BC]], %[[Z]], %[[CONF]])
// CHECK: %[[L:.*]] = vector.shuffle %[[P]], %[[P]] [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] : vector<32xi64>, vector<32xi64>
// CHECK: llvm.bitcast %[[L]] : vector<16xi64> to vector<32xi32>
func.func @mul_i8_32(%a: vector<32xi8>, %b: vector<32xi8>) -> vector<32xi32> {
  %0 = aievec.mul_elem %a, %b : vector<32xi8>, vector<32xi8>, vector<32xi32>
  return %0 : vector<32xi32>
}

// -----

// So do 32 lanes of i16.
// CHECK-LABEL: func.func @mul_i16_32
// CHECK-SAME: (%[[A:.*]]: vector<32xi16>, %[[B:.*]]: vector<32xi16>)
// CHECK-DAG: %[[CONF:.*]] = llvm.mlir.constant(825 : i32) : i32
// CHECK-DAG: %[[Z:.*]] = llvm.mlir.constant(dense<0> : vector<32xi64>) : vector<32xi64>
// CHECK-DAG: %[[AP:.*]] = vector.shuffle %[[A]], %[[A]] [0, 1, {{.*}}, 31, -1, {{.*}}] : vector<32xi16>, vector<32xi16>
// CHECK-DAG: %[[BP:.*]] = vector.shuffle %[[B]], %[[B]] [0, 1, {{.*}}, 31, -1, {{.*}}] : vector<32xi16>, vector<32xi16>
// CHECK-DAG: %[[AC:.*]] = llvm.bitcast %[[AP]] : vector<64xi16> to vector<32xi32>
// CHECK: %[[P:.*]] = "xllvm.intr.aie2p.I1024.I1024.ACC2048.mac.conf"(%[[AC]], %[[BP]], %[[Z]], %[[CONF]])
// CHECK: %[[L:.*]] = vector.shuffle %[[P]], %[[P]] [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] : vector<32xi64>, vector<32xi64>
// CHECK: llvm.bitcast %[[L]] : vector<16xi64> to vector<32xi32>
func.func @mul_i16_32(%a: vector<32xi16>, %b: vector<32xi16>) -> vector<32xi32> {
  %0 = aievec.mul_elem %a, %b : vector<32xi16>, vector<32xi16>, vector<32xi32>
  return %0 : vector<32xi32>
}

// -----

// 16 lanes of i32 are multiplied by their i16 halves: upper by upper, upper by
// lower, lower by upper, and lower by lower, the upper ones signed.
// CHECK-LABEL: func.func @mul_i32_16
// CHECK-SAME: (%[[A:.*]]: vector<16xi32>, %[[B:.*]]: vector<16xi32>)
// CHECK: %[[LO:.*]] = llvm.mlir.constant(2 : i32) : i32
// CHECK: %[[AL:.*]] = "xllvm.intr.aie2p.vshuffle"(%[[A]], %[[A]], %[[LO]])
// CHECK: %[[HI:.*]] = llvm.mlir.constant(3 : i32) : i32
// CHECK: %[[AH:.*]] = "xllvm.intr.aie2p.vshuffle"(%[[A]], %[[A]], %[[HI]])
// CHECK: %[[LO2:.*]] = llvm.mlir.constant(2 : i32) : i32
// CHECK: %[[BL:.*]] = "xllvm.intr.aie2p.vshuffle"(%[[B]], %[[B]], %[[LO2]])
// CHECK: %[[HI2:.*]] = llvm.mlir.constant(3 : i32) : i32
// CHECK: %[[BH:.*]] = "xllvm.intr.aie2p.vshuffle"(%[[B]], %[[B]], %[[HI2]])
// CHECK: %[[Z:.*]] = llvm.mlir.constant(dense<0> : vector<32xi64>) : vector<32xi64>
// CHECK: %[[C0:.*]] = llvm.mlir.constant(859 : i32) : i32
// CHECK: %[[BH0:.*]] = llvm.bitcast %[[BH]] : vector<16xi32> to vector<32xi16>
// CHECK: %[[P0:.*]] = "xllvm.intr.aie2p.I512.I512.ACC2048.mac.conf"(%[[AH]], %[[BH0]], %[[Z]], %[[C0]])
// CHECK: %[[C1:.*]] = llvm.mlir.constant(1626 : i32) : i32
// CHECK: %[[BL1:.*]] = llvm.bitcast %[[BL]] : vector<16xi32> to vector<32xi16>
// CHECK: %[[P1:.*]] = "xllvm.intr.aie2p.I512.I512.ACC2048.mac.conf"(%[[AH]], %[[BL1]], %[[P0]], %[[C1]])
// CHECK: %[[C2:.*]] = llvm.mlir.constant(346 : i32) : i32
// CHECK: %[[BH2:.*]] = llvm.bitcast %[[BH]] : vector<16xi32> to vector<32xi16>
// CHECK: %[[P2:.*]] = "xllvm.intr.aie2p.I512.I512.ACC2048.mac.conf"(%[[AL]], %[[BH2]], %[[P1]], %[[C2]])
// CHECK: %[[C3:.*]] = llvm.mlir.constant(1114 : i32) : i32
// CHECK: %[[BL3:.*]] = llvm.bitcast %[[BL]] : vector<16xi32> to vector<32xi16>
// CHECK: %[[P3:.*]] = "xllvm.intr.aie2p.I512.I512.ACC2048.mac.conf"(%[[AL]], %[[BL3]], %[[P2]], %[[C3]])
// CHECK: vector.shuffle %[[P3]], %[[P3]] [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] : vector<32xi64>, vector<32xi64>
func.func @mul_i32_16(%a: vector<16xi32>, %b: vector<16xi32>) -> vector<16xi64> {
  %0 = aievec.mul_elem %a, %b : vector<16xi32>, vector<16xi32>, vector<16xi64>
  return %0 : vector<16xi64>
}

// -----

// Operands of more dimensions are flattened before they are padded.
// CHECK-LABEL: func.func @mul_i8_4x8
// CHECK-COUNT-2: vector.shuffle %{{.*}}, %{{.*}} [0, 1, {{.*}}, 31, -1, {{.*}}] : vector<32xi8>, vector<32xi8>
// CHECK: "xllvm.intr.aie2p.I512.I512.ACC2048.mac.conf"
func.func @mul_i8_4x8(%a: vector<4x8xi8>, %b: vector<4x8xi8>) -> vector<4x8xi32> {
  %0 = aievec.mul_elem %a, %b : vector<4x8xi8>, vector<4x8xi8>, vector<4x8xi32>
  return %0 : vector<4x8xi32>
}

// -----

// CHECK-LABEL: func.func @mul_i16_2x16
// CHECK-COUNT-2: vector.shuffle %{{.*}}, %{{.*}} [0, 1, {{.*}}, 31, -1, {{.*}}] : vector<32xi16>, vector<32xi16>
// CHECK: "xllvm.intr.aie2p.I1024.I1024.ACC2048.mac.conf"
func.func @mul_i16_2x16(%a: vector<2x16xi16>, %b: vector<2x16xi16>) -> vector<2x16xi32> {
  %0 = aievec.mul_elem %a, %b : vector<2x16xi16>, vector<2x16xi16>, vector<2x16xi32>
  return %0 : vector<2x16xi32>
}
