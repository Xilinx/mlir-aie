//===- test-unpack-i8-i16-aie2p.mlir ---------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt %s -split-input-file --convert-aievec-to-llvm="aie-target=aie2p" | FileCheck %s

// An unpack of 32 bytes to i16 zero-extends them with unpack.I512.I16.I8.
// CHECK-LABEL: @unpack32
// CHECK-SAME: %[[A:.*]]: vector<32xi8>
// CHECK: %[[Z:.*]] = llvm.mlir.constant(0 : i32) : i32
// CHECK: %[[R:.*]] = "xllvm.intr.aie2p.unpack.I512.I16.I8"(%[[A]], %[[Z]]) : (vector<32xi8>, i32) -> vector<32xi16>
// CHECK: return %[[R]] : vector<32xi16>
func.func @unpack32(%a: vector<32xi8>) -> vector<32xi16> {
  %0 = aievec.unpack %a : vector<32xi8>, vector<32xi16>
  return %0 : vector<32xi16>
}

// -----

// 16 bytes are padded to 32 and the low 16 lanes kept.
// CHECK-LABEL: @unpack16
// CHECK-SAME: %[[A:.*]]: vector<16xi8>
// CHECK: %[[P:.*]] = vector.shuffle %[[A]], %[[A]] [0, 1, {{.*}}, 15, -1, {{.*}}, -1] : vector<16xi8>, vector<16xi8>
// CHECK: %[[U:.*]] = "xllvm.intr.aie2p.unpack.I512.I16.I8"(%[[P]], %{{.*}}) : (vector<32xi8>, i32) -> vector<32xi16>
// CHECK: %[[R:.*]] = vector.shuffle %[[U]], %[[U]] [0, 1, {{.*}}, 15] : vector<32xi16>, vector<32xi16>
// CHECK: return %[[R]] : vector<16xi16>
func.func @unpack16(%a: vector<16xi8>) -> vector<16xi16> {
  %0 = aievec.unpack %a : vector<16xi8>, vector<16xi16>
  return %0 : vector<16xi16>
}
