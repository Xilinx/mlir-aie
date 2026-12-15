//===- test-add-sub-elem-narrow-int-aie2p.mlir -----------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt %s --convert-aievec-to-llvm="aie-target=aie2p" | FileCheck %s

// add_elem and sub_elem of 512-bit i8 and i16 vectors have no accumulator form
// on AIE2p and lower to a plain LLVM add or sub.

// CHECK-LABEL: @add_elem_v32i16
// CHECK-SAME: %[[A:.*]]: vector<32xi16>, %[[B:.*]]: vector<32xi16>
// CHECK-NEXT: %[[R:.*]] = llvm.add %[[A]], %[[B]] : vector<32xi16>
// CHECK-NEXT: return %[[R]]
func.func @add_elem_v32i16(%a : vector<32xi16>, %b : vector<32xi16>) -> vector<32xi16> {
  %0 = aievec.add_elem %a, %b : vector<32xi16>
  return %0 : vector<32xi16>
}

// CHECK-LABEL: @add_elem_v64i8
// CHECK-SAME: %[[A:.*]]: vector<64xi8>, %[[B:.*]]: vector<64xi8>
// CHECK-NEXT: %[[R:.*]] = llvm.add %[[A]], %[[B]] : vector<64xi8>
// CHECK-NEXT: return %[[R]]
func.func @add_elem_v64i8(%a : vector<64xi8>, %b : vector<64xi8>) -> vector<64xi8> {
  %0 = aievec.add_elem %a, %b : vector<64xi8>
  return %0 : vector<64xi8>
}

// CHECK-LABEL: @sub_elem_v32i16
// CHECK-SAME: %[[A:.*]]: vector<32xi16>, %[[B:.*]]: vector<32xi16>
// CHECK-NEXT: %[[R:.*]] = llvm.sub %[[A]], %[[B]] : vector<32xi16>
// CHECK-NEXT: return %[[R]]
func.func @sub_elem_v32i16(%a : vector<32xi16>, %b : vector<32xi16>) -> vector<32xi16> {
  %0 = aievec.sub_elem %a, %b : vector<32xi16>
  return %0 : vector<32xi16>
}

// CHECK-LABEL: @sub_elem_v64i8
// CHECK-SAME: %[[A:.*]]: vector<64xi8>, %[[B:.*]]: vector<64xi8>
// CHECK-NEXT: %[[R:.*]] = llvm.sub %[[A]], %[[B]] : vector<64xi8>
// CHECK-NEXT: return %[[R]]
func.func @sub_elem_v64i8(%a : vector<64xi8>, %b : vector<64xi8>) -> vector<64xi8> {
  %0 = aievec.sub_elem %a, %b : vector<64xi8>
  return %0 : vector<64xi8>
}
