// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Products the signed i16 MAC does not cover stay generic.
//
// RUN: aie-opt %s --lower-vector-to-aievec="aie-target=aie4b" | FileCheck %s --implicit-check-not=aievec.aie4.mac_ewise_i16_i32

// Unsigned i16 does not fit in the signed i16 operands.
// CHECK-LABEL: @unsigned_i16_product
// CHECK: arith.muli
func.func @unsigned_i16_product(%a: vector<32xi16>, %b: vector<32xi16>) -> vector<32xi32> {
  %ea = arith.extui %a : vector<32xi16> to vector<32xi32>
  %eb = arith.extui %b : vector<32xi16> to vector<32xi32>
  %p = arith.muli %ea, %eb : vector<32xi32>
  return %p : vector<32xi32>
}

// i8 operands would need a widening to i16 first.
// CHECK-LABEL: @i8_product
// CHECK: arith.extsi %arg0 : vector<32xi8> to vector<32xi32>
// CHECK: arith.extsi %arg1 : vector<32xi8> to vector<32xi32>
// CHECK: arith.muli
func.func @i8_product(%a: vector<32xi8>, %b: vector<32xi8>) -> vector<32xi32> {
  %ea = arith.extsi %a : vector<32xi8> to vector<32xi32>
  %eb = arith.extsi %b : vector<32xi8> to vector<32xi32>
  %p = arith.muli %ea, %eb : vector<32xi32>
  return %p : vector<32xi32>
}

// CHECK-LABEL: @mixed_sign_product
// CHECK: arith.muli
func.func @mixed_sign_product(%a: vector<32xi16>, %b: vector<32xi16>, %acc: vector<32xi32>) -> vector<32xi32> {
  %ea = arith.extsi %a : vector<32xi16> to vector<32xi32>
  %eb = arith.extui %b : vector<32xi16> to vector<32xi32>
  %p = arith.muli %ea, %eb : vector<32xi32>
  %r = arith.addi %acc, %p : vector<32xi32>
  return %r : vector<32xi32>
}
