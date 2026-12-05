// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Products used as accumulators, returned, or used outside fusible MACs need
// standalone native lowering. A sum of two products also arises when a
// one-tile GEMV's initial add-to-zero is canonicalized away.
//
// RUN: aie-opt %s --convert-vector-to-aievec="aie-target=aie4b" | FileCheck %s --implicit-check-not=arith.muli --implicit-check-not=arith.extsi --implicit-check-not=arith.extui

// CHECK-LABEL: @two_products
// CHECK: %[[ZERO:.*]] = arith.constant dense<0> : vector<32xi32>
// CHECK: %[[P:.*]] = aievec.aie4.mac_ewise_i16_i32 %arg0, %arg1, %[[ZERO]]
// CHECK: %[[R:.*]] = aievec.aie4.mac_ewise_i16_i32 %arg2, %arg3, %[[P]]
// CHECK: return %[[R]]
func.func @two_products(%a: vector<32xi16>, %b: vector<32xi16>, %c: vector<32xi16>, %d: vector<32xi16>) -> vector<32xi32> {
  %ea = arith.extsi %a : vector<32xi16> to vector<32xi32>
  %eb = arith.extsi %b : vector<32xi16> to vector<32xi32>
  %ec = arith.extsi %c : vector<32xi16> to vector<32xi32>
  %ed = arith.extsi %d : vector<32xi16> to vector<32xi32>
  %p = arith.muli %ea, %eb : vector<32xi32>
  %q = arith.muli %ec, %ed : vector<32xi32>
  %r = arith.addi %p, %q : vector<32xi32>
  return %r : vector<32xi32>
}

// CHECK-LABEL: @shared_product
// CHECK: %[[ZERO:.*]] = arith.constant dense<0> : vector<32xi32>
// CHECK: %[[P:.*]] = aievec.aie4.mac_ewise_i16_i32 %arg0, %arg1, %[[ZERO]]
// CHECK: %[[R:.*]] = aievec.aie4.mac_ewise_i16_i32 %arg0, %arg1, %arg2
// CHECK: return %[[R]], %[[P]]
func.func @shared_product(%a: vector<32xi16>, %b: vector<32xi16>, %acc: vector<32xi32>) -> (vector<32xi32>, vector<32xi32>) {
  %ea = arith.extsi %a : vector<32xi16> to vector<32xi32>
  %eb = arith.extsi %b : vector<32xi16> to vector<32xi32>
  %p = arith.muli %ea, %eb : vector<32xi32>
  %r = arith.addi %acc, %p : vector<32xi32>
  return %r, %p : vector<32xi32>, vector<32xi32>
}

// Both uses belong to a MAC root, but one is its accumulator and survives.
// CHECK-LABEL: @doubled_product
// CHECK: %[[ZERO:.*]] = arith.constant dense<0> : vector<32xi32>
// CHECK: %[[P:.*]] = aievec.aie4.mac_ewise_i16_i32 %arg0, %arg1, %[[ZERO]]
// CHECK: %[[R:.*]] = aievec.aie4.mac_ewise_i16_i32 %arg0, %arg1, %[[P]]
// CHECK: return %[[R]]
func.func @doubled_product(%a: vector<32xi16>, %b: vector<32xi16>) -> vector<32xi32> {
  %ea = arith.extsi %a : vector<32xi16> to vector<32xi32>
  %eb = arith.extsi %b : vector<32xi16> to vector<32xi32>
  %p = arith.muli %ea, %eb : vector<32xi32>
  %r = arith.addi %p, %p : vector<32xi32>
  return %r : vector<32xi32>
}

// CHECK-LABEL: @i16_product
// CHECK: %[[ZERO:.*]] = arith.constant dense<0> : vector<32xi32>
// CHECK: aievec.aie4.mac_ewise_i16_i32 %arg0, %arg1, %[[ZERO]]
func.func @i16_product(%a: vector<32xi16>, %b: vector<32xi16>) -> vector<32xi32> {
  %ea = arith.extsi %a : vector<32xi16> to vector<32xi32>
  %eb = arith.extsi %b : vector<32xi16> to vector<32xi32>
  %p = arith.muli %ea, %eb : vector<32xi32>
  return %p : vector<32xi32>
}

// A product whose uses all fuse needs no standalone MAC.
// CHECK-LABEL: @two_fused_uses
// CHECK-NOT: arith.constant
// CHECK: %[[R:.*]] = aievec.aie4.mac_ewise_i16_i32 %arg0, %arg1, %arg2
// CHECK: %[[S:.*]] = aievec.aie4.mac_ewise_i16_i32 %arg0, %arg1, %arg3
// CHECK-NOT: aievec.aie4.mac_ewise_i16_i32
// CHECK: return %[[R]], %[[S]]
func.func @two_fused_uses(%a: vector<32xi16>, %b: vector<32xi16>, %acc0: vector<32xi32>, %acc1: vector<32xi32>) -> (vector<32xi32>, vector<32xi32>) {
  %ea = arith.extsi %a : vector<32xi16> to vector<32xi32>
  %eb = arith.extsi %b : vector<32xi16> to vector<32xi32>
  %p = arith.muli %ea, %eb : vector<32xi32>
  %r = arith.addi %acc0, %p : vector<32xi32>
  %s = arith.addi %p, %acc1 : vector<32xi32>
  return %r, %s : vector<32xi32>, vector<32xi32>
}
