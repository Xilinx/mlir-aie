// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// aievec.aie4.srs lowers to the v64 / v32 XLLVM SRS. Stated modes lower where
// the function's aie4.entry_modes (or aie4-assume-modes) guarantees them.
//
// RUN: aie-opt %s -split-input-file -convert-aievec-to-llvm="aie-target=aie4" | FileCheck %s
// The same cases lower with aie4-assume-modes: the attribute takes precedence.
// RUN: aie-opt %s -split-input-file -convert-aievec-to-llvm="aie-target=aie4 aie4-assume-modes=rnd:9,sat:1" | FileCheck %s

// CHECK-LABEL: func.func @modeless_v64
// CHECK: "xllvm.intr.aie4.I512.v64.acc32.srs"(%{{.*}}) <{shift = 12 : i32, sign = 1 : i32}> : (vector<64xi32>) -> vector<64xi8>
func.func @modeless_v64(%acc : vector<64xi32>) -> vector<64xi8> {
  %0 = aievec.aie4.srs %acc {shift = 12 : i32, isSigned = true} : vector<64xi32> -> vector<64xi8>
  return %0 : vector<64xi8>
}

// -----

// CHECK-LABEL: func.func @modeless_v32_unsigned
// CHECK: "xllvm.intr.aie4.I512.v32.acc32.srs"(%{{.*}}) <{shift = 3 : i32, sign = 0 : i32}> : (vector<32xi32>) -> vector<32xi16>
func.func @modeless_v32_unsigned(%acc : vector<32xi32>) -> vector<32xi16> {
  %0 = aievec.aie4.srs %acc {shift = 3 : i32, isSigned = false} : vector<32xi32> -> vector<32xi16>
  return %0 : vector<32xi16>
}

// -----

// CHECK-LABEL: func.func @explicit_both
// CHECK: "xllvm.intr.aie4.I512.v64.acc32.srs"(%{{.*}}) <{shift = 12 : i32, sign = 1 : i32}>
func.func @explicit_both(%acc : vector<64xi32>) -> vector<64xi8>
    attributes {aie4.entry_modes = {rnd = 9 : i32, sat = 1 : i32}} {
  %0 = aievec.aie4.srs %acc {shift = 12 : i32, isSigned = true, rounding = #aievec.aie4_rnd<pos_inf>, saturation = #aievec.aie4_sat<saturate>} : vector<64xi32> -> vector<64xi8>
  return %0 : vector<64xi8>
}

// -----

// Rounding only, against an attribute that fixes only crRnd.
// CHECK-LABEL: func.func @explicit_rnd_only
// CHECK: "xllvm.intr.aie4.I512.v64.acc32.srs"(%{{.*}}) <{shift = 8 : i32, sign = 1 : i32}>
func.func @explicit_rnd_only(%acc : vector<64xi32>) -> vector<64xi8>
    attributes {aie4.entry_modes = {rnd = 9 : i32}} {
  %0 = aievec.aie4.srs %acc {shift = 8 : i32, isSigned = true, rounding = #aievec.aie4_rnd<pos_inf>} : vector<64xi32> -> vector<64xi8>
  return %0 : vector<64xi8>
}

// -----

// CHECK-LABEL: func.func @v32_shift59
// CHECK: "xllvm.intr.aie4.I512.v32.acc32.srs"(%{{.*}}) <{shift = 59 : i32, sign = 1 : i32}> : (vector<32xi32>) -> vector<32xi16>
func.func @v32_shift59(%acc : vector<32xi32>) -> vector<32xi16> {
  %0 = aievec.aie4.srs %acc {shift = 59 : i32, isSigned = true} : vector<32xi32> -> vector<32xi16>
  return %0 : vector<32xi16>
}

// -----

// An SRS without stated modes reads whatever the function set, even with
// aie4-assume-modes.
func.func private @llvm.aie4.set.ctrl.reg(i32, i32)
// CHECK-LABEL: func.func @modeless_after_write
// CHECK: call @llvm.aie4.set.ctrl.reg
// CHECK: "xllvm.intr.aie4.I512.v64.acc32.srs"
func.func @modeless_after_write(%acc: vector<64xi32>) -> vector<64xi8> {
  %reg = arith.constant 46 : i32
  %floor = arith.constant 0 : i32
  func.call @llvm.aie4.set.ctrl.reg(%reg, %floor) : (i32, i32) -> ()
  %y = aievec.aie4.srs %acc {shift = 1 : i32, isSigned = true} : vector<64xi32> -> vector<64xi8>
  return %y : vector<64xi8>
}

// -----

// A stated conversion rounding lowers to the same intrinsic as the ambient
// form; the mode is not an operand.
// CHECK-LABEL: func.func @conv_stated
// CHECK: "xllvm.intr.aie4.v32float.to.v32int32"(%{{.*}}) <{scale = 0 : i32, sign = 1 : i32}>
// CHECK: "xllvm.intr.aie4.v32float.to.v32int32"(%{{.*}}) <{scale = 0 : i32, sign = 0 : i32}>
// CHECK-NOT: set.ctrl.reg
func.func @conv_stated(%a : vector<32xf32>) -> (vector<32xi32>, vector<32xi32>)
    attributes {aie4.entry_modes = {rnd = 2 : i32, sat = 0 : i32}} {
  %0 = aievec.aie4.conv_f32_i32 %a {rounding = #aievec.aie4_rnd<sym_floor>} : vector<32xf32>, vector<32xi32>
  %1 = aievec.aie4.conv_f32_i32 %a {isSigned = false, rounding = #aievec.aie4_rnd<sym_floor>} : vector<32xf32>, vector<32xi32>
  return %0, %1 : vector<32xi32>, vector<32xi32>
}
