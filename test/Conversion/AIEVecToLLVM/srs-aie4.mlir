// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// aievec.aie4.srs lowers to the v64 / v32 XLLVM SRS. Only the modeless form
// reaches this pass; aie-standard-lowering drops stated modes.
//
// RUN: aie-opt %s -split-input-file -convert-aievec-to-llvm="aie-target=aie4" | FileCheck %s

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

// CHECK-LABEL: func.func @v32_shift59
// CHECK: "xllvm.intr.aie4.I512.v32.acc32.srs"(%{{.*}}) <{shift = 59 : i32, sign = 1 : i32}> : (vector<32xi32>) -> vector<32xi16>
func.func @v32_shift59(%acc : vector<32xi32>) -> vector<32xi16> {
  %0 = aievec.aie4.srs %acc {shift = 59 : i32, isSigned = true} : vector<32xi32> -> vector<32xi16>
  return %0 : vector<32xi16>
}

// -----

// An SRS without stated modes reads whatever the function set.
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
