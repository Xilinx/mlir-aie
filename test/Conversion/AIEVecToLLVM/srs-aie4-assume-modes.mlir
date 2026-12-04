// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// aie4-assume-modes states the caller's modes for functions without
// aie4.entry_modes (functions not reached from an aie.core).
//
// RUN: aie-opt %s -convert-aievec-to-llvm="aie-target=aie4 aie4-assume-modes=rnd:9,sat:1" | FileCheck %s
// RUN: aie-opt %s -convert-aievec-to-llvm="aie-target=aie4 aie4-assume-modes=sat:1,rnd:9" | FileCheck %s

// CHECK-LABEL: func.func @assumed
// CHECK: "xllvm.intr.aie4.I512.v64.acc32.srs"(%{{.*}}) <{shift = 12 : i32, sign = 1 : i32}>
// CHECK: "xllvm.intr.aie4.I512.v32.acc32.srs"(%{{.*}}) <{shift = 12 : i32, sign = 0 : i32}>
func.func @assumed(%a : vector<64xi32>, %b : vector<32xi32>) -> (vector<64xi8>, vector<32xi16>) {
  %0 = aievec.aie4.srs %a {shift = 12 : i32, isSigned = true, rounding = #aievec.aie4_rnd<pos_inf>, saturation = #aievec.aie4_sat<saturate>} : vector<64xi32> -> vector<64xi8>
  %1 = aievec.aie4.srs %b {shift = 12 : i32, isSigned = false, saturation = #aievec.aie4_sat<saturate>} : vector<32xi32> -> vector<32xi16>
  return %0, %1 : vector<64xi8>, vector<32xi16>
}

// Internal callees are inspected and do not write the modes.
func.func private @leaf(%v: i32) -> i32 {
  %one = arith.constant 1 : i32
  %result = arith.addi %v, %one : i32
  return %result : i32
}
func.func private @middle(%v: i32) -> i32 {
  %result = func.call @leaf(%v) : (i32) -> i32
  return %result : i32
}
// CHECK-LABEL: func.func @internal_helper
// CHECK: call @middle
// CHECK: "xllvm.intr.aie4.I512.v64.acc32.srs"
func.func @internal_helper(%acc: vector<64xi32>, %v: i32) -> vector<64xi8> {
  %unused = func.call @middle(%v) : (i32) -> i32
  %y = aievec.aie4.srs %acc {shift = 1 : i32, isSigned = true, rounding = #aievec.aie4_rnd<pos_inf>, saturation = #aievec.aie4_sat<saturate>} : vector<64xi32> -> vector<64xi8>
  return %y : vector<64xi8>
}

// By the calling convention a called function leaves the modes as it found
// them: external, indirect and LLVM calls and aie.debug are not mode writes.
func.func private @external()
llvm.func @llvm_external()
// CHECK-LABEL: func.func @calls
// CHECK: call @external
// CHECK: "xllvm.intr.aie4.I512.v64.acc32.srs"
func.func @calls(%acc: vector<64xi32>, %f: () -> ()) -> vector<64xi8> {
  func.call @external() : () -> ()
  func.call_indirect %f() : () -> ()
  llvm.call @llvm_external() : () -> ()
  %value = arith.constant 1 : i32
  aie.debug(%value : i32)
  %y = aievec.aie4.srs %acc {shift = 1 : i32, isSigned = true, rounding = #aievec.aie4_rnd<pos_inf>, saturation = #aievec.aie4_sat<saturate>} : vector<64xi32> -> vector<64xi8>
  return %y : vector<64xi8>
}

// Writes of the other mode registers do not change crRnd or crSat.
func.func private @llvm.aie4.set.ctrl.reg(i32, i32)
// CHECK-LABEL: func.func @other_register
// CHECK: call @llvm.aie4.set.ctrl.reg
// CHECK: "xllvm.intr.aie4.I512.v64.acc32.srs"
func.func @other_register(%acc: vector<64xi32>) -> vector<64xi8> {
  %reg = arith.constant 24 : i32
  %floor = arith.constant 0 : i32
  func.call @llvm.aie4.set.ctrl.reg(%reg, %floor) : (i32, i32) -> ()
  %y = aievec.aie4.srs %acc {shift = 1 : i32, isSigned = true, rounding = #aievec.aie4_rnd<pos_inf>, saturation = #aievec.aie4_sat<saturate>} : vector<64xi32> -> vector<64xi8>
  return %y : vector<64xi8>
}

// CHECK-LABEL: llvm.func @llvm_function
// CHECK: "xllvm.intr.aie4.I512.v64.acc32.srs"
llvm.func @llvm_function(%acc: vector<64xi32>) -> vector<64xi8> {
  %y = aievec.aie4.srs %acc {shift = 1 : i32, isSigned = true, rounding = #aievec.aie4_rnd<pos_inf>, saturation = #aievec.aie4_sat<saturate>} : vector<64xi32> -> vector<64xi8>
  llvm.return %y : vector<64xi8>
}
