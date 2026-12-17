// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// RUN: aie-opt %s -split-input-file -verify-diagnostics

// Only the six mode registers are accessible.
func.func @not_a_mode_register() -> i32 {
  // expected-error @+2 {{expected ::xilinx::aievec::AIE4ModeRegister to be one of: crVecSat, crVecRnd, crFPConvSat, crSat, crRnd, crFPOrder}}
  // expected-error @+1 {{failed to parse AIEVec_AIE4ModeRegisterAttr parameter 'value' which is to be a `::xilinx::aievec::AIE4ModeRegister`}}
  %0 = aievec.aie4.get_ctrl_reg crSrsMode : i32
  return %0 : i32
}

// -----

func.func @register_id(%v: i32) {
  // expected-error @+1 {{attribute 'reg' failed to satisfy constraint: AIE4 rounding, saturation or float mode register}}
  "aievec.aie4.set_ctrl_reg"(%v) {reg = 46 : i32} : (i32) -> ()
  return
}

// -----

func.func @set_i64(%v: i64) {
  // expected-error @+1 {{operand #0 must be 32-bit signless integer, but got 'i64'}}
  aievec.aie4.set_ctrl_reg crRnd, %v : i64
  return
}

// -----

func.func @get_i64() -> i64 {
  // expected-error @+1 {{result #0 must be 32-bit signless integer, but got 'i64'}}
  %0 = aievec.aie4.get_ctrl_reg crRnd : i64
  return %0 : i64
}
