// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// An assumption about function entry also requires that no function reaching
// the op writes crRnd or crSat, wherever the write is.
// RUN: aie-opt %s -split-input-file -convert-aievec-to-llvm="aie-target=aie4 aie4-assume-modes=rnd:9,sat:1" -verify-diagnostics

func.func private @llvm.aie4.set.ctrl.reg(i32, i32)
func.func @direct_write(%acc: vector<64xi32>) -> vector<64xi8> {
  %reg = arith.constant 46 : i32
  %floor = arith.constant 0 : i32
  // expected-note@+1 {{may write crRnd or crSat}}
  func.call @llvm.aie4.set.ctrl.reg(%reg, %floor) : (i32, i32) -> ()
  // expected-error@+1 {{relies on aie4-assume-modes at function entry, but a function that reaches it may change crRnd or crSat first}}
  %y = aievec.aie4.srs %acc {shift = 1 : i32, isSigned = true, rounding = #aievec.aie4_rnd<pos_inf>, saturation = #aievec.aie4_sat<saturate>} : vector<64xi32> -> vector<64xi8>
  return %y : vector<64xi8>
}

// -----

// Through the intrinsic op, and after the SRS.
func.func @intrinsic_write(%acc: vector<64xi32>) -> vector<64xi8> {
  // expected-error@+1 {{relies on aie4-assume-modes at function entry}}
  %y = aievec.aie4.srs %acc {shift = 1 : i32, isSigned = true, rounding = #aievec.aie4_rnd<pos_inf>, saturation = #aievec.aie4_sat<saturate>} : vector<64xi32> -> vector<64xi8>
  %reg = arith.constant 45 : i32
  %none = arith.constant 0 : i32
  // expected-note@+1 {{may write crRnd or crSat}}
  llvm.call_intrinsic "llvm.aie4.set.ctrl.reg"(%reg, %none) : (i32, i32) -> ()
  return %y : vector<64xi8>
}

// -----

// A register that is not a constant may be crRnd.
func.func private @llvm.aie4.set.ctrl.reg(i32, i32)
func.func @unknown_register(%acc: vector<64xi32>, %reg: i32) -> vector<64xi8> {
  %v = arith.constant 0 : i32
  // expected-note@+1 {{may write crRnd or crSat}}
  func.call @llvm.aie4.set.ctrl.reg(%reg, %v) : (i32, i32) -> ()
  // expected-error@+1 {{relies on aie4-assume-modes at function entry}}
  %y = aievec.aie4.srs %acc {shift = 1 : i32, isSigned = true, rounding = #aievec.aie4_rnd<pos_inf>} : vector<64xi32> -> vector<64xi8>
  return %y : vector<64xi8>
}

// -----

// Follow internal calls to the write.
func.func private @llvm.aie4.set.ctrl.reg(i32, i32)
func.func private @leaf() {
  %reg = arith.constant 46 : i32
  %v = arith.constant 0 : i32
  // expected-note@+1 {{may write crRnd or crSat}}
  func.call @llvm.aie4.set.ctrl.reg(%reg, %v) : (i32, i32) -> ()
  return
}
func.func private @middle() {
  func.call @leaf() : () -> ()
  return
}
func.func @transitive(%acc: vector<64xi32>) -> vector<64xi8> {
  func.call @middle() : () -> ()
  // expected-error@+1 {{relies on aie4-assume-modes at function entry}}
  %y = aievec.aie4.srs %acc {shift = 1 : i32, isSigned = true, rounding = #aievec.aie4_rnd<pos_inf>, saturation = #aievec.aie4_sat<saturate>} : vector<64xi32> -> vector<64xi8>
  return %y : vector<64xi8>
}

// -----

// A helper that holds the op is reached from a caller that writes the modes.
func.func private @srs_helper(%acc: vector<64xi32>) -> vector<64xi8> {
  // expected-error@+1 {{relies on aie4-assume-modes at function entry}}
  %y = aievec.aie4.srs %acc {shift = 1 : i32, isSigned = true, rounding = #aievec.aie4_rnd<pos_inf>, saturation = #aievec.aie4_sat<saturate>} : vector<64xi32> -> vector<64xi8>
  return %y : vector<64xi8>
}
func.func @caller(%acc: vector<64xi32>) -> vector<64xi8> {
  // expected-note@+1 {{may write crRnd or crSat}}
  llvm.inline_asm has_side_effects "movx crrnd, #0", "" : () -> ()
  %y = func.call @srs_helper(%acc) : (vector<64xi32>) -> vector<64xi8>
  return %y : vector<64xi8>
}

// -----

// Inline assembly may write anything.
func.func @inline_asm(%acc: vector<64xi32>) -> vector<64xi8> {
  // expected-note@+1 {{may write crRnd or crSat}}
  llvm.inline_asm "movx crrnd, #0", "" : () -> ()
  // expected-error@+1 {{relies on aie4-assume-modes at function entry}}
  %y = aievec.aie4.srs %acc {shift = 1 : i32, isSigned = true, rounding = #aievec.aie4_rnd<pos_inf>, saturation = #aievec.aie4_sat<saturate>} : vector<64xi32> -> vector<64xi8>
  return %y : vector<64xi8>
}

// -----

// LLVM functions and LLVM callers are followed as well.
llvm.func @llvm_srs_helper(%acc: vector<64xi32>) -> vector<64xi8> {
  // expected-error@+1 {{relies on aie4-assume-modes at function entry}}
  %y = aievec.aie4.srs %acc {shift = 1 : i32, isSigned = true, rounding = #aievec.aie4_rnd<pos_inf>, saturation = #aievec.aie4_sat<saturate>} : vector<64xi32> -> vector<64xi8>
  llvm.return %y : vector<64xi8>
}
llvm.func @llvm_srs_caller(%acc: vector<64xi32>) -> vector<64xi8> {
  // expected-note@+1 {{may write crRnd or crSat}}
  llvm.inline_asm "movx crrnd, #0", "" : () -> ()
  %y = llvm.call @llvm_srs_helper(%acc) : (vector<64xi32>) -> vector<64xi8>
  llvm.return %y : vector<64xi8>
}

// -----

// Only a dictionary guarantees modes; a malformed attribute falls back to the
// option and its checks.
func.func @invalid_entry_attr(%acc: vector<64xi32>) -> vector<64xi8>
    attributes {aie4.entry_modes = "invalid"} {
  // expected-note@+1 {{may write crRnd or crSat}}
  llvm.inline_asm "movx crrnd, #0", "" : () -> ()
  // expected-error@+1 {{relies on aie4-assume-modes at function entry}}
  %y = aievec.aie4.srs %acc {shift = 1 : i32, isSigned = true, rounding = #aievec.aie4_rnd<pos_inf>, saturation = #aievec.aie4_sat<saturate>} : vector<64xi32> -> vector<64xi8>
  return %y : vector<64xi8>
}
