// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// A function entered with crRnd != 12 must not hold ops that round to
// nearest even (bf16/f16 arithmetic and truncation).
// RUN: aie-opt %s -split-input-file -verify-diagnostics -convert-aievec-to-llvm="aie-target=aie4 aie4-assume-modes=rnd:2"

// The toward-zero conversion matches the option; the truncation does not.
// expected-error@+1 {{'func.func' op is entered with crRnd = 2 (sym_floor) (aie4-assume-modes), but holds an op that rounds to nearest even (crRnd = 12)}}
func.func @k(%x: vector<32xf32>) -> (vector<32xi32>, vector<32xbf16>) {
  %i = aievec.aie4.conv_f32_i32 %x {rounding = #aievec.aie4_rnd<sym_floor>} : vector<32xf32>, vector<32xi32>
  // expected-note@+1 {{needs crRnd = 12}}
  %b = arith.truncf %x : vector<32xf32> to vector<32xbf16>
  return %i, %b : vector<32xi32>, vector<32xbf16>
}

// -----

// The reader may be in a callee (whose own entry modes exempt it).
func.func private @half(%x: bf16) -> bf16
    attributes {aie4.entry_modes = {rnd = 12 : i32, sat = 0 : i32}} {
  // expected-note@+1 {{needs crRnd = 12}}
  %y = arith.addf %x, %x : bf16
  return %y : bf16
}
// expected-error@+1 {{'func.func' op is entered with crRnd = 2 (sym_floor) (aie4-assume-modes), but holds an op that rounds to nearest even}}
func.func @caller(%x: vector<32xf32>, %h: bf16) -> (vector<32xi32>, bf16) {
  %i = aievec.aie4.conv_f32_i32 %x {rounding = #aievec.aie4_rnd<sym_floor>} : vector<32xf32>, vector<32xi32>
  %y = func.call @half(%h) : (bf16) -> bf16
  return %i, %y : vector<32xi32>, bf16
}

// -----

// The function's own entry modes take precedence over the option.
// expected-error@+1 {{'func.func' op is entered with crRnd = 0 (floor) (its aie4.entry_modes), but holds an op that rounds to nearest even}}
func.func @entry(%a: vector<64xi32>, %v: vector<32xbf16>) -> (vector<64xi8>, bf16)
    attributes {aie4.entry_modes = {rnd = 0 : i32, sat = 0 : i32}} {
  %y = aievec.aie4.srs %a {shift = 4 : i32, isSigned = true, rounding = #aievec.aie4_rnd<floor>} : vector<64xi32> -> vector<64xi8>
  // expected-note@+1 {{needs crRnd = 12}}
  %s = vector.reduction <add>, %v : vector<32xbf16> into bf16
  return %y, %s : vector<64xi8>, bf16
}

// -----

// Entry modes with crRnd = 12 accept the truncation whatever the option says.
func.func @entry_rne(%x: vector<32xf32>) -> vector<32xbf16>
    attributes {aie4.entry_modes = {rnd = 12 : i32, sat = 0 : i32}} {
  %b = arith.truncf %x : vector<32xf32> to vector<32xbf16>
  return %b : vector<32xbf16>
}
