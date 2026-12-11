// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// A function entered with crSat = 3 (symmetric) must not hold a signed
// float -> int conversion, which would then clip -2^31.
// RUN: aie-opt %s -split-input-file -verify-diagnostics --convert-vector-to-aievec="aie-target=aie4" -convert-aievec-to-llvm="aie-target=aie4 aie4-assume-modes=rnd:2,sat:3"

// expected-error@+1 {{'func.func' op is entered with crSat = 3 (symmetric) (aie4-assume-modes), but holds a signed float -> int conversion, which would then clip -2^31}}
func.func @fptosi(%x: vector<32xf32>) -> vector<32xi32> {
  // expected-note@+1 {{needs crSat bit 1 clear}}
  %i = arith.fptosi %x : vector<32xf32> to vector<32xi32>
  return %i : vector<32xi32>
}

// -----

// The unsigned bounds do not depend on crSat.
func.func @fptoui(%x: vector<32xf32>) -> vector<32xi32> {
  %i = arith.fptoui %x : vector<32xf32> to vector<32xi32>
  return %i : vector<32xi32>
}

// -----

// The conversion may be in a callee.
func.func private @convert(%x: vector<32xf32>) -> vector<32xi32>
    attributes {aie4.entry_modes = {rnd = 2 : i32, sat = 0 : i32}} {
  // expected-note@+1 {{needs crSat bit 1 clear}}
  %i = aievec.aie4.conv_f32_i32 %x {rounding = #aievec.aie4_rnd<sym_floor>} : vector<32xf32>, vector<32xi32>
  return %i : vector<32xi32>
}
// expected-error@+1 {{'func.func' op is entered with crSat = 3 (symmetric) (aie4-assume-modes), but holds a signed float -> int conversion}}
func.func @caller(%x: vector<32xf32>) -> vector<32xi32> {
  %i = func.call @convert(%x) : (vector<32xf32>) -> vector<32xi32>
  return %i : vector<32xi32>
}

// -----

// The function's own entry modes take precedence over the option.
// expected-error@+1 {{'func.func' op is entered with crSat = 3 (symmetric) (its aie4.entry_modes), but holds a signed float -> int conversion}}
func.func @entry(%x: vector<32xf32>) -> vector<32xi32>
    attributes {aie4.entry_modes = {rnd = 2 : i32, sat = 3 : i32}} {
  // expected-note@+1 {{needs crSat bit 1 clear}}
  %i = aievec.aie4.conv_f32_i32 %x {rounding = #aievec.aie4_rnd<sym_floor>} : vector<32xf32>, vector<32xi32>
  return %i : vector<32xi32>
}
