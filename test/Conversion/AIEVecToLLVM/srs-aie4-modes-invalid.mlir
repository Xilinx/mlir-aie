// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// An op that states a mode needs it guaranteed at function entry.
//
// RUN: aie-opt %s -split-input-file -verify-diagnostics -convert-aievec-to-llvm="aie-target=aie4"
//
// With the option, it applies only where there is no attribute (@no_guarantee).
// RUN: not aie-opt %s -split-input-file -convert-aievec-to-llvm="aie-target=aie4 aie4-assume-modes=rnd:12" 2>&1 | FileCheck %s --check-prefix=E3
// E3: 'aievec.aie4.srs' op needs crRnd = 9 (pos_inf), but aie4-assume-modes gives crRnd = 12 (conv_even)
// E3: 'aievec.aie4.srs' op needs crSat = 1 (saturate), but aie4-assume-modes does not set crSat
// E3: the entry modes of '@wrong_rnd' give crRnd = 12 (conv_even)
// E3: 'aievec.aie4.conv_f32_i32' op needs crRnd = 2 (sym_floor), but aie4-assume-modes gives crRnd = 12 (conv_even)
//
// Option errors, each in its own RUN.
// RUN: not aie-opt %s -convert-aievec-to-llvm="aie-target=aie2p aie4-assume-modes=rnd:9" 2>&1 | FileCheck %s --check-prefix=TARGET
// TARGET: aie4-assume-modes requires an AIE4 target, got 'aie2p'
// RUN: not aie-opt %s -convert-aievec-to-llvm="aie-target=aie4 aie4-assume-modes=rnd=9" 2>&1 | FileCheck %s --check-prefix=SYNTAX
// SYNTAX: invalid aie4-assume-modes 'rnd=9': expected rnd:<mode> and/or sat:<mode>, comma-separated
// RUN: not aie-opt %s -convert-aievec-to-llvm="aie-target=aie4 aie4-assume-modes=rnd:4" 2>&1 | FileCheck %s --check-prefix=RND4
// RND4: invalid aie4-assume-modes: crRnd mode 4 is not a valid encoding (0-3, 8-13)
// RUN: not aie-opt %s -convert-aievec-to-llvm="aie-target=aie4 aie4-assume-modes=sat:2" 2>&1 | FileCheck %s --check-prefix=SAT2
// SAT2: invalid aie4-assume-modes: crSat mode 2 is not a valid encoding (0, 1, 3)
// RUN: not aie-opt %s -convert-aievec-to-llvm="aie-target=aie4 aie4-assume-modes=rnd:9,rnd:9" 2>&1 | FileCheck %s --check-prefix=TWICE
// TWICE: invalid aie4-assume-modes: 'rnd' given twice

// No entry attribute and no assumption.
func.func @no_guarantee(%acc : vector<64xi32>) -> vector<64xi8> {
  // expected-error @+1 {{'aievec.aie4.srs' op needs crRnd = 9 (pos_inf) and crSat = 1 (saturate) at entry to '@no_guarantee', which is not reached from an AIE4 core (no aie4.entry_modes); pass aie4-assume-modes=rnd:9,sat:1 to convert-aievec-to-llvm to state the caller's modes}}
  %0 = aievec.aie4.srs %acc {shift = 12 : i32, isSigned = true, rounding = #aievec.aie4_rnd<pos_inf>, saturation = #aievec.aie4_sat<saturate>} : vector<64xi32> -> vector<64xi8>
  return %0 : vector<64xi8>
}

// -----

func.func @wrong_rnd(%acc : vector<64xi32>) -> vector<64xi8>
    attributes {aie4.entry_modes = {rnd = 12 : i32, sat = 0 : i32}} {
  // expected-error @+1 {{'aievec.aie4.srs' op needs crRnd = 9 (pos_inf), but the entry modes of '@wrong_rnd' give crRnd = 12 (conv_even)}}
  %0 = aievec.aie4.srs %acc {shift = 12 : i32, isSigned = true, rounding = #aievec.aie4_rnd<pos_inf>} : vector<64xi32> -> vector<64xi8>
  return %0 : vector<64xi8>
}

// -----

// The entry modes do not fix crSat (the cores that reach the function
// disagree).
func.func @missing_sat(%acc : vector<64xi32>) -> vector<64xi8>
    attributes {aie4.entry_modes = {rnd = 9 : i32}} {
  // expected-error @+1 {{'aievec.aie4.srs' op needs crSat = 1 (saturate), but the entry modes of '@missing_sat' do not fix crSat}}
  %0 = aievec.aie4.srs %acc {shift = 12 : i32, isSigned = true, rounding = #aievec.aie4_rnd<pos_inf>, saturation = #aievec.aie4_sat<saturate>} : vector<64xi32> -> vector<64xi8>
  return %0 : vector<64xi8>
}

// -----

func.func @empty_entry_modes(%acc : vector<32xi32>) -> vector<32xi16>
    attributes {aie4.entry_modes = {}} {
  // expected-error @+1 {{'aievec.aie4.srs' op needs crRnd = 12 (conv_even), but the entry modes of '@empty_entry_modes' do not fix crRnd}}
  %0 = aievec.aie4.srs %acc {shift = 12 : i32, isSigned = true, rounding = #aievec.aie4_rnd<conv_even>} : vector<32xi32> -> vector<32xi16>
  return %0 : vector<32xi16>
}

// -----

// A conversion that states its rounding (arith.fptosi becomes one) is checked
// the same way.
func.func @conv_no_guarantee(%a : vector<32xf32>) -> vector<32xi32> {
  // expected-error @+1 {{'aievec.aie4.conv_f32_i32' op needs crRnd = 2 (sym_floor) at entry to '@conv_no_guarantee', which is not reached from an AIE4 core (no aie4.entry_modes); pass aie4-assume-modes=rnd:2 to convert-aievec-to-llvm to state the caller's modes}}
  %0 = aievec.aie4.conv_f32_i32 %a {rounding = #aievec.aie4_rnd<sym_floor>} : vector<32xf32>, vector<32xi32>
  return %0 : vector<32xi32>
}

// -----

// So is a truncation that names to_nearest_even.
func.func @truncf_rne_no_guarantee(%a : vector<32xf32>) -> vector<32xbf16> {
  // expected-error @+1 {{'arith.truncf' op needs crRnd = 12 (conv_even) at entry to '@truncf_rne_no_guarantee', which is not reached from an AIE4 core (no aie4.entry_modes); pass aie4-assume-modes=rnd:12 to convert-aievec-to-llvm to state the caller's modes}}
  %0 = arith.truncf %a to_nearest_even : vector<32xf32> to vector<32xbf16>
  return %0 : vector<32xbf16>
}

// -----

// Ops in a core that has not been lowered have no function entry yet.
module {
  aie.device(npu3) {
    %t = aie.tile(0, 2)
    %a = aie.buffer(%t) : memref<64xi32>
    aie.core(%t) {
      %c0 = arith.constant 0 : index
      %acc = vector.load %a[%c0] : memref<64xi32>, vector<64xi32>
      // expected-error@+1 {{states a mode, but is not in a function; lower AIE cores with aie-standard-lowering first}}
      %y = aievec.aie4.srs %acc {shift = 1 : i32, isSigned = true, rounding = #aievec.aie4_rnd<pos_inf>} : vector<64xi32> -> vector<64xi8>
      aie.end
    }
  }
}
