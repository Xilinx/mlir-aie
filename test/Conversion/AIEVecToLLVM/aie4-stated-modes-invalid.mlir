// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Only code in an AIE4 device may state modes: aie-standard-lowering writes
// them at core entry and drops them. Any statement that remains is
// rejected; the patterns only see modeless ops.
//
// RUN: aie-opt %s -split-input-file -verify-diagnostics -convert-aievec-to-llvm="aie-target=aie4" | FileCheck %s
//
// Other targets do not reject to_nearest_even. aie2p has no lowering for the
// aievec.aie4 ops in the other cases, so only @truncf_rne converts there.
// RUN: not aie-opt %s -split-input-file -convert-aievec-to-llvm="aie-target=aie2p" 2>/dev/null | FileCheck %s --check-prefix=AIE2P

func.func @srs_rnd(%acc : vector<64xi32>) -> vector<64xi8> {
  // expected-error @+1 {{'aievec.aie4.srs' op states crRnd = 9 (pos_inf), but only code in an AIE4 device lowered by aie-standard-lowering may state modes; elsewhere, omit them and rely on the caller's modes}}
  %0 = aievec.aie4.srs %acc {shift = 12 : i32, isSigned = true, rounding = #aievec.aie4_rnd<pos_inf>} : vector<64xi32> -> vector<64xi8>
  return %0 : vector<64xi8>
}

// -----

func.func @srs_sat(%acc : vector<32xi32>) -> vector<32xi16> {
  // expected-error @+1 {{'aievec.aie4.srs' op states crSat = 3 (symmetric), but only code in an AIE4 device lowered by aie-standard-lowering may state modes; elsewhere, omit them and rely on the caller's modes}}
  %0 = aievec.aie4.srs %acc {shift = 3 : i32, isSigned = false, saturation = #aievec.aie4_sat<symmetric>} : vector<32xi32> -> vector<32xi16>
  return %0 : vector<32xi16>
}

// -----

func.func @srs_both(%acc : vector<64xi32>) -> vector<64xi8> {
  // expected-error @+1 {{'aievec.aie4.srs' op states crRnd = 9 (pos_inf) and crSat = 1 (saturate), but only code in an AIE4 device lowered by aie-standard-lowering may state modes; elsewhere, omit them and rely on the caller's modes}}
  %0 = aievec.aie4.srs %acc {shift = 12 : i32, isSigned = true, rounding = #aievec.aie4_rnd<pos_inf>, saturation = #aievec.aie4_sat<saturate>} : vector<64xi32> -> vector<64xi8>
  return %0 : vector<64xi8>
}

// -----

// arith.fptosi and arith.fptoui of a non-integral input become this.
func.func @conv(%a : vector<32xf32>) -> vector<32xi32> {
  // expected-error @+1 {{'aievec.aie4.conv_f32_i32' op states crRnd = 2 (sym_floor), but only code in an AIE4 device lowered by aie-standard-lowering may state modes; elsewhere, omit them and rely on the caller's modes}}
  %0 = aievec.aie4.conv_f32_i32 %a {rounding = #aievec.aie4_rnd<sym_floor>} : vector<32xf32>, vector<32xi32>
  return %0 : vector<32xi32>
}

// -----

// Every statement is reported.
// AIE2P-LABEL: func.func @truncf_rne
// AIE2P:         arith.truncf %{{.*}} to_nearest_even : vector<32xf32> to vector<32xbf16>
// AIE2P:         arith.truncf %{{.*}} to_nearest_even : f32 to bf16
// AIE2P:         arith.truncf %{{.*}} to_nearest_even : vector<32xf32> to vector<32xf16>
// AIE2P:         arith.truncf %{{.*}} to_nearest_even : f32 to f16
func.func @truncf_rne(%v : vector<32xf32>, %s : f32) -> (vector<32xbf16>, bf16, vector<32xf16>, f16) {
  // expected-error @+1 {{'arith.truncf' op names to_nearest_even, which states crRnd = 12 (conv_even), but only code in an AIE4 device lowered by aie-standard-lowering may state modes; elsewhere, omit them and rely on the caller's modes}}
  %0 = arith.truncf %v to_nearest_even : vector<32xf32> to vector<32xbf16>
  // expected-error @+1 {{'arith.truncf' op names to_nearest_even, which states crRnd = 12 (conv_even)}}
  %1 = arith.truncf %s to_nearest_even : f32 to bf16
  // expected-error @+1 {{'arith.truncf' op names to_nearest_even, which states crRnd = 12 (conv_even)}}
  %2 = arith.truncf %v to_nearest_even : vector<32xf32> to vector<32xf16>
  // expected-error @+1 {{'arith.truncf' op names to_nearest_even, which states crRnd = 12 (conv_even)}}
  %3 = arith.truncf %s to_nearest_even : f32 to f16
  return %0, %1, %2, %3 : vector<32xbf16>, bf16, vector<32xf16>, f16
}

// -----

// A core that has not been lowered has not written its modes.
module {
  aie.device(npu3) {
    %t = aie.tile(0, 2)
    %a = aie.buffer(%t) : memref<64xi32>
    aie.core(%t) {
      %c0 = arith.constant 0 : index
      %acc = vector.load %a[%c0] : memref<64xi32>, vector<64xi32>
      // expected-error@+1 {{'aievec.aie4.srs' op states crRnd = 9 (pos_inf), but only code in an AIE4 device lowered by aie-standard-lowering may state modes}}
      %y = aievec.aie4.srs %acc {shift = 1 : i32, isSigned = true, rounding = #aievec.aie4_rnd<pos_inf>} : vector<64xi32> -> vector<64xi8>
      aie.end
    }
  }
}

// -----

// A function outside a device, called from another one.
func.func private @narrow(%acc : vector<64xi32>) -> vector<64xi8> {
  // expected-error @+1 {{'aievec.aie4.srs' op states crRnd = 9 (pos_inf), but only code in an AIE4 device lowered by aie-standard-lowering may state modes}}
  %0 = aievec.aie4.srs %acc {shift = 3 : i32, isSigned = true, rounding = #aievec.aie4_rnd<pos_inf>} : vector<64xi32> -> vector<64xi8>
  return %0 : vector<64xi8>
}
func.func @standalone(%acc : vector<64xi32>) -> vector<64xi8> {
  %0 = func.call @narrow(%acc) : (vector<64xi32>) -> vector<64xi8>
  return %0 : vector<64xi8>
}

// -----

// Not statements: to_nearest_even on a truncation to f32, and modeless ops.
// CHECK-LABEL: func.func @not_stated
// CHECK:         arith.truncf %{{.*}} to_nearest_even : f64 to f32
// CHECK:         "xllvm.intr.aie4.I512.v64.acc32.srs"
// CHECK:         "xllvm.intr.aie4.v32float.to.v32int32"
// CHECK:         "xllvm.intr.aie4.v32accfloat.to.v32bfloat16"
func.func @not_stated(%d : f64, %acc : vector<64xi32>, %v : vector<32xf32>) -> (f32, vector<64xi8>, vector<32xi32>, vector<32xbf16>) {
  %0 = arith.truncf %d to_nearest_even : f64 to f32
  %1 = aievec.aie4.srs %acc {shift = 3 : i32, isSigned = true} : vector<64xi32> -> vector<64xi8>
  %2 = aievec.aie4.conv_f32_i32 %v : vector<32xf32>, vector<32xi32>
  %3 = arith.truncf %v : vector<32xf32> to vector<32xbf16>
  return %0, %1, %2, %3 : f32, vector<64xi8>, vector<32xi32>, vector<32xbf16>
}
