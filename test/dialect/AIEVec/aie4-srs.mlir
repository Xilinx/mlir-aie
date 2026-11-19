// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// aievec.aie4.srs and the stated rounding of aievec.aie4.conv_f32_i32: round
// trip, and the effects that keep them in place.
//
// RUN: aie-opt %s -split-input-file | FileCheck %s
// RUN: aie-opt %s -split-input-file | aie-opt -split-input-file | FileCheck %s
// RUN: aie-opt %s -split-input-file -cse -canonicalize | FileCheck %s --check-prefix=CSE

// CHECK-LABEL: func.func @round_trip
// CHECK: aievec.aie4.srs %{{.*}} {isSigned = true, rounding = #aievec.aie4_rnd<pos_inf>, saturation = #aievec.aie4_sat<saturate>, shift = 12 : i32} : vector<64xi32> -> vector<64xi8>
// CHECK: aievec.aie4.srs %{{.*}} {isSigned = false, shift = 0 : i32} : vector<32xi32> -> vector<32xi16>
// CHECK: aievec.aie4.srs %{{.*}} {isSigned = true, saturation = #aievec.aie4_sat<symmetric>, shift = 59 : i32} : vector<32xi32> -> vector<32xi16>
// CHECK: aievec.aie4.conv_f32_i32 %{{.*}} {rounding = #aievec.aie4_rnd<sym_floor>} : vector<32xf32>, vector<32xi32>
// CHECK: aievec.aie4.conv_f32_i32 %{{.*}} {isSigned = false, rounding = #aievec.aie4_rnd<conv_odd>} : vector<32xf32>, vector<32xi32>
func.func @round_trip(%a : vector<64xi32>, %b : vector<32xi32>, %f : vector<32xf32>)
    -> (vector<64xi8>, vector<32xi16>, vector<32xi16>, vector<32xi32>, vector<32xi32>) {
  %0 = aievec.aie4.srs %a {shift = 12 : i32, isSigned = true, rounding = #aievec.aie4_rnd<pos_inf>, saturation = #aievec.aie4_sat<saturate>} : vector<64xi32> -> vector<64xi8>
  %1 = aievec.aie4.srs %b {shift = 0 : i32, isSigned = false} : vector<32xi32> -> vector<32xi16>
  %2 = aievec.aie4.srs %b {shift = 59 : i32, isSigned = true, saturation = #aievec.aie4_sat<symmetric>} : vector<32xi32> -> vector<32xi16>
  %3 = aievec.aie4.conv_f32_i32 %f {rounding = #aievec.aie4_rnd<sym_floor>} : vector<32xf32>, vector<32xi32>
  %4 = aievec.aie4.conv_f32_i32 %f {isSigned = false, rounding = #aievec.aie4_rnd<conv_odd>} : vector<32xf32>, vector<32xi32>
  return %0, %1, %2, %3, %4 : vector<64xi8>, vector<32xi16>, vector<32xi16>, vector<32xi32>, vector<32xi32>
}

// -----

// SRS reads crRnd and crSat and writes the overflow status, so identical SRS
// ops are not merged and an unused one is not removed.
// CSE-LABEL: func.func @effects
// CSE-COUNT-3: aievec.aie4.srs
// CSE: return
func.func @effects(%a : vector<64xi32>) -> (vector<64xi8>, vector<64xi8>) {
  %0 = aievec.aie4.srs %a {shift = 4 : i32, isSigned = true, rounding = #aievec.aie4_rnd<conv_even>} : vector<64xi32> -> vector<64xi8>
  %1 = aievec.aie4.srs %a {shift = 4 : i32, isSigned = true, rounding = #aievec.aie4_rnd<conv_even>} : vector<64xi32> -> vector<64xi8>
  %2 = aievec.aie4.srs %a {shift = 5 : i32, isSigned = true} : vector<64xi32> -> vector<64xi8>
  return %0, %1 : vector<64xi8>, vector<64xi8>
}
