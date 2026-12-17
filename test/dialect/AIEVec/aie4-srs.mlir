// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// aievec.aie4.srs: round trip, and the effects that keep it in place.
//
// RUN: aie-opt %s -split-input-file | FileCheck %s
// RUN: aie-opt %s -split-input-file | aie-opt -split-input-file | FileCheck %s
// RUN: aie-opt %s -split-input-file -cse -canonicalize | FileCheck %s --check-prefix=CSE

// CHECK-LABEL: func.func @round_trip
// CHECK: aievec.aie4.srs %{{.*}} {isSigned = true, shift = 12 : i32} : vector<64xi32> -> vector<64xi8>
// CHECK: aievec.aie4.srs %{{.*}} {isSigned = false, shift = 0 : i32} : vector<32xi32> -> vector<32xi16>
// CHECK: aievec.aie4.srs %{{.*}} {isSigned = true, shift = 59 : i32} : vector<32xi32> -> vector<32xi16>
func.func @round_trip(%a : vector<64xi32>, %b : vector<32xi32>)
    -> (vector<64xi8>, vector<32xi16>, vector<32xi16>) {
  %0 = aievec.aie4.srs %a {shift = 12 : i32, isSigned = true} : vector<64xi32> -> vector<64xi8>
  %1 = aievec.aie4.srs %b {shift = 0 : i32, isSigned = false} : vector<32xi32> -> vector<32xi16>
  %2 = aievec.aie4.srs %b {shift = 59 : i32, isSigned = true} : vector<32xi32> -> vector<32xi16>
  return %0, %1, %2 : vector<64xi8>, vector<32xi16>, vector<32xi16>
}

// -----

// SRS reads crRnd and crSat and writes the overflow status, so identical SRS
// ops are not merged and an unused one is not removed.
// CSE-LABEL: func.func @effects
// CSE-COUNT-3: aievec.aie4.srs
// CSE: return
func.func @effects(%a : vector<64xi32>) -> (vector<64xi8>, vector<64xi8>) {
  %0 = aievec.aie4.srs %a {shift = 4 : i32, isSigned = true} : vector<64xi32> -> vector<64xi8>
  %1 = aievec.aie4.srs %a {shift = 4 : i32, isSigned = true} : vector<64xi32> -> vector<64xi8>
  %2 = aievec.aie4.srs %a {shift = 5 : i32, isSigned = true} : vector<64xi32> -> vector<64xi8>
  return %0, %1 : vector<64xi8>, vector<64xi8>
}
