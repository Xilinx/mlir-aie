// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// The exact i8 -> i16 unpack reads no mode, so it merges and dies like a pure
// op; the paired UPS writes a status flag, so it does neither.

// RUN: aie-opt %s -split-input-file | aie-opt -split-input-file | FileCheck %s --check-prefix=ROUND
// RUN: aie-opt %s -split-input-file -cse | FileCheck %s --check-prefix=CSE
// RUN: aie-opt %s -split-input-file -canonicalize | FileCheck %s --check-prefix=DCE

// ROUND-LABEL: func.func @unpack_merged
// ROUND: aievec.aie4.unpack_i8_i16 %arg0 : vector<32xi8>, vector<32xi16>
// ROUND: aievec.aie4.unpack_i8_i16 %arg0 : vector<32xi8>, vector<32xi16>
// ROUND: aievec.aie4.unpack_i8_i16 %arg0 {isSigned = false} : vector<32xi8>, vector<32xi16>
// CSE-LABEL: func.func @unpack_merged
// CSE: %[[S:.*]] = aievec.aie4.unpack_i8_i16 %arg0 : vector<32xi8>, vector<32xi16>
// CSE: %[[U:.*]] = aievec.aie4.unpack_i8_i16 %arg0 {isSigned = false}
// CSE-NOT: aievec.aie4.unpack_i8_i16
// CSE: return %[[S]], %[[S]], %[[U]]
func.func @unpack_merged(%x: vector<32xi8>)
    -> (vector<32xi16>, vector<32xi16>, vector<32xi16>) {
  %0 = aievec.aie4.unpack_i8_i16 %x : vector<32xi8>, vector<32xi16>
  %1 = aievec.aie4.unpack_i8_i16 %x {isSigned = true} : vector<32xi8>, vector<32xi16>
  %2 = aievec.aie4.unpack_i8_i16 %x {isSigned = false} : vector<32xi8>, vector<32xi16>
  return %0, %1, %2 : vector<32xi16>, vector<32xi16>, vector<32xi16>
}

// -----

// DCE-LABEL: func.func @unused_removed
// DCE-COUNT-1: aievec.aie4.unpack_i8_i16
// DCE-NOT: aievec.aie4.unpack_i8_i16
// DCE: aievec.aie4.ups_i16_i32
// DCE: return
func.func @unused_removed(%x: vector<32xi8>) {
  %0 = aievec.aie4.unpack_i8_i16 %x : vector<32xi8>, vector<32xi16>
  %1 = aievec.aie4.unpack_i8_i16 %x : vector<32xi8>, vector<32xi16>
  %2 = aievec.aie4.ups_i16_i32 %1 {shift = 0 : i32} : vector<32xi16>, vector<32xi32>
  return
}
