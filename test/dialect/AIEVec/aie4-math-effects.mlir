// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// VEXP2 and VTANH read no control register and set no status flag, so
// identical ops merge and unused ones are removed. INV writes the srFPNlf
// status flags, so its ops are neither merged nor removed.

// RUN: aie-opt %s -split-input-file -cse | FileCheck %s --check-prefix=CSE
// RUN: aie-opt %s -split-input-file -canonicalize | FileCheck %s --check-prefix=DCE

// CSE-LABEL: func.func @exp2_tanh_merged
// CSE-COUNT-1: aievec.aie4.biased_exp2
// CSE-COUNT-1: aievec.aie4.tanh
// CSE-NOT: aievec.aie4
func.func @exp2_tanh_merged(%x: vector<32xf32>)
    -> (vector<32xf32>, vector<32xf32>, vector<32xbf16>, vector<32xbf16>) {
  %0 = aievec.aie4.biased_exp2 %x : vector<32xf32>, vector<32xf32>
  %1 = aievec.aie4.biased_exp2 %x : vector<32xf32>, vector<32xf32>
  %2 = aievec.aie4.tanh %x : vector<32xf32>, vector<32xbf16>
  %3 = aievec.aie4.tanh %x : vector<32xf32>, vector<32xbf16>
  return %0, %1, %2, %3 : vector<32xf32>, vector<32xf32>, vector<32xbf16>, vector<32xbf16>
}

// -----

// DCE-LABEL: func.func @unused_removed
// DCE-NOT: aievec.aie4
// DCE: return
func.func @unused_removed(%x: vector<32xf32>) {
  %0 = aievec.aie4.biased_exp2 %x : vector<32xf32>, vector<32xbf16>
  %1 = aievec.aie4.tanh %x : vector<32xf32>, vector<32xbf16>
  return
}

// -----

// CSE-LABEL: func.func @inv_not_merged
// CSE: %[[A:.*]] = aievec.aie4.inv
// CSE: %[[B:.*]] = aievec.aie4.inv
// CSE: arith.addf %[[A]], %[[B]]
func.func @inv_not_merged(%x: f32) -> f32 {
  %0 = aievec.aie4.inv %x : f32
  %1 = aievec.aie4.inv %x : f32
  %2 = arith.addf %0, %1 : f32
  return %2 : f32
}

// -----

// DCE-LABEL: func.func @inv_unused_kept
// DCE: aievec.aie4.inv
func.func @inv_unused_kept(%x: f32) {
  %0 = aievec.aie4.inv %x : f32
  return
}
