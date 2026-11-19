// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Round trip and ordering effects of the staging, commit and committed-matrix
// MMAC ops produced by aievec-aie4-expand-matrix-region.
// RUN: aie-opt %s | FileCheck %s
// RUN: aie-opt %s | aie-opt | FileCheck %s
// RUN: aie-opt %s -mlir-print-op-generic | aie-opt | FileCheck %s
// RUN: aie-opt %s -cse -canonicalize | FileCheck %s --check-prefix=EFFECTS

// CHECK-LABEL: func.func @flat
// CHECK: aievec.aie4.stage bf16 %{{.*}}, %{{.*}} : vector<64xbf16>, i32
// CHECK: aievec.aie4.stage int8 %{{.*}}, %{{.*}} {rhs_signed = true} : vector<128xi8>, i32
// CHECK: aievec.aie4.stage int4 %{{.*}}, %{{.*}} {rhs_signed = false} : vector<256xi4>, i32
// CHECK: aievec.aie4.stage int4 %{{.*}}, %{{.*}} {rhs_signed = true} : vector<128xi8>, i32
// CHECK: aievec.aie4.stage fp8 %{{.*}}, %{{.*}} : vector<128xf8E4M3FN>, i32
// CHECK: aievec.aie4.commit bf16
// CHECK: aievec.aie4.commit int8 {rhs_signed = true}
// CHECK: aievec.aie4.mmac_active bf16 %{{.*}}, %{{.*}} : vector<32xbf16>, vector<64xf32> -> vector<64xf32>
// CHECK: aievec.aie4.mmac_active int8 %{{.*}} {lhs_signed = false, rhs_signed = true} : vector<64xi8> -> vector<64xi32>
func.func @flat(%bf: vector<64xbf16>, %i8: vector<128xi8>, %i4: vector<256xi4>, %f8: vector<128xf8E4M3FN>, %slot: i32,
                %abf: vector<32xbf16>, %cf: vector<64xf32>, %a8: vector<64xi8>) -> (vector<64xf32>, vector<64xi32>) {
  aievec.aie4.stage bf16 %bf, %slot : vector<64xbf16>, i32
  aievec.aie4.stage int8 %i8, %slot {rhs_signed = true} : vector<128xi8>, i32
  aievec.aie4.stage int4 %i4, %slot {rhs_signed = false} : vector<256xi4>, i32
  aievec.aie4.stage int4 %i8, %slot {rhs_signed = true} : vector<128xi8>, i32
  aievec.aie4.stage fp8 %f8, %slot : vector<128xf8E4M3FN>, i32
  aievec.aie4.commit bf16
  aievec.aie4.commit int8 {rhs_signed = true}
  %0 = aievec.aie4.mmac_active bf16 %abf, %cf : vector<32xbf16>, vector<64xf32> -> vector<64xf32>
  %1 = aievec.aie4.mmac_active int8 %a8 {lhs_signed = false, rhs_signed = true} : vector<64xi8> -> vector<64xi32>
  return %0, %1 : vector<64xf32>, vector<64xi32>
}

// Identical stages, commits and MMACs are neither merged nor erased, and a
// dead MMAC stays: each reads or writes the matrix state.
// EFFECTS-LABEL: func.func @no_cse_no_dce
// EFFECTS-COUNT-2: aievec.aie4.stage int8
// EFFECTS-COUNT-2: aievec.aie4.commit int8
// EFFECTS-COUNT-3: aievec.aie4.mmac_active int8
// EFFECTS-NEXT: return
func.func @no_cse_no_dce(%i8: vector<128xi8>, %a8: vector<64xi8>) -> (vector<64xi32>, vector<64xi32>) {
  %s = arith.constant 3 : i32
  aievec.aie4.stage int8 %i8, %s {rhs_signed = true} : vector<128xi8>, i32
  aievec.aie4.stage int8 %i8, %s {rhs_signed = true} : vector<128xi8>, i32
  aievec.aie4.commit int8 {rhs_signed = true}
  aievec.aie4.commit int8 {rhs_signed = true}
  %0 = aievec.aie4.mmac_active int8 %a8 {lhs_signed = true, rhs_signed = true} : vector<64xi8> -> vector<64xi32>
  %1 = aievec.aie4.mmac_active int8 %a8 {lhs_signed = true, rhs_signed = true} : vector<64xi8> -> vector<64xi32>
  %unused = aievec.aie4.mmac_active int8 %a8 {lhs_signed = true, rhs_signed = true} : vector<64xi8> -> vector<64xi32>
  return %0, %1 : vector<64xi32>, vector<64xi32>
}
