// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Round trip and ordering effects of the staging, commit and committed-matrix
// MMAC ops produced by aievec-aie4-expand-matrix-region.
// RUN: aie-opt %s | FileCheck %s
// RUN: aie-opt %s | aie-opt | FileCheck %s
// RUN: aie-opt %s -mlir-print-op-generic | aie-opt | FileCheck %s
// RUN: aie-opt %s -cse -canonicalize | FileCheck %s --check-prefix=EFFECTS
// RUN: aie-opt %s -mlir-print-op-generic | FileCheck %s --check-prefix=GENERIC
// RUN: aie-opt %s -loop-invariant-code-motion | FileCheck %s --check-prefix=LICM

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

// stage_stream in every format.
// CHECK-LABEL: func.func @stage_stream
// CHECK: aievec.aie4.stage_stream bf16 %{{.*}}, %{{.*}} : i32, i32
// CHECK: aievec.aie4.stage_stream int8 %{{.*}}, %{{.*}} {rhs_signed = true} : i32, i32
// CHECK: aievec.aie4.stage_stream int4 %{{.*}}, %{{.*}} {rhs_signed = false} : i32, i32
// CHECK: aievec.aie4.stage_stream fp8 %{{.*}}, %{{.*}} : i32, i32
// GENERIC-LABEL: sym_name = "stage_stream"
// GENERIC: "aievec.aie4.stage_stream"(%{{.*}}, %{{.*}}) <{format = #aievec<aie4_matrix_format bf16>}> : (i32, i32) -> ()
// GENERIC: "aievec.aie4.stage_stream"(%{{.*}}, %{{.*}}) <{format = #aievec<aie4_matrix_format int8>, rhs_signed = true}> : (i32, i32) -> ()
func.func @stage_stream(%port: i32, %slot: i32) {
  aievec.aie4.stage_stream bf16 %port, %slot : i32, i32
  aievec.aie4.stage_stream int8 %port, %slot {rhs_signed = true} : i32, i32
  aievec.aie4.stage_stream int4 %port, %slot {rhs_signed = false} : i32, i32
  aievec.aie4.stage_stream fp8 %port, %slot : i32, i32
  return
}

// mmac_active with zero_if. The zero_if operand type is implied (i1) and not
// printed; the generic form carries the operand segment sizes.
// CHECK-LABEL: func.func @mmac_active_zero_if
// CHECK: aievec.aie4.mmac_active int8 %{{.*}}, %{{.*}} zero_if %{{.*}} {lhs_signed = true, rhs_signed = true} : vector<64xi8>, vector<64xi32> -> vector<64xi32>
// CHECK: aievec.aie4.mmac_active int4 %{{.*}}, %{{.*}} zero_if %{{.*}} {lhs_signed = false, rhs_signed = true} : vector<128xi4>, vector<64xi32> -> vector<64xi32>
// CHECK: aievec.aie4.mmac_active int8 %{{.*}} {lhs_signed = true, rhs_signed = true} : vector<64xi8> -> vector<64xi32>
// GENERIC-LABEL: sym_name = "mmac_active_zero_if"
// GENERIC: "aievec.aie4.mmac_active"(%{{.*}}, %{{.*}}, %{{.*}}) <{format = #aievec<aie4_matrix_format int8>, lhs_signed = true, operandSegmentSizes = array<i32: 1, 1, 1>, rhs_signed = true}> : (vector<64xi8>, vector<64xi32>, i1) -> vector<64xi32>
// GENERIC: operandSegmentSizes = array<i32: 1, 1, 1>
// GENERIC: "aievec.aie4.mmac_active"(%{{.*}}) <{format = #aievec<aie4_matrix_format int8>, lhs_signed = true, operandSegmentSizes = array<i32: 1, 0, 0>, rhs_signed = true}>
func.func @mmac_active_zero_if(%a8: vector<64xi8>, %a4: vector<128xi4>, %ci: vector<64xi32>, %z: i1) -> (vector<64xi32>, vector<64xi32>, vector<64xi32>) {
  %0 = aievec.aie4.mmac_active int8 %a8, %ci zero_if %z {lhs_signed = true, rhs_signed = true} : vector<64xi8>, vector<64xi32> -> vector<64xi32>
  %1 = aievec.aie4.mmac_active int4 %a4, %ci zero_if %z {lhs_signed = false, rhs_signed = true} : vector<128xi4>, vector<64xi32> -> vector<64xi32>
  %2 = aievec.aie4.mmac_active int8 %a8 {lhs_signed = true, rhs_signed = true} : vector<64xi8> -> vector<64xi32>
  return %0, %1, %2 : vector<64xi32>, vector<64xi32>, vector<64xi32>
}

// Repeated identical stream pops are kept, and a constant zero_if does not
// make an unused MMAC dead.
// EFFECTS-LABEL: func.func @stream_no_cse_no_dce
// EFFECTS-COUNT-2: aievec.aie4.stage_stream bf16
// EFFECTS: aievec.aie4.mmac_active int8 {{.*}} zero_if
// EFFECTS-NEXT: return
func.func @stream_no_cse_no_dce(%p: i32, %i: i32, %a: vector<64xi8>, %c: vector<64xi32>) {
  %f = arith.constant false
  aievec.aie4.stage_stream bf16 %p, %i : i32, i32
  aievec.aie4.stage_stream bf16 %p, %i : i32, i32
  %y = aievec.aie4.mmac_active int8 %a, %c zero_if %f {lhs_signed = true, rhs_signed = true} : vector<64xi8>, vector<64xi32> -> vector<64xi32>
  return
}

// Loop-invariant flat ops stay in the loop.
// LICM-LABEL: func.func @licm_flat
// LICM: scf.for
// LICM-NEXT: aievec.aie4.stage bf16
// LICM-NEXT: aievec.aie4.stage_stream bf16
// LICM-NEXT: aievec.aie4.commit bf16
// LICM-NEXT: aievec.aie4.mmac_active bf16
// LICM: scf.yield
func.func @licm_flat(%chunk: vector<64xbf16>, %p: i32, %i: i32, %a: vector<32xbf16>, %c: vector<64xf32>) -> vector<64xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %r = scf.for %k = %c0 to %c4 step %c1 iter_args(%acc = %c) -> (vector<64xf32>) {
    aievec.aie4.stage bf16 %chunk, %i : vector<64xbf16>, i32
    aievec.aie4.stage_stream bf16 %p, %i : i32, i32
    aievec.aie4.commit bf16
    %y = aievec.aie4.mmac_active bf16 %a, %c : vector<32xbf16>, vector<64xf32> -> vector<64xf32>
    %s = arith.addf %acc, %y : vector<64xf32>
    scf.yield %s : vector<64xf32>
  }
  return %r : vector<64xf32>
}
