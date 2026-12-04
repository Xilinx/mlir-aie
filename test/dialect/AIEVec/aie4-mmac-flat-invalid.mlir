// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Verifier errors of the staging, commit and committed-matrix MMAC ops.
// RUN: aie-opt %s -split-input-file -verify-diagnostics

func.func @stage_chunk_type(%c: vector<64xbf16>, %s: i32) {
  // expected-error @+1 {{chunk must be 'vector<128xi8>' for format int8, got 'vector<64xbf16>'}}
  aievec.aie4.stage int8 %c, %s {rhs_signed = true} : vector<64xbf16>, i32
  return
}

// -----

func.func @stage_int4_chunk_type(%c: vector<128xi4>, %s: i32) {
  // expected-error @+1 {{chunk must be 'vector<256xi4>' or 'vector<128xi8>' for format int4, got 'vector<128xi4>'}}
  aievec.aie4.stage int4 %c, %s {rhs_signed = true} : vector<128xi4>, i32
  return
}

// -----

func.func @stage_bf16_byte_image(%c: vector<128xi8>, %s: i32) {
  // expected-error @+1 {{chunk must be 'vector<64xbf16>' for format bf16, got 'vector<128xi8>'}}
  aievec.aie4.stage bf16 %c, %s : vector<128xi8>, i32
  return
}

// -----

func.func @stage_slot_range(%c: vector<128xi8>) {
  %s = arith.constant 32 : i32
  // expected-error @+1 {{slot 32 is out of range [0, 32)}}
  aievec.aie4.stage int8 %c, %s {rhs_signed = true} : vector<128xi8>, i32
  return
}

// -----

func.func @stage_negative_slot(%c: vector<128xi8>) {
  %s = arith.constant -1 : i32
  // expected-error @+1 {{slot -1 is out of range [0, 32)}}
  aievec.aie4.stage int8 %c, %s {rhs_signed = true} : vector<128xi8>, i32
  return
}

// -----

func.func @stage_int_needs_sign(%c: vector<128xi8>, %s: i32) {
  // expected-error @+1 {{integer format requires 'rhs_signed'}}
  aievec.aie4.stage int8 %c, %s : vector<128xi8>, i32
  return
}

// -----

func.func @stage_float_rejects_sign(%c: vector<128xf8E4M3FN>, %s: i32) {
  // expected-error @+1 {{'rhs_signed' applies only to integer formats}}
  aievec.aie4.stage fp8 %c, %s {rhs_signed = true} : vector<128xf8E4M3FN>, i32
  return
}

// -----

func.func @commit_int_needs_sign() {
  // expected-error @+1 {{integer format requires 'rhs_signed'}}
  aievec.aie4.commit int4
  return
}

// -----

func.func @commit_float_rejects_sign() {
  // expected-error @+1 {{'rhs_signed' applies only to integer formats}}
  aievec.aie4.commit bf16 {rhs_signed = false}
  return
}

// -----

func.func @mmac_active_lhs_type(%a: vector<32xbf16>, %c: vector<64xi32>) -> vector<64xi32> {
  // expected-error @+1 {{lhs must be 'vector<64xi8>' for format int8, got 'vector<32xbf16>'}}
  %0 = aievec.aie4.mmac_active int8 %a, %c {lhs_signed = true, rhs_signed = true} : vector<32xbf16>, vector<64xi32> -> vector<64xi32>
  return %0 : vector<64xi32>
}

// -----

func.func @mmac_active_acc_type(%a: vector<64xf8E4M3FN>, %c: vector<64xi32>) -> vector<64xf32> {
  // expected-error @+1 {{acc must be 'vector<64xf32>' for format fp8, got 'vector<64xi32>'}}
  %0 = aievec.aie4.mmac_active fp8 %a, %c : vector<64xf8E4M3FN>, vector<64xi32> -> vector<64xf32>
  return %0 : vector<64xf32>
}

// -----

func.func @mmac_active_needs_signs(%a: vector<128xi4>) -> vector<64xi32> {
  // expected-error @+1 {{integer format requires 'lhs_signed'}}
  %0 = aievec.aie4.mmac_active int4 %a {rhs_signed = true} : vector<128xi4> -> vector<64xi32>
  return %0 : vector<64xi32>
}

// -----

// Region bodies use aievec.aie4.mmac, never the flat form.
func.func @mmac_active_in_region(%b: vector<32x64xbf16>, %a: vector<32xbf16>) -> vector<64xf32> {
  // expected-error @+1 {{body must not contain 'aievec.aie4.mmac_active'; region bodies use 'aievec.aie4.mmac'}}
  %r = aievec.aie4.matrix_region bf16 %b : vector<32x64xbf16> -> vector<64xf32> {
    // expected-note @+1 {{flat MMAC here}}
    %x = aievec.aie4.mmac_active bf16 %a : vector<32xbf16> -> vector<64xf32>
    aievec.aie4.matrix_yield %x : vector<64xf32>
  }
  return %r : vector<64xf32>
}

// -----

// The AIEVec staging and commit ops clobber the resident matrix, like the
// XLLVM ones.
func.func @stage_in_region(%b: vector<64x64xi8>, %c: vector<128xi8>, %s: i32) {
  // expected-error @+1 {{body must not contain matrix staging or commit operations}}
  aievec.aie4.matrix_region int8 %b : vector<64x64xi8> attributes {rhs_signed = true} {
    // expected-note @+1 {{matrix-state write here}}
    aievec.aie4.stage int8 %c, %s {rhs_signed = true} : vector<128xi8>, i32
    aievec.aie4.matrix_yield
  }
  return
}

// -----

func.func @commit_in_region(%b: vector<32x64xbf16>) {
  // expected-error @+1 {{body must not contain matrix staging or commit operations}}
  aievec.aie4.matrix_region bf16 %b : vector<32x64xbf16> {
    // expected-note @+1 {{matrix-state write here}}
    aievec.aie4.commit bf16
    aievec.aie4.matrix_yield
  }
  return
}

// -----

func.func @stage_stream_slot_32(%p: i32) {
  %s = arith.constant 32 : i32
  // expected-error @+1 {{slot 32 is out of range [0, 32)}}
  aievec.aie4.stage_stream bf16 %p, %s : i32, i32
  return
}

// -----

func.func @stage_stream_port_2(%s: i32) {
  %p = arith.constant 2 : i32
  // expected-error @+1 {{port 2 is not an AIE4 core input stream (0 or 1)}}
  aievec.aie4.stage_stream int8 %p, %s {rhs_signed = true} : i32, i32
  return
}

// -----

func.func @stage_stream_negative_port(%s: i32) {
  %p = arith.constant -1 : i32
  // expected-error @+1 {{port -1 is not an AIE4 core input stream (0 or 1)}}
  aievec.aie4.stage_stream bf16 %p, %s : i32, i32
  return
}

// -----

func.func @stage_stream_missing_rhs_signed(%p: i32, %s: i32) {
  // expected-error @+1 {{integer format requires 'rhs_signed'}}
  aievec.aie4.stage_stream int4 %p, %s : i32, i32
  return
}

// -----

func.func @stage_stream_float_rhs_signed(%p: i32, %s: i32) {
  // expected-error @+1 {{'rhs_signed' applies only to integer formats}}
  aievec.aie4.stage_stream fp8 %p, %s {rhs_signed = false} : i32, i32
  return
}

// -----

func.func @stage_stream_in_region_loop(%b: vector<32x64xbf16>, %p: i32, %i: i32) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  // expected-error @+1 {{body must not contain matrix staging or commit operations}}
  aievec.aie4.matrix_region bf16 %b : vector<32x64xbf16> {
    scf.for %k = %c0 to %c4 step %c1 {
      // expected-note @+1 {{matrix-state write here}}
      aievec.aie4.stage_stream bf16 %p, %i : i32, i32
    }
    aievec.aie4.matrix_yield
  }
  return
}

// -----

func.func @mmac_active_zero_if_bf16(%a: vector<32xbf16>, %c: vector<64xf32>, %z: i1) {
  // expected-error @+1 {{'zero_if' applies only to integer formats (int8, int4); float formats peel the first K tile}}
  %r = aievec.aie4.mmac_active bf16 %a, %c zero_if %z : vector<32xbf16>, vector<64xf32> -> vector<64xf32>
  return
}

// -----

func.func @mmac_active_zero_if_fp8(%a: vector<64xf8E4M3FN>, %c: vector<64xf32>, %z: i1) {
  // expected-error @+1 {{'zero_if' applies only to integer formats}}
  %r = aievec.aie4.mmac_active fp8 %a, %c zero_if %z : vector<64xf8E4M3FN>, vector<64xf32> -> vector<64xf32>
  return
}

// -----

func.func @mmac_active_zero_if_no_acc(%a: vector<64xi8>, %z: i1) {
  // expected-error @+1 {{'zero_if' requires 'acc'; without 'acc' the accumulator is always zero}}
  %r = aievec.aie4.mmac_active int8 %a zero_if %z {lhs_signed = true, rhs_signed = true} : vector<64xi8> -> vector<64xi32>
  return
}
