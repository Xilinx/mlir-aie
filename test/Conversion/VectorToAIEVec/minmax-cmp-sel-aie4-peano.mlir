// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// The AIE4 min/max/compare/select ops, explicit and matched from arith,
// compile with Peano to the native vadd-family instructions.
// REQUIRES: peano_aie4
// RUN: rm -rf minmax_cmp_sel_aie4_peano && mkdir -p minmax_cmp_sel_aie4_peano
// RUN: aie-opt %s --convert-vector-to-aievec="aie-target=aie4" \
// RUN:   --convert-aievec-to-llvm="aie-target=aie4" --convert-to-llvm \
// RUN:   --reconcile-unrealized-casts \
// RUN:   | aie-translate --mlir-to-llvmir \
// RUN:   | %PEANO_INSTALL_DIR/bin/opt -S -O2 -mtriple=aie4 \
// RUN:   | %PEANO_INSTALL_DIR/bin/llc -O2 -mtriple=aie4 -mcpu=aie4b -filetype=obj -o minmax_cmp_sel_aie4_peano/out.o
// RUN: %PEANO_INSTALL_DIR/bin/llvm-objdump -d --no-show-raw-insn minmax_cmp_sel_aie4_peano/out.o | FileCheck %s

// Signed ops use vaddsign1 and unsigned ops vaddsign0.

// CHECK-LABEL: <min_i8x64>:
// CHECK: vmin_ge.8 {{.*}}vaddsign1
func.func @min_i8x64(%a: vector<64xi8>, %b: vector<64xi8>) -> vector<64xi8> {
  %0 = aievec.aie4.minmax %a, %b[kind = <min>, signed = true] : vector<64xi8>
  return %0 : vector<64xi8>
}

// CHECK-LABEL: <max_u16x32>:
// CHECK: vmax_lt.16 {{.*}}vaddsign0
func.func @max_u16x32(%a: vector<32xi16>, %b: vector<32xi16>) -> vector<32xi16> {
  %0 = aievec.aie4.minmax %a, %b[kind = <max>, signed = false] : vector<32xi16>
  return %0 : vector<32xi16>
}

// CHECK-LABEL: <max_i32x32>:
// CHECK: vmax_lt.32 {{.*}}vaddsign1
func.func @max_i32x32(%a: vector<32xi32>, %b: vector<32xi32>) -> vector<32xi32> {
  %0 = aievec.aie4.minmax %a, %b[kind = <max>, signed = true] : vector<32xi32>
  return %0 : vector<32xi32>
}

// CHECK-LABEL: <lt_i16x64>:
// CHECK: vlt.16 r1:r0, {{.*}}vaddsign1
func.func @lt_i16x64(%a: vector<64xi16>, %b: vector<64xi16>) -> ui64 {
  %0 = aievec.aie4.cmp %a, %b[pred = <lt>, signed = true] : vector<64xi16>, ui64
  return %0 : ui64
}

// CHECK-LABEL: <ge_u32x16>:
// CHECK: vge.32 {{.*}}vaddsign0
func.func @ge_u32x16(%a: vector<16xi32>, %b: vector<16xi32>) -> ui32 {
  %0 = aievec.aie4.cmp %a, %b[pred = <ge>, signed = false] : vector<16xi32>, ui32
  return %0 : ui32
}

// CHECK-LABEL: <sel_i32x16>:
// CHECK: vsel.32
func.func @sel_i32x16(%a: vector<16xi32>, %b: vector<16xi32>, %m: ui32) -> vector<16xi32> {
  %0 = aievec.aie4.sel %a, %b, %m : vector<16xi32>, ui32, vector<16xi32>
  return %0 : vector<16xi32>
}

// CHECK-LABEL: <sel_i8x64>:
// CHECK: vsel.8 {{.*}}, r1:r0
func.func @sel_i8x64(%a: vector<64xi8>, %b: vector<64xi8>, %m: ui64) -> vector<64xi8> {
  %0 = aievec.aie4.sel %a, %b, %m : vector<64xi8>, ui64, vector<64xi8>
  return %0 : vector<64xi8>
}

// The native float ops are called through their crFPOrder helpers.
// CHECK-LABEL: <fmin_bf16x32>:
// CHECK-NOT: vmin_ge
// CHECK-LABEL: <fge_f32x32>:
// CHECK-NOT: vge
func.func @fmin_bf16x32(%a: vector<32xbf16>, %b: vector<32xbf16>) -> vector<32xbf16> {
  %0 = aievec.aie4.fminmax %a, %b[kind = <min>] : vector<32xbf16>
  return %0 : vector<32xbf16>
}

func.func @fge_f32x32(%a: vector<32xf32>, %b: vector<32xf32>) -> ui32 {
  %0 = aievec.aie4.fcmp %a, %b[pred = <ge>] : vector<32xf32>, ui32
  return %0 : ui32
}

// CHECK-LABEL: <minsi_i16x32>:
// CHECK: vmin_ge.16 {{.*}}vaddsign1
func.func @minsi_i16x32(%a: vector<32xi16>, %b: vector<32xi16>) -> vector<32xi16> {
  %0 = arith.minsi %a, %b : vector<32xi16>
  return %0 : vector<32xi16>
}

// sgt swaps the operands of the native lt.
// CHECK-LABEL: <cmpi_select_i8x64>:
// CHECK: vlt.8 [[MASK:r1:r0]], {{.*}}vaddsign1
// CHECK: vsel.8 {{.*}}, [[MASK]]
func.func @cmpi_select_i8x64(%a: vector<64xi8>, %b: vector<64xi8>, %t: vector<64xi8>, %f: vector<64xi8>) -> vector<64xi8> {
  %m = arith.cmpi sgt, %a, %b : vector<64xi8>
  %0 = arith.select %m, %t, %f : vector<64xi1>, vector<64xi8>
  return %0 : vector<64xi8>
}

// Source float ops compare the encodings with integer instructions.
// CHECK-LABEL: <minimumf_f32x16>:
// CHECK-NOT: jl
// CHECK: vlt.32
// CHECK: vsel.32
// CHECK-LABEL: <__mlir_aie4_fporder_llvm.aie4.vaddbfloat16.512_20>:
// CHECK: vmin_ge.bf16
// CHECK-LABEL: <__mlir_aie4_fporder_llvm.aie4.vaddfloat.1024_48>:
// CHECK: vge.fp32
func.func @minimumf_f32x16(%a: vector<16xf32>, %b: vector<16xf32>) -> vector<16xf32> {
  %0 = arith.minimumf %a, %b : vector<16xf32>
  return %0 : vector<16xf32>
}
