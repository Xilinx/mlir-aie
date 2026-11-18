// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Each AIE4 elementwise, SRS/UPS and conversion op compiles with Peano to its
// native instruction.
// REQUIRES: peano_aie4
// RUN: rm -rf ewise_aie4_peano && mkdir -p ewise_aie4_peano
// RUN: aie-opt %s --convert-aievec-to-llvm="aie-target=aie4" --convert-to-llvm \
// RUN:   --reconcile-unrealized-casts \
// RUN:   | aie-translate --mlir-to-llvmir \
// RUN:   | %PEANO_INSTALL_DIR/bin/opt -S -mtriple=aie4 \
// RUN:   | %PEANO_INSTALL_DIR/bin/llc -O2 -mtriple=aie4 -mcpu=aie4b -filetype=obj -o ewise_aie4_peano/ewise.o
// RUN: %PEANO_INSTALL_DIR/bin/llvm-objdump -d --no-show-raw-insn ewise_aie4_peano/ewise.o | FileCheck %s

// CHECK-LABEL: <mul_f32>:
// CHECK: vmul.f
func.func @mul_f32(%a: vector<32xf32>, %b: vector<32xf32>) -> vector<32xf32> {
  %0 = aievec.aie4.mul_ewise_f32 %a, %b : vector<32xf32>
  return %0 : vector<32xf32>
}

// CHECK-LABEL: <mac_f32>:
// CHECK: vmac.f
func.func @mac_f32(%a: vector<32xf32>, %b: vector<32xf32>, %c: vector<32xf32>) -> vector<32xf32> {
  %0 = aievec.aie4.mac_ewise_f32 %a, %b, %c : vector<32xf32>
  return %0 : vector<32xf32>
}

// CHECK-LABEL: <msc_f32>:
// CHECK: vmsc.f
func.func @msc_f32(%a: vector<32xf32>, %b: vector<32xf32>, %c: vector<32xf32>) -> vector<32xf32> {
  %0 = aievec.aie4.msc_ewise_f32 %a, %b, %c : vector<32xf32>
  return %0 : vector<32xf32>
}

// CHECK-LABEL: <mul_bf16>:
// CHECK: vmul.f
func.func @mul_bf16(%a: vector<32xbf16>, %b: vector<32xbf16>) -> vector<32xf32> {
  %0 = aievec.aie4.mul_ewise_bf16_f32 %a, %b : vector<32xbf16>, vector<32xf32>
  return %0 : vector<32xf32>
}

// CHECK-LABEL: <mac_bf16>:
// CHECK: vmac.f
func.func @mac_bf16(%a: vector<32xbf16>, %b: vector<32xbf16>, %c: vector<32xf32>) -> vector<32xf32> {
  %0 = aievec.aie4.mac_ewise_bf16_f32 %a, %b, %c : vector<32xbf16>, vector<32xf32>
  return %0 : vector<32xf32>
}

// CHECK-LABEL: <msc_bf16>:
// CHECK: vmsc.f
func.func @msc_bf16(%a: vector<32xbf16>, %b: vector<32xbf16>, %c: vector<32xf32>) -> vector<32xf32> {
  %0 = aievec.aie4.msc_ewise_bf16_f32 %a, %b, %c : vector<32xbf16>, vector<32xf32>
  return %0 : vector<32xf32>
}

// CHECK-LABEL: <mac_i16>:
// CHECK: vmac {{.*}}r8
func.func @mac_i16(%a: vector<32xi16>, %b: vector<32xi16>, %c: vector<32xi32>) -> vector<32xi32> {
  %0 = aievec.aie4.mac_ewise_i16_i32 %a, %b, %c : vector<32xi16>, vector<32xi32>
  return %0 : vector<32xi32>
}

// CHECK-LABEL: <srs_i32_i16>:
// CHECK: vsrs.2x {{.*}}srssign1
func.func @srs_i32_i16(%a: vector<32xi32>) -> vector<32xi16> {
  %0 = aievec.aie4.srs_i32_i16 %a {shift = 4 : i32} : vector<32xi32>, vector<32xi16>
  return %0 : vector<32xi16>
}

// CHECK-LABEL: <ups_i16_i32>:
// CHECK: vups.2x {{.*}}upssign0
func.func @ups_i16_i32(%a: vector<32xi16>) -> vector<32xi32> {
  %0 = aievec.aie4.ups_i16_i32 %a {shift = 0 : i32, isSigned = false} : vector<32xi16>, vector<32xi32>
  return %0 : vector<32xi32>
}

// arith.extsi lowers to the signed form, which reads upsSign1 (signed by the
// ABI).
// CHECK-LABEL: <ups_i16_i32_signed>:
// CHECK: vups.2x {{.*}}upssign1
func.func @ups_i16_i32_signed(%a: vector<32xi16>) -> vector<32xi32> {
  %0 = aievec.aie4.ups_i16_i32 %a {shift = 0 : i32} : vector<32xi16>, vector<32xi32>
  return %0 : vector<32xi32>
}

// CHECK-LABEL: <conv_bf16_f32>:
// CHECK: vconv.fp32.bf16
func.func @conv_bf16_f32(%a: vector<32xbf16>) -> vector<32xf32> {
  %0 = aievec.aie4.conv_bf16_f32 %a : vector<32xbf16>, vector<32xf32>
  return %0 : vector<32xf32>
}

// CHECK-LABEL: <conv_f32_bf16>:
// CHECK: vconv.bf16.fp32
func.func @conv_f32_bf16(%a: vector<32xf32>) -> vector<32xbf16> {
  %0 = aievec.aie4.conv_f32_bf16 %a : vector<32xf32>, vector<32xbf16>
  return %0 : vector<32xbf16>
}

// CHECK-LABEL: <conv_f32_i32>:
// CHECK: vconv.i32.fp32 {{.*}}srssign1
func.func @conv_f32_i32(%a: vector<32xf32>) -> vector<32xi32> {
  %0 = aievec.aie4.conv_f32_i32 %a : vector<32xf32>, vector<32xi32>
  return %0 : vector<32xi32>
}
