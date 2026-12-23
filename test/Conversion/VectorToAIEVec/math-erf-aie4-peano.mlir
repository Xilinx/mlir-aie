// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// afn erf compiles with Peano to native multiplies and VTANH, with no library
// call. Peano's LLVM cannot parse the f0x literals aie-translate prints, so
// the sed rewrites them in the double-widened hex form, as aiecc does.
// REQUIRES: peano
// RUN: rm -rf math_erf_aie4_peano && mkdir -p math_erf_aie4_peano
// RUN: aie-opt %s --convert-vector-to-aievec="aie-target=aie4 aie4-flush-subnormals" \
// RUN:   --convert-aievec-to-llvm="aie-target=aie4 aie4-flush-subnormals" --convert-vector-to-llvm \
// RUN:   --convert-to-llvm --reconcile-unrealized-casts \
// RUN:   | aie-translate --mlir-to-llvmir \
// RUN:   | sed -e 's/f0x3DCEAA63/0x3FB9D54C60000000/g' \
// RUN:         -e 's/f0x3F906EBB/0x3FF20DD760000000/g' \
// RUN:   | %PEANO_INSTALL_DIR/bin/llc -O2 -mtriple=aie4 -mcpu=aie4b -filetype=obj -o math_erf_aie4_peano/out.o
// RUN: %PEANO_INSTALL_DIR/bin/llvm-objdump -dr --no-show-raw-insn math_erf_aie4_peano/out.o \
// RUN:   | FileCheck %s --implicit-check-not=R_AIE

// CHECK-LABEL: <erf_f32>:
// CHECK: vmul.f
// CHECK: vmac.f
// CHECK: vmul.f
// CHECK: vtanh
func.func @erf_f32(%x: vector<32xf32>) -> vector<32xf32> {
  %0 = math.erf %x fastmath<afn> : vector<32xf32>
  return %0 : vector<32xf32>
}

// CHECK-LABEL: <erf_bf16>:
// CHECK: vtanh
func.func @erf_bf16(%x: vector<32xbf16>) -> vector<32xbf16> {
  %0 = math.erf %x fastmath<afn> : vector<32xbf16>
  return %0 : vector<32xbf16>
}
