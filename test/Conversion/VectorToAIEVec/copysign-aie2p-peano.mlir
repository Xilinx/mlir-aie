// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// A vector math.copysign compiles with Peano: after opt -O2 no copysign is
// left (on lanes of the elements' width instcombine would fold the sign masks
// back into one, which llc cannot legalize), and llc compiles the result.
// REQUIRES: peano
// RUN: rm -rf copysign_aie2p_peano && mkdir -p copysign_aie2p_peano
// RUN: aie-opt %s --convert-vector-to-aievec="aie-target=aie2p" \
// RUN:   --convert-aievec-to-llvm="aie-target=aie2p" --convert-vector-to-llvm \
// RUN:   --convert-to-llvm --reconcile-unrealized-casts \
// RUN:   | aie-translate --mlir-to-llvmir > copysign_aie2p_peano/in.ll
// RUN: %PEANO_INSTALL_DIR/bin/opt -S -O2 -mtriple=aie2p copysign_aie2p_peano/in.ll -o copysign_aie2p_peano/opt.ll
// RUN: FileCheck %s --input-file=copysign_aie2p_peano/opt.ll --implicit-check-not=@llvm.copysign
// RUN: %PEANO_INSTALL_DIR/bin/llc -O2 -mtriple=aie2p -filetype=obj copysign_aie2p_peano/opt.ll -o copysign_aie2p_peano/out.o

// CHECK-LABEL: @copysign_f32(
// CHECK: or {{(disjoint )?}}<32 x i16>
func.func @copysign_f32(%a: vector<16xf32>, %b: vector<16xf32>) -> vector<16xf32> {
  %r = math.copysign %a, %b : vector<16xf32>
  return %r : vector<16xf32>
}

// CHECK-LABEL: @copysign_bf16(
// CHECK: or {{(disjoint )?}}<16 x i32>
func.func @copysign_bf16(%a: vector<32xbf16>, %b: vector<32xbf16>) -> vector<32xbf16> {
  %r = math.copysign %a, %b : vector<32xbf16>
  return %r : vector<32xbf16>
}
