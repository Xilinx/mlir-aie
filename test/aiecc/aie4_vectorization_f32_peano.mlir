//===- aie4_vectorization_f32_peano.mlir -----------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// An AIE4 core with f32 vector code at widths other than AIE4's 32 lanes: a
// tree of 16-lane adds, an fma of bf16 widened to 64 lanes of f32, and a
// 16-lane fma. With --enable-aie4-vectorization the core compiles with Peano.

// REQUIRES: peano
// RUN: rm -rf %t && mkdir -p %t
// RUN: %aiecc --enable-aie4-vectorization --get-core-elfs --tmpdir=%t/prj --output-dir=%t/out %s
// RUN: FileCheck %s --input-file=%t/prj/peano-compat_main_core_0_2.ll
// RUN: %PEANO_INSTALL_DIR/bin/llvm-readelf -h %t/out/elfs_main_core_0_2/elfs_main_core_0_2.elf | FileCheck %s --check-prefix=ELF

// CHECK-LABEL: define void @core_0_2()
// CHECK-NOT:     fadd <16 x float>
// CHECK-NOT:     fmuladd
// CHECK-NOT:     fpext <64 x bfloat>
// ELF: Type: EXEC

module {
  aie.device(npu3) {
    %tile = aie.tile(0, 2)
    %p = aie.buffer(%tile) {sym_name = "p"} : memref<64xf32>
    %s = aie.buffer(%tile) {sym_name = "s"} : memref<16xf32>
    %a = aie.buffer(%tile) {sym_name = "a"} : memref<64xbf16>
    %b = aie.buffer(%tile) {sym_name = "b"} : memref<64xbf16>
    %acc = aie.buffer(%tile) {sym_name = "acc"} : memref<64xf32>
    %core = aie.core(%tile) {
      %c0 = arith.constant 0 : index
      %c16 = arith.constant 16 : index
      %c32 = arith.constant 32 : index
      %c48 = arith.constant 48 : index
      %pf = arith.constant 0.0 : f32
      %pb = arith.constant 0.0 : bf16
      // four 16-lane partial sums added in a tree
      %p0 = vector.transfer_read %p[%c0], %pf {in_bounds = [true]} : memref<64xf32>, vector<16xf32>
      %p1 = vector.transfer_read %p[%c16], %pf {in_bounds = [true]} : memref<64xf32>, vector<16xf32>
      %p2 = vector.transfer_read %p[%c32], %pf {in_bounds = [true]} : memref<64xf32>, vector<16xf32>
      %p3 = vector.transfer_read %p[%c48], %pf {in_bounds = [true]} : memref<64xf32>, vector<16xf32>
      %s0 = arith.addf %p0, %p2 : vector<16xf32>
      %s1 = arith.addf %p1, %p3 : vector<16xf32>
      %s2 = arith.addf %s0, %s1 : vector<16xf32>
      // a 16-lane fma
      %s3 = vector.fma %s2, %s2, %s0 : vector<16xf32>
      vector.transfer_write %s3, %s[%c0] {in_bounds = [true]} : vector<16xf32>, memref<16xf32>
      // acc += a * b on 64 lanes
      %va = vector.transfer_read %a[%c0], %pb {in_bounds = [true]} : memref<64xbf16>, vector<64xbf16>
      %vb = vector.transfer_read %b[%c0], %pb {in_bounds = [true]} : memref<64xbf16>, vector<64xbf16>
      %vc = vector.transfer_read %acc[%c0], %pf {in_bounds = [true]} : memref<64xf32>, vector<64xf32>
      %fa = arith.extf %va : vector<64xbf16> to vector<64xf32>
      %fb = arith.extf %vb : vector<64xbf16> to vector<64xf32>
      %r = vector.fma %fa, %fb, %vc : vector<64xf32>
      vector.transfer_write %r, %acc[%c0] {in_bounds = [true]} : vector<64xf32>, memref<64xf32>
      aie.end
    }
  }
}
