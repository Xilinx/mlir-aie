//===- aie4_vectorization_16_lanes_peano.mlir ------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// An AIE4 core whose bf16 vector code works on 16 lanes, half of AIE4's
// 32-lane float vector: a multiply by a constant, an add, and a compare and
// select. With --enable-aie4-vectorization the ops are computed on 32 lanes
// and the core compiles with Peano.

// REQUIRES: peano
// RUN: rm -rf %t && mkdir -p %t
// RUN: %aiecc --enable-aie4-vectorization --get-core-elfs --tmpdir=%t/prj --output-dir=%t/out %s
// RUN: FileCheck %s --input-file=%t/prj/peano-compat_main_core_0_2.ll
// RUN: %PEANO_INSTALL_DIR/bin/llvm-readelf -h %t/out/elfs_main_core_0_2/elfs_main_core_0_2.elf | FileCheck %s --check-prefix=ELF

// CHECK-LABEL: define void @core_0_2()
// CHECK-NOT:     fmul <16 x bfloat>
// CHECK-NOT:     fadd <16 x bfloat>
// ELF: Type: EXEC

module {
  aie.device(npu3) {
    %tile = aie.tile(0, 2)
    %x = aie.buffer(%tile) {sym_name = "x"} : memref<16xbf16>
    %y = aie.buffer(%tile) {sym_name = "y"} : memref<16xbf16>
    %core = aie.core(%tile) {
      %c0 = arith.constant 0 : index
      %pb = arith.constant 0.0 : bf16
      %two = arith.constant dense<2.0> : vector<16xbf16>
      %zero = arith.constant dense<0.0> : vector<16xbf16>
      %vx = vector.transfer_read %x[%c0], %pb {in_bounds = [true]} : memref<16xbf16>, vector<16xbf16>
      %vy = vector.transfer_read %y[%c0], %pb {in_bounds = [true]} : memref<16xbf16>, vector<16xbf16>
      %m = arith.mulf %vx, %two : vector<16xbf16>
      %s = arith.addf %m, %vy : vector<16xbf16>
      %c = arith.cmpf oge, %s, %zero : vector<16xbf16>
      %r = arith.select %c, %s, %m : vector<16xi1>, vector<16xbf16>
      vector.transfer_write %r, %x[%c0] {in_bounds = [true]} : vector<16xbf16>, memref<16xbf16>
      aie.end
    }
  }
}
