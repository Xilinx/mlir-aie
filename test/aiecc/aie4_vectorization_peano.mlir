//===- aie4_vectorization_peano.mlir ---------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// With --enable-aie4-vectorization --aie4-flush-subnormals, an AIE4 core that
// multiplies f32 vectors compiles with Peano. Without them, Peano cannot
// select the generic vector multiply.

// REQUIRES: peano
// RUN: rm -rf %t && mkdir -p %t
// RUN: %aiecc --enable-aie4-vectorization --aie4-flush-subnormals --get-core-elfs --tmpdir=%t/prj --output-dir=%t/out %s
// RUN: FileCheck %s --check-prefix=LLVM --input-file=%t/prj/peano-compat_main_core_0_2.ll
// RUN: %PEANO_INSTALL_DIR/bin/llvm-readelf -h %t/out/elfs_main_core_0_2/elfs_main_core_0_2.elf | FileCheck %s --check-prefix=ELF
// RUN: not %aiecc --get-core-elfs --tmpdir=%t/off --output-dir=%t/off %s 2>&1 | FileCheck %s --check-prefix=OFF

// LLVM-LABEL: define void @core_0_2()
// LLVM:         call <32 x float> @llvm.aie4.
// ELF: Type: EXEC
// OFF: unable to legalize instruction

module {
  aie.device(npu3) {
    %tile = aie.tile(0, 2)
    %x = aie.buffer(%tile) {sym_name = "x"} : memref<32xf32>
    %y = aie.buffer(%tile) {sym_name = "y"} : memref<32xf32>
    %core = aie.core(%tile) {
      %c0 = arith.constant 0 : index
      %pf = arith.constant 0.0 : f32
      %vx = vector.transfer_read %x[%c0], %pf {in_bounds = [true]} : memref<32xf32>, vector<32xf32>
      %vy = vector.transfer_read %y[%c0], %pf {in_bounds = [true]} : memref<32xf32>, vector<32xf32>
      %p = arith.mulf %vx, %vy : vector<32xf32>
      vector.transfer_write %p, %x[%c0] {in_bounds = [true]} : vector<32xf32>, memref<32xf32>
      aie.end
    }
  }
}
