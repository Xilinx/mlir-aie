//===- aie4_vectorization_helper_peano.mlir --------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// A function outside the device copies an 8x64 f32 tile whole. Each
// core's module copies it, so with AIE4 vectorization it is accessed one row
// at a time, as code inside the device is, and the core compiles with Peano.
// The arguments are assumed aligned as buffers are: llc splits a row that may
// be unaligned into scalars, and takes minutes for 8 of them.

// REQUIRES: peano
// RUN: rm -rf %t && mkdir -p %t
// RUN: %aiecc --enable-aie4-vectorization --get-core-elfs --tmpdir=%t/prj --output-dir=%t/out %s
// RUN: FileCheck %s --input-file=%t/prj/peano-compat_main_core_0_2.ll
// RUN: %PEANO_INSTALL_DIR/bin/llvm-readelf -h %t/out/elfs_main_core_0_2/elfs_main_core_0_2.elf | FileCheck %s --check-prefix=ELF

// CHECK-LABEL:  define {{.*}}@copy(
// CHECK-COUNT-8: load <64 x float>
// CHECK-NOT:     load <{{[0-9]+}} x float>
// ELF: Type: EXEC

module {
  func.func @copy(%src: memref<8x64xf32>, %dst: memref<8x64xf32>) {
    %c0 = arith.constant 0 : index
    %pf = arith.constant 0.0 : f32
    %s = memref.assume_alignment %src, 128 : memref<8x64xf32>
    %d = memref.assume_alignment %dst, 128 : memref<8x64xf32>
    %v = vector.transfer_read %s[%c0, %c0], %pf {in_bounds = [true, true]} : memref<8x64xf32>, vector<8x64xf32>
    vector.transfer_write %v, %d[%c0, %c0] {in_bounds = [true, true]} : vector<8x64xf32>, memref<8x64xf32>
    return
  }
  aie.device(npu3) {
    %tile = aie.tile(0, 2)
    %core = aie.core(%tile) {
      aie.end
    }
  }
}
