//===- aie4_scalar_core.mlir -----------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// aiecc lowers and compiles a scalar AIE4 core: the core lowering runs
// convert-aievec-to-llvm with aie-target=aie4, which leaves a core without
// AIEVec ops as it is, and Peano compiles and links it for aie4. The locks
// become llvm.aie4 intrinsics.

// REQUIRES: peano_aie4
// RUN: rm -rf aie4_scalar_core && mkdir -p aie4_scalar_core
// RUN: aiecc --get-core-elfs --tmpdir=aie4_scalar_core/prj --output-dir=aie4_scalar_core/out %s
// RUN: FileCheck %s --check-prefix=LLVM --input-file=aie4_scalar_core/prj/peano-compat_main_core_0_2.ll
// RUN: %PEANO_INSTALL_DIR/bin/llvm-readelf -h aie4_scalar_core/out/elfs_main_core_0_2/elfs_main_core_0_2.elf | FileCheck %s --check-prefix=ELF

// LLVM-LABEL: define void @core_0_2()
// LLVM:       call void @llvm.aie4.acquire(
// LLVM:       fadd float
// LLVM:       mul i32
// LLVM:       call void @llvm.aie4.release(

// ELF: Type: EXEC

module {
  aie.device(npu3) {
    %tile = aie.tile(0, 2)
    %a = aie.buffer(%tile) {sym_name = "a"} : memref<4xf32>
    %b = aie.buffer(%tile) {sym_name = "b"} : memref<4xi32>
    %l = aie.lock(%tile, 0) {init = 1 : i32, sym_name = "l"}
    %core = aie.core(%tile) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %one = arith.constant 1 : i32
      aie.use_lock(%l, AcquireGreaterEqual, %one)
      %fa = memref.load %a[%c0] : memref<4xf32>
      %fb = memref.load %a[%c1] : memref<4xf32>
      %fs = arith.addf %fa, %fb : f32
      memref.store %fs, %a[%c0] : memref<4xf32>
      %ia = memref.load %b[%c0] : memref<4xi32>
      %ib = memref.load %b[%c1] : memref<4xi32>
      %ip = arith.muli %ia, %ib : i32
      memref.store %ip, %b[%c0] : memref<4xi32>
      aie.use_lock(%l, Release, %one)
      aie.end
    }
  }
}
