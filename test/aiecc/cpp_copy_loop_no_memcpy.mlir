//===- cpp_copy_loop_no_memcpy.mlir ----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: peano

// An AIE2P core copies one buffer into another, 16 lanes at a time. opt keeps
// the copy loop instead of turning it into a memcpy, so the core links no
// memcpy.

// RUN: rm -rf %t && mkdir -p %t && cd %t
// RUN: %aiecc -O 3 --get-core-elfs --verbose --tmpdir=%t/prj --output-dir=%t/out %s 2>&1 | FileCheck %s --check-prefix=OPT
// RUN: cat %t/prj/peano-opted_*.ll | FileCheck %s
// RUN: llvm-readelf -s %t/out/elfs_main_core_0_2/elfs_main_core_0_2.elf | FileCheck %s --check-prefix=SYMS

// OPT: opt{{.*}} -disable-builtin=memcpy

// CHECK-NOT: llvm.memcpy
// CHECK: load <16 x bfloat>
// CHECK: store <16 x bfloat>
// CHECK-NOT: llvm.memcpy

// SYMS-NOT: memcpy

module {
  aie.device(npu2) {
    %tile = aie.tile(0, 2)
    %src = aie.buffer(%tile) {sym_name = "src"} : memref<1536xbf16>
    %dst = aie.buffer(%tile) {sym_name = "dst"} : memref<1536xbf16>
    %core = aie.core(%tile) {
      %c0 = arith.constant 0 : index
      %c16 = arith.constant 16 : index
      %c1536 = arith.constant 1536 : index
      %pad = arith.constant 0.0 : bf16
      scf.for %i = %c0 to %c1536 step %c16 {
        %v = vector.transfer_read %src[%i], %pad {in_bounds = [true]} : memref<1536xbf16>, vector<16xbf16>
        vector.transfer_write %v, %dst[%i] {in_bounds = [true]} : vector<16xbf16>, memref<1536xbf16>
      }
      aie.end
    }
  }
}
