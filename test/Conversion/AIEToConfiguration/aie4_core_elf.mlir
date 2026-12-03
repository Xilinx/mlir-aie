//===- aie4_core_elf.mlir --------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// The configuration of an AIE4 core loads its program and enables the core
// (Core_Control of tile (0, 2) is 0x6A3000; its program memory starts at
// 0x680000). A core without a program is neither loaded nor enabled: an AIE4
// configuration starts with a partition reset, which leaves program memory as
// an earlier design left it. Core (0, 3)'s Core_Control is 0x7A3000.

// REQUIRES: peano_aie4
// RUN: rm -rf aie4_core_elf && mkdir -p aie4_core_elf
// RUN: aie-translate --aie-generate-ldscript --tilecol=0 --tilerow=2 %s > aie4_core_elf/core.ld.script
// RUN: echo 'int b[4]; void core_0_2(void) { b[0] = 7; }' > aie4_core_elf/core.c
// RUN: %PEANO_INSTALL_DIR/bin/clang --target=aie4-none-unknown-elf -O2 aie4_core_elf/core.c -Wl,-T,aie4_core_elf/core.ld.script -o aie4_core_elf/core.elf
// RUN: aie-opt --convert-aie-to-transaction="elf-dir=aie4_core_elf" %s | FileCheck %s --implicit-check-not="maskwrite32(%c8007680_i32, %c1_i32"

// CHECK: aiex.npu.maskwrite32(%c6959104_i32, %c0_i32, %c1_i32)
// CHECK: aiex.npu.blockwrite(%{{.*}}) {address = 6815744 : ui32}
// CHECK: aiex.npu.maskwrite32(%c6959104_i32, %c1_i32, %c1_i32)

aie.device(npu3) {
  %t02 = aie.tile(0, 2)
  %t03 = aie.tile(0, 3)
  aie.core(%t02) {
    aie.end
  } {elf_file = "core.elf"}
  aie.core(%t03) {
    aie.end
  }
}
