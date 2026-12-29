//===- aie4_full_elf_load_sites.mlir ---------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// A -> B -> A in an AIE4 full ELF: each load site gets its own section copy
// (aiebu takes one load of a label per column); @a's copies are identical and
// share one content-hashed id. Each configuration starts with the partition
// reset, whose first phase holds the cores in reset (written through uC DMA)
// and reads core (0, 2)'s Core_Control back.

// REQUIRES: aiebu_aie4
// RUN: rm -rf aie4_full_elf_load_sites && mkdir -p aie4_full_elf_load_sites
// RUN: aiecc --get-full-elf --dump-intermediates --tmpdir=aie4_full_elf_load_sites --output-dir=aie4_full_elf_load_sites %s
// RUN: FileCheck %s --input-file=aie4_full_elf_load_sites/full_elf_cert.asm
// RUN: diff aie4_full_elf_load_sites/a__site0.asm aie4_full_elf_load_sites/a__site1.asm
// RUN: FileCheck %s --check-prefix=SEC --input-file=aie4_full_elf_load_sites/a__site0.asm
// RUN: test -s aie4_full_elf_load_sites/aie.elf

// With --expand-load-pdis everything is inline: no sections, no LOAD_PDI.
// RUN: aiecc --get-full-elf --expand-load-pdis --dump-intermediates --tmpdir=aie4_full_elf_load_sites/exp --output-dir=aie4_full_elf_load_sites/exp %s
// RUN: FileCheck %s --check-prefix=EXP --input-file=aie4_full_elf_load_sites/exp/full_elf_cert.asm
// RUN: test -s aie4_full_elf_load_sites/exp/aie.elf

// Disabling configuration DMA keeps the reset on DMA and uses register
// writes for the configuration itself.
// RUN: aiecc --get-full-elf --no-config-uc-dma --dump-intermediates --tmpdir=aie4_full_elf_load_sites/off --output-dir=aie4_full_elf_load_sites/off %s
// RUN: FileCheck %s --check-prefix=OFF --input-file=aie4_full_elf_load_sites/off/a__site0.asm
// OFF: uC_DMA_WRITE_DES_SYNC
// OFF: MASK_POLL_32 {{ *}}0x006a3000, 0x00000003, 0x00000002
// OFF: WRITE_32 {{ *}}0x006ae000, 0x00000001

// CHECK: LOAD_PDI [[A:[0-9]+]], @a__site0
// CHECK-NOT: [[A]]
// CHECK: LOAD_PDI {{[0-9]+}}, @b__site0
// CHECK: LOAD_PDI [[A]], @a__site1

// The lock writes go through uC-DMA chains, like the resets' writes.
// EXP-NOT: LOAD_PDI
// EXP: MASK_POLL_32 {{ *}}0x006a3000, 0x00000003, 0x00000002
// EXP: MASK_POLL_32 {{ *}}0x006a3000, 0x00000003, 0x00000002
// EXP: MASK_POLL_32 {{ *}}0x006a3000, 0x00000003, 0x00000002
// EXP-NOT: WRITE_32 {{ *}}0x006ae0
// EXP: UC_DMA_BD {{ *}}0, 0x006ae000, @config_{{[0-9_]+}}, 1, 0, {{[01]}}
// EXP: UC_DMA_BD {{ *}}0, 0x006ae010, @{{[a-z]+_[0-9_]+}}, 1, 0, {{[01]}}
// EXP: UC_DMA_BD {{ *}}0, 0x006ae000, @config_{{[0-9_]+}}, 1, 0, {{[01]}}
// EXP-NOT: LOAD_PDI

// SEC: START_JOB 1
// SEC-NEXT: uC_DMA_WRITE_DES_SYNC
// SEC-NEXT: MASK_POLL_32 {{ *}}0x006a3000, 0x00000003, 0x00000002
// SEC-NOT: WRITE_32
// SEC: END_JOB
// The configuration's lock write follows the reset's, in a chain.
// SEC: UC_DMA_BD {{ *}}0, 0x006ae000, @[[ONE:config_[0-9_]+]], 1, 0, {{[01]}}
// SEC: [[ONE]]:
// SEC-NEXT: .long {{ *}}0x00000001

module {
  aie.device(npu3_1col) @main {
    aie.runtime_sequence @seq(%x: memref<16xi32>) {
      aiex.configure @a {
        aiex.run @run(%x) : (memref<16xi32>)
      }
      aiex.configure @b {
        aiex.run @run(%x) : (memref<16xi32>)
      }
      aiex.configure @a {
        aiex.run @run(%x) : (memref<16xi32>)
      }
    }
  }
  aie.device(npu3_1col) @a {
    %tile = aie.tile(0, 2)
    %l = aie.lock(%tile, 0) {init = 1 : i32}
    aie.runtime_sequence @run(%x: memref<16xi32>) {
    }
  }
  aie.device(npu3_1col) @b {
    %tile = aie.tile(0, 2)
    %l = aie.lock(%tile, 1) {init = 2 : i32}
    aie.runtime_sequence @run(%x: memref<16xi32>) {
    }
  }
}
