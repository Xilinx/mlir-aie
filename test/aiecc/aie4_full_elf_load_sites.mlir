//===- aie4_full_elf_load_sites.mlir ---------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// A -> B -> A in an AIE4 full ELF: each loaded device is a section of the
// entry's program, each load site has its own copy (aiebu takes one load of a
// label per column), and the copies of @a are the same file and share one id
// hashed from their content. Each configuration starts with the partition
// reset (its first phase holds core (0, 2) in reset).

// REQUIRES: aiebu_aie4
// RUN: rm -rf aie4_full_elf_load_sites && mkdir -p aie4_full_elf_load_sites
// RUN: aiecc --get-full-elf --dump-intermediates --tmpdir=aie4_full_elf_load_sites --output-dir=aie4_full_elf_load_sites %s
// RUN: FileCheck %s --input-file=aie4_full_elf_load_sites/full_elf_cert.asm
// RUN: diff aie4_full_elf_load_sites/a__site0.asm aie4_full_elf_load_sites/a__site1.asm
// RUN: FileCheck %s --check-prefix=SEC --input-file=aie4_full_elf_load_sites/a__site0.asm
// RUN: test -s aie4_full_elf_load_sites/aie.elf

// With --expand-load-pdis each load is a reset and the configuration written
// in line: no sections, no LOAD_PDI.
// RUN: aiecc --get-full-elf --expand-load-pdis --dump-intermediates --tmpdir=aie4_full_elf_load_sites/exp --output-dir=aie4_full_elf_load_sites/exp %s
// RUN: FileCheck %s --check-prefix=EXP --input-file=aie4_full_elf_load_sites/exp/full_elf_cert.asm
// RUN: test -s aie4_full_elf_load_sites/exp/aie.elf

// CHECK: LOAD_PDI [[A:[0-9]+]], @a__site0
// CHECK-NOT: [[A]]
// CHECK: LOAD_PDI {{[0-9]+}}, @b__site0
// CHECK: LOAD_PDI [[A]], @a__site1

// EXP-NOT: LOAD_PDI
// EXP: MASK_WRITE_32 {{ *}}0x006a3000, 0x00000002, 0x00000002
// EXP: WRITE_32 {{ *}}0x006ae000, 0x00000001
// EXP: MASK_WRITE_32 {{ *}}0x006a3000, 0x00000002, 0x00000002
// EXP: WRITE_32 {{ *}}0x006ae010, 0x00000002
// EXP: MASK_WRITE_32 {{ *}}0x006a3000, 0x00000002, 0x00000002
// EXP: WRITE_32 {{ *}}0x006ae000, 0x00000001
// EXP-NOT: LOAD_PDI

// SEC: START_JOB 1
// SEC-NEXT: MASK_WRITE_32 {{ *}}0x006a3000, 0x00000002, 0x00000002
// SEC: WRITE_32 {{ *}}0x006ae000, 0x00000001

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
