//===- aie4_full_elf_entry.mlir --------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// An AIE4 full ELF holds one CERT program: the control code of the entry
// device, --device-name or "main", running one of its runtime sequences. The
// config has one kernel, named after the entry, with an instance named after
// the sequence, and aiebu assembles it as an aie4_config ELF. The program runs
// the jobs of every sequence it holds, so an entry with several sequences
// needs --sequence-name to select one.

// REQUIRES: aiebu_aie4
// RUN: rm -rf aie4_full_elf_entry && mkdir -p aie4_full_elf_entry

// RUN: not aiecc --get-full-elf --tmpdir=aie4_full_elf_entry/all --output-dir=aie4_full_elf_entry/all %s 2>&1 | FileCheck %s --check-prefix=ALL

// RUN: aiecc --get-full-elf --dump-intermediates --sequence-name=first --tmpdir=aie4_full_elf_entry/seq --output-dir=aie4_full_elf_entry/seq %s
// RUN: FileCheck %s --check-prefix=SEQ-ASM --input-file=aie4_full_elf_entry/seq/full_elf_cert.asm
// RUN: FileCheck %s --check-prefix=SEQ-JSON --input-file=aie4_full_elf_entry/seq/full_elf_config.json
// The ELF identifies itself as AIE4 control code: OS/ABI 0x4b, ABI version 0x21.
// RUN: od -An -tx1 -j7 -N2 aie4_full_elf_entry/seq/aie.elf | FileCheck %s --check-prefix=ELF

// RUN: aiecc --get-full-elf --dump-intermediates --device-name=other --tmpdir=aie4_full_elf_entry/dev --output-dir=aie4_full_elf_entry/dev %s
// RUN: FileCheck %s --check-prefix=DEV-ASM --input-file=aie4_full_elf_entry/dev/full_elf_cert.asm
// RUN: FileCheck %s --check-prefix=DEV-JSON --input-file=aie4_full_elf_entry/dev/full_elf_config.json

// RUN: not aiecc --get-full-elf --sequence-name=missing --tmpdir=aie4_full_elf_entry/bad-seq --output-dir=aie4_full_elf_entry/bad-seq %s 2>&1 | FileCheck %s --check-prefix=BAD-SEQ
// RUN: sed 's/@main/@top/' %s > aie4_full_elf_entry/no_main.mlir
// RUN: not aiecc --get-full-elf --tmpdir=aie4_full_elf_entry/no-main --output-dir=aie4_full_elf_entry/no-main aie4_full_elf_entry/no_main.mlir 2>&1 | FileCheck %s --check-prefix=NO-MAIN

// ALL: aiecc: device 'main' has 2 runtime sequences, but an AIE4 full ELF holds one; select it with --sequence-name

// ELF: 4b 21

// SEQ-ASM: WRITE_32 {{.*}}0x11111111
// SEQ-ASM-NOT: 0x22222222
// SEQ-ASM-NOT: 0x33333333
// SEQ-JSON-NOT: "second"
// SEQ-JSON: "id": "first"
// SEQ-JSON-NOT: "second"
// SEQ-JSON: "name": "main"

// DEV-ASM-NOT: 0x11111111
// DEV-ASM-NOT: 0x22222222
// DEV-ASM: WRITE_32 {{.*}}0x33333333
// DEV-JSON-NOT: "main"
// DEV-JSON: "id": "third"
// DEV-JSON: "name": "other"
// DEV-JSON-NOT: "main"

// BAD-SEQ: no runtime sequence 'missing' in device 'main'
// NO-MAIN: no device 'main' to be the AIE4 full ELF's program; name it with --device-name

module {
  aie.device(npu3) @main {
    aie.runtime_sequence @first() {
      %addr = arith.constant 393216 : i32
      %value = arith.constant 286331153 : i32
      aiex.npu.write32(%addr, %value) : i32, i32
    }
    aie.runtime_sequence @second() {
      %addr = arith.constant 393220 : i32
      %value = arith.constant 572662306 : i32
      aiex.npu.write32(%addr, %value) : i32, i32
    }
  }
  aie.device(npu3) @other {
    aie.runtime_sequence @third() {
      %addr = arith.constant 393224 : i32
      %value = arith.constant 858993459 : i32
      aiex.npu.write32(%addr, %value) : i32, i32
    }
  }
}
