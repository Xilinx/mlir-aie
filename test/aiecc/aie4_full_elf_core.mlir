//===- aie4_full_elf_core.mlir ---------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// An AIE4 full ELF with a compiled core. The entry's configuration section
// starts with the partition reset, then loads core (0, 2)'s program into its
// program memory (0x680000) and enables the core last.

// REQUIRES: aiebu_aie4, peano_aie4
// RUN: rm -rf aie4_full_elf_core && mkdir -p aie4_full_elf_core
// RUN: aiecc --get-full-elf --dump-intermediates --tmpdir=aie4_full_elf_core/main --output-dir=aie4_full_elf_core/main %s
// RUN: FileCheck %s --input-file=aie4_full_elf_core/main/main__site0.asm
// RUN: test -s aie4_full_elf_core/main/aie.elf

// The reset first holds every core in reset (written through uC DMA) and
// reads each Core_Control back ...
// CHECK: START_JOB 1
// CHECK-NEXT: uC_DMA_WRITE_DES_SYNC
// CHECK-NEXT: MASK_POLL_32 {{ *}}0x006a3000, 0x00000003, 0x00000002
// ... then the core's program is loaded, and the core enabled last, through
// uC-DMA chains too: no register write.
// CHECK: uC_DMA_WRITE_DES_SYNC
// CHECK-NOT: WRITE_32
// CHECK: END_JOB
// CHECK: UC_DMA_BD {{ *}}0, 0x00680000,
// The enable, Core_Control = 1, comes after the program.
// CHECK: UC_DMA_BD {{ *}}0, 0x006a3000, @[[ENABLE:[a-zA-Z0-9_]+]], 1, 0, 0
// CHECK: [[ENABLE]]:
// CHECK-NEXT: .long {{ *}}0x00000001

// --device-name names the entry, and the cores of the devices it loads are
// compiled too: @cfg's, and not @unused's. The loaded device's section is the
// same as when the entry is the default "main".
// RUN: sed -n 's|^// DISPATCH: ||p' %s > aie4_full_elf_core/main.mlir
// RUN: sed 's/@ENTRY/@main/' aie4_full_elf_core/main.mlir > aie4_full_elf_core/dispatch_main.mlir
// RUN: sed 's/@ENTRY/@top/' aie4_full_elf_core/main.mlir > aie4_full_elf_core/dispatch_top.mlir
// RUN: aiecc --get-full-elf --dump-intermediates --tmpdir=aie4_full_elf_core/dmain --output-dir=aie4_full_elf_core/dmain aie4_full_elf_core/dispatch_main.mlir
// RUN: aiecc --get-full-elf --dump-intermediates --device-name=top --tmpdir=aie4_full_elf_core/dtop --output-dir=aie4_full_elf_core/dtop aie4_full_elf_core/dispatch_top.mlir
// RUN: FileCheck %s --check-prefix=ELFS --input-file=aie4_full_elf_core/dtop/physical_with_elfs.mlir
// RUN: diff aie4_full_elf_core/dmain/cfg__site0.asm aie4_full_elf_core/dtop/cfg__site0.asm
// RUN: FileCheck %s --check-prefix=JSON --input-file=aie4_full_elf_core/dtop/full_elf_config.json

// ELFS-NOT: elfs_unused_core
// ELFS: elf_file = "{{.*}}elfs_cfg_core_0_3.elf"
// ELFS-NOT: elfs_unused_core

// JSON: "id": "seq"
// JSON: "name": "top"

// DISPATCH: module {
// DISPATCH:   aie.device(npu3) @ENTRY {
// DISPATCH:     aie.runtime_sequence @seq(%x: memref<16xi32>) {
// DISPATCH:       aiex.configure @cfg {
// DISPATCH:         aiex.run @run(%x) : (memref<16xi32>)
// DISPATCH:       }
// DISPATCH:     }
// DISPATCH:   }
// DISPATCH:   aie.device(npu3) @cfg {
// DISPATCH:     %t03 = aie.tile(0, 3)
// DISPATCH:     %buf = aie.buffer(%t03) {sym_name = "dbuf"} : memref<16xi32>
// DISPATCH:     aie.core(%t03) {
// DISPATCH:       %c0 = arith.constant 0 : index
// DISPATCH:       %v = arith.constant 9 : i32
// DISPATCH:       memref.store %v, %buf[%c0] : memref<16xi32>
// DISPATCH:       aie.end
// DISPATCH:     }
// DISPATCH:     aie.runtime_sequence @run(%x: memref<16xi32>) {
// DISPATCH:     }
// DISPATCH:   }
// DISPATCH:   aie.device(npu3) @unused {
// DISPATCH:     %tile = aie.tile(0, 2)
// DISPATCH:     aie.core(%tile) {
// DISPATCH:       aie.end
// DISPATCH:     }
// DISPATCH:   }
// DISPATCH: }

module {
  aie.device(npu3) @main {
    %t02 = aie.tile(0, 2)
    %buf = aie.buffer(%t02) {sym_name = "cbuf"} : memref<16xi32>
    %core = aie.core(%t02) {
      %c0 = arith.constant 0 : index
      %v = arith.constant 7 : i32
      memref.store %v, %buf[%c0] : memref<16xi32>
      aie.end
    }
    aie.runtime_sequence @seq(%x: memref<16xi32>) {
    }
  }
}
