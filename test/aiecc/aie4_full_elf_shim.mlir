//===- aie4_full_elf_shim.mlir ---------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// An AIE4 full ELF of a design with a shim tile: data moves shim -> memtile ->
// shim, and the runtime sequence waits for both shim tasks' completion tokens.
// The design routes the tokens itself, from the shim's Control32 port to its
// Controller32 port, so aiecc adds no column control overlay.

// REQUIRES: aiebu_aie4
// RUN: rm -rf aie4_full_elf_shim && mkdir -p aie4_full_elf_shim
// RUN: aiecc --get-full-elf --dump-intermediates --tmpdir=aie4_full_elf_shim --output-dir=aie4_full_elf_shim %s
// RUN: FileCheck %s --check-prefix=PHYS --input-file=aie4_full_elf_shim/input_physical.mlir
// RUN: FileCheck %s --check-prefix=ASM --input-file=aie4_full_elf_shim/full_elf_cert.asm
// RUN: test -s aie4_full_elf_shim/aie.elf

// PHYS-NOT: overlay
// PHYS: aie.masterset(Controller32 : 0
// PHYS: aie.packet_rules(Control32 : 0)
// PHYS-NOT: overlay

// The two shim channels' tasks are started with a token request, then awaited.
// ASM: START_JOB 2
// ASM: WRITE_32 {{ *}}0x00018554, 0x80000000
// ASM: WRITE_32 {{ *}}0x00018544, 0x80000001
// ASM-NEXT: WAIT_TCTS
// ASM-NEXT: WAIT_TCTS
// ASM-NEXT: END_JOB

module {
  aie.device(npu3) @main {
    %shim = aie.tile(0, 0) {controller_id = #aie.packet_info<pkt_type = 0, pkt_id = 1>}
    %mem = aie.tile(0, 1)
    aie.objectfifo @in(%shim, {%mem}, 2 : i32) : !aie.objectfifo<memref<1024xi32>>
    aie.objectfifo @out(%mem, {%shim}, 2 : i32) : !aie.objectfifo<memref<1024xi32>>
    aie.objectfifo.link [@in] -> [@out]([] [])
    aie.packet_flow(1) {
      aie.packet_source<%shim, Control32 : 0>
      aie.packet_dest<%shim, Controller32 : 0>
    }
    aie.runtime_sequence @seq(%a: memref<4096xi32>, %c: memref<4096xi32>) {
      %0 = aiex.dma_configure_task_for @in {
        aie.dma_bd(%a : memref<4096xi32> offset = 0 len = 4096 sizes = [1, 1, 1, 4096] strides = [0, 0, 0, 1])
        aie.end
      } {issue_token = true}
      %1 = aiex.dma_configure_task_for @out {
        aie.dma_bd(%c : memref<4096xi32> offset = 0 len = 4096 sizes = [1, 1, 1, 4096] strides = [0, 0, 0, 1])
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%0)
      aiex.dma_start_task(%1)
      aiex.dma_await_task(%0)
      aiex.dma_await_task(%1)
    }
  }
}
