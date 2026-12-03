//===- aie4_full_elf_token_routes.mlir -------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// An AIE4 full ELF of a design that does not route its task-complete tokens:
// aiecc gives the shim a controller id, routes both of its Control32 ports to
// Controller32:0, and the runtime sequence writes the id to each channel that
// issues a token before starting its task.

// REQUIRES: aiebu_aie4
// RUN: rm -rf aie4_full_elf_token_routes && mkdir -p aie4_full_elf_token_routes
// RUN: aiecc --get-full-elf --dump-intermediates --tmpdir=aie4_full_elf_token_routes --output-dir=aie4_full_elf_token_routes %s
// RUN: FileCheck %s --check-prefix=PHYS --input-file=aie4_full_elf_token_routes/input_physical.mlir
// RUN: FileCheck %s --check-prefix=ASM --input-file=aie4_full_elf_token_routes/full_elf_cert.asm

// PHYS: aie.tile(0, 0) {controller_id = #aie.packet_info<pkt_id = 15>}
// PHYS: aie.switchbox(%{{.*}}tile_0_0) {
// PHYS: aie.masterset(Controller32 : 0
// PHYS-DAG: aie.packet_rules(Control32 : 0) {
// PHYS-DAG: aie.packet_rules(Control32 : 1) {

// ASM: START_JOB 2
// ASM: MASK_WRITE_32 {{ *}}0x00018550, 0x00001f00, 0x00000f00
// ASM-NEXT: WRITE_32 {{ *}}0x00018554, 0x80000000
// ASM-NEXT: MASK_WRITE_32 {{ *}}0x00018540, 0x00001f00, 0x00000f00
// ASM-NEXT: WRITE_32 {{ *}}0x00018544, 0x80000001
// ASM-NEXT: WAIT_TCTS
// ASM-NEXT: WAIT_TCTS
// ASM-NEXT: END_JOB

module {
  aie.device(npu3) @main {
    %shim = aie.tile(0, 0)
    %mem = aie.tile(0, 1)
    aie.objectfifo @in(%shim, {%mem}, 2 : i32) : !aie.objectfifo<memref<1024xi32>>
    aie.objectfifo @out(%mem, {%shim}, 2 : i32) : !aie.objectfifo<memref<1024xi32>>
    aie.objectfifo.link [@in] -> [@out]([] [])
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
