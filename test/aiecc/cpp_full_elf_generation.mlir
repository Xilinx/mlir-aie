//===- cpp_full_elf_generation.mlir ---------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// Test full ELF generation via aiebu-asm aie2_config target.
// This tests --get-full-elf and --full-elf-name options.

// REQUIRES: peano

// RUN: aiecc --get-full-elf --full-elf-name=test_full.elf --verbose %s 2>&1 | FileCheck %s

// Full ELF via aiebu-asm aie2_config target: config JSON then full ELF,
// honoring --full-elf-name.
// CHECK: ({{[0-9]+}}/{{[0-9]+}}) full_elf_config.json
// CHECK: ({{[0-9]+}}/{{[0-9]+}}) test_full.elf
// CHECK: wrote edge 'test_full.elf'

// The insts.bin beside a full ELF keeps its locmap, though the full ELF's
// own translation builds none.
// RUN: aiecc --get-full-elf --get-npu-insts --get-locmap --full-elf-name=with_locmap.elf --npu-insts-name=with_locmap.bin %s
// RUN: test -s with_locmap.elf
// RUN: FileCheck %s --check-prefix=LOCMAP < with_locmap.bin.locmap.json
// LOCMAP: "binary": "with_locmap.bin"
// LOCMAP: "opcode": "BLOCKWRITE"
// LOCMAP: "source_op": "aiex.npu.blockwrite"

module {
  aie.device(npu1_1col) {
    %tile_0_0 = aie.tile(0, 0)
    %tile_0_2 = aie.tile(0, 2)

    aie.objectfifo @of_in(%tile_0_0, {%tile_0_2}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @of_out(%tile_0_2, {%tile_0_0}, 2 : i32) : !aie.objectfifo<memref<16xi32>>

    %core_0_2 = aie.core(%tile_0_2) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c16 = arith.constant 16 : index
      %c1_i32 = arith.constant 1 : i32

      %elem_in = aie.objectfifo.acquire @of_in(Consume, 1) : memref<16xi32>

      %elem_out = aie.objectfifo.acquire @of_out(Produce, 1) : memref<16xi32>

      scf.for %i = %c0 to %c16 step %c1 {
        %val = memref.load %elem_in[%i] : memref<16xi32>
        %result = arith.addi %val, %c1_i32 : i32
        memref.store %result, %elem_out[%i] : memref<16xi32>
      }

      aie.objectfifo.release @of_in(Consume, 1)
      aie.objectfifo.release @of_out(Produce, 1)
      aie.end
    }

    aie.runtime_sequence(%in : memref<16xi32>, %out : memref<16xi32>) {
      %c0 = arith.constant 0 : i64
      %c1 = arith.constant 1 : i64
      %c16 = arith.constant 16 : i64
      %mcpy_task_0 = aiex.dma_configure_task_for @of_out {
        aie.dma_bd(%out : memref<16xi32> offset = 0 len = 16) {bd_id = 1 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_0)
      %mcpy_task_1 = aiex.dma_configure_task_for @of_in {
        aie.dma_bd(%in : memref<16xi32> offset = 0 len = 16) {bd_id = 0 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_1)
      aiex.dma_await_task(%mcpy_task_0)
      aiex.dma_free_task(%mcpy_task_1)
    }
  }
}
