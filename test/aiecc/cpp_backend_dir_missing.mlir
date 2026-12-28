//===- cpp_backend_dir_missing.mlir ----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// A --peano path that does not exist used to be dropped and the search fell
// through to PATH, which answers `opt` and `llc` with the host LLVM. The build
// then ran most of the way against the wrong toolchain before failing inside
// one of those tools. Stop at the flag instead.

// RUN: not aiecc --peano=%t.does.not.exist --get-full-elf -n %s 2>&1 | FileCheck %s
// CHECK: --peano directory does not exist

// Same rule on the Chess side: discoverAietoolsDir would fall through to
// $AIETOOLS_ROOT and then xchesscc on PATH.
// RUN: not aiecc --xchesscc --xbridge --aietools=%t.no.aietools --get-full-elf -n %s 2>&1 | FileCheck %s --check-prefix=AIETOOLS
// AIETOOLS: --aietools directory does not exist

// An empty value is not a stated path, so it must still reach discovery.
// RUN: aiecc --peano= --get-full-elf -n %s 2>&1 | FileCheck %s --check-prefix=DISCOVER
// DISCOVER-NOT: does not exist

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
