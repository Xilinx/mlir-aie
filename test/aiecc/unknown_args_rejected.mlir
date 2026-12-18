//===- unknown_args_rejected.mlir -------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// Verify that aiecc rejects unknown command-line options that appear before
// the `--` host-passthrough separator. See issue #2989.

// REQUIRES: peano

// An unknown long option is rejected.
// RUN: not aiecc --garbage %s 2>&1 | FileCheck %s --check-prefix=GARBAGE
// GARBAGE: {{[Uu]nknown command line argument.*--garbage}}

// A typo'd `--aie-*` option is rejected (the case reported in #2989).
// RUN: not aiecc --aie-genrate-npu-insts %s 2>&1 | FileCheck %s --check-prefix=TYPO
// TYPO: {{[Uu]nknown command line argument.*--aie-genrate-npu-insts}}

// Anything after `--` is forwarded to host compilation and not validated by
// aiecc. Host compilation is off by default, so the passthrough args are
// not consumed at all, which is fine.
// RUN: aiecc -n --verbose %s -- --garbage 2>&1 | FileCheck %s --check-prefix=PASSTHROUGH
// PASSTHROUGH-NOT: {{[Uu]nknown command line argument}}

module {
  aie.device(npu1_1col) {
    %tile_0_0 = aie.tile(0, 0)
    %tile_0_2 = aie.tile(0, 2)

    aie.objectfifo @of_in(%tile_0_0, {%tile_0_2}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @of_out(%tile_0_2, {%tile_0_0}, 2 : i32) : !aie.objectfifo<memref<16xi32>>

    %core_0_2 = aie.core(%tile_0_2) {
      %input = aie.objectfifo.acquire @of_in (Consume, 1) : memref<16xi32>
      %output = aie.objectfifo.acquire @of_out (Produce, 1) : memref<16xi32>
      aie.objectfifo.release @of_in (Consume, 1)
      aie.objectfifo.release @of_out (Produce, 1)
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
