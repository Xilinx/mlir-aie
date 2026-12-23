//===- aie.mlir ------------------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// A mem tile holds 40 rows, more than a channel's buffer descriptors, so its
// pool walks them with one descriptor a side stepping a row a run. 80 rows
// go through, twice round the pool; the core adds each row's index.

module {
  aie.device(NPUDEVICE) {
    %s = aie.tile(0, 0)
    %m = aie.tile(0, 1)
    %t = aie.tile(0, 2)

    aie.objectfifo @in(%s, {%m}, [2 : i32, 40 : i32]) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @held(%m, {%t}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.link [@in] -> [@held] ([] [])
    aie.objectfifo @out(%t, {%s}, 2 : i32) : !aie.objectfifo<memref<64xi32>>

    aie.core(%t) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c64 = arith.constant 64 : index
      %c80 = arith.constant 80 : index
      scf.for %i = %c0 to %c80 step %c1 {
        %x = aie.objectfifo.acquire @held(Consume, 1) : memref<64xi32>
        %y = aie.objectfifo.acquire @out(Produce, 1) : memref<64xi32>
        %k = arith.index_cast %i : index to i32
        scf.for %j = %c0 to %c64 step %c1 {
          %v = memref.load %x[%j] : memref<64xi32>
          %w = arith.addi %v, %k : i32
          memref.store %w, %y[%j] : memref<64xi32>
        }
        aie.objectfifo.release @held(Consume, 1)
        aie.objectfifo.release @out(Produce, 1)
      }
      aie.end
    }

    aie.runtime_sequence(%in : memref<5120xi32>, %unused : memref<5120xi32>, %out : memref<5120xi32>) {
      %mcpy_task_0 = aiex.dma_configure_task_for @out {
        aie.dma_bd(%out : memref<5120xi32> offset = 0 len = 5120) {bd_id = 1 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_0)
      %mcpy_task_1 = aiex.dma_configure_task_for @in {
        aie.dma_bd(%in : memref<5120xi32> offset = 0 len = 5120) {bd_id = 0 : i32}
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_1)
      aiex.dma_await_task(%mcpy_task_0)
      aiex.dma_free_task(%mcpy_task_1)
    }
  }
}
