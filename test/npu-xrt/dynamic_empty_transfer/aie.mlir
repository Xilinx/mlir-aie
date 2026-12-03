//===- aie.mlir ------------------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A passthrough of the first %n tiles: one transfer in, one out, each a single
// buffer descriptor whose tile count is the runtime %n, straight-line, so BD
// ids are assigned statically. At %n = 0 both transfers are empty, and the
// generated instruction builder writes, pushes and awaits neither.
//
//===----------------------------------------------------------------------===//

module {
  aie.device(NPUDEVICE) {
    %logical_core = aie.logical_tile<CoreTile>(?, ?)
    %logical_shim_noc = aie.logical_tile<ShimNOCTile>(?, ?)
    %logical_shim_noc_0 = aie.logical_tile<ShimNOCTile>(?, ?)
    aie.objectfifo @of_in(%logical_shim_noc, {%logical_core}, 2 : i32) : !aie.objectfifo<memref<256xi32>>
    aie.objectfifo @of_out(%logical_core, {%logical_shim_noc_0}, 2 : i32) : !aie.objectfifo<memref<256xi32>>
    %0 = aie.core(%logical_core) {
      scf.while : () -> () {
        %true = arith.constant true
        scf.condition(%true)
      } do {
        %out = aie.objectfifo.acquire @of_out(Produce, 1) : memref<256xi32>
        %in = aie.objectfifo.acquire @of_in(Consume, 1) : memref<256xi32>
        %c0 = arith.constant 0 : index
        %c256 = arith.constant 256 : index
        %c1 = arith.constant 1 : index
        scf.for %i = %c0 to %c256 step %c1 {
          %v = memref.load %in[%i] : memref<256xi32>
          memref.store %v, %out[%i] : memref<256xi32>
        }
        aie.objectfifo.release @of_in(Consume, 1)
        aie.objectfifo.release @of_out(Produce, 1)
        scf.yield
      }
      aie.end
    }
    aie.runtime_sequence(%in: memref<4096xi32>, %out: memref<4096xi32>, %n: i64) {
      %out_task = aiex.dma_configure_task_for @of_out {
        aie.dma_bd(%out : memref<4096xi32> offset = 0 sizes = [1, 1, %n, 256] strides = [0, 0, 256, 1])
        aie.end
      } {issue_token = true}
      %in_task = aiex.dma_configure_task_for @of_in {
        aie.dma_bd(%in : memref<4096xi32> offset = 0 sizes = [1, 1, %n, 256] strides = [0, 0, 256, 1])
        aie.end
      }
      aiex.dma_start_task(%out_task)
      aiex.dma_start_task(%in_task)
      aiex.dma_await_task(%out_task)
      aiex.dma_free_task(%in_task)
    }
  }
}
