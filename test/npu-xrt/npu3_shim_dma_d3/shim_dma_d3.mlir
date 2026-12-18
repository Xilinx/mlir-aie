//===- shim_dma_d3.mlir ----------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// NPU3 hardware test of the shim BD's fourth addressing dimension (d3).
//
// Each 192-word frame is X[a][b][c][d] with shape [2][3][4][8]. The pattern
// [frame, c, b, a, d], sizes [2, 4, 3, 2, 8] and strides [192, 8, 32, 96, 1],
// visits it in the order (c, b, a, d), below an iteration over the two frames.
// No two adjacent data dimensions merge (no stride is the next inner one's
// extent), so the walk needs all four addressing dimensions.
//
// (a) A five-entry aiex.npu.dma_memcpy_nd reads `in` in that order, so `out_a`
//     receives it reordered.
// (b) `in` is streamed linearly, and a five-entry dma_task BD on the shim S2MM
//     channel scatters it to `out_b` in that order.
//
// The data passes through a memtile buffer; there are no cores.
//
//===----------------------------------------------------------------------===//

module {
  aie.device(npu3) {
    %shim = aie.tile(0, 0)
    %mem = aie.tile(0, 1)

    %buf = aie.buffer(%mem) {sym_name = "buf"} : memref<384xi32>

    aie.flow(%shim, DMA : 0, %mem, DMA : 0)
    aie.flow(%mem, DMA : 0, %shim, DMA : 0)

    aie.shim_dma_allocation @shim_mm2s(%shim, MM2S, 0)
    aie.shim_dma_allocation @shim_s2mm(%shim, S2MM, 0)

    aie.runtime_sequence @sequence(%in: memref<384xi32>, %out_a: memref<384xi32>, %out_b: memref<384xi32>) {
      // (a) Reordering read: one BD execution per frame.
      aiex.npu.dma_memcpy_nd(%in[0, 0, 0, 0, 0][2, 4, 3, 2, 8][192, 8, 32, 96, 1]) {metadata = @shim_mm2s, id = 0 : i64} : memref<384xi32>
      %a_fill = aiex.dma_configure_task(%mem, S2MM, 0) {
        aie.dma_bd(%buf : memref<384xi32> offset = 0 len = 192 sizes = [2, 1, 1, 192] strides = [192, 0, 0, 1])
        aie.end
      } {issue_token = true, repeat_count = 1 : i32}
      aiex.dma_start_task(%a_fill)
      aiex.dma_await_task(%a_fill)
      %a_drain = aiex.dma_configure_task(%mem, MM2S, 0) {
        aie.dma_bd(%buf : memref<384xi32> offset = 0 len = 384)
        aie.end
      }
      aiex.dma_start_task(%a_drain)
      aiex.npu.dma_memcpy_nd(%out_a[0, 0, 0, 0][1, 1, 1, 384][0, 0, 0, 1]) {metadata = @shim_s2mm, id = 1 : i64, issue_token = true} : memref<384xi32>
      aiex.npu.dma_wait {symbol = @shim_s2mm}
      aiex.dma_free_task(%a_drain)

      // (b) Reordering write: one BD execution per frame.
      %b_read = aiex.dma_configure_task(%shim, MM2S, 0) {
        aie.dma_bd(%in : memref<384xi32> offset = 0 len = 384)
        aie.end
      }
      %b_fill = aiex.dma_configure_task(%mem, S2MM, 0) {
        aie.dma_bd(%buf : memref<384xi32> offset = 0 len = 384)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%b_read)
      aiex.dma_start_task(%b_fill)
      aiex.dma_await_task(%b_fill)
      aiex.dma_free_task(%b_read)
      %b_drain = aiex.dma_configure_task(%mem, MM2S, 0) {
        aie.dma_bd(%buf : memref<384xi32> offset = 0 len = 384)
        aie.end
      }
      %b_write = aiex.dma_configure_task(%shim, S2MM, 0) {
        aie.dma_bd(%out_b : memref<384xi32> offset = 0 len = 192 sizes = [2, 4, 3, 2, 8] strides = [192, 8, 32, 96, 1])
        aie.end
      } {issue_token = true, repeat_count = 1 : i32}
      aiex.dma_start_task(%b_drain)
      aiex.dma_start_task(%b_write)
      aiex.dma_await_task(%b_write)
      aiex.dma_free_task(%b_drain)
    }
  }
}
