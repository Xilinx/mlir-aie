//===- test_sa_pack_subgraphs.mlir -----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// Four independent weight-read subgraphs in one device, as a pack of
// concurrent runs places them: the SA finds a legal placement that routes,
// and their weight streams take four shim columns.

// RUN: aie-opt --pass-pipeline='builtin.module(aie-resource-stages{placer=sa_placer sa-seed=1})' %s -o /dev/null
// RUN: aie-opt --aie-place-tiles='placer=sa_placer sa-seed=1' %s 2>&1 | FileCheck %s

// CHECK-NOT: warning
// CHECK-COUNT-4: aie.tile({{[0-7]}}, 0)

module @pack {
  aie.device(npu2) {
    %in0 = aie.logical_tile<ShimNOCTile>(?, ?)
    %out0 = aie.logical_tile<ShimNOCTile>(?, ?)
    %core0 = aie.logical_tile<CoreTile>(?, ?)
    aie.objectfifo @w0(%in0, {%core0}, 2 : i32) : !aie.objectfifo<memref<1024xbf16>>
    aie.objectfifo @y0(%core0, {%out0}, 2 : i32) : !aie.objectfifo<memref<64xbf16>>
    aie.core(%core0) {
      %w = aie.objectfifo.acquire @w0(Consume, 1) : memref<1024xbf16>
      %y = aie.objectfifo.acquire @y0(Produce, 1) : memref<64xbf16>
      aie.objectfifo.release @w0(Consume, 1)
      aie.objectfifo.release @y0(Produce, 1)
      aie.end
    }
    %in1 = aie.logical_tile<ShimNOCTile>(?, ?)
    %out1 = aie.logical_tile<ShimNOCTile>(?, ?)
    %core1 = aie.logical_tile<CoreTile>(?, ?)
    aie.objectfifo @w1(%in1, {%core1}, 2 : i32) : !aie.objectfifo<memref<1024xbf16>>
    aie.objectfifo @y1(%core1, {%out1}, 2 : i32) : !aie.objectfifo<memref<64xbf16>>
    aie.core(%core1) {
      %w = aie.objectfifo.acquire @w1(Consume, 1) : memref<1024xbf16>
      %y = aie.objectfifo.acquire @y1(Produce, 1) : memref<64xbf16>
      aie.objectfifo.release @w1(Consume, 1)
      aie.objectfifo.release @y1(Produce, 1)
      aie.end
    }
    %in2 = aie.logical_tile<ShimNOCTile>(?, ?)
    %out2 = aie.logical_tile<ShimNOCTile>(?, ?)
    %core2 = aie.logical_tile<CoreTile>(?, ?)
    aie.objectfifo @w2(%in2, {%core2}, 2 : i32) : !aie.objectfifo<memref<1024xbf16>>
    aie.objectfifo @y2(%core2, {%out2}, 2 : i32) : !aie.objectfifo<memref<64xbf16>>
    aie.core(%core2) {
      %w = aie.objectfifo.acquire @w2(Consume, 1) : memref<1024xbf16>
      %y = aie.objectfifo.acquire @y2(Produce, 1) : memref<64xbf16>
      aie.objectfifo.release @w2(Consume, 1)
      aie.objectfifo.release @y2(Produce, 1)
      aie.end
    }
    %in3 = aie.logical_tile<ShimNOCTile>(?, ?)
    %out3 = aie.logical_tile<ShimNOCTile>(?, ?)
    %core3 = aie.logical_tile<CoreTile>(?, ?)
    aie.objectfifo @w3(%in3, {%core3}, 2 : i32) : !aie.objectfifo<memref<1024xbf16>>
    aie.objectfifo @y3(%core3, {%out3}, 2 : i32) : !aie.objectfifo<memref<64xbf16>>
    aie.core(%core3) {
      %w = aie.objectfifo.acquire @w3(Consume, 1) : memref<1024xbf16>
      %y = aie.objectfifo.acquire @y3(Produce, 1) : memref<64xbf16>
      aie.objectfifo.release @w3(Consume, 1)
      aie.objectfifo.release @y3(Produce, 1)
      aie.end
    }
    aie.runtime_sequence @run(%a0 : memref<65536xbf16>, %b0 : memref<64xbf16>, %a1 : memref<65536xbf16>, %b1 : memref<64xbf16>, %a2 : memref<65536xbf16>, %b2 : memref<64xbf16>, %a3 : memref<65536xbf16>, %b3 : memref<64xbf16>) {
      %mcpy_task_0 = aiex.dma_configure_task_for @w0 {
        aie.dma_bd(%a0 : memref<65536xbf16> offset = 0 len = 65536) {bd_id = 0 : i32}
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_0)
      %mcpy_task_1 = aiex.dma_configure_task_for @w1 {
        aie.dma_bd(%a1 : memref<65536xbf16> offset = 0 len = 65536) {bd_id = 2 : i32}
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_1)
      %mcpy_task_2 = aiex.dma_configure_task_for @w2 {
        aie.dma_bd(%a2 : memref<65536xbf16> offset = 0 len = 65536) {bd_id = 4 : i32}
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_2)
      %mcpy_task_3 = aiex.dma_configure_task_for @w3 {
        aie.dma_bd(%a3 : memref<65536xbf16> offset = 0 len = 65536) {bd_id = 6 : i32}
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_3)
      %mcpy_task_4 = aiex.dma_configure_task_for @y0 {
        aie.dma_bd(%b0 : memref<64xbf16> offset = 0 len = 64) {bd_id = 1 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_4)
      %mcpy_task_5 = aiex.dma_configure_task_for @y1 {
        aie.dma_bd(%b1 : memref<64xbf16> offset = 0 len = 64) {bd_id = 3 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_5)
      %mcpy_task_6 = aiex.dma_configure_task_for @y2 {
        aie.dma_bd(%b2 : memref<64xbf16> offset = 0 len = 64) {bd_id = 5 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_6)
      %mcpy_task_7 = aiex.dma_configure_task_for @y3 {
        aie.dma_bd(%b3 : memref<64xbf16> offset = 0 len = 64) {bd_id = 7 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_7)
      aiex.dma_await_task(%mcpy_task_4)
      aiex.dma_free_task(%mcpy_task_0)
      aiex.dma_free_task(%mcpy_task_1)
      aiex.dma_free_task(%mcpy_task_2)
      aiex.dma_free_task(%mcpy_task_3)
      aiex.dma_await_task(%mcpy_task_5)
      aiex.dma_await_task(%mcpy_task_6)
      aiex.dma_await_task(%mcpy_task_7)
    }
  }
}
