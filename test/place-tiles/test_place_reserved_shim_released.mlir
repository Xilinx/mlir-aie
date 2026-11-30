//===- test_place_reserved_shim_released.mlir ------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-place-tiles %s | FileCheck %s
// RUN: aie-opt --aie-place-tiles='placer=sa_placer sa-seed=1' %s 2>/dev/null | FileCheck %s

// %feed reserves id 10 and releases it before any task; later its task and
// %shim's both pin id 3. A reservation still open meets no task, so the
// shortfall is the pinned ids' and stays soft, as without the reservation:
// both shims share the one shim tile, where the placer refused %shim as
// taking reserved ids and named none ("..., where ").
// CHECK: aie.objectfifo @in(%shim_noc_tile_0_0, {%tile_0_2}
// CHECK: aie.objectfifo @out(%tile_0_2, {%shim_noc_tile_0_0}
module @dangling {
  aie.device(npu2_1col) {
    %core = aie.logical_tile<CoreTile>(0, 2)
    %feed = aie.logical_tile<ShimNOCTile>(0, 0)
    %shim = aie.logical_tile<ShimNOCTile>(?, ?)
    aie.objectfifo @in(%shim, {%core}, 2 : i32) : !aie.objectfifo<memref<4096xbf16>>
    aie.objectfifo @out(%core, {%feed}, 2 : i32) : !aie.objectfifo<memref<4096xbf16>>
    aie.core(%core) {
      %0 = aie.objectfifo.acquire @in(Consume, 1) : memref<4096xbf16>
      aie.objectfifo.release @in(Consume, 1)
      %1 = aie.objectfifo.acquire @out(Produce, 1) : memref<4096xbf16>
      aie.objectfifo.release @out(Produce, 1)
      aie.end
    }
    aie.runtime_sequence(%b: memref<4096xbf16>, %c: memref<4096xbf16>) {
      aiex.reserve_bd_ids(%feed) [10]
      aiex.release_bd_ids(%feed) [10]
      %t = aiex.dma_configure_task_for @in {
        aie.dma_bd(%b : memref<4096xbf16> offset = 0 len = 4096) {bd_id = 3 : i32}
        aie.end
      } {issue_token = true}
      %u = aiex.dma_configure_task_for @out {
        aie.dma_bd(%c : memref<4096xbf16> offset = 0 len = 4096) {bd_id = 3 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t)
      aiex.dma_start_task(%u)
      aiex.dma_await_task(%t)
      aiex.dma_await_task(%u)
    }
  }
}
