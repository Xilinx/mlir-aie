//===- test_place_reserved_span.mlir ---------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --pass-pipeline='builtin.module(aie-place-tiles,aie.device(aie-objectFifo-stateful-transform,aie-assign-bd-ids),aie-materialize-runtime-sequences,aie.device(aie-materialize-bd-chains,aie-substitute-shim-dma-allocations),aie-assign-runtime-sequence-bd-ids)' %s | FileCheck %s

// A configuration runs @gather, which programs all 16 of the shim's BD ids
// itself, then @add, whose fill the placer puts on that shim, the array's
// only one: the placer counts the reservation in @gather's sequence alone,
// and once both are inlined the BD ids follow it, so the fill takes id 0.

// CHECK-LABEL: aie.runtime_sequence @main_seq
// CHECK-NOT:   aiex.reserve_bd_ids
// CHECK:       aiex.dma_configure_task(%{{.*}}shim_noc_tile_0_0{{.*}}, MM2S, 0)
// CHECK-NEXT:  aie.dma_bd({{.*}}) {bd_id = 0 : i32}
// CHECK-NOT:   aiex.release_bd_ids

module {
  aie.device(npu2_1col) @main {
    aie.runtime_sequence @main_seq(%a: memref<4096xbf16>) {
      aiex.configure @dev {
        aiex.run @gather(%a) : (memref<4096xbf16>)
        aiex.run @add(%a) : (memref<4096xbf16>)
      }
    }
  }

  aie.device(npu2_1col) @dev {
    %core = aie.logical_tile<CoreTile>(?, ?)
    %feed = aie.logical_tile<ShimNOCTile>(0, 0)
    %shim = aie.logical_tile<ShimNOCTile>(?, ?)
    aie.objectfifo @in(%shim, {%core}, 2 : i32) : !aie.objectfifo<memref<4096xbf16>>
    aie.core(%core) {
      %0 = aie.objectfifo.acquire @in(Consume, 1) : memref<4096xbf16>
      aie.objectfifo.release @in(Consume, 1)
      aie.end
    }
    aie.runtime_sequence @gather(%unused: memref<4096xbf16>) {
      aiex.reserve_bd_ids(%feed) [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
    }
    aie.runtime_sequence @add(%a: memref<4096xbf16>) {
      %t = aiex.dma_configure_task_for @in {
        aie.dma_bd(%a : memref<4096xbf16> offset = 0 len = 4096)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t)
      aiex.dma_await_task(%t)
    }
  }
}
