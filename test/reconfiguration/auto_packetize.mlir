// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// RUN: aie-opt --aie-objectfifo-split --aie-generate-column-control-overlay="configuration=true adaptive=false" --aie-import-overlay --aie-annotate-shim-sharing %s | FileCheck %s --check-prefix=PLAN
// RUN: aie-opt --aie-objectfifo-split --aie-generate-column-control-overlay="configuration=true adaptive=false" --aie-import-overlay --aie-annotate-shim-sharing --aie-assign-packet-ids --aie-objectfifo-allocate %s | FileCheck %s --check-prefix=ALLOC

// PLAN-LABEL: @shared
// PLAN: aie.shim_dma_allocation @ctrlpkt_col0_mm2s_chan0
// PLAN-SAME: aie.shareable_with = [@a__prod__dma, @b__prod__dma]
// PLAN-LABEL: @ctrl_pkt_overlay
// ALLOC-LABEL: @shared
// ALLOC-DAG: aie.shim_dma_allocation @ctrlpkt_col0_mm2s_chan0(%{{.*}}, MM2S, 0)
// ALLOC-DAG: aie.shim_dma_allocation @{{[ab]}}__shim_alloc(%{{.*}}, MM2S, 0, <pkt_id = {{[0-9]+}}>)
// ALLOC-DAG: aie.shim_dma_allocation @{{[ab]}}__shim_alloc(%{{.*}}, MM2S, 1)
// ALLOC-NOT: _relay

module {
  aie.device(npu2_1col) @shared {
    %shim = aie.tile(0, 0)
    %core = aie.tile(0, 2)
    aie.objectfifo @a(%shim, {%core}, 1 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @b(%shim, {%core}, 1 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.core(%core) {
      %a = aie.objectfifo.acquire @a(Consume, 1) : memref<16xi32>
      %b = aie.objectfifo.acquire @b(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @a(Consume, 1)
      aie.objectfifo.release @b(Consume, 1)
      aie.end
    }
    aie.runtime_sequence @run(%input : memref<16xi32>) {
      %mcpy_task_0 = aiex.dma_configure_task_for @a {
        aie.dma_bd(%input : memref<16xi32> offset = 0 len = 16) {bd_id = 0 : i32}
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_0)
      %mcpy_task_1 = aiex.dma_configure_task_for @b {
        aie.dma_bd(%input : memref<16xi32> offset = 0 len = 16) {bd_id = 1 : i32}
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_1)
      aiex.dma_free_task(%mcpy_task_0)
      aiex.dma_free_task(%mcpy_task_1)
    }
  }
}
