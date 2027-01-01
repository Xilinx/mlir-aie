//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//

// RUN: aie-opt --aie-materialize-bd-chains %s | FileCheck %s

module {
  aie.device(npu1) {
    %tile_0_0 = aie.tile(0, 0)

    aie.shim_dma_allocation @alloc0 (%tile_0_0, MM2S, 0) {packet = #aie.packet_info<pkt_type = 0, pkt_id = 3>}

    aie.bd_chain @simple_chain(%arg0: memref<8xi16>) {
            aie.dma_bd(%arg0 : memref<8xi16> offset = 0 len = 8)
            aie.end
    }

    aie.runtime_sequence(%arg0: memref<8xi16>) {
      %t1 = aiex.dma_start_bd_chain_for @simple_chain(%arg0) : (memref<8xi16>)
                                        for @alloc0
      // CHECK: %[[task1:.+]] = aiex.dma_configure_task(%{{.*}}tile_0_0, MM2S, 0, <pkt_id = 3>) {
      // CHECK: aiex.dma_start_task(%[[task1]])
      aiex.dma_await_task(%t1)
    }
  }
}
