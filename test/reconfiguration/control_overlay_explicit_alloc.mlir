// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// RUN: aie-opt --split-input-file --aie-generate-column-control-overlay="configuration=true" %s | FileCheck %s
// RUN: aie-opt --split-input-file --aie-generate-column-control-overlay="configuration=true" --aie-import-overlay --aie-create-pathfinder-flows %s -o /dev/null
// RUN: aie-opt --split-input-file --aie-generate-column-control-overlay="configuration=true multicast-span=2" %s -o %t.mcast
// RUN: FileCheck %s --check-prefix=MCAST < %t.mcast
// RUN: aie-opt --split-input-file --aie-import-overlay --aie-create-pathfinder-flows %t.mcast -o /dev/null
// RUN: not aie-opt --split-input-file --aie-generate-column-control-overlay="configuration=true adaptive=false" %s 2>&1 | FileCheck %s --check-prefix=FIXED

// CHECK-LABEL: aie.device(npu2_1col) @explicit
// CHECK-DAG: aie.flow(%{{.*}}, DMA : 0, %{{.*}}, DMA : 0)
// CHECK-DAG: aie.flow(%{{.*}}, DMA : 0, %{{.*}}, DMA : 0)
// CHECK-DAG: aie.packet_flow(0) {
// CHECK-DAG: aie.packet_source<%{{.*}}, DMA : 1>
// CHECK-DAG: aie.packet_dest<%{{.*}}, DMA : 1>
// CHECK-DAG: aie.shim_dma_allocation @a(%{{.*}}, MM2S, 0)
// CHECK-DAG: aie.shim_dma_allocation @b(%{{.*}}, MM2S, 1, <pkt_id = 0>)
// CHECK-LABEL: @ctrl_pkt_overlay
// CHECK: aie.shim_dma_allocation @ctrlpkt_col0_mm2s_chan1
// FIXED: failed to generate control overlay: no available shim MM2S channel in column 0

module {
  aie.device(npu2_1col) @explicit {
    %shim = aie.tile(0, 0)
    %c2 = aie.tile(0, 2)
    %c3 = aie.tile(0, 3)
    aie.flow(%shim, DMA : 0, %c2, DMA : 0)
    aie.flow(%shim, DMA : 0, %c3, DMA : 0)
    aie.flow(%shim, DMA : 1, %c2, DMA : 1)
    aie.shim_dma_allocation @a(%shim, MM2S, 0)
    aie.shim_dma_allocation @b(%shim, MM2S, 1)
    aie.bd_chain @chain(%x: memref<8xi32>) {
      aie.dma_bd(%x : memref<8xi32> offset = 0 len = 8)
      aie.end
    }
    aie.runtime_sequence(%x: memref<8xi32>) {
      %a = aiex.dma_configure_task_for @a {
        aie.dma_bd(%x : memref<8xi32> offset = 0 len = 8)
        aie.end
      }
      aiex.dma_start_task(%a)
      aiex.dma_free_task(%a)
      %b = aiex.dma_start_bd_chain_for @chain(%x) : (memref<8xi32>) for @b
      aiex.dma_free_task(%b)
    }
  }
}

// -----

// A destination tile defined between the merged flows.

// CHECK-LABEL: aie.device(npu2_1col) @late_tile
// CHECK: aie.packet_flow(0) {
// CHECK-DAG: aie.packet_dest<%{{.*}}tile_0_2, DMA : 1>
// CHECK-DAG: aie.packet_dest<%{{.*}}tile_0_4, DMA : 1>
// CHECK: aie.shim_dma_allocation @b(%{{.*}}, MM2S, 1, <pkt_id = 0>)

module {
  aie.device(npu2_1col) @late_tile {
    %shim = aie.tile(0, 0)
    %c2 = aie.tile(0, 2)
    aie.flow(%shim, DMA : 0, %c2, DMA : 0)
    aie.shim_dma_allocation @a(%shim, MM2S, 0) {plio = true}
    aie.flow(%shim, DMA : 1, %c2, DMA : 1)
    %c4 = aie.tile(0, 4)
    aie.flow(%shim, DMA : 1, %c4, DMA : 1)
    aie.shim_dma_allocation @b(%shim, MM2S, 1)
  }
}

// -----

// The merged flow's id avoids a controller id another configuration sets.

// CHECK-LABEL: aie.device(npu2_1col) @sets_controller_id
// CHECK-LABEL: aie.device(npu2_1col) @merges
// CHECK-DAG: aie.packet_flow(1) {
// CHECK-DAG: aie.shim_dma_allocation @x(%{{.*}}, MM2S, 0, <pkt_id = 1>)
// CHECK-LABEL: @ctrl_pkt_overlay
// CHECK: aie.shim_dma_allocation @ctrlpkt_col0_mm2s_chan0

module {
  aie.device(npu2_1col) @sets_controller_id {
    %shim = aie.tile(0, 0)
    %c2 = aie.tile(0, 2) {controller_id = #aie.packet_info<pkt_type = 0, pkt_id = 0>}
  }
  aie.device(npu2_1col) @merges {
    %shim = aie.tile(0, 0)
    %c3 = aie.tile(0, 3)
    aie.flow(%shim, DMA : 0, %c3, DMA : 0)
    aie.flow(%shim, DMA : 1, %c3, DMA : 1)
    aie.shim_dma_allocation @x(%shim, MM2S, 0)
    aie.shim_dma_allocation @y(%shim, MM2S, 1)
  }
}

// -----

// Each configuration's flows get their own packet flow on the shared channel.

// CHECK-LABEL: aie.device(npu2_1col) @p0
// CHECK-DAG: aie.packet_flow(0) {
// CHECK-DAG: aie.shim_dma_allocation @a(%{{.*}}, MM2S, 0, <pkt_id = 0>)
// CHECK-DAG: aie.shim_dma_allocation @b(%{{.*}}, MM2S, 1)
// CHECK-LABEL: aie.device(npu2_1col) @p1
// CHECK-DAG: aie.packet_flow(0) {
// CHECK-DAG: aie.shim_dma_allocation @c(%{{.*}}, MM2S, 0, <pkt_id = 0>)
// CHECK-DAG: aie.shim_dma_allocation @d(%{{.*}}, MM2S, 1)
// CHECK-LABEL: @ctrl_pkt_overlay
// CHECK: aie.shim_dma_allocation @ctrlpkt_col0_mm2s_chan0

module {
  aie.device(npu2_1col) @p0 {
    %shim = aie.tile(0, 0)
    %c2 = aie.tile(0, 2)
    aie.flow(%shim, DMA : 0, %c2, DMA : 0)
    aie.flow(%shim, DMA : 1, %c2, DMA : 1)
    aie.shim_dma_allocation @a(%shim, MM2S, 0)
    aie.shim_dma_allocation @b(%shim, MM2S, 1)
    aie.runtime_sequence @seq(%x: memref<8xi32>) {
      aiex.npu.dma_memcpy_nd(%x[0, 0, 0, 0][1, 1, 1, 8][0, 0, 0, 1]) {id = 0 : i64, metadata = @a} : memref<8xi32>
      aiex.npu.dma_memcpy_nd(%x[0, 0, 0, 0][1, 1, 1, 8][0, 0, 0, 1]) {id = 1 : i64, metadata = @b} : memref<8xi32>
      aiex.npu.dma_wait {symbol = @a}
    }
  }
  aie.device(npu2_1col) @p1 {
    %shim = aie.tile(0, 0)
    %c3 = aie.tile(0, 3)
    aie.flow(%shim, DMA : 0, %c3, DMA : 0)
    aie.flow(%shim, DMA : 1, %c3, DMA : 1)
    aie.shim_dma_allocation @c(%shim, MM2S, 0)
    aie.shim_dma_allocation @d(%shim, MM2S, 1)
    aie.runtime_sequence @seq(%x: memref<8xi32>) {
      aiex.npu.dma_memcpy_nd(%x[0, 0, 0, 0][1, 1, 1, 8][0, 0, 0, 1]) {id = 0 : i64, metadata = @c} : memref<8xi32>
      aiex.npu.dma_memcpy_nd(%x[0, 0, 0, 0][1, 1, 1, 8][0, 0, 0, 1]) {id = 1 : i64, metadata = @d} : memref<8xi32>
    }
  }
  aie.device(npu2_1col) @main {
    aie.runtime_sequence @run(%x: memref<8xi32>) {
      aiex.configure @p0 {
        aiex.run @seq(%x) : (memref<8xi32>)
      }
      aiex.configure @p1 {
        aiex.run @seq(%x) : (memref<8xi32>)
      }
    }
  }
}

// -----

// A free channel leaves the application's flows alone.

// CHECK-LABEL: aie.device(npu2_1col) @fits
// CHECK-NOT: aie.packet_flow
// CHECK: aie.flow(%{{.*}}, DMA : 0, %{{.*}}, DMA : 0)
// CHECK: aie.shim_dma_allocation @a(%{{.*}}, MM2S, 0)
// CHECK-LABEL: @ctrl_pkt_overlay
// CHECK: aie.shim_dma_allocation @ctrlpkt_col0_mm2s_chan1

module {
  aie.device(npu2_1col) @fits {
    %shim = aie.tile(0, 0)
    %c2 = aie.tile(0, 2)
    aie.flow(%shim, DMA : 0, %c2, DMA : 0)
    aie.shim_dma_allocation @a(%shim, MM2S, 0)
  }
}

// -----

// The flows of the shared channel merge into one packet flow, which drops the
// header at every destination, as the flows did.

// CHECK-LABEL: aie.device(npu2_1col) @merged
// CHECK: aie.packet_flow(0) {
// CHECK-NEXT: aie.packet_source<%{{.*}}, DMA : 0>
// CHECK-NEXT: aie.packet_dest<%{{.*}}tile_0_2, Core : 0>
// CHECK-NEXT: aie.packet_dest<%{{.*}}tile_0_3, DMA : 0>
// CHECK-NEXT: } {keep_pkt_header = false}
// CHECK: aie.shim_dma_allocation @a(%{{.*}}, MM2S, 0, <pkt_id = 0>)
// CHECK-LABEL: @ctrl_pkt_overlay
// CHECK: aie.shim_dma_allocation @ctrlpkt_col0_mm2s_chan0

module {
  aie.device(npu2_1col) @merged {
    %shim = aie.tile(0, 0)
    %c2 = aie.tile(0, 2)
    %c3 = aie.tile(0, 3)
    %c4 = aie.tile(0, 4)
    aie.flow(%shim, DMA : 0, %c2, Core : 0)
    aie.flow(%shim, DMA : 0, %c3, DMA : 0)
    aie.flow(%shim, DMA : 1, %c2, DMA : 0)
    aie.flow(%shim, DMA : 1, %c3, DMA : 1)
    aie.flow(%shim, DMA : 1, %c4, DMA : 0)
    aie.shim_dma_allocation @a(%shim, MM2S, 0)
    aie.shim_dma_allocation @b(%shim, MM2S, 1)
  }
}

// -----

// @b's and @c's flows are packet-switched with id 0 and each ends in the
// other column, so routing must keep them apart. The overlay uses other ids.

// CHECK-LABEL: aie.device(npu2) @two_columns
// CHECK-DAG: aie.shim_dma_allocation @b(%{{.*}}, MM2S, 1, <pkt_id = 0>)
// CHECK-DAG: aie.shim_dma_allocation @c(%{{.*}}, MM2S, 0, <pkt_id = 0>)
// MCAST-LABEL: aie.device(npu2) @two_columns
// MCAST: aie.shim_dma_allocation @b(%{{.*}}, MM2S, 1, <pkt_id = 0>)
// MCAST: aie.shim_dma_allocation @c(%{{.*}}, MM2S, 0, <pkt_id = 0>)
// MCAST: aie.ctrl_pkt_multicast = [{allocation = @ctrlpkt_col0_mm2s_chan1, packet_id = {{[1-9][0-9]*}} : i32

module {
  aie.device(npu2) @two_columns {
    %s0 = aie.tile(0, 0)
    %s1 = aie.tile(1, 0)
    %c02 = aie.tile(0, 2)
    %c03 = aie.tile(0, 3)
    %c12 = aie.tile(1, 2)
    %c13 = aie.tile(1, 3)
    aie.flow(%s0, DMA : 0, %c02, DMA : 0)
    aie.flow(%s0, DMA : 0, %c13, DMA : 0)
    aie.flow(%s0, DMA : 1, %c12, DMA : 1)
    aie.flow(%s1, DMA : 0, %c03, DMA : 1)
    aie.flow(%s1, DMA : 1, %c13, DMA : 1)
    aie.flow(%s1, DMA : 1, %c02, DMA : 1)
    aie.shim_dma_allocation @a(%s0, MM2S, 0)
    aie.shim_dma_allocation @b(%s0, MM2S, 1)
    aie.shim_dma_allocation @c(%s1, MM2S, 0)
    aie.shim_dma_allocation @e(%s1, MM2S, 1)
    aie.core(%c02) { aie.end }
    aie.core(%c03) { aie.end }
    aie.core(%c12) { aie.end }
    aie.core(%c13) { aie.end }
  }
}
