//===- npu3_task_complete_token_routes_masked.mlir -------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --split-input-file --aie-assign-task-complete-token-routes %s | FileCheck %s
// RUN: aie-opt --split-input-file --aie-assign-task-complete-token-routes --aie-create-pathfinder-flows %s | FileCheck %s --check-prefix=ROUTED

// A masked packet flow matches every id that agrees with its ID on the masked
// bits: ID 14 with mask 0x1e matches 14 and 15, the shim's default id. A token
// must not use either.
// CHECK-LABEL: @other_masked
// CHECK:       aie.tile(0, 0) {controller_id = #aie.packet_info<pkt_id = 0>}
// CHECK:       aie.packet_flow(0) {
// CHECK-NEXT:    aie.packet_source<%{{.*}}, Control32 : 0>
// CHECK:       aie.packet_flow(0) {
// CHECK-NEXT:    aie.packet_source<%{{.*}}, Control32 : 1>
// ROUTED-LABEL: @other_masked
module @other_masked {
  aie.device(npu3_1col) {
    %shim = aie.tile(0, 0)
    %mem = aie.tile(0, 1)
    aie.packet_flow(14, mask = 0x1e) {
      aie.packet_source<%mem, DMA : 0>
      aie.packet_dest<%mem, DMA : 1>
    }
    aie.runtime_sequence(%arg0 : memref<64xi32>) {
      %t = aiex.dma_configure_task(%shim, MM2S, 0) {
        aie.dma_bd(%arg0 : memref<64xi32> offset = 0 len = 64) {bd_id = 0 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t)
    }
  }
}

// -----

// A masked token route accepts a pinned controller_id it matches; the port it
// leaves unrouted gets that id.
// CHECK-LABEL: @pinned_masked
// CHECK:       aie.tile(0, 0) {controller_id = #aie.packet_info<pkt_id = 15>}
// CHECK:       aie.packet_flow(14, mask = 30) {
// CHECK-NEXT:    aie.packet_source<%{{.*}}, Control32 : 0>
// CHECK:       aie.packet_flow(15) {
// CHECK-NEXT:    aie.packet_source<%{{.*}}, Control32 : 1>
// ROUTED-LABEL: @pinned_masked
module @pinned_masked {
  aie.device(npu3_1col) {
    %shim = aie.tile(0, 0) {controller_id = #aie.packet_info<pkt_id = 15>}
    aie.packet_flow(14, mask = 0x1e) {
      aie.packet_source<%shim, Control32 : 0>
      aie.packet_dest<%shim, Controller32 : 0>
    }
    aie.runtime_sequence(%arg0 : memref<64xi32>) {
      %t = aiex.dma_configure_task(%shim, MM2S, 0) {
        aie.dma_bd(%arg0 : memref<64xi32> offset = 0 len = 64) {bd_id = 0 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t)
    }
  }
}

// -----

// Without a pin, the tile adopts the masked route's own ID.
// CHECK-LABEL: @adopt_masked
// CHECK:       aie.tile(0, 0) {controller_id = #aie.packet_info<pkt_id = 12>}
// CHECK:       aie.packet_flow(12) {
// CHECK-NEXT:    aie.packet_source<%{{.*}}, Control32 : 1>
// ROUTED-LABEL: @adopt_masked
module @adopt_masked {
  aie.device(npu3_1col) {
    %shim = aie.tile(0, 0)
    aie.packet_flow(12, mask = 0x1c) {
      aie.packet_source<%shim, Control32 : 0>
      aie.packet_dest<%shim, Controller32 : 0>
    }
    aie.runtime_sequence(%arg0 : memref<64xi32>) {
      %t = aiex.dma_configure_task(%shim, MM2S, 0) {
        aie.dma_bd(%arg0 : memref<64xi32> offset = 0 len = 64) {bd_id = 0 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t)
    }
  }
}
