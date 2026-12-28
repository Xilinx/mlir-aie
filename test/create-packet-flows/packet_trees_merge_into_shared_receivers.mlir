//===- packet_trees_merge_into_shared_receivers.mlir -----------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-create-pathfinder-flows %s | FileCheck %s

// Both sources of flow 30 send id 30 to both its receivers, (2,0) DMA:1 and
// (2,1) DMA:5. Trees that meet only at the masters into the receivers each
// hold the arbiter at one receiver that the other needs, so the trees meet at
// (2,2) and go on as one tree into both receivers.
// Reduced from router_properties.py npu2 seed 1325.

// CHECK-LABEL: aie.switchbox(%shim_noc_tile_2_0)
// CHECK:         aie.masterset(South : 3, %{{[0-9]+}}){{$}}
// CHECK-LABEL: aie.switchbox(%tile_2_2)
// CHECK:         aie.packet_rules(North : 3) {
// CHECK-NEXT:      aie.rule(31, 30, %[[T:[0-9]+]])
// CHECK:         aie.packet_rules(West : {{[0-9]+}}) {
// CHECK-NEXT:      aie.rule(31, 30, %[[T]])

module {
  aie.device(npu2_3col) {
    %t_1_0 = aie.tile(1, 0)
    %t_1_1 = aie.tile(1, 1)
    %t_2_0 = aie.tile(2, 0)
    %t_2_1 = aie.tile(2, 1)
    %t_2_4 = aie.tile(2, 4)
    %t_2_5 = aie.tile(2, 5)
    aie.packet_flow(1) { aie.packet_source<%t_2_4, Core : 0> aie.packet_dest<%t_2_0, DMA : 1> }
    aie.packet_flow(30) { aie.packet_source<%t_1_1, DMA : 5> aie.packet_source<%t_2_5, Core : 0> aie.packet_dest<%t_2_0, DMA : 1> aie.packet_dest<%t_2_1, DMA : 5> }
    aie.packet_flow(25) { aie.packet_source<%t_1_1, DMA : 5> aie.packet_dest<%t_2_0, DMA : 1> aie.packet_dest<%t_2_4, Core : 0> }
    aie.packet_flow(0) { aie.packet_source<%t_1_0, DMA : 0> aie.packet_dest<%t_2_1, DMA : 5> }
    aie.shim_dma_allocation @in1_0(%t_1_0, MM2S, 0, <pkt_id = 0, pkt_type = 0>)
    aie.shim_dma_allocation @out1_1(%t_1_0, S2MM, 1)
    aie.shim_dma_allocation @out2_1(%t_2_0, S2MM, 1)
    aie.runtime_sequence @seq0(%a0: memref<16xi32>, %a1: memref<64xi32>, %a2: memref<16xi32>) {
      %mcpy_task_0 = aiex.dma_configure_task_for @out1_1 {
        aie.dma_bd(%a0 : memref<16xi32> offset = 0 len = 16) {bd_id = 0 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_0)
      %mcpy_task_1 = aiex.dma_configure_task_for @in1_0 {
        aie.dma_bd(%a1 : memref<64xi32> offset = 0 len = 64) {bd_id = 1 : i32, packet = #aie.packet_info<pkt_id = 0>}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_1)
      %mcpy_task_2 = aiex.dma_configure_task_for @out2_1 {
        aie.dma_bd(%a2 : memref<16xi32> offset = 0 len = 16) {bd_id = 2 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_2)
      aiex.dma_await_task(%mcpy_task_0)
      aiex.dma_free_task(%mcpy_task_1)
      aiex.dma_await_task(%mcpy_task_2)
    }
  }
}
