//===- aie4_no_route_off_device.mlir ---------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-create-pathfinder-flows %s | FileCheck %s

// The routing graph has a tile one past the device's last row and column. On
// npu3 the narrow bundles (NorthControl, North32, East32 / West32) wired into
// it, and under congestion a route took the off-device row 6: the pass then
// made aie.tile(0, 6) and failed ("row index (6) must be less than the number
// of rows in the device"). These flows (reduced from a decode design) congest
// enough to take that detour; every route must stay on the device.

// CHECK-LABEL: aie.device(npu3)
// CHECK-NOT: aie.tile({{[0-9]+}}, 6)
// CHECK-NOT: aie.tile(3, {{[0-9]+}})
module {
  aie.device(npu3) {
    %mem_tile_1_1 = aie.tile(1, 1)
    %mem_tile_0_1 = aie.tile(0, 1)
    %mem_tile_2_1 = aie.tile(2, 1)
    %shim_noc_tile_0_0 = aie.tile(0, 0)
    %shim_noc_tile_1_0 = aie.tile(1, 0)
    %shim_noc_tile_2_0 = aie.tile(2, 0)
    %tile_0_4 = aie.tile(0, 4)
    %tile_1_4 = aie.tile(1, 4)
    %tile_0_5 = aie.tile(0, 5)
    %tile_1_5 = aie.tile(1, 5)
    %tile_2_4 = aie.tile(2, 4)
    %tile_0_2 = aie.tile(0, 2)
    %tile_1_2 = aie.tile(1, 2)
    %tile_0_3 = aie.tile(0, 3)
    %tile_1_3 = aie.tile(1, 3)
    %tile_2_2 = aie.tile(2, 2)
    %tile_2_3 = aie.tile(2, 3)
    aie.packet_flow(31) {
      aie.packet_source<%mem_tile_2_1, DMA : 1>
      aie.packet_dest<%tile_2_3, DMA : 0>
    } 
    aie.packet_flow(30) {
      aie.packet_source<%tile_1_3, DMA : 0>
      aie.packet_dest<%mem_tile_0_1, DMA : 0>
    } 
    aie.packet_flow(30) {
      aie.packet_source<%tile_0_3, DMA : 0>
      aie.packet_dest<%mem_tile_0_1, DMA : 1>
    } 
    aie.packet_flow(30) {
      aie.packet_source<%tile_1_2, DMA : 0>
      aie.packet_dest<%mem_tile_0_1, DMA : 2>
    } 
    aie.flow(%tile_2_4, DMA : 0, %mem_tile_2_1, DMA : 2) 
    aie.flow(%tile_1_5, DMA : 0, %mem_tile_1_1, DMA : 0) 
    aie.flow(%tile_0_5, DMA : 0, %mem_tile_1_1, DMA : 1) 
    aie.flow(%tile_1_4, DMA : 0, %mem_tile_1_1, DMA : 2) 
    aie.flow(%tile_0_4, DMA : 0, %mem_tile_1_1, DMA : 3) 
    aie.flow(%shim_noc_tile_0_0, DMA : 0, %mem_tile_0_1, DMA : 4) 
    aie.flow(%shim_noc_tile_1_0, DMA : 0, %mem_tile_1_1, DMA : 4) 
    aie.flow(%shim_noc_tile_1_0, DMA : 1, %mem_tile_1_1, DMA : 5) 
    aie.flow(%tile_0_4, Core : 0, %shim_noc_tile_0_0, DMA : 0) 
    aie.flow(%tile_0_5, Core : 0, %shim_noc_tile_0_0, DMA : 1) 
    aie.flow(%tile_1_4, Core : 0, %shim_noc_tile_1_0, DMA : 0) 
    aie.flow(%tile_1_5, Core : 0, %shim_noc_tile_1_0, DMA : 1) 
    aie.flow(%mem_tile_2_1, DMA : 3, %shim_noc_tile_2_0, DMA : 1) 
  }
}
