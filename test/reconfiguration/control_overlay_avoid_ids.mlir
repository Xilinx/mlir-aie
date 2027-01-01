// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// RUN: aie-opt --aie-generate-column-control-overlay="configuration=true" --aie-import-overlay --aie-annotate-shim-sharing %s -o %t
// RUN: FileCheck %s < %t
// RUN: aie-opt --aie-create-pathfinder-flows --aie-import-overlay %t -o /dev/null
// RUN: aie-opt --aie-generate-column-control-overlay="configuration=true adaptive=false" --aie-import-overlay --aie-annotate-shim-sharing %s -o %t.fixed
// RUN: FileCheck %s < %t.fixed
// RUN: aie-opt --aie-create-pathfinder-flows --aie-import-overlay %t.fixed -o /dev/null

// On the slave port where the design's packets enter, the overlay's rules match
// none of the design's ids.
// CHECK-LABEL: aie.device(npu2_1col) @ctrl_pkt_overlay
// CHECK: aie.switchbox(%{{.*}}shim_noc_tile_0_0) {
// CHECK: aie.packet_rules(South : 3) {
// CHECK-NEXT: aie.rule(27, 26,
// CHECK: aie.packet_rules(TileControl : 0)

module {
  aie.device(npu2_1col) @design {
    %shim = aie.tile(0, 0)
    %tile = aie.tile(0, 4)
    aie.flow(%shim, DMA : 1, %tile, DMA : 1)
    aie.packet_flow(24) {
      aie.packet_source<%shim, DMA : 0>
      aie.packet_dest<%tile, DMA : 0>
    }
  }
}
