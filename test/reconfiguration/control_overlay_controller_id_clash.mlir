// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// RUN: aie-opt --aie-generate-column-control-overlay="configuration=true" %s | sed -n '/@ctrl_pkt_overlay/,$p' > %t.clash
// RUN: sed 's/packet_flow(26)/packet_flow(2)/' %s | aie-opt --aie-generate-column-control-overlay="configuration=true" | sed -n '/@ctrl_pkt_overlay/,$p' > %t.free
// RUN: diff %t.clash %t.free
// RUN: aie-opt --aie-generate-column-control-overlay="configuration=true" --aie-import-overlay %s | not aie-opt --aie-create-pathfinder-flows 2>&1 | FileCheck %s

// The design sends the memtile controller's id where the overlay does. The
// overlay cannot avoid that id, so routing the design reports the clash.
// CHECK: error: 'aie.rule' op packet id 26 is the control overlay's controller id for tile (0, 1); the design cannot send it through this port
// CHECK: remark: use another packet id for the design's flow

module {
  aie.device(npu2_1col) {
    %t_0_0 = aie.tile(0, 0)
    %t_0_1 = aie.tile(0, 1)
    %t_0_2 = aie.tile(0, 2)
    %t_0_3 = aie.tile(0, 3)
    %t_0_4 = aie.tile(0, 4)
    %t_0_5 = aie.tile(0, 5)
    aie.packet_flow(26) { aie.packet_source<%t_0_0, DMA : 1> aie.packet_dest<%t_0_3, DMA : 0> }
    aie.packet_flow(23) { aie.packet_source<%t_0_0, DMA : 0> aie.packet_source<%t_0_1, DMA : 3> aie.packet_dest<%t_0_1, DMA : 3> aie.packet_dest<%t_0_5, DMA : 0> }
    aie.packet_flow(9) { aie.packet_source<%t_0_0, DMA : 0> aie.packet_dest<%t_0_4, DMA : 1> }
  }
}
