//===- aie4_control_overlay_fan_in.mlir ------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-create-pathfinder-flows %s | FileCheck %s

// Same-packet-id fan-in (the legal counterpart of same_id_shared_link.mlir):
// AIE4 column control overlay token return, each shim's Control32:0/1 into the
// first shim's Controller32:0 with the source tile's controller_id as packet id.
// The two same-id streams must share one amsel driving exactly one master.

// CHECK-LABEL: aie.device(npu3)

// CHECK:      %[[shim1:.*]] = aie.tile(1, 0)
// CHECK:      aie.switchbox(%[[shim1]]) {
// CHECK-NEXT:   %[[c0:.*]] = aie.amsel<0> (0)
// CHECK-NEXT:   aie.masterset(West32 : 0, %[[c0]])
// CHECK-NEXT:   aie.packet_rules(Control32 : 1) {
// CHECK-NEXT:     aie.rule(31, 1, %[[c0]])
// CHECK-NEXT:   }
// CHECK-NEXT:   aie.packet_rules(Control32 : 0) {
// CHECK-NEXT:     aie.rule(31, 1, %[[c0]])
// CHECK-NEXT:   }
// CHECK-NEXT: }

module {
  aie.device(npu3) {
    %shim_noc_tile_0_0 = aie.tile(0, 0) {controller_id = #aie.packet_info<pkt_type = 0, pkt_id = 0>}
    %shim_noc_tile_1_0 = aie.tile(1, 0) {controller_id = #aie.packet_info<pkt_type = 0, pkt_id = 1>}
    aie.packet_flow(0) {
      aie.packet_source<%shim_noc_tile_0_0, Control32 : 0>
      aie.packet_dest<%shim_noc_tile_0_0, Controller32 : 0>
    }
    aie.packet_flow(0) {
      aie.packet_source<%shim_noc_tile_0_0, Control32 : 1>
      aie.packet_dest<%shim_noc_tile_0_0, Controller32 : 0>
    }
    aie.packet_flow(1) {
      aie.packet_source<%shim_noc_tile_1_0, Control32 : 0>
      aie.packet_dest<%shim_noc_tile_0_0, Controller32 : 0>
    }
    aie.packet_flow(1) {
      aie.packet_source<%shim_noc_tile_1_0, Control32 : 1>
      aie.packet_dest<%shim_noc_tile_0_0, Controller32 : 0>
    }
  }
}
