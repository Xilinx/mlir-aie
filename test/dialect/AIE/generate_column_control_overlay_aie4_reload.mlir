// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// RUN: aie-opt %s --split-input-file --verify-diagnostics -aie-generate-column-control-overlay="configuration=true adaptive=false" | FileCheck %s

// A control-packet reload runs with only the overlay configured. On AIE4 the
// overlay therefore reaches the shim's own TileControl and routes the shim's
// completion tokens to the controller, taking over the application's copies
// of those routes.

// CHECK-LABEL: module @carried
// CHECK: aie.device(npu3_1col) {
// CHECK-NOT: aie.packet_flow
// CHECK: } {{{.*}}overlay = @ctrl_pkt_overlay
// CHECK-LABEL: aie.device(npu3_1col) @ctrl_pkt_overlay
// CHECK: aie.switchbox(%shim_noc_tile_0_0) {
// CHECK-DAG: aie.connect<DMAControl : 0, {{.*}}> {aie.is_ctrl_pkt_overlay}
// CHECK-DAG: aie.masterset(TileControl : 0, {{.*}}) {aie.is_ctrl_pkt_overlay, keep_pkt_header = false}
// CHECK-DAG: aie.masterset(Controller32 : 0, {{.*}}) {aie.is_ctrl_pkt_overlay}
// CHECK-DAG: aie.packet_rules(Control32 : 0) {
// CHECK-DAG: aie.packet_rules(Control32 : 1) {
module @carried {
  aie.device(npu3_1col) {
    %shim = aie.tile(0, 0) {controller_id = #aie.packet_info<pkt_type = 0, pkt_id = 0>}
    %core = aie.tile(0, 2)
    aie.packet_flow(0) {
      aie.packet_source<%shim, Control32 : 0>
      aie.packet_dest<%shim, Controller32 : 0>
    }
    aie.packet_flow(0) {
      aie.packet_source<%shim, Control32 : 1>
      aie.packet_dest<%shim, Controller32 : 0>
    }
  }
}

// -----

// A completion route the overlay does not carry would contend with it.
module @different_id {
  aie.device(npu3_1col) {
    %shim = aie.tile(0, 0) {controller_id = #aie.packet_info<pkt_type = 0, pkt_id = 0>}
    %core = aie.tile(0, 2)
    // expected-error@+1 {{'aie.packet_flow' op routes completion tokens other than as the control overlay does}}
    aie.packet_flow(3) {
      aie.packet_source<%shim, Control32 : 0>
      aie.packet_dest<%shim, Controller32 : 0>
    }
  }
}
