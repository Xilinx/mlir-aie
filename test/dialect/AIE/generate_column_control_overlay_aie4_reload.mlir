// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// RUN: aie-opt %s --split-input-file --verify-diagnostics -aie-generate-column-control-overlay="configuration=true adaptive=false" | FileCheck %s

// A control-packet reload runs with only the overlay configured. On AIE4 the
// overlay therefore reaches the shim's own TileControl and routes completion
// tokens to the controller, taking over the application's copies of those
// routes.

// CHECK-LABEL: module @carried
// CHECK: aie.device(npu3_1col) {
// CHECK-NOT: aie.packet_flow
// CHECK: } {{{.*}}overlay = @ctrl_pkt_overlay
// CHECK-LABEL: aie.device(npu3_1col) @ctrl_pkt_overlay
// CHECK: aie.switchbox(%shim_noc_tile_0_0) {
// CHECK-DAG: aie.packet_rules(DMAControl : 0) {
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
    // expected-error@+1 {{'aie.packet_flow' op routes completion tokens from a Control32 port the control overlay routes, other than as the overlay does}}
    aie.packet_flow(3) {
      aie.packet_source<%shim, Control32 : 0>
      aie.packet_dest<%shim, Controller32 : 0>
    }
  }
}

// -----

// The overlay's completion tokens go to the shim in column 0, the uC that runs
// the runtime sequence, even when the application has no tile there.

// CHECK-LABEL: module @column1
// CHECK-LABEL: aie.device(npu3_2col) @ctrl_pkt_overlay
// CHECK: aie.switchbox(%shim_noc_tile_0_0) {
// CHECK: aie.masterset(Controller32 : 0, {{.*}}) {aie.is_ctrl_pkt_overlay}
// CHECK: aie.packet_rules(East32 : 0) {
// CHECK-NEXT: aie.rule(31, 15, {{.*}}) {aie.is_ctrl_pkt_overlay}
// CHECK: aie.switchbox(%shim_noc_tile_1_0) {
// CHECK-DAG: aie.masterset(West32 : 0, {{.*}}) {aie.is_ctrl_pkt_overlay}
// CHECK-DAG: aie.packet_rules(Control32 : 0) {
// CHECK-DAG: aie.packet_rules(Control32 : 1) {
module @column1 {
  aie.device(npu3_2col) {
    %shim = aie.tile(1, 0)
    %core = aie.tile(1, 2)
  }
}

// -----

// The overlay owns the controller's Controller32:0, so it takes over a core
// tile's token route too, under the tile's controller ID.

// CHECK-LABEL: module @core_route
// CHECK: aie.device(npu3_1col) {
// CHECK-NOT: aie.packet_flow
// CHECK: } {{{.*}}overlay = @ctrl_pkt_overlay
// CHECK-LABEL: aie.device(npu3_1col) @ctrl_pkt_overlay
// CHECK: aie.switchbox(%tile_0_2) {
// CHECK: aie.packet_rules(Control32 : 0) {
// CHECK-NEXT: aie.rule(31, 5, {{.*}}) {aie.is_ctrl_pkt_overlay}
module @core_route {
  aie.device(npu3_1col) {
    %shim = aie.tile(0, 0) {controller_id = #aie.packet_info<pkt_type = 0, pkt_id = 0>}
    %core = aie.tile(0, 2) {controller_id = #aie.packet_info<pkt_type = 0, pkt_id = 5>}
    aie.packet_flow(5) {
      aie.packet_source<%core, Control32 : 0>
      aie.packet_dest<%shim, Controller32 : 0>
    }
  }
}

// -----

// An explicit full mask and retained header give the same delivery. The
// overlay owns routing priority even if the application requested none.
// CHECK-LABEL: module @equivalent
// CHECK-NOT: aie.packet_flow
// CHECK: aie.device(npu3_1col) @ctrl_pkt_overlay
// CHECK: aie.masterset(Controller32 : 0, {{.*}}) {aie.is_ctrl_pkt_overlay}
module @equivalent {
  aie.device(npu3_1col) {
    %s = aie.tile(0, 0)
    aie.packet_flow(15, mask = 31) {
      aie.packet_source<%s, Control32 : 0>
      aie.packet_dest<%s, Controller32 : 0>
    } {keep_pkt_header = true, priority_route = false}
  }
}

// -----

// The base ID agrees, but the application also routes IDs 1, 2 and 3.
module @wider_mask {
  aie.device(npu3_1col) {
    %s = aie.tile(0, 0) {controller_id = #aie.packet_info<pkt_id = 0>}
    // expected-error@+1 {{cannot replace a token route matching multiple packet IDs}}
    aie.packet_flow(0, mask = 28) {
      aie.packet_source<%s, Control32 : 0>
      aie.packet_dest<%s, Controller32 : 0>
    }
  }
}

// -----

// Accepting the controller ID (15) is insufficient for replacement.
module @masked_controller {
  aie.device(npu3_1col) {
    %s = aie.tile(0, 0)
    // expected-error@+1 {{other than as the overlay does}}
    aie.packet_flow(14, mask = 30) {
      aie.packet_source<%s, Control32 : 0>
      aie.packet_dest<%s, Controller32 : 0>
    }
  }
}

// -----

module @strip_header {
  aie.device(npu3_1col) {
    %s = aie.tile(0, 0)
    // expected-error@+1 {{the control overlay keeps token packet headers at Controller32:0}}
    aie.packet_flow(15) {
      aie.packet_source<%s, Control32 : 1>
      aie.packet_dest<%s, Controller32 : 0>
    } {keep_pkt_header = false}
  }
}

// -----

module @waypoint {
  aie.device(npu3) {
    %s = aie.tile(2, 0)
    %via = aie.tile(1, 0)
    %c = aie.tile(0, 0)
    // expected-error@+1 {{cannot preserve explicit token route waypoints}}
    aie.packet_flow(15) {
      aie.packet_source<%s, Control32 : 0>
      aie.packet_dest<%c, Controller32 : 0>
    } via (%via : East32 : 0 -> West32 : 0)
  }
}

// -----

// A core tile only has Control32:0. No overlay flow replaces channel 1.
module @missing_port {
  aie.device(npu3_1col) {
    %s = aie.tile(0, 0)
    %t = aie.tile(0, 2)
    aie.packet_flow(27) {
      // expected-error@+1 {{the control overlay has no Control32 port 1 on tile (0, 2)}}
      aie.packet_source<%t, Control32 : 1>
      aie.packet_dest<%s, Controller32 : 0>
    }
  }
}
