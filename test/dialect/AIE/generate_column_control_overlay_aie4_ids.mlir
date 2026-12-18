// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// RUN: aie-opt %s --split-input-file --verify-diagnostics -aie-generate-column-control-overlay="configuration=true adaptive=false" -aie-import-overlay | FileCheck %s

// The unpinned tile inherits ID 5 from @pins in either declaration order.
// This frees its default ID 27 for row 3. Another column can reuse ID 5.
// CHECK-LABEL: module @implicit_first
// CHECK: aie.device(npu3_2col) @implicit
// CHECK-DAG: aie.tile(0, 2) {controller_id = #aie.packet_info<pkt_id = 5>}
// CHECK-DAG: aie.tile(0, 3) {controller_id = #aie.packet_info<pkt_id = 27>}
module @implicit_first {
  aie.device(npu3_2col) @implicit {
    %a = aie.tile(0, 2)
  }
  aie.device(npu3_2col) @pins {
    %a = aie.tile(0, 2) {controller_id = #aie.packet_info<pkt_id = 5>}
    %b = aie.tile(0, 3) {controller_id = #aie.packet_info<pkt_id = 27>}
    %c = aie.tile(1, 2) {controller_id = #aie.packet_info<pkt_id = 5>}
  }
}

// -----

// CHECK-LABEL: module @pins_first
// CHECK: aie.device(npu3_1col) @implicit
// CHECK-DAG: aie.tile(0, 2) {controller_id = #aie.packet_info<pkt_id = 5>}
// CHECK-DAG: aie.tile(0, 3) {controller_id = #aie.packet_info<pkt_id = 27>}
module @pins_first {
  aie.device(npu3_1col) @pins {
    %a = aie.tile(0, 2) {controller_id = #aie.packet_info<pkt_id = 5>}
    %b = aie.tile(0, 3) {controller_id = #aie.packet_info<pkt_id = 27>}
  }
  aie.device(npu3_1col) @implicit {
    %a = aie.tile(0, 2)
  }
}

// -----

module @duplicate_implicit_first {
  aie.device(npu3_1col) @implicit {
    %a = aie.tile(0, 2)
  }
  aie.device(npu3_1col) @pins {
    %a = aie.tile(0, 2) {controller_id = #aie.packet_info<pkt_id = 5>}
    // expected-error@+1 {{has controller ID 5, as tile (0, 2) in its column does}}
    %b = aie.tile(0, 3) {controller_id = #aie.packet_info<pkt_id = 5>}
  }
}

// -----

module @duplicate_pins_first {
  aie.device(npu3_1col) @pins {
    %a = aie.tile(0, 2) {controller_id = #aie.packet_info<pkt_id = 5>}
    // expected-error@+1 {{has controller ID 5, as tile (0, 2) in its column does}}
    %b = aie.tile(0, 3) {controller_id = #aie.packet_info<pkt_id = 5>}
  }
  aie.device(npu3_1col) @implicit {
    %a = aie.tile(0, 2)
  }
}
