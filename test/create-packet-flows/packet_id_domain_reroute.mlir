//===- packet_id_domain_reroute.mlir ----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-create-pathfinder-flows -split-input-file %s | aie-opt --aie-create-pathfinder-flows -split-input-file | FileCheck %s

// The router may compact the Data ids of one port into a masked rule that also
// covers Trace ids. Those ids never enter that port, and a masked rule on a
// concrete port claims no id, so the routed output routes again.

// Data ids {1, 2} on DMA : 0 share rule (28, 0), which also matches Trace id 3.
// CHECK-LABEL: module @data_rule_mask_covers_trace_id
// CHECK: aie.packet_rules(DMA : 0) {
// CHECK-NEXT: aie.rule(28, 0, %{{.*}})
module @data_rule_mask_covers_trace_id {
  aie.device(npu1_1col) {
    %shim = aie.tile(0, 0)
    %core = aie.tile(0, 2)
    aie.packet_flow(1) {
      aie.packet_source<%core, DMA : 0>
      aie.packet_dest<%shim, DMA : 0>
    }
    aie.packet_flow(2) {
      aie.packet_source<%core, DMA : 0>
      aie.packet_dest<%shim, DMA : 0>
    }
    aie.packet_flow(3) {
      aie.packet_source<%core, Trace : 0>
      aie.packet_dest<%shim, DMA : 1>
    } {keep_pkt_header = true}
  }
}

// -----

// Five Data ids interleave with four Trace ids and need the masked rule.
// CHECK-LABEL: module @interleaved_ids_exceed_slots
// CHECK: aie.packet_rules(DMA : 0) {
// CHECK-NEXT: aie.rule(16, 0, %{{.*}})
module @interleaved_ids_exceed_slots {
  aie.device(npu1) {
    %shim = aie.tile(0, 0)
    %core = aie.tile(0, 2)
    %t03 = aie.tile(0, 3)
    %t04 = aie.tile(0, 4)
    %t05 = aie.tile(0, 5)
    %t12 = aie.tile(1, 2)
    aie.packet_flow(0) {
      aie.packet_source<%core, DMA : 0>
      aie.packet_dest<%shim, DMA : 0>
    }
    aie.packet_flow(3) {
      aie.packet_source<%core, DMA : 0>
      aie.packet_dest<%shim, DMA : 0>
    }
    aie.packet_flow(5) {
      aie.packet_source<%core, DMA : 0>
      aie.packet_dest<%shim, DMA : 0>
    }
    aie.packet_flow(6) {
      aie.packet_source<%core, DMA : 0>
      aie.packet_dest<%shim, DMA : 0>
    }
    aie.packet_flow(9) {
      aie.packet_source<%core, DMA : 0>
      aie.packet_dest<%shim, DMA : 0>
    }
    aie.packet_flow(1) {
      aie.packet_source<%t03, Trace : 0>
      aie.packet_dest<%shim, DMA : 1>
    } {keep_pkt_header = true}
    aie.packet_flow(2) {
      aie.packet_source<%t04, Trace : 0>
      aie.packet_dest<%shim, DMA : 1>
    } {keep_pkt_header = true}
    aie.packet_flow(4) {
      aie.packet_source<%t05, Trace : 0>
      aie.packet_dest<%shim, DMA : 1>
    } {keep_pkt_header = true}
    aie.packet_flow(7) {
      aie.packet_source<%t12, Trace : 0>
      aie.packet_dest<%shim, DMA : 1>
    } {keep_pkt_header = true}
  }
}

// -----

// Priority and Data ids share DMA : 0 and interleave with Trace ids.
// CHECK-LABEL: module @priority_and_interleaved_ids
// CHECK: aie.packet_rules(DMA : 0) {
// CHECK-DAG: aie.rule(31, 0, %{{.*}}) {aie.priority_route}
// CHECK-DAG: aie.rule(31, 3, %{{.*}}) {aie.priority_route}
module @priority_and_interleaved_ids {
  aie.device(npu1) {
    %s0 = aie.tile(0, 0)
    %s1 = aie.tile(1, 0)
    %m = aie.tile(0, 1)
    %c = aie.tile(0, 2)
    %c3 = aie.tile(0, 3)
    %t12 = aie.tile(1, 2)
    %t13 = aie.tile(1, 3)
    %t14 = aie.tile(1, 4)
    aie.packet_flow(0) {
      aie.packet_source<%c, DMA : 0>
      aie.packet_dest<%s0, DMA : 0>
    } {priority_route = true}
    aie.packet_flow(3) {
      aie.packet_source<%c, DMA : 0>
      aie.packet_dest<%s0, DMA : 0>
    } {priority_route = true}
    aie.packet_flow(2) {
      aie.packet_source<%c, DMA : 0>
      aie.packet_dest<%c3, DMA : 0>
    }
    aie.packet_flow(5) {
      aie.packet_source<%c, DMA : 0>
      aie.packet_dest<%c3, DMA : 0>
    }
    aie.packet_flow(9) {
      aie.packet_source<%c, DMA : 0>
      aie.packet_dest<%c3, DMA : 0>
    }
    aie.packet_flow(1) {
      aie.packet_source<%t12, Trace : 0>
      aie.packet_dest<%s1, DMA : 1>
    } {keep_pkt_header = true}
    aie.packet_flow(4) {
      aie.packet_source<%t13, Trace : 0>
      aie.packet_dest<%s1, DMA : 1>
    } {keep_pkt_header = true}
    aie.packet_flow(8) {
      aie.packet_source<%t14, Trace : 0>
      aie.packet_dest<%s1, DMA : 1>
    } {keep_pkt_header = true}
  }
}
