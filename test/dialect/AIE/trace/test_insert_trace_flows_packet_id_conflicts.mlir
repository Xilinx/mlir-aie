//===- test_insert_trace_flows_packet_id_conflicts.mlir --------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt %s --split-input-file --aie-insert-trace-flows --verify-diagnostics

// Explicit trace packet id colliding with an existing DMA packet_flow.
module @trace_vs_data_flow {
  aie.device(npu3_1col) {
    %shim = aie.tile(0, 0) {controller_id = #aie.packet_info<pkt_id = 0>}
    %mem = aie.tile(0, 1)
    %c0 = aie.tile(0, 2)
    // expected-note@+1 {{packet id 8 is already used here for data traffic}}
    aie.packet_flow(8) {
      aie.packet_source<%c0, DMA : 0>
      aie.packet_dest<%mem, DMA : 0>
    }
    aie.trace @core_trace(%c0) {
      aie.trace.mode "Event-Time"
      // expected-error@+1 {{uses packet id 8 for trace traffic, which conflicts with data traffic; packet ids cannot be shared across traffic domains}}
      aie.trace.packet id=8 type=core
      aie.trace.event<"INSTR_EVENT_0">
      aie.trace.start broadcast=15
      aie.trace.stop broadcast=14
    }
    aie.runtime_sequence @seq(%arg0: memref<1024xi32>) {
      aie.trace.host_config {buffer_size = 8192 : i32}
    }
  }
}

// -----

// Explicit trace packet id colliding with a masked data packet_flow
// (id=1, mask=0x17 matches both 1 and 9).
module @trace_vs_masked_data_flow {
  aie.device(npu3_1col) {
    %shim = aie.tile(0, 0) {controller_id = #aie.packet_info<pkt_id = 0>}
    %mem = aie.tile(0, 1)
    %c0 = aie.tile(0, 2)
    // expected-note@+1 {{packet id 9 is already matched here (base id 1, mask 0x17) for data traffic}}
    aie.packet_flow(1, mask = 0x17) {
      aie.packet_source<%c0, DMA : 0>
      aie.packet_dest<%mem, DMA : 0>
    }
    aie.trace @core_trace(%c0) {
      aie.trace.mode "Event-Time"
      // expected-error@+1 {{uses packet id 9 for trace traffic, which conflicts with data traffic; packet ids cannot be shared across traffic domains}}
      aie.trace.packet id=9 type=core
      aie.trace.event<"INSTR_EVENT_0">
      aie.trace.start broadcast=15
      aie.trace.stop broadcast=14
    }
    aie.runtime_sequence @seq(%arg0: memref<1024xi32>) {
      aie.trace.host_config {buffer_size = 8192 : i32}
    }
  }
}

// -----

// Explicit trace packet id colliding with a pinned objectfifo packet header.
module @trace_vs_objectfifo {
  aie.device(npu1_1col) {
    %shim = aie.tile(0, 0)
    %c0 = aie.tile(0, 2)
    %c1 = aie.tile(0, 3)
    // expected-note@+1 {{packet id 2 is already used here for data traffic}}
    aie.objectfifo @of(%shim, {%c1}, 2 : i32) {transport = #aie.transport<dma, packet = #aie.packet_info<pkt_id = 2>>} : !aie.objectfifo<memref<16xi32>>
    aie.trace @core_trace(%c0) {
      aie.trace.mode "Event-Time"
      // expected-error@+1 {{uses packet id 2 for trace traffic, which conflicts with data traffic; packet ids cannot be shared across traffic domains}}
      aie.trace.packet id=2 type=core
      aie.trace.event<"INSTR_EVENT_0">
      aie.trace.start broadcast=15
      aie.trace.stop broadcast=14
    }
    aie.runtime_sequence @seq(%arg0: memref<16xi32>) {
      aie.trace.host_config {buffer_size = 8192 : i32}
    }
  }
}

// -----

// Explicit trace packet id colliding with a pinned aie.route packet header.
module @trace_vs_route {
  aie.device(npu1_1col) {
    %shim = aie.tile(0, 0)
    %c0 = aie.tile(0, 2)
    %c1 = aie.tile(0, 3)
    aie.route_endpoint @src(%shim) DMA
    aie.route_endpoint @dst(%c1) Core
    // expected-note@+1 {{packet id 4 is already used here for data traffic}}
    aie.route from @src to [@dst] {packet = #aie.packet_info<pkt_id = 4>}
    aie.trace @core_trace(%c0) {
      aie.trace.mode "Event-Time"
      // expected-error@+1 {{uses packet id 4 for trace traffic, which conflicts with data traffic; packet ids cannot be shared across traffic domains}}
      aie.trace.packet id=4 type=core
      aie.trace.event<"INSTR_EVENT_0">
      aie.trace.start broadcast=15
      aie.trace.stop broadcast=14
    }
    aie.runtime_sequence @seq(%arg0: memref<16xi32>) {
      aie.trace.host_config {buffer_size = 8192 : i32}
    }
  }
}

// -----

// Explicit trace packet id colliding with a task-complete token route.
module @trace_vs_token_flow {
  aie.device(npu3_1col) {
    %shim = aie.tile(0, 0) {controller_id = #aie.packet_info<pkt_id = 1>}
    %c0 = aie.tile(0, 2)
    // expected-note@+1 {{packet id 1 is already used here for task-complete token traffic}}
    aie.packet_flow(1) {
      aie.packet_source<%shim, Control32 : 0>
      aie.packet_dest<%shim, Controller32 : 0>
    }
    aie.trace @core_trace(%c0) {
      aie.trace.mode "Event-Time"
      // expected-error@+1 {{uses packet id 1 for trace traffic, which conflicts with task-complete token traffic; packet ids cannot be shared across traffic domains}}
      aie.trace.packet id=1 type=core
      aie.trace.event<"INSTR_EVENT_0">
      aie.trace.start broadcast=15
      aie.trace.stop broadcast=14
    }
    aie.runtime_sequence @seq(%arg0: memref<1024xi32>) {
      aie.trace.host_config {buffer_size = 8192 : i32}
    }
  }
}

// -----

// Positive case: explicit trace id disjoint from data and token flows succeeds.
module @trace_disjoint_ok {
  aie.device(npu3_1col) {
    %shim = aie.tile(0, 0) {controller_id = #aie.packet_info<pkt_id = 0>}
    %mem = aie.tile(0, 1)
    %c0 = aie.tile(0, 2)
    aie.packet_flow(0) {
      aie.packet_source<%shim, Control32 : 0>
      aie.packet_dest<%shim, Controller32 : 0>
    }
    aie.packet_flow(2) {
      aie.packet_source<%c0, DMA : 0>
      aie.packet_dest<%mem, DMA : 0>
    }
    aie.trace @core_trace(%c0) {
      aie.trace.mode "Event-Time"
      aie.trace.packet id=8 type=core
      aie.trace.event<"INSTR_EVENT_0">
      aie.trace.start broadcast=15
      aie.trace.stop broadcast=14
    }
    aie.runtime_sequence @seq(%arg0: memref<1024xi32>) {
      aie.trace.host_config {buffer_size = 8192 : i32}
    }
  }
}

// -----

// A materialized exact Core -> DMA switchbox rule on id 8 claims Data even with
// no PacketFlowOp for id 8, so an explicit aie.trace.packet id=8 conflicts.
module @conflict_materialized_dma_rule {
  aie.device(npu1_1col) {
    %shim = aie.tile(0, 0)
    %core = aie.tile(0, 2)
    %sb = aie.switchbox(%core) {
      %as = aie.amsel<0> (0)
      %m = aie.masterset(DMA : 0, %as)
      aie.packet_rules(Core : 0) {
        // expected-note@+1 {{packet id 8 is already used here for data traffic}}
        aie.rule(31, 8, %as)
      }
    }
    aie.trace @core_trace(%core) {
      // expected-error@+1 {{'aie.trace.packet' op uses packet id 8 for trace traffic, which conflicts with data traffic}}
      aie.trace.packet id=8 type=core
      aie.trace.event<"INSTR_EVENT_0">
      aie.trace.start broadcast=15
      aie.trace.stop broadcast=14
    }
    aie.runtime_sequence(%arg0: memref<16xi32>) {
      aie.trace.host_config {buffer_size = 65536 : i32}
      aie.trace.start_config @core_trace
    }
  }
}

// -----

// Materialized shim-DMA route entering the shim switchbox through aie.shim_mux
// on id 15 claims Data, so an explicit aie.trace.packet id=15 conflicts.
module @conflict_materialized_shim_mux_dma_rule {
  aie.device(npu1_1col) {
    %t00 = aie.tile(0, 0)
    %t01 = aie.tile(0, 1)
    %t02 = aie.tile(0, 2)
    %mux00 = aie.shim_mux(%t00) {
      aie.connect<DMA : 0, North : 3>
    }
    %sb00 = aie.switchbox(%t00) {
      %a0 = aie.amsel<0> (0)
      %m0 = aie.masterset(North : 0, %a0)
      aie.packet_rules(South : 3) {
        // expected-note@+1 {{packet id 15 is already used here for data traffic}}
        aie.rule(31, 15, %a0)
      }
    }
    %sb01 = aie.switchbox(%t01) {
      %a0 = aie.amsel<0> (0)
      %m0 = aie.masterset(DMA : 0, %a0)
      aie.packet_rules(South : 0) {
        aie.rule(31, 15, %a0)
      }
    }
    aie.trace @core_trace(%t02) {
      // expected-error@+1 {{'aie.trace.packet' op uses packet id 15 for trace traffic, which conflicts with data traffic}}
      aie.trace.packet id=15 type=core
      aie.trace.event<"INSTR_EVENT_0">
      aie.trace.start broadcast=15
      aie.trace.stop broadcast=14
    }
    aie.runtime_sequence(%arg0: memref<16xi32>) {
      aie.trace.host_config {buffer_size = 65536 : i32}
      aie.trace.start_config @core_trace
    }
  }
}

// -----

// An unfinished materialized shim-DMA relay ending on a transit port still
// claims Data on its matched rule, so an explicit aie.trace.packet id=15
// conflicts.
module @conflict_unfinished_shim_mux_dma_rule {
  aie.device(npu1_1col) {
    %t00 = aie.tile(0, 0)
    %t02 = aie.tile(0, 2)
    %mux00 = aie.shim_mux(%t00) {
      aie.connect<DMA : 0, North : 3>
    }
    %sb00 = aie.switchbox(%t00) {
      %a0 = aie.amsel<0> (0)
      %m0 = aie.masterset(North : 0, %a0)
      aie.packet_rules(South : 3) {
        // expected-note@+1 {{packet id 15 is already used here for data traffic}}
        aie.rule(31, 15, %a0)
      }
    }
    aie.trace @core_trace(%t02) {
      // expected-error@+1 {{'aie.trace.packet' op uses packet id 15 for trace traffic, which conflicts with data traffic}}
      aie.trace.packet id=15 type=core
      aie.trace.event<"INSTR_EVENT_0">
      aie.trace.start broadcast=15
      aie.trace.stop broadcast=14
    }
    aie.runtime_sequence(%arg0: memref<16xi32>) {
      aie.trace.host_config {buffer_size = 65536 : i32}
      aie.trace.start_config @core_trace
    }
  }
}
