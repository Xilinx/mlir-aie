//===- packet_id_domain_split_vias.mlir -------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-split-flow-vias --aie-create-pathfinder-flows -split-input-file -verify-diagnostics %s

// Valid AIE2 via-split Trace -> DMA flow must preserve Trace across all hops
// and must not self-conflict between its source hop and DMA tail hop.
module @aie2_split_trace_to_dma_ok {
  aie.device(npu1_1col) {
    %shim = aie.tile(0, 0)
    %mem = aie.tile(0, 1)
    %core = aie.tile(0, 2)
    aie.packet_flow(5) {
      aie.packet_source<%core, Trace : 0>
      aie.packet_dest<%shim, DMA : 0>
    } via (%mem : North : 0 -> South : 0) {keep_pkt_header = true}
  }
}

// -----

// A via-split AIE2 Trace -> DMA flow still claims the Trace domain and
// conflicts with a Data flow reusing the same packet id.
module @aie2_split_trace_to_dma_conflicts_data {
  aie.device(npu1_1col) {
    %shim = aie.tile(0, 0)
    %mem = aie.tile(0, 1)
    %core = aie.tile(0, 2)
    // expected-note@+1 {{packet id 5 is already used here for trace traffic}}
    aie.packet_flow(5) {
      aie.packet_source<%core, Trace : 0>
      aie.packet_dest<%shim, DMA : 0>
    } via (%mem : North : 0 -> South : 0) {keep_pkt_header = true}
    // expected-error@+1 {{'aie.packet_flow' op uses packet id 5 for data traffic, which conflicts with trace traffic}}
    aie.packet_flow(5) {
      aie.packet_source<%core, DMA : 0>
      aie.packet_dest<%shim, DMA : 1>
    }
  }
}

// -----

// Valid split DMA -> DMATrace flow preserves Trace across head and tail hops.
module @aie4_split_dma_to_dmatrace_ok {
  aie.device(npu3_1col) {
    %shim = aie.tile(0, 0)
    %mem = aie.tile(0, 1)
    %core = aie.tile(0, 2)
    aie.packet_flow(9) {
      aie.packet_source<%core, DMA : 0>
      aie.packet_dest<%shim, DMATrace : 0>
    } via (%mem : North : 0 -> South : 0) {keep_pkt_header = true}
  }
}

// -----

// Valid split DMA -> Controller32 segments preserve Data across head and tail
// hops instead of treating the tail as a Token flow.
module @aie4_split_dma_to_controller32_ok {
  aie.device(npu3_1col) {
    %shim = aie.tile(0, 0)
    %mem = aie.tile(0, 1)
    %core = aie.tile(0, 2)
    aie.packet_flow(10) {
      aie.packet_source<%core, DMA : 0>
      aie.packet_dest<%shim, Controller32 : 0>
    } via (%mem : North : 0 -> South : 0)
  }
}

// -----

// A via-split DMA -> Controller32 flow claims Data and conflicts with a Token
// flow reusing the same packet id.
module @aie4_split_dma_to_controller32_conflicts_token {
  aie.device(npu3_1col) {
    %shim = aie.tile(0, 0)
    %mem = aie.tile(0, 1)
    %core = aie.tile(0, 2)
    // expected-note@+1 {{packet id 11 is already used here for data traffic}}
    aie.packet_flow(11) {
      aie.packet_source<%core, DMA : 0>
      aie.packet_dest<%shim, Controller32 : 0>
    } via (%mem : North : 0 -> South : 0)
    // expected-error@+1 {{'aie.packet_flow' op uses packet id 11 for task-complete token traffic, which conflicts with data traffic}}
    aie.packet_flow(11) {
      aie.packet_source<%core, Control32 : 0>
      aie.packet_dest<%shim, Controller32 : 0>
    }
  }
}

// -----

// Split Trace -> DMA flow bridged across a materialized switchbox relay (as
// emitted by aie-find-flows=emit-vias=true for a broadcast) preserves Trace
// across the switchbox and conflicts with a Data flow on the same packet id.
module @aie2_switchbox_relay_trace_conflicts_data {
  aie.device(npu1_1col) {
    %shim = aie.tile(0, 0)
    %mem = aie.tile(0, 1)
    %core = aie.tile(0, 2)
    %sb = aie.switchbox(%mem) {
      %as = aie.amsel<0> (0)
      %m0 = aie.masterset(South : 0, %as)
      aie.packet_rules(North : 0) {
        aie.rule(31, 12, %as)
      }
    }
    // expected-note@+1 {{packet id 12 is already used here for trace traffic}}
    aie.packet_flow(12) {
      aie.packet_source<%core, Trace : 0>
      aie.packet_dest<%core, South : 0>
    }
    aie.packet_flow(12) {
      aie.packet_source<%shim, North : 0>
      aie.packet_dest<%shim, DMA : 0>
    } {keep_pkt_header = true}
    // expected-error@+1 {{'aie.packet_flow' op uses packet id 12 for data traffic, which conflicts with trace traffic}}
    aie.packet_flow(12) {
      aie.packet_source<%core, DMA : 0>
      aie.packet_dest<%shim, DMA : 1>
    }
  }
}

// -----

// First matching packet rule wins per input: at the mem tile, exact id 5 goes
// to South : 0 and DMA (Data). The later catch-all rule would send id 5 on to
// a DMATrace tail and mix data and trace, so it must not count.
module @aie4_switchbox_first_match_rule_priority_ok {
  aie.device(npu3_1col) {
    %shim = aie.tile(0, 0)
    %mem = aie.tile(0, 1)
    %core = aie.tile(0, 2)
    %sb_mem = aie.switchbox(%mem) {
      %as_dma = aie.amsel<0> (0)
      %as_trace = aie.amsel<1> (0)
      %m0 = aie.masterset(South : 0, %as_dma)
      %m1 = aie.masterset(South : 1, %as_trace)
      aie.packet_rules(North : 0) {
        aie.rule(31, 5, %as_dma)
        aie.rule(0, 0, %as_trace)
      }
    }
    %sb_shim = aie.switchbox(%shim) {
      %as_trace = aie.amsel<0> (0)
      %m = aie.masterset(DMATrace : 0, %as_trace) {keep_pkt_header = true}
      aie.packet_rules(North : 1) {
        aie.rule(24, 0, %as_trace)
      }
    }
    aie.packet_flow(5) {
      aie.packet_source<%core, DMA : 0>
      aie.packet_dest<%core, South : 0>
    }
    aie.packet_flow(5) {
      aie.packet_source<%shim, North : 0>
      aie.packet_dest<%shim, DMA : 0>
    }
  }
}

// -----

// A matching packet rule with no connected masterset still shadows later rules
// on the same input port, preventing a fall-through to a shadowed DMATrace rule.
module @aie4_switchbox_empty_rule_shadows_later_ok {
  aie.device(npu3_1col) {
    %shim = aie.tile(0, 0)
    %mem = aie.tile(0, 1)
    %sb = aie.switchbox(%shim) {
      %as_empty = aie.amsel<0> (0)
      %as_trace = aie.amsel<1> (0)
      %m1 = aie.masterset(DMATrace : 0, %as_trace) {keep_pkt_header = true}
      aie.packet_rules(North : 0) {
        aie.rule(31, 5, %as_empty)
        aie.rule(0, 0, %as_trace)
      }
    }
    aie.packet_flow(5) {
      aie.packet_source<%mem, DMA : 0>
      aie.packet_dest<%mem, South : 0>
      aie.packet_dest<%mem, DMA : 1>
    }
  }
}

// -----

// A split Control32 -> Controller32 token route crossing a materialized
// North32 -> South32 circuit connection claims Token and conflicts with a
// DMA flow reusing the same packet id.
module @aie4_circuit_connect_relay_token_conflicts_data {
  aie.device(npu3_1col) {
    %shim = aie.tile(0, 0)
    %mem = aie.tile(0, 1)
    %core = aie.tile(0, 2)
    %sb = aie.switchbox(%mem) {
      aie.connect<North32 : 0, South32 : 0>
    }
    // expected-note@+1 {{packet id 13 is already used here for task-complete token traffic}}
    aie.packet_flow(13) {
      aie.packet_source<%core, Control32 : 0>
      aie.packet_dest<%core, South32 : 0>
    }
    aie.packet_flow(13) {
      aie.packet_source<%shim, North32 : 0>
      aie.packet_dest<%shim, Controller32 : 0>
    }
    // expected-error@+1 {{'aie.packet_flow' op uses packet id 13 for data traffic, which conflicts with task-complete token traffic}}
    aie.packet_flow(13) {
      aie.packet_source<%core, DMA : 0>
      aie.packet_dest<%shim, DMA : 0>
    }
  }
}

// -----

// A split Control32 -> Controller32 token route crossing an unmaterialized
// aie.flow circuit relay claims Token and conflicts with a DMA flow on id 14.
module @aie4_unmaterialized_flow_relay_token_conflicts_data {
  aie.device(npu3_1col) {
    %shim = aie.tile(0, 0)
    %mem = aie.tile(0, 1)
    %core = aie.tile(0, 2)
    aie.flow(%mem, North32 : 0, %mem, South32 : 0)
    // expected-note@+1 {{packet id 14 is already used here for task-complete token traffic}}
    aie.packet_flow(14) {
      aie.packet_source<%core, Control32 : 0>
      aie.packet_dest<%core, South32 : 0>
    }
    aie.packet_flow(14) {
      aie.packet_source<%shim, North32 : 0>
      aie.packet_dest<%shim, Controller32 : 0>
    }
    // expected-error@+1 {{'aie.packet_flow' op uses packet id 14 for data traffic, which conflicts with task-complete token traffic}}
    aie.packet_flow(14) {
      aie.packet_source<%core, DMA : 0>
      aie.packet_dest<%shim, DMA : 0>
    }
  }
}

// -----

// A concrete-source Control32 -> South32 circuit connect feeding a relay and
// downstream id-13 Controller32 packet rule claims Token and conflicts with a
// DMA flow reusing id 13.
module @aie4_concrete_connect_to_token_rule_conflicts_data {
  aie.device(npu3_1col) {
    %shim = aie.tile(0, 0)
    %mem = aie.tile(0, 1)
    %core = aie.tile(0, 2)
    %sb_core = aie.switchbox(%core) {
      aie.connect<Control32 : 0, South32 : 0>
    }
    %sb_mem = aie.switchbox(%mem) {
      aie.connect<North32 : 0, South32 : 0>
    }
    %sb_shim = aie.switchbox(%shim) {
      %as = aie.amsel<0> (0)
      %m = aie.masterset(Controller32 : 0, %as)
      aie.packet_rules(North32 : 0) {
        // expected-error@+1 {{'aie.rule' op uses packet id 13 for task-complete token traffic, which conflicts with data traffic}}
        aie.rule(31, 13, %as)
      }
    }
    // expected-note@+1 {{packet id 13 is already used here for data traffic}}
    aie.packet_flow(13) {
      aie.packet_source<%core, DMA : 0>
      aie.packet_dest<%shim, DMA : 0>
    }
  }
}

// -----

// A circuit-connected Trace source crossing a matching packet rule and ending
// on an unfinished transit hop still retains that rule as its Trace owner and
// rejects a Data flow reusing id 7.
module @aie2_circuit_trace_to_unfinished_rule_conflicts_data {
  aie.device(npu1_1col) {
    %shim = aie.tile(0, 0)
    %mem = aie.tile(0, 1)
    %core = aie.tile(0, 2)
    %sb_core = aie.switchbox(%core) {
      aie.connect<Trace : 0, South : 0>
    }
    %sb_mem = aie.switchbox(%mem) {
      %as = aie.amsel<0> (0)
      %m = aie.masterset(South : 0, %as)
      aie.packet_rules(North : 0) {
        // expected-error@+1 {{'aie.rule' op uses packet id 7 for trace traffic, which conflicts with data traffic}}
        aie.rule(31, 7, %as)
      }
    }
    // expected-note@+1 {{packet id 7 is already used here for data traffic}}
    aie.packet_flow(7) {
      aie.packet_source<%core, DMA : 0>
      aie.packet_dest<%shim, DMA : 0>
    }
  }
}
