//===- packet_id_domain_conflicts.mlir -------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt %s --split-input-file --aie-create-pathfinder-flows --verify-diagnostics

// Manual Trace32 -> DMATrace flow colliding with a 512-bit DMA packet_flow.
module @manual_trace_vs_dma {
  aie.device(npu3_1col) {
    %shim = aie.tile(0, 0) {controller_id = #aie.packet_info<pkt_id = 0>}
    %mem = aie.tile(0, 1)
    %c0 = aie.tile(0, 2)
    // expected-note@+1 {{packet id 8 is already used here for data traffic}}
    aie.packet_flow(8) {
      aie.packet_source<%c0, DMA : 0>
      aie.packet_dest<%mem, DMA : 0>
    }
    // expected-error@+1 {{uses packet id 8 for trace traffic, which conflicts with data traffic; packet ids cannot be shared across traffic domains}}
    aie.packet_flow(8) {
      aie.packet_source<%c0, Trace32 : 0>
      aie.packet_dest<%shim, DMATrace : 0>
    } {keep_pkt_header = true}
  }
}

// -----

// Manual Control32 -> DMATrace flow (control-packet response on the trace
// channel) colliding with a 512-bit DMA packet_flow.
module @manual_ctrl_dmatrace_vs_dma {
  aie.device(npu3_1col) {
    %shim = aie.tile(0, 0) {controller_id = #aie.packet_info<pkt_id = 0>}
    %mem = aie.tile(0, 1)
    %c0 = aie.tile(0, 2)
    // expected-note@+1 {{packet id 8 is already used here for data traffic}}
    aie.packet_flow(8) {
      aie.packet_source<%c0, DMA : 0>
      aie.packet_dest<%mem, DMA : 0>
    }
    // expected-error@+1 {{uses packet id 8 for trace traffic, which conflicts with data traffic; packet ids cannot be shared across traffic domains}}
    aie.packet_flow(8) {
      aie.packet_source<%c0, Control32 : 0>
      aie.packet_dest<%shim, DMATrace : 0>
    } {keep_pkt_header = true}
  }
}

// -----

// Control packets to a TileControl port use the controller-id scheme, which
// reuses ids on purpose, so a trace flow may share id 12.
module @manual_dmacontrol_and_trace_ok {
  aie.device(npu3_1col) {
    %shim = aie.tile(0, 0)
    %mem = aie.tile(0, 1)
    %c0 = aie.tile(0, 2)
    aie.packet_flow(12) {
      aie.packet_source<%shim, DMAControl : 0>
      aie.packet_dest<%mem, TileControl : 0>
    } {keep_pkt_header = false}
    aie.packet_flow(12) {
      aie.packet_source<%c0, Trace32 : 0>
      aie.packet_dest<%shim, DMATrace : 0>
    } {keep_pkt_header = true}
  }
}

// -----

// Manual Trace32 -> DMATrace flow colliding with a task-complete token route.
module @manual_trace_vs_token {
  aie.device(npu3_1col) {
    %shim = aie.tile(0, 0)
    %c0 = aie.tile(0, 2)
    // expected-note@+1 {{packet id 0 is already used here for task-complete token traffic}}
    aie.packet_flow(0) {
      aie.packet_source<%shim, Control32 : 0>
      aie.packet_dest<%shim, Controller32 : 0>
    }
    // expected-error@+1 {{uses packet id 0 for trace traffic, which conflicts with task-complete token traffic; packet ids cannot be shared across traffic domains}}
    aie.packet_flow(0) {
      aie.packet_source<%c0, Trace32 : 0>
      aie.packet_dest<%shim, DMATrace : 0>
    } {keep_pkt_header = true}
  }
}

// -----

// Manual DMA flow colliding with a task-complete token route.
module @manual_dma_vs_token {
  aie.device(npu3_1col) {
    %shim = aie.tile(0, 0)
    %mem = aie.tile(0, 1)
    // expected-note@+1 {{packet id 1 is already used here for task-complete token traffic}}
    aie.packet_flow(1) {
      aie.packet_source<%shim, Control32 : 0>
      aie.packet_dest<%shim, Controller32 : 0>
    }
    // expected-error@+1 {{uses packet id 1 for data traffic, which conflicts with task-complete token traffic; packet ids cannot be shared across traffic domains}}
    aie.packet_flow(1) {
      aie.packet_source<%shim, DMA : 0>
      aie.packet_dest<%mem, DMA : 0>
    }
  }
}

// -----

// AIE2 Trace -> DMA flow colliding with a DMA -> DMA flow.
module @aie2_trace_vs_dma {
  aie.device(npu1_1col) {
    %shim = aie.tile(0, 0)
    %c0 = aie.tile(0, 2)
    %c1 = aie.tile(0, 3)
    // expected-note@+1 {{packet id 5 is already used here for data traffic}}
    aie.packet_flow(5) {
      aie.packet_source<%c0, DMA : 0>
      aie.packet_dest<%c1, DMA : 0>
    }
    // expected-error@+1 {{uses packet id 5 for trace traffic, which conflicts with data traffic; packet ids cannot be shared across traffic domains}}
    aie.packet_flow(5) {
      aie.packet_source<%c0, Trace : 0>
      aie.packet_dest<%shim, DMA : 0>
    } {keep_pkt_header = true}
  }
}

// -----

// Masked data flow colliding with an unmasked Trace32 -> DMATrace flow
// (id=1, mask=0x17 matches both 1 and 9).
module @masked_data_vs_trace {
  aie.device(npu3_1col) {
    %shim = aie.tile(0, 0) {controller_id = #aie.packet_info<pkt_id = 0>}
    %mem = aie.tile(0, 1)
    %c0 = aie.tile(0, 2)
    // expected-note@+1 {{packet id 9 is already matched here (base id 1, mask 0x17) for data traffic}}
    aie.packet_flow(1, mask = 0x17) {
      aie.packet_source<%c0, DMA : 0>
      aie.packet_dest<%mem, DMA : 0>
    }
    // expected-error@+1 {{uses packet id 9 for trace traffic, which conflicts with data traffic; packet ids cannot be shared across traffic domains}}
    aie.packet_flow(9) {
      aie.packet_source<%c0, Trace32 : 0>
      aie.packet_dest<%shim, DMATrace : 0>
    } {keep_pkt_header = true}
  }
}

// -----

// Unmasked data flow colliding with a masked Trace32 -> DMATrace flow
// (id=1, mask=0x17 matches both 1 and 9).
module @data_vs_masked_trace {
  aie.device(npu3_1col) {
    %shim = aie.tile(0, 0)
    %mem = aie.tile(0, 1)
    %c0 = aie.tile(0, 2)
    // expected-note@+1 {{packet id 9 is already used here for data traffic}}
    aie.packet_flow(9) {
      aie.packet_source<%c0, DMA : 0>
      aie.packet_dest<%mem, DMA : 0>
    }
    // expected-error@+1 {{matches packet id 9 (base id 1, mask 0x17) for trace traffic, which conflicts with data traffic; packet ids cannot be shared across traffic domains}}
    aie.packet_flow(1, mask = 0x17) {
      aie.packet_source<%c0, Trace32 : 0>
      aie.packet_dest<%shim, DMATrace : 0>
    } {keep_pkt_header = true}
  }
}

// -----

// Multiple independent conflicts in one device are all reported in a single run.
module @multiple_conflicts {
  aie.device(npu3_1col) {
    %shim = aie.tile(0, 0)
    %mem = aie.tile(0, 1)
    %c0 = aie.tile(0, 2)
    // expected-note@+1 {{packet id 4 is already used here for data traffic}}
    aie.packet_flow(4) {
      aie.packet_source<%c0, DMA : 0>
      aie.packet_dest<%mem, DMA : 0>
    }
    // expected-note@+1 {{packet id 6 is already used here for data traffic}}
    aie.packet_flow(6) {
      aie.packet_source<%mem, DMA : 0>
      aie.packet_dest<%c0, DMA : 0>
    }
    // expected-error@+1 {{uses packet id 4 for trace traffic, which conflicts with data traffic; packet ids cannot be shared across traffic domains}}
    aie.packet_flow(4) {
      aie.packet_source<%c0, Trace32 : 0>
      aie.packet_dest<%shim, DMATrace : 0>
    } {keep_pkt_header = true}
    // expected-error@+1 {{uses packet id 6 for trace traffic, which conflicts with data traffic; packet ids cannot be shared across traffic domains}}
    aie.packet_flow(6) {
      aie.packet_source<%c0, Control32 : 0>
      aie.packet_dest<%shim, DMATrace : 0>
    } {keep_pkt_header = true}
  }
}

// -----

// Same-domain reuse is allowed: two token flows share id 0, two DMATrace
// answers share id 25, and two control requests share id 26.
module @same_domain_multi_col_ok {
  aie.device(npu3_2col) {
    %s0 = aie.tile(0, 0) {controller_id = #aie.packet_info<pkt_id = 0>}
    %s1 = aie.tile(1, 0) {controller_id = #aie.packet_info<pkt_id = 0>}
    %m0 = aie.tile(0, 1)
    %m1 = aie.tile(1, 1)
    %c0 = aie.tile(0, 2)
    %c1 = aie.tile(1, 2)
    aie.packet_flow(0) {
      aie.packet_source<%s0, Control32 : 0>
      aie.packet_dest<%s0, Controller32 : 0>
    }
    aie.packet_flow(0) {
      aie.packet_source<%s1, Control32 : 0>
      aie.packet_dest<%s0, Controller32 : 0>
    }
    aie.packet_flow(25) {
      aie.packet_source<%c0, Control32 : 0>
      aie.packet_dest<%s0, DMATrace : 0>
    } {keep_pkt_header = true}
    aie.packet_flow(25) {
      aie.packet_source<%c1, Control32 : 0>
      aie.packet_dest<%s1, DMATrace : 0>
    } {keep_pkt_header = true}
    aie.packet_flow(26) {
      aie.packet_source<%s0, DMAControl : 0>
      aie.packet_dest<%m0, TileControl : 0>
    } {keep_pkt_header = false}
    aie.packet_flow(26) {
      aie.packet_source<%s1, DMAControl : 0>
      aie.packet_dest<%m1, TileControl : 0>
    } {keep_pkt_header = false}
  }
}

// -----

// Positive case: via-split transit segments for trace and token flows do not
// self-conflict with their endpoint hops.
module @via_split_segments_ok {
  aie.device(npu3_2col) {
    %s0 = aie.tile(0, 0)
    %s1 = aie.tile(1, 0)
    %m0 = aie.tile(0, 1)
    %c0 = aie.tile(0, 2)
    // Split Trace32 -> DMATrace across (0, 2) South32 -> (0, 1) North32.
    aie.packet_flow(8) {
      aie.packet_source<%c0, Trace32 : 0>
      aie.packet_dest<%c0, South32 : 0>
    } {keep_pkt_header = true}
    aie.packet_flow(8) {
      aie.packet_source<%m0, North32 : 0>
      aie.packet_dest<%s0, DMATrace : 0>
    } {keep_pkt_header = true}
    // Split Control32 -> Controller32 across (1, 0) West32 -> (0, 0) East32.
    aie.packet_flow(0) {
      aie.packet_source<%s1, Control32 : 0>
      aie.packet_dest<%s1, West32 : 0>
    }
    aie.packet_flow(0) {
      aie.packet_source<%s0, East32 : 0>
      aie.packet_dest<%s0, Controller32 : 0>
    }
  }
}

// -----

// Positive case: a shim tile's controller_id used for unicast control packets
// (DMAControl -> TileControl) without a conflicting token route is allowed.
module @shim_controller_id_ctrlpkt_ok {
  aie.device(npu3_1col) {
    %shim = aie.tile(0, 0) {controller_id = #aie.packet_info<pkt_id = 15>}
    aie.packet_flow(15) {
      aie.packet_source<%shim, DMAControl : 0>
      aie.packet_dest<%shim, TileControl : 0>
    } {keep_pkt_header = false}
  }
}

// -----

// A single packet flow mixing Trace and DMA sources to a DMA sink must be
// rejected rather than classified solely as trace.
module @mixed_trace_and_data_sources {
  aie.device(npu1_1col) {
    %shim = aie.tile(0, 0)
    %core = aie.tile(0, 2)
    // expected-error@+1 {{'aie.packet_flow' op mixes trace and data traffic in one packet flow}}
    aie.packet_flow(5) {
      aie.packet_source<%core, Trace : 0>
      aie.packet_source<%core, DMA : 0>
      aie.packet_dest<%shim, DMA : 0>
    } {keep_pkt_header = true}
  }
}

// -----

// A token route may also feed a DMA port, as the token pass allows; it stays
// a token route, and a trace flow cannot reuse its id.
module @token_route_also_to_dma {
  aie.device(npu3_1col) {
    %shim = aie.tile(0, 0)
    %core = aie.tile(0, 2)
    // expected-note@+1 {{packet id 6 is already used here for task-complete token traffic}}
    aie.packet_flow(6) {
      aie.packet_source<%core, Control32 : 0>
      aie.packet_dest<%shim, Controller32 : 0>
      aie.packet_dest<%shim, DMA : 0>
    }
    // expected-error@+1 {{uses packet id 6 for trace traffic, which conflicts with task-complete token traffic}}
    aie.packet_flow(6) {
      aie.packet_source<%core, Trace32 : 0>
      aie.packet_dest<%shim, DMATrace : 0>
    } {keep_pkt_header = true}
  }
}

// -----

// A single packet flow fanning out to both DMATrace (trace) and DMA (data)
// mixes two domains.
module @mixed_trace_and_data_dests {
  aie.device(npu3_1col) {
    %shim = aie.tile(0, 0)
    %core = aie.tile(0, 2)
    // expected-error@+1 {{'aie.packet_flow' op mixes trace and data traffic in one packet flow}}
    aie.packet_flow(7) {
      aie.packet_source<%core, DMA : 0>
      aie.packet_dest<%shim, DMATrace : 0>
      aie.packet_dest<%shim, DMA : 0>
    } {keep_pkt_header = true}
  }
}

// -----

// A masked DMATrace tail reached on id 1 must still claim its other matched
// ids (here id 9) as trace, catching an independent data flow on id 9.
module @masked_dmatrace_tail_claims_all_ids {
  aie.device(npu3_1col) {
    %s0 = aie.tile(0, 0)
    %m0 = aie.tile(0, 1)
    %c0 = aie.tile(0, 2)
    aie.packet_flow(1) {
      aie.packet_source<%c0, Trace32 : 0>
      aie.packet_dest<%c0, South32 : 0>
    } {keep_pkt_header = true}
    // expected-error@+1 {{'aie.packet_flow' op matches packet id 9 (base id 1, mask 0x17) for trace traffic, which conflicts with data traffic}}
    aie.packet_flow(1, mask = 23) {
      aie.packet_source<%m0, North32 : 0>
      aie.packet_dest<%s0, DMATrace : 0>
    } {keep_pkt_header = true}
    // expected-note@+1 {{packet id 9 is already used here for data traffic}}
    aie.packet_flow(9) {
      aie.packet_source<%c0, DMA : 0>
      aie.packet_dest<%s0, DMA : 0>
    }
  }
}

// -----

// Opposite bridge directions reusing packet id 5 for Control32 -> DMA and
// DMA -> Controller32 (both Data) must follow only getLinkedInput
// (Switch512 -> Switch32 and Switch32 -> Switch512), not same-port self-edges.
module @opposite_bridge_directions_same_id_ok {
  aie.device(npu3_1col) {
    %s0 = aie.tile(0, 0)
    %m0 = aie.tile(0, 1)
    %c0 = aie.tile(0, 2)
    aie.packet_flow(5) {
      aie.packet_source<%c0, Control32 : 0>
      aie.packet_dest<%m0, Switch512 : 0>
    }
    aie.packet_flow(5) {
      aie.packet_source<%m0, Switch32 : 0>
      aie.packet_dest<%s0, DMA : 0>
    }
    aie.packet_flow(5) {
      aie.packet_source<%c0, DMA : 0>
      aie.packet_dest<%m0, Switch32 : 0>
    }
    aie.packet_flow(5) {
      aie.packet_source<%m0, Switch512 : 0>
      aie.packet_dest<%s0, Controller32 : 0>
    }
  }
}

// -----

// Non-transitive masked relay matching {1, 9}: id 1 carries Control32 -> DMA
// (Data) and id 9 carries DMA -> Controller32 (Data). Per-id traversal must
// not let id 1 cross into the id 9 Controller32 tail.
module @non_transitive_masked_relay_ok {
  aie.device(npu3_1col) {
    %s0 = aie.tile(0, 0)
    %m0 = aie.tile(0, 1)
    %c0 = aie.tile(0, 2)
    aie.packet_flow(1) {
      aie.packet_source<%c0, Control32 : 0>
      aie.packet_dest<%c0, South : 0>
    }
    aie.packet_flow(9) {
      aie.packet_source<%c0, DMA : 0>
      aie.packet_dest<%c0, South : 0>
    }
    aie.packet_flow(1, mask = 23) {
      aie.packet_source<%m0, North : 0>
      aie.packet_dest<%m0, South : 0>
    }
    aie.packet_flow(1) {
      aie.packet_source<%s0, North : 0>
      aie.packet_dest<%s0, DMA : 0>
    }
    aie.packet_flow(9) {
      aie.packet_source<%s0, North : 0>
      aie.packet_dest<%s0, Controller32 : 0>
    }
  }
}

// -----

// A single packet flow mixing Control32 (token) and DMA (data) sources to
// Controller32 must be rejected, unlike a Control32-only token route fanning
// out to both Controller32 and DMA.
module @mixed_control32_and_dma_sources_to_controller32 {
  aie.device(npu3_1col) {
    %shim = aie.tile(0, 0)
    %core = aie.tile(0, 2)
    // expected-error@+1 {{'aie.packet_flow' op mixes task-complete token and data traffic in one packet flow}}
    aie.packet_flow(6) {
      aie.packet_source<%core, Control32 : 0>
      aie.packet_source<%core, DMA : 0>
      aie.packet_dest<%shim, Controller32 : 0>
    }
  }
}

// -----

// A transit-only flow fanning out to both DMATrace (trace) and DMA (data)
// without a Trace source mixes domains.
module @mixed_transit_dmatrace_and_dma_dests {
  aie.device(npu3_1col) {
    %shim = aie.tile(0, 0)
    // expected-error@+1 {{'aie.packet_flow' op mixes trace and data traffic in one packet flow}}
    aie.packet_flow(7) {
      aie.packet_source<%shim, North : 0>
      aie.packet_dest<%shim, DMATrace : 0>
      aie.packet_dest<%shim, DMA : 0>
    } {keep_pkt_header = true}
  }
}

// -----

// The i8 rule mask 255 covers the 5-bit id field, so rule (255, 1) is exact and
// claims id 1 for data traffic.
module @rule_mask_wider_than_id_field {
  aie.device(npu1_1col) {
    %t00 = aie.tile(0, 0)
    %t01 = aie.tile(0, 1)
    %t02 = aie.tile(0, 2)
    %sb02 = aie.switchbox(%t02) {
      %a0 = aie.amsel<0> (0)
      %m0 = aie.masterset(South : 0, %a0)
      aie.packet_rules(DMA : 0) {
        // expected-error@+1 {{'aie.rule' op uses packet id 1 for data traffic, which conflicts with trace traffic}}
        aie.rule(255, 1, %a0)
      }
    }
    // expected-note@+1 {{packet id 1 is already used here for trace traffic}}
    aie.packet_flow(1) {
      aie.packet_source<%t02, Trace : 0>
      aie.packet_dest<%t00, DMA : 1>
    } {keep_pkt_header = true}
  }
}

// -----

// Trace and DMA sources into an unfinished relay mix trace and data traffic.
module @mixed_sources_to_unfinished_relay {
  aie.device(npu1_1col) {
    %t00 = aie.tile(0, 0)
    %t01 = aie.tile(0, 1)
    %t02 = aie.tile(0, 2)
    // expected-error@+1 {{'aie.packet_flow' op mixes trace and data traffic in one packet flow}}
    aie.packet_flow(5) {
      aie.packet_source<%t02, Trace : 0>
      aie.packet_source<%t02, DMA : 0>
      aie.packet_dest<%t02, South : 0>
    } {keep_pkt_header = true}
  }
}

// -----

// The diagnostic names all three mixed domains.
module @mixes_three_domains {
  aie.device(npu3_1col) {
    %shim = aie.tile(0, 0)
    %core = aie.tile(0, 2)
    // expected-error@+1 {{'aie.packet_flow' op mixes task-complete token, trace and data traffic in one packet flow}}
    aie.packet_flow(4) {
      aie.packet_source<%core, Control32 : 0>
      aie.packet_source<%core, DMA : 0>
      aie.packet_dest<%shim, Controller32 : 0>
      aie.packet_dest<%shim, DMATrace : 0>
    } {keep_pkt_header = true}
  }
}
