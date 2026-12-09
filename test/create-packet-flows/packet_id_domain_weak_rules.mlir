//===- packet_id_domain_weak_rules.mlir -------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-create-pathfinder-flows -split-input-file %s | FileCheck %s

// A masked rule matches ids its source may never send, so it claims none of
// them, and routed designs that use such rules route again.

// A masked Data rule on DMA : 0 matching ids 0..3 does not clash with trace
// id 1 on the Trace port.
// CHECK-LABEL: module @masked_dma_rule_and_trace_ok
module @masked_dma_rule_and_trace_ok {
  aie.device(npu1_1col) {
    %t00 = aie.tile(0, 0)
    %t01 = aie.tile(0, 1)
    %t02 = aie.tile(0, 2)
    %sb02 = aie.switchbox(%t02) {
      %a0 = aie.amsel<0> (0)
      %a1 = aie.amsel<1> (0)
      %m0 = aie.masterset(South : 0, %a0)
      %m1 = aie.masterset(South : 1, %a1)
      aie.packet_rules(DMA : 0) {
        aie.rule(28, 0, %a0)
      }
      aie.packet_rules(Trace : 0) {
        aie.rule(31, 1, %a1)
      }
    }
  }
}

// -----

// A catch-all rule to DMATrace on a transit port does not claim Trace for
// every id: data flow 6 never reaches it.
// CHECK-LABEL: module @catch_all_dmatrace_rule_ok
module @catch_all_dmatrace_rule_ok {
  aie.device(npu3_1col) {
    %shim = aie.tile(0, 0)
    %mem = aie.tile(0, 1)
    %c2 = aie.tile(0, 2)
    %c3 = aie.tile(0, 3)
    %sb = aie.switchbox(%shim) {
      %a0 = aie.amsel<0> (0)
      %a1 = aie.amsel<1> (0)
      %m0 = aie.masterset(DMA : 0, %a0)
      %m1 = aie.masterset(DMATrace : 0, %a1) {keep_pkt_header = true}
      aie.packet_rules(North : 0) {
        aie.rule(31, 5, %a0)
        aie.rule(0, 0, %a1)
      }
    }
    aie.packet_flow(5) {
      aie.packet_source<%mem, DMA : 0>
      aie.packet_dest<%mem, South : 0>
    }
    aie.packet_flow(6) {
      aie.packet_source<%c3, DMA : 0>
      aie.packet_dest<%c2, DMA : 0>
    }
  }
}

// -----

// A controller response (TileControl source) uses the controller-id scheme, so
// a trace flow may reuse id 15.
// CHECK-LABEL: module @controller_response_and_trace_ok
module @controller_response_and_trace_ok {
  aie.device(npu2_1col) {
    %shim = aie.tile(0, 0)
    %core = aie.tile(0, 2)
    aie.packet_flow(15) {
      aie.packet_source<%shim, TileControl : 0>
      aie.packet_dest<%shim, South : 0>
    } {keep_pkt_header = true, priority_route = true}
    aie.packet_flow(15) {
      aie.packet_source<%core, Trace : 0>
      aie.packet_dest<%shim, DMA : 1>
    } {keep_pkt_header = true}
  }
}
