//===- npu3_task_complete_token_routes_bad.mlir ----------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --split-input-file --aie-assign-task-complete-token-routes --verify-diagnostics %s

// The design gives the shim a controller id another flow uses. The id is what
// the shim's DMA channels stamp on their tokens, so it cannot be renumbered.

module {
  aie.device(npu3) {
    // expected-error@+1 {{has controller_id 3, which another packet flow uses}}
    %s0 = aie.tile(0, 0) {controller_id = #aie.packet_info<pkt_id = 3>}
    %m0 = aie.tile(0, 1)
    aie.packet_flow(3) {
      aie.packet_source<%s0, DMA : 0>
      aie.packet_dest<%m0, DMA : 0>
    }
  }
}

// -----

// The design routes the shim's port to the controller with an id other than
// its controller id.

module {
  aie.device(npu3) {
    // expected-error@+1 {{has controller_id 3, but routes its Control32 ports to a controller with packet id 1}}
    %s0 = aie.tile(0, 0) {controller_id = #aie.packet_info<pkt_id = 3>}
    aie.packet_flow(1) {
      aie.packet_source<%s0, Control32 : 0>
      aie.packet_dest<%s0, Controller32 : 0>
    }
  }
}

// -----

// The design routes the shim's two ports to the controller with different ids.

module {
  aie.device(npu3) {
    // expected-error@+1 {{routes its Control32 ports to a controller with different packet ids 1 and 2}}
    %s0 = aie.tile(0, 0)
    aie.packet_flow(1) {
      aie.packet_source<%s0, Control32 : 0>
      aie.packet_dest<%s0, Controller32 : 0>
    }
    aie.packet_flow(2) {
      aie.packet_source<%s0, Control32 : 1>
      aie.packet_dest<%s0, Controller32 : 0>
    }
  }
}

// -----

// The design routes the shim's port to the controller with an id another flow
// from its other port uses. The tile's controller id must be the routed id.

module {
  aie.device(npu3) {
    // expected-error@+1 {{routes its Control32 ports to a controller with packet id 3, which another packet flow uses}}
    %s0 = aie.tile(0, 0)
    %m0 = aie.tile(0, 1)
    aie.packet_flow(3) {
      aie.packet_source<%s0, Control32 : 0>
      aie.packet_dest<%s0, Controller32 : 0>
    }
    aie.packet_flow(3) {
      aie.packet_source<%s0, Control32 : 1>
      aie.packet_dest<%m0, DMA : 0>
    }
  }
}

// -----

// The design routes the shim's ports to the controller with an id a DMA flow
// uses, and gives another shim that id.

module {
  aie.device(npu3) {
    // expected-error@+1 {{routes its Control32 ports to a controller with packet id 3, which another packet flow uses}}
    %s0 = aie.tile(0, 0)
    %s1 = aie.tile(1, 0) {controller_id = #aie.packet_info<pkt_id = 3>}
    %m0 = aie.tile(0, 1)
    aie.packet_flow(3) {
      aie.packet_source<%s0, Control32 : 0>
      aie.packet_dest<%s0, Controller32 : 0>
    }
    aie.packet_flow(3) {
      aie.packet_source<%s0, Control32 : 1>
      aie.packet_dest<%s0, Controller32 : 0>
    }
    aie.packet_flow(3) {
      aie.packet_source<%s1, DMA : 0>
      aie.packet_dest<%m0, DMA : 0>
    }
  }
}
