//===- npu3_task_complete_token_routes.mlir --------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --split-input-file --aie-assign-task-complete-token-routes %s | FileCheck %s

// One column: the shim gets the controller id aie-assign-tile-controller-ids
// would give it, and both its Control32 ports route to its own Controller32:0.

// CHECK-LABEL: @one_column
// CHECK: %[[SHIM:.*]] = aie.tile(0, 0) {controller_id = #aie.packet_info<pkt_id = 15>}
// CHECK: %[[MEM:.*]] = aie.tile(0, 1)
// CHECK-NOT: controller_id
// CHECK: aie.packet_flow(15) {
// CHECK-NEXT: aie.packet_source<%[[SHIM]], Control32 : 0>
// CHECK-NEXT: aie.packet_dest<%[[SHIM]], Controller32 : 0>
// CHECK: aie.packet_flow(15) {
// CHECK-NEXT: aie.packet_source<%[[SHIM]], Control32 : 1>
// CHECK-NEXT: aie.packet_dest<%[[SHIM]], Controller32 : 0>
// CHECK-NOT: aie.packet_flow
module @one_column {
  aie.device(npu3) {
    %shim = aie.tile(0, 0)
    %mem = aie.tile(0, 1)
    aie.objectfifo @in(%shim, {%mem}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out(%mem, {%shim}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo.link [@in] -> [@out]([] [])
    aie.runtime_sequence(%a: memref<16xi32>, %b: memref<16xi32>) {
      %0 = aiex.dma_configure_task_for @in {
        aie.dma_bd(%a : memref<16xi32> offset = 0 len = 16)
        aie.end
      }
      %1 = aiex.dma_configure_task_for @out {
        aie.dma_bd(%b : memref<16xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%0)
      aiex.dma_start_task(%1)
      aiex.dma_await_task(%1)
    }
  }
}

// -----

// Three columns: every shim routes to Controller32:0 of the shim in column 0,
// the microcontroller that runs the runtime sequence.

// CHECK-LABEL: @three_columns
// CHECK-DAG: %[[S0:.*]] = aie.tile(0, 0) {controller_id = #aie.packet_info<pkt_id = 15>}
// CHECK-DAG: %[[S1:.*]] = aie.tile(1, 0) {controller_id = #aie.packet_info<pkt_id = 15>}
// CHECK-DAG: %[[S2:.*]] = aie.tile(2, 0) {controller_id = #aie.packet_info<pkt_id = 15>}
// CHECK: aie.packet_source<%[[S0]], Control32 : 0>
// CHECK-NEXT: aie.packet_dest<%[[S0]], Controller32 : 0>
// CHECK: aie.packet_source<%[[S0]], Control32 : 1>
// CHECK-NEXT: aie.packet_dest<%[[S0]], Controller32 : 0>
// CHECK: aie.packet_source<%[[S1]], Control32 : 0>
// CHECK-NEXT: aie.packet_dest<%[[S0]], Controller32 : 0>
// CHECK: aie.packet_source<%[[S1]], Control32 : 1>
// CHECK-NEXT: aie.packet_dest<%[[S0]], Controller32 : 0>
// CHECK: aie.packet_source<%[[S2]], Control32 : 0>
// CHECK-NEXT: aie.packet_dest<%[[S0]], Controller32 : 0>
// CHECK: aie.packet_source<%[[S2]], Control32 : 1>
// CHECK-NEXT: aie.packet_dest<%[[S0]], Controller32 : 0>
// CHECK-NOT: aie.packet_flow
module @three_columns {
  aie.device(npu3) {
    %s0 = aie.tile(0, 0)
    %s1 = aie.tile(1, 0)
    %s2 = aie.tile(2, 0)
    %c0 = aie.tile(0, 2)
    %c1 = aie.tile(1, 2)
    %c2 = aie.tile(2, 2)
    aie.objectfifo @in0(%s0, {%c0}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @in1(%s1, {%c1}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @in2(%s2, {%c2}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
  }
}

// -----

// A design in column 1 alone still reports to the microcontroller of column 0.

// CHECK-LABEL: @second_column_only
// CHECK-DAG: %[[S0:.*]] = aie.tile(0, 0)
// CHECK-DAG: %[[S1:.*]] = aie.tile(1, 0) {controller_id = #aie.packet_info<pkt_id = 15>}
// CHECK: aie.packet_source<%[[S1]], Control32 : 0>
// CHECK-NEXT: aie.packet_dest<%[[S0]], Controller32 : 0>
// CHECK: aie.packet_source<%[[S1]], Control32 : 1>
// CHECK-NEXT: aie.packet_dest<%[[S0]], Controller32 : 0>
// CHECK-NOT: aie.packet_flow
module @second_column_only {
  aie.device(npu3) {
    %s1 = aie.tile(1, 0)
    %m1 = aie.tile(1, 1)
    aie.objectfifo @in(%s1, {%m1}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
  }
}

// -----

// A memtile task and a core tile queue push that ask for a token route the
// tile's own Control32 ports, with the tile's controller id. A core tile has
// one. A controller id the design gives is kept.

// CHECK-LABEL: @memtile_and_core_tokens
// CHECK-DAG: %[[S0:.*]] = aie.tile(0, 0) {controller_id = #aie.packet_info<pkt_id = 3>}
// CHECK-DAG: %[[M0:.*]] = aie.tile(0, 1) {controller_id = #aie.packet_info<pkt_id = 26>}
// CHECK-DAG: %[[C0:.*]] = aie.tile(0, 2) {controller_id = #aie.packet_info<pkt_id = 27>}
// CHECK: aie.packet_flow(3) {
// CHECK-NEXT: aie.packet_source<%[[S0]], Control32 : 0>
// CHECK: aie.packet_flow(3) {
// CHECK-NEXT: aie.packet_source<%[[S0]], Control32 : 1>
// CHECK: aie.packet_flow(26) {
// CHECK-NEXT: aie.packet_source<%[[M0]], Control32 : 0>
// CHECK-NEXT: aie.packet_dest<%[[S0]], Controller32 : 0>
// CHECK: aie.packet_flow(26) {
// CHECK-NEXT: aie.packet_source<%[[M0]], Control32 : 1>
// CHECK-NEXT: aie.packet_dest<%[[S0]], Controller32 : 0>
// CHECK: aie.packet_flow(27) {
// CHECK-NEXT: aie.packet_source<%[[C0]], Control32 : 0>
// CHECK-NEXT: aie.packet_dest<%[[S0]], Controller32 : 0>
// CHECK-NOT: aie.packet_flow
module @memtile_and_core_tokens {
  aie.device(npu3) {
    %s0 = aie.tile(0, 0) {controller_id = #aie.packet_info<pkt_id = 3>}
    %m0 = aie.tile(0, 1)
    %c0 = aie.tile(0, 2)
    %buf = aie.buffer(%m0) : memref<16xi32>
    aie.runtime_sequence() {
      %0 = aiex.dma_configure_task(%m0, MM2S, 0) {
        aie.dma_bd(%buf : memref<16xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%0)
      aiex.dma_await_task(%0)
      %zero = arith.constant 0 : i32
      aiex.npu.push_queue (0, 2, S2MM:0) bd_id %zero repeat %zero {issue_token = true} : i32, i32
    }
  }
}

// -----

// A BD chain started on a memtile with a token routes the memtile's ports.

// CHECK-LABEL: @memtile_bd_chain_token
// CHECK-DAG: %[[S0:.*]] = aie.tile(0, 0) {controller_id = #aie.packet_info<pkt_id = 15>}
// CHECK-DAG: %[[M0:.*]] = aie.tile(0, 1) {controller_id = #aie.packet_info<pkt_id = 26>}
// CHECK: aie.packet_flow(15) {
// CHECK-NEXT: aie.packet_source<%[[S0]], Control32 : 0>
// CHECK: aie.packet_flow(15) {
// CHECK-NEXT: aie.packet_source<%[[S0]], Control32 : 1>
// CHECK: aie.packet_flow(26) {
// CHECK-NEXT: aie.packet_source<%[[M0]], Control32 : 0>
// CHECK-NEXT: aie.packet_dest<%[[S0]], Controller32 : 0>
// CHECK: aie.packet_flow(26) {
// CHECK-NEXT: aie.packet_source<%[[M0]], Control32 : 1>
// CHECK-NEXT: aie.packet_dest<%[[S0]], Controller32 : 0>
// CHECK-NOT: aie.packet_flow
module @memtile_bd_chain_token {
  aie.device(npu3) {
    %s0 = aie.tile(0, 0)
    %m0 = aie.tile(0, 1)
    aie.bd_chain @chain(%buf: memref<16xi32>) {
      aie.end
    }
    aie.runtime_sequence(%a: memref<16xi32>) {
      %t = aiex.dma_start_bd_chain @chain(%a) : (memref<16xi32>) on (%m0, MM2S, 0) {issue_token = true}
      aiex.dma_await_task(%t)
    }
  }
}

// -----

// A Control32 port the design already routes to a Controller32 port is left
// alone; the shim's other port shares the design's id. A shim without a
// route gets both, and so does a shim whose port reaches the controller as a
// circuit.

// CHECK-LABEL: @partly_routed
// CHECK-DAG: %[[S0:.*]] = aie.tile(0, 0) {controller_id = #aie.packet_info<pkt_id = 1>}
// CHECK-DAG: %[[S1:.*]] = aie.tile(1, 0) {controller_id = #aie.packet_info<pkt_id = 15>}
// CHECK-DAG: %[[S2:.*]] = aie.tile(2, 0) {controller_id = #aie.packet_info<pkt_id = 15>}
// CHECK-NOT: controller_id
// CHECK: aie.packet_flow(1) {
// CHECK-NEXT: aie.packet_source<%[[S0]], Control32 : 0>
// CHECK-NEXT: aie.packet_dest<%[[S0]], Controller32 : 0>
// CHECK: aie.flow(%[[S2]], Control32 : 0, %[[S0]], Controller32 : 1)
// CHECK: aie.packet_flow(1) {
// CHECK-NEXT: aie.packet_source<%[[S0]], Control32 : 1>
// CHECK-NEXT: aie.packet_dest<%[[S0]], Controller32 : 0>
// CHECK: aie.packet_flow(15) {
// CHECK-NEXT: aie.packet_source<%[[S1]], Control32 : 0>
// CHECK: aie.packet_flow(15) {
// CHECK-NEXT: aie.packet_source<%[[S1]], Control32 : 1>
// CHECK: aie.packet_flow(15) {
// CHECK-NEXT: aie.packet_source<%[[S2]], Control32 : 1>
// CHECK-NOT: aie.packet_flow
module @partly_routed {
  aie.device(npu3) {
    %s0 = aie.tile(0, 0) {controller_id = #aie.packet_info<pkt_id = 1>}
    %s1 = aie.tile(1, 0)
    %s2 = aie.tile(2, 0)
    aie.packet_flow(1) {
      aie.packet_source<%s0, Control32 : 0>
      aie.packet_dest<%s0, Controller32 : 0>
    }
    aie.flow(%s2, Control32 : 0, %s0, Controller32 : 1)
  }
}

// -----

// The id a shim would get is pinned by another flow: the shims take the lowest
// free id instead, all the same one.

// CHECK-LABEL: @preferred_id_taken
// CHECK-DAG: %[[S0:.*]] = aie.tile(0, 0) {controller_id = #aie.packet_info<pkt_id = 0>}
// CHECK-DAG: %[[S1:.*]] = aie.tile(1, 0) {controller_id = #aie.packet_info<pkt_id = 0>}
// CHECK: aie.packet_flow(15) {
// CHECK-NEXT: aie.packet_source<%{{.*}}, DMA : 0>
// CHECK-COUNT-4: aie.packet_flow(0) {
// CHECK-NOT: aie.packet_flow
module @preferred_id_taken {
  aie.device(npu3) {
    %s0 = aie.tile(0, 0)
    %s1 = aie.tile(1, 0)
    %m0 = aie.tile(0, 1)
    aie.packet_flow(15) {
      aie.packet_source<%s0, DMA : 0>
      aie.packet_dest<%m0, DMA : 0>
    }
  }
}

// -----

// Every id but 15 is taken: the memtile, whose preferred id is taken, shares
// the shim's.

// CHECK-LABEL: @ids_exhausted
// CHECK-DAG: %[[S0:.*]] = aie.tile(0, 0) {controller_id = #aie.packet_info<pkt_id = 15>}
// CHECK-DAG: %[[M0:.*]] = aie.tile(0, 1) {controller_id = #aie.packet_info<pkt_id = 15>}
// CHECK: aie.packet_flow(15) {
// CHECK-NEXT: aie.packet_source<%[[S0]], Control32 : 0>
// CHECK: aie.packet_flow(15) {
// CHECK-NEXT: aie.packet_source<%[[S0]], Control32 : 1>
// CHECK: aie.packet_flow(15) {
// CHECK-NEXT: aie.packet_source<%[[M0]], Control32 : 0>
// CHECK-NEXT: aie.packet_dest<%[[S0]], Controller32 : 0>
// CHECK: aie.packet_flow(15) {
// CHECK-NEXT: aie.packet_source<%[[M0]], Control32 : 1>
// CHECK-NEXT: aie.packet_dest<%[[S0]], Controller32 : 0>
// CHECK-NOT: aie.packet_flow
module @ids_exhausted {
  aie.device(npu3) {
    %s0 = aie.tile(0, 0)
    %m0 = aie.tile(0, 1)
    aie.packet_flow(0) { aie.packet_source<%s0, DMA : 0> aie.packet_dest<%m0, DMA : 0> }
    aie.packet_flow(1) { aie.packet_source<%s0, DMA : 0> aie.packet_dest<%m0, DMA : 0> }
    aie.packet_flow(2) { aie.packet_source<%s0, DMA : 0> aie.packet_dest<%m0, DMA : 0> }
    aie.packet_flow(3) { aie.packet_source<%s0, DMA : 0> aie.packet_dest<%m0, DMA : 0> }
    aie.packet_flow(4) { aie.packet_source<%s0, DMA : 0> aie.packet_dest<%m0, DMA : 0> }
    aie.packet_flow(5) { aie.packet_source<%s0, DMA : 0> aie.packet_dest<%m0, DMA : 0> }
    aie.packet_flow(6) { aie.packet_source<%s0, DMA : 0> aie.packet_dest<%m0, DMA : 0> }
    aie.packet_flow(7) { aie.packet_source<%s0, DMA : 0> aie.packet_dest<%m0, DMA : 0> }
    aie.packet_flow(8) { aie.packet_source<%s0, DMA : 0> aie.packet_dest<%m0, DMA : 0> }
    aie.packet_flow(9) { aie.packet_source<%s0, DMA : 0> aie.packet_dest<%m0, DMA : 0> }
    aie.packet_flow(10) { aie.packet_source<%s0, DMA : 0> aie.packet_dest<%m0, DMA : 0> }
    aie.packet_flow(11) { aie.packet_source<%s0, DMA : 0> aie.packet_dest<%m0, DMA : 0> }
    aie.packet_flow(12) { aie.packet_source<%s0, DMA : 0> aie.packet_dest<%m0, DMA : 0> }
    aie.packet_flow(13) { aie.packet_source<%s0, DMA : 0> aie.packet_dest<%m0, DMA : 0> }
    aie.packet_flow(14) { aie.packet_source<%s0, DMA : 0> aie.packet_dest<%m0, DMA : 0> }
    aie.packet_flow(16) { aie.packet_source<%s0, DMA : 0> aie.packet_dest<%m0, DMA : 0> }
    aie.packet_flow(17) { aie.packet_source<%s0, DMA : 0> aie.packet_dest<%m0, DMA : 0> }
    aie.packet_flow(18) { aie.packet_source<%s0, DMA : 0> aie.packet_dest<%m0, DMA : 0> }
    aie.packet_flow(19) { aie.packet_source<%s0, DMA : 0> aie.packet_dest<%m0, DMA : 0> }
    aie.packet_flow(20) { aie.packet_source<%s0, DMA : 0> aie.packet_dest<%m0, DMA : 0> }
    aie.packet_flow(21) { aie.packet_source<%s0, DMA : 0> aie.packet_dest<%m0, DMA : 0> }
    aie.packet_flow(22) { aie.packet_source<%s0, DMA : 0> aie.packet_dest<%m0, DMA : 0> }
    aie.packet_flow(23) { aie.packet_source<%s0, DMA : 0> aie.packet_dest<%m0, DMA : 0> }
    aie.packet_flow(24) { aie.packet_source<%s0, DMA : 0> aie.packet_dest<%m0, DMA : 0> }
    aie.packet_flow(25) { aie.packet_source<%s0, DMA : 0> aie.packet_dest<%m0, DMA : 0> }
    aie.packet_flow(26) { aie.packet_source<%s0, DMA : 0> aie.packet_dest<%m0, DMA : 0> }
    aie.packet_flow(27) { aie.packet_source<%s0, DMA : 0> aie.packet_dest<%m0, DMA : 0> }
    aie.packet_flow(28) { aie.packet_source<%s0, DMA : 0> aie.packet_dest<%m0, DMA : 0> }
    aie.packet_flow(29) { aie.packet_source<%s0, DMA : 0> aie.packet_dest<%m0, DMA : 0> }
    aie.packet_flow(30) { aie.packet_source<%s0, DMA : 0> aie.packet_dest<%m0, DMA : 0> }
    aie.packet_flow(31) { aie.packet_source<%s0, DMA : 0> aie.packet_dest<%m0, DMA : 0> }
    aie.runtime_sequence() {
      %zero = arith.constant 0 : i32
      aiex.npu.push_queue (0, 1, S2MM:0) bd_id %zero repeat %zero {issue_token = true} : i32, i32
    }
  }
}

// -----

// A flow from a Control32 port to the controller and elsewhere is not a token
// route: the port gets one, with an id of its own.

// CHECK-LABEL: @control_to_controller_and_dma
// CHECK-DAG: %[[S0:.*]] = aie.tile(0, 0) {controller_id = #aie.packet_info<pkt_id = 15>}
// CHECK-DAG: %[[M0:.*]] = aie.tile(0, 1)
// CHECK: aie.packet_flow(3) {
// CHECK-NEXT: aie.packet_source<%[[S0]], Control32 : 0>
// CHECK-NEXT: aie.packet_dest<%[[S0]], Controller32 : 0>
// CHECK-NEXT: aie.packet_dest<%[[M0]], DMA : 0>
// CHECK: aie.packet_flow(15) {
// CHECK-NEXT: aie.packet_source<%[[S0]], Control32 : 0>
// CHECK: aie.packet_flow(15) {
// CHECK-NEXT: aie.packet_source<%[[S0]], Control32 : 1>
// CHECK-NOT: aie.packet_flow
module @control_to_controller_and_dma {
  aie.device(npu3) {
    %s0 = aie.tile(0, 0)
    %m0 = aie.tile(0, 1)
    aie.packet_flow(3) {
      aie.packet_source<%s0, Control32 : 0>
      aie.packet_dest<%s0, Controller32 : 0>
      aie.packet_dest<%m0, DMA : 0>
    }
  }
}

// -----

// A configuration overlay reserves each tile's controller id for that tile's
// control traffic. Its tokens are part of that traffic, so they keep the id the
// overlay gave the tile.

// CHECK-LABEL: @reserved_controller_id
// CHECK: %[[SHIM:.*]] = aie.tile(0, 0) {controller_id = #aie.packet_info<pkt_id = 15>}
// CHECK: aie.packet_flow(15) {
// CHECK-NEXT: aie.packet_source<%[[SHIM]], Control32 : 0>
// CHECK-NEXT: aie.packet_dest<%[[SHIM]], Controller32 : 0>
// CHECK: aie.packet_flow(15) {
// CHECK-NEXT: aie.packet_source<%[[SHIM]], Control32 : 1>
// CHECK-NEXT: aie.packet_dest<%[[SHIM]], Controller32 : 0>
// CHECK-NOT: aie.packet_flow
module @reserved_controller_id {
  aie.device(npu3) {
    %shim = aie.tile(0, 0) {controller_id = #aie.packet_info<pkt_id = 15>}
    %mem = aie.tile(0, 1) {controller_id = #aie.packet_info<pkt_id = 26>}
    aie.objectfifo @out(%mem, {%shim}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.runtime_sequence(%b: memref<16xi32>) {
      %0 = aiex.dma_configure_task_for @out {
        aie.dma_bd(%b : memref<16xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%0)
      aiex.dma_await_task(%0)
    }
  } {aie.reserve_controller_packet_ids}
}

// -----

// The same with no controller id yet: the tile takes the one reserved for it.

// CHECK-LABEL: @reserved_preferred_id
// CHECK: %[[SHIM:.*]] = aie.tile(0, 0) {controller_id = #aie.packet_info<pkt_id = 15>}
// CHECK: aie.packet_flow(15) {
// CHECK-NEXT: aie.packet_source<%[[SHIM]], Control32 : 0>
// CHECK: aie.packet_flow(15) {
// CHECK-NEXT: aie.packet_source<%[[SHIM]], Control32 : 1>
// CHECK-NOT: aie.packet_flow
module @reserved_preferred_id {
  aie.device(npu3) {
    %shim = aie.tile(0, 0)
    %mem = aie.tile(0, 1)
    aie.objectfifo @out(%mem, {%shim}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.runtime_sequence(%b: memref<16xi32>) {
      %0 = aiex.dma_configure_task_for @out {
        aie.dma_bd(%b : memref<16xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%0)
      aiex.dma_await_task(%0)
    }
  } {aie.reserve_controller_packet_ids}
}

// -----

// A control-packet overlay is left alone.

// CHECK-LABEL: @overlay
// CHECK: aie.tile(0, 0)
// CHECK-NOT: controller_id
// CHECK-NOT: aie.packet_flow
module @overlay {
  aie.device(npu3) {
    %s0 = aie.tile(0, 0)
  } {aie.is_ctrl_pkt_overlay}
}

// -----

// Other targets are left alone.

// CHECK-LABEL: @npu2
// CHECK: aie.tile(0, 0)
// CHECK-NOT: controller_id
// CHECK-NOT: aie.packet_flow
module @npu2 {
  aie.device(npu2) {
    %s0 = aie.tile(0, 0)
    %m0 = aie.tile(0, 1)
    aie.objectfifo @in(%s0, {%m0}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.runtime_sequence(%a: memref<16xi32>) {
      %0 = aiex.dma_configure_task_for @in {
        aie.dma_bd(%a : memref<16xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%0)
      aiex.dma_await_task(%0)
    }
  }
}
