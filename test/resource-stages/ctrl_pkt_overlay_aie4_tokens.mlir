//===- ctrl_pkt_overlay_aie4_tokens.mlir -----------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --split-input-file --pass-pipeline='builtin.module(aie-resource-stages{generate-ctrl-pkt-overlay=true})' %s | FileCheck %s
// RUN: aie-opt --split-input-file --pass-pipeline='builtin.module(aie-resource-stages{load-pdi-to-ctrl-pkt=true})' %s | FileCheck %s
// RUN: aie-opt --split-input-file --verify-diagnostics --pass-pipeline='builtin.module(aie-resource-stages{load-pdi-to-ctrl-pkt=true})' %S/ctrl_pkt_overlay_aie4_tokens_invalid.mlir

// The configuring overlay owns Controller32:0 of column 0's shim, so it routes
// every task-complete token there itself, under the tile's controller id: from
// the covered shims, column 0's shim and every token-issuing tile. Imported,
// those rules are the tiles' own control traffic: the token pass accepts their
// controller ids and adds no second route. Without cores there is no
// multicast.

// CHECK-LABEL: aie.device(npu3_1col) @shim
// CHECK-NOT: aie.ctrl_pkt_multicast
// CHECK: aie.tile(0, 0) {{.*}}controller_id = #aie.packet_info<pkt_id = [[ID:[0-9]+]]>
// CHECK-NOT: aie.packet_flow
// CHECK: aie.switchbox(%{{.*}}tile_0_0)
// CHECK-DAG: aie.packet_rules(Control32 : 0) {
// CHECK-DAG: aie.packet_rules(Control32 : 1) {
// CHECK-DAG: aie.rule(31, [[ID]], %{{.*}}) {aie.is_ctrl_pkt_overlay}
// CHECK-NOT: aie.packet_flow
// CHECK-LABEL: aie.device(npu3_1col) @ctrl_pkt_overlay
// CHECK-NOT: aie.ctrl_pkt_multicast
// CHECK: } {aie.is_ctrl_pkt_overlay}

module {
  aie.device(npu3_1col) @shim {
    %shim = aie.tile(0, 0)
    %core = aie.tile(0, 2)
    %core3 = aie.tile(0, 3)
    %buf = aie.buffer(%core) {sym_name = "buf"} : memref<16xi32>
    aie.mem(%core) {
      %0 = aie.dma_start(MM2S, 0, ^bb1, ^bb2)
    ^bb1:
      aie.dma_bd(%buf : memref<16xi32> offset = 0 len = 16)
      aie.next_bd ^bb2
    ^bb2:
      aie.end
    }
    aie.flow(%core, DMA : 0, %shim, DMA : 0)
    aie.shim_dma_allocation @out (%shim, S2MM, 0)
    aie.runtime_sequence @run(%out: memref<16xi32>) {
      aiex.npu.dma_memcpy_nd(%out[0, 0, 0, 0][1, 1, 1, 16][0, 0, 0, 1]) {id = 0 : i64, issue_token = true, metadata = @out} : memref<16xi32>
      aiex.npu.dma_wait {symbol = @out}
    }
  }
}

// -----

// An application outside column 0 still sends its tokens to column 0's
// controller, so the overlay routes column 0's shim too.

// CHECK-LABEL: aie.device(npu3_2col) @column1
// CHECK-NOT: aie.packet_flow
// CHECK: aie.switchbox(%{{.*}}tile_0_0)
// CHECK: aie.masterset(Controller32 : 0
// CHECK-NOT: aie.packet_flow
// CHECK-LABEL: aie.device(npu3_2col) @ctrl_pkt_overlay

module {
  aie.device(npu3_2col) @column1 {
    %shim = aie.tile(1, 0)
    %core = aie.tile(1, 2)
    %buf = aie.buffer(%core) {sym_name = "buf"} : memref<16xi32>
    aie.mem(%core) {
      %0 = aie.dma_start(MM2S, 0, ^bb1, ^bb2)
    ^bb1:
      aie.dma_bd(%buf : memref<16xi32> offset = 0 len = 16)
      aie.next_bd ^bb2
    ^bb2:
      aie.end
    }
    aie.flow(%core, DMA : 0, %shim, DMA : 0)
    aie.shim_dma_allocation @out (%shim, S2MM, 0)
    aie.runtime_sequence @run(%out: memref<16xi32>) {
      aiex.npu.dma_memcpy_nd(%out[0, 0, 0, 0][1, 1, 1, 16][0, 0, 0, 1]) {id = 0 : i64, issue_token = true, metadata = @out} : memref<16xi32>
      aiex.npu.dma_wait {symbol = @out}
    }
  }
}

// -----

// A memtile's tokens go through the overlay as well.

// CHECK-LABEL: aie.device(npu3_1col) @memtile
// CHECK: aie.tile(0, 1) {{.*}}controller_id = #aie.packet_info<pkt_id = [[MID:[0-9]+]]>
// CHECK-NOT: aie.packet_flow
// CHECK: aie.switchbox(%{{.*}}tile_0_1)
// CHECK: aie.packet_rules(Control32 : 0) {
// CHECK-NEXT: aie.rule(31, [[MID]], %{{.*}}) {aie.is_ctrl_pkt_overlay}
// CHECK-NOT: aie.packet_flow
// CHECK-LABEL: aie.device(npu3_1col) @ctrl_pkt_overlay

module {
  aie.device(npu3_1col) @memtile {
    %shim = aie.tile(0, 0)
    %mem = aie.tile(0, 1)
    %buf = aie.buffer(%mem) {sym_name = "mbuf"} : memref<16xi32>
    aie.flow(%mem, DMA : 0, %shim, DMA : 0)
    aie.shim_dma_allocation @out (%shim, S2MM, 0)
    aie.runtime_sequence @run(%b: memref<16xi32>) {
      %t = aiex.dma_configure_task(%mem, MM2S, 0) {
        aie.dma_bd(%buf : memref<16xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t)
      aiex.dma_await_task(%t)
    }
  }
}

// -----

// Column 2's tokens reach column 0's controller through column 1's shim. Once
// imported, that shim is the application's too, so the overlay routes its
// tokens as well and the application gets no route of its own to the
// controller the overlay holds.

// CHECK-LABEL: aie.device(npu3) @column2
// CHECK: aie.tile(1, 0) {controller_id = #aie.packet_info<pkt_id = [[ID1:[0-9]+]]>}
// CHECK-NOT: aie.packet_flow
// CHECK: aie.switchbox(%{{.*}}tile_1_0)
// CHECK-DAG: aie.packet_rules(Control32 : 0) {
// CHECK-DAG: aie.packet_rules(Control32 : 1) {
// CHECK-DAG: aie.rule(31, [[ID1]], %{{.*}}) {aie.is_ctrl_pkt_overlay}
// CHECK: } {aie.is_ctrl_pkt_overlay}
// CHECK: aie.switchbox(%{{.*}}tile_0_0)
// CHECK: aie.masterset(Controller32 : 0
// CHECK-NOT: aie.packet_flow
// CHECK-LABEL: aie.device(npu3) @ctrl_pkt_overlay

module {
  aie.device(npu3) @column2 {
    %shim = aie.tile(2, 0)
    %core = aie.tile(2, 2)
    %buf = aie.buffer(%core) {sym_name = "buf"} : memref<16xi32>
    aie.mem(%core) {
      %0 = aie.dma_start(MM2S, 0, ^bb1, ^bb2)
    ^bb1:
      aie.dma_bd(%buf : memref<16xi32> offset = 0 len = 16)
      aie.next_bd ^bb2
    ^bb2:
      aie.end
    }
    aie.flow(%core, DMA : 0, %shim, DMA : 0)
    aie.shim_dma_allocation @out (%shim, S2MM, 0)
    aie.runtime_sequence @run(%out: memref<16xi32>) {
      aiex.npu.dma_memcpy_nd(%out[0, 0, 0, 0][1, 1, 1, 16][0, 0, 0, 1]) {id = 0 : i64, issue_token = true, metadata = @out} : memref<16xi32>
      aiex.npu.dma_wait {symbol = @out}
    }
  }
}

// -----

// Configurations share one overlay, so column 1's shim joins the column 0
// configuration as well, and the overlay routes its tokens for both.

// CHECK-LABEL: aie.device(npu3) @config0
// CHECK: aie.tile(1, 0) {controller_id = #aie.packet_info<pkt_id = [[ID1:[0-9]+]]>}
// CHECK-NOT: aie.packet_flow
// CHECK: aie.switchbox(%{{.*}}tile_1_0)
// CHECK-DAG: aie.packet_rules(Control32 : 0) {
// CHECK-DAG: aie.packet_rules(Control32 : 1) {
// CHECK-DAG: aie.rule(31, [[ID1]], %{{.*}}) {aie.is_ctrl_pkt_overlay}
// CHECK: } {aie.is_ctrl_pkt_overlay}
// CHECK-NOT: aie.packet_flow
// CHECK-LABEL: aie.device(npu3) @config2
// CHECK: aie.tile(1, 0) {controller_id = #aie.packet_info<pkt_id = [[ID1]]>}
// CHECK-NOT: aie.packet_flow
// CHECK-LABEL: aie.device(npu3) @ctrl_pkt_overlay

module {
  aie.device(npu3) @config0 {
    %shim = aie.tile(0, 0)
    %core = aie.tile(0, 2)
    aie.core(%core) {
      aie.end
    }
  }
  aie.device(npu3) @config2 {
    %shim = aie.tile(2, 0)
    %core = aie.tile(2, 2)
    aie.core(%core) {
      aie.end
    }
  }
}
