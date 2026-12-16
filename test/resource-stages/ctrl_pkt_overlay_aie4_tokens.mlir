//===- ctrl_pkt_overlay_aie4_tokens.mlir -----------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --pass-pipeline='builtin.module(aie-resource-stages{generate-ctrl-pkt-overlay=true})' %s | FileCheck %s
// RUN: aie-opt --pass-pipeline='builtin.module(aie-resource-stages{load-pdi-to-ctrl-pkt=true})' %s | FileCheck %s

// The configuring overlay routes the shim's own TileControl and its Control32
// task-complete tokens under the shim's controller id. Imported, those rules
// are the shim's own control traffic: the token pass accepts the shim's
// controller id and adds no second route from its Control32 ports.

// CHECK-LABEL: aie.device(npu3_1col) @app
// CHECK: aie.tile(0, 0) {{.*}}controller_id = #aie.packet_info<pkt_id = [[ID:[0-9]+]]>
// CHECK-NOT: aie.packet_flow
// CHECK: aie.switchbox(%{{.*}}tile_0_0)
// CHECK-DAG: aie.packet_rules(Control32 : 0) {
// CHECK-DAG: aie.packet_rules(Control32 : 1) {
// CHECK-DAG: aie.rule(31, [[ID]], %{{.*}}) {aie.is_ctrl_pkt_overlay}
// CHECK-NOT: aie.packet_flow
// CHECK-LABEL: aie.device(npu3_1col) @ctrl_pkt_overlay

module {
  aie.device(npu3_1col) @app {
    %shim = aie.tile(0, 0)
    %core = aie.tile(0, 2)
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
