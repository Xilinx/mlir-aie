//===- npu3_column_control_overlay.mlir ------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// Without configuration, the column control overlay only carries
// task-completion-token flows. On AIE4,
// --aie-assign-task-complete-token-routes adds those to the device itself, so
// an AIE4 device with token-issuing shim tiles gets no overlay and is left as it
// is. The same design on npu2, without the AIE4 token flow, still gets one.
// Configuring through the overlay on AIE4 is tested in
// generate_column_control_overlay_aie4.mlir.

// RUN: aie-opt --aie-generate-column-control-overlay %s | FileCheck %s --check-prefix=NPU3
// RUN: sed -e 's/npu3/npu2/' -e '/^    aie.packet_flow/,/^    }$/d' %s | aie-opt --aie-generate-column-control-overlay | FileCheck %s --check-prefix=NPU2

// NPU3-NOT: overlay
// NPU3: aie.device(npu3) {
// NPU3: aie.packet_flow(1) {
// NPU3-NEXT: aie.packet_source<%{{.*}}, Control32 : 0>
// NPU3-NEXT: aie.packet_dest<%{{.*}}, Controller32 : 0>
// NPU3-NOT: overlay

// NPU2: aie.device(npu2) {
// NPU2: } {overlay = @ctrl_pkt_overlay}
// NPU2: aie.device(npu2) @ctrl_pkt_overlay {
// NPU2: aie.packet_source<%{{.*}}, TileControl : 0>

module {
  aie.device(npu3) @main {
    %shim = aie.tile(0, 0) {controller_id = #aie.packet_info<pkt_type = 0, pkt_id = 1>}
    %mem = aie.tile(0, 1)
    aie.objectfifo @in(%shim, {%mem}, 2 : i32) : !aie.objectfifo<memref<1024xi32>>
    aie.objectfifo @out(%mem, {%shim}, 2 : i32) : !aie.objectfifo<memref<1024xi32>>
    aie.objectfifo.link [@in] -> [@out]([] [])
    aie.packet_flow(1) {
      aie.packet_source<%shim, Control32 : 0>
      aie.packet_dest<%shim, Controller32 : 0>
    }
    aie.runtime_sequence(%a: memref<4096xi32>, %c: memref<4096xi32>) {
      %0 = aiex.dma_configure_task_for @in {
        aie.dma_bd(%a : memref<4096xi32> offset = 0 len = 4096 sizes = [1, 1, 1, 4096] strides = [0, 0, 0, 1])
        aie.end
      } {issue_token = true}
      %1 = aiex.dma_configure_task_for @out {
        aie.dma_bd(%c : memref<4096xi32> offset = 0 len = 4096 sizes = [1, 1, 1, 4096] strides = [0, 0, 0, 1])
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%0)
      aiex.dma_start_task(%1)
      aiex.dma_await_task(%0)
      aiex.dma_await_task(%1)
    }
  }
}
