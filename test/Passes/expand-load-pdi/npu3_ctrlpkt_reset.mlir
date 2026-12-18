//===- npu3_ctrlpkt_reset.mlir ---------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// On AIE4 a control-packet reload writes the overlay after a partition reset,
// rather than loading it: the firmware skips the load of the PDI it loaded
// last, and the overlay and a copy of it would share one content-derived PDI
// id. So there is no overlay copy and no trailing load.

// RUN: aie-opt --aie-expand-load-pdi="ctrl-pkt=true" %s | FileCheck %s

// CHECK-NOT: load_pdi
// CHECK-NOT: @ctrl_pkt_overlay_copy
// CHECK-LABEL: aie.runtime_sequence @seq
// CHECK: aiex.npu.write_reset
// CHECK-NEXT: aiex.npu.write_config @ctrl_pkt_overlay
// CHECK-NEXT: aiex.set_device @a
// CHECK: aiex.control_packet
// CHECK: aiex.npu.write_reset
// CHECK-NEXT: aiex.npu.write_config @ctrl_pkt_overlay
// CHECK-NEXT: aiex.set_device @b
// CHECK: aiex.control_packet
// CHECK-NOT: write_reset
// CHECK-NOT: load_pdi
// CHECK: }

module {
  aie.device(npu3_1col) @ctrl_pkt_overlay {
    %core = aie.tile(0, 2)
    aie.switchbox(%core) {
      aie.connect<SouthControl : 0, TileControl : 0> {aie.is_ctrl_pkt_overlay}
    }
  } {aie.is_ctrl_pkt_overlay}
  aie.device(npu3_1col) @a {
    %t = aie.tile(0, 2)
    %l = aie.lock(%t, 0) {init = 1 : i32}
  } {overlay = @ctrl_pkt_overlay}
  aie.device(npu3_1col) @b {
    %t = aie.tile(0, 2)
    %l = aie.lock(%t, 0) {init = 2 : i32}
  } {overlay = @ctrl_pkt_overlay}
  aie.device(npu3_1col) @main {
    aie.runtime_sequence @seq(%arg0: memref<1xi32>) {
      aiex.npu.load_pdi {device_ref = @a}
      aiex.npu.load_pdi {device_ref = @b}
    }
  }
}
