// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// A control-packet reload streams through the overlay's shim ControlMM2S
// channel, so the reloaded device may not configure that channel itself. Other
// channels stay available.
// RUN: not aie-opt %s --aie-expand-load-pdi="ctrl-pkt=true" 2>&1 | FileCheck %s
// RUN: sed 's/dma_start(ControlMM2S, 0/dma_start(MM2S, 0/' %s | aie-opt --aie-expand-load-pdi="ctrl-pkt=true" > /dev/null
// RUN: sed 's/dma_start(ControlMM2S, 0/dma_start(ControlMM2S, 1/' %s | aie-opt --aie-expand-load-pdi="ctrl-pkt=true" > /dev/null
// CHECK: a control-packet reload cannot configure the shim ControlMM2S channel carrying its configuration packets

module {
  aie.device(npu3_1col) @ctrl_pkt_overlay {
    %t = aie.tile(0, 0)
    aie.switchbox(%t) {
      aie.connect<DMAControl : 0, TileControl : 0> {aie.is_ctrl_pkt_overlay}
    }
  } {aie.is_ctrl_pkt_overlay}
  aie.device(npu3_1col) @design {
    %t = aie.tile(0, 0)
    aie.switchbox(%t) {
      aie.connect<DMAControl : 0, TileControl : 0> {aie.is_ctrl_pkt_overlay}
    }
    %buffer = aie.external_buffer {address = 4096 : i64} : memref<64xi32>
    aie.shim_dma(%t) {
      %c = aie.dma_start(ControlMM2S, 0, ^bd, ^end)
    ^bd:
      aie.dma_bd(%buffer : memref<64xi32> offset = 0 len = 64) {bd_id = 0 : i32}
      aie.next_bd ^bd
    ^end:
      aie.end
    }
  } {overlay = @ctrl_pkt_overlay}
  aie.device(npu3_1col) @main {
    aie.runtime_sequence(%arg0: memref<1xi32>) {
      aiex.npu.load_pdi {device_ref = @design}
    }
  }
}
