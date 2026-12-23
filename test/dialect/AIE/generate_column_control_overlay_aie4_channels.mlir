// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// RUN: aie-opt %s -aie-generate-column-control-overlay="configuration=true" -aie-import-overlay | FileCheck %s
// RUN: sed 's/dma_start(MM2S, 1/dma_start(ControlMM2S, 1/' %s | not aie-opt -aie-generate-column-control-overlay="configuration=true" 2>&1 | FileCheck %s --check-prefix=FULL
// RUN: not aie-opt %s -aie-generate-column-control-overlay="configuration=true adaptive=false" 2>&1 | FileCheck %s --check-prefix=FULL

// The overlay must work for both devices. @a programs control channel 0,
// while @b uses the independent data channel 1. Changing @b to use control
// channel 1 leaves no common channel. Fixed placement can only use 0.
// CHECK-LABEL: aie.device(npu3_1col) @ctrl_pkt_overlay
// CHECK: aie.packet_rules(DMAControl : 1)
// CHECK: aie.shim_dma_allocation @ctrlpkt_col0_mm2s_chan1({{.*}}, ControlMM2S, 1)
// FULL: no available shim ControlMM2S channel in column 0

module {
  aie.device(npu3_1col) @a {
    %s = aie.tile(0, 0)
    %buf = aie.external_buffer : memref<16xi32>
    aie.shim_dma(%s) {
      %c = aie.dma_start(ControlMM2S, 0, ^bd, ^end)
    ^bd:
      aie.dma_bd(%buf : memref<16xi32> offset = 0 len = 16)
      aie.next_bd ^end
    ^end:
      aie.end
    }
  }
  aie.device(npu3_1col) @b {
    %s = aie.tile(0, 0)
    %buf = aie.external_buffer : memref<16xi32>
    aie.shim_dma(%s) {
      %c = aie.dma_start(MM2S, 1, ^bd, ^end)
    ^bd:
      aie.dma_bd(%buf : memref<16xi32> offset = 0 len = 16)
      aie.next_bd ^end
    ^end:
      aie.end
    }
  }
}
