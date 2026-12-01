//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//

// RUN: aie-opt --split-input-file --aie-expand-load-pdi='ctrl-pkt=true teardown=true' \
// RUN:         --aie-substitute-shim-dma-allocations \
// RUN:         --aie-assign-runtime-sequence-bd-ids='warn-unsafe-bd-reuse=true warn-unreleased-transfers=false' \
// RUN:         --verify-diagnostics %s | FileCheck %s

// Control packets configure @two over the overlay's PDI, tear it down and
// configure @three, with no load between. @three's static mem tile program
// takes BD ids 0 and 1 on (0, 1), so the task after it takes 2, as it does
// after a real load of @three (load-pdi-static-bds.mlir).

// CHECK-LABEL: aie.runtime_sequence
// CHECK: aie.dma_bd({{.*}} offset = 32 len = 16) {bd_id = 0 : i32}
// CHECK: aie.dma_bd({{.*}} offset = 48 len = 16) {bd_id = 2 : i32}
module {
  aie.device(npu2_1col) @ctrl_pkt_overlay {
    %t = aie.tile(0, 0)
    %m = aie.tile(0, 1)
    aie.switchbox(%m) {
      aie.connect<South : 0, TileControl : 0>
    }
  }
  aie.device(npu2_1col) @two {
    %t = aie.tile(0, 0)
    %m = aie.tile(0, 1)
  } {overlay = @ctrl_pkt_overlay}
  aie.device(npu2_1col) @three {
    %t = aie.tile(0, 0)
    %m = aie.tile(0, 1)
    %buf = aie.buffer(%m) {address = 0 : i32, sym_name = "pool"} : memref<64xi32>
    %dma = aie.memtile_dma(%m) {
      %s = aie.dma_start(S2MM, 0, ^bd0, ^end)
    ^bd0:
      aie.dma_bd(%buf : memref<64xi32> offset = 0 len = 16) {bd_id = 0 : i32, next_bd_id = 1 : i32}
      aie.next_bd ^bd1
    ^bd1:
      aie.dma_bd(%buf : memref<64xi32> offset = 16 len = 16) {bd_id = 1 : i32}
      aie.next_bd ^end
    ^end:
      aie.end
    }
  } {overlay = @ctrl_pkt_overlay}
  aie.device(npu2_1col) @main {
    %t = aie.tile(0, 0)
    %m = aie.tile(0, 1)
    %buf = aie.buffer(%m) {address = 0 : i32} : memref<64xi32>
    aie.runtime_sequence(%a: memref<16xi32>) {
      aiex.npu.load_pdi {device_ref = @two}
      %0 = aiex.dma_configure_task(%m, MM2S, 0) {
        aie.dma_bd(%buf : memref<64xi32> offset = 32 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%0)
      aiex.dma_await_task(%0)
      aiex.dma_free_task(%0)
      aiex.npu.load_pdi {device_ref = @three}
      %1 = aiex.dma_configure_task(%m, MM2S, 0) {
        aie.dma_bd(%buf : memref<64xi32> offset = 48 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%1)
      aiex.dma_await_task(%1)
      aiex.dma_free_task(%1)
    }
  } {overlay = @ctrl_pkt_overlay}
}

// -----

// A task still running on (0, 1) holds BD id 0 when control packets configure
// @three, whose static program takes it: both the transfer in flight and the
// id it holds warn.
module {
  aie.device(npu2_1col) @ctrl_pkt_overlay {
    %t = aie.tile(0, 0)
    %m = aie.tile(0, 1)
    aie.switchbox(%m) {
      aie.connect<South : 0, TileControl : 0>
    }
  }
  aie.device(npu2_1col) @two {
    %t = aie.tile(0, 0)
    %m = aie.tile(0, 1)
  } {overlay = @ctrl_pkt_overlay}
  aie.device(npu2_1col) @three {
    %t = aie.tile(0, 0)
    %m = aie.tile(0, 1)
    %buf = aie.buffer(%m) {address = 0 : i32, sym_name = "pool"} : memref<64xi32>
    %dma = aie.memtile_dma(%m) {
      %s = aie.dma_start(S2MM, 0, ^bd0, ^end)
    ^bd0:
      aie.dma_bd(%buf : memref<64xi32> offset = 0 len = 16) {bd_id = 0 : i32}
      aie.next_bd ^end
    ^end:
      aie.end
    }
  } {overlay = @ctrl_pkt_overlay}
  aie.device(npu2_1col) @main {
    %t = aie.tile(0, 0)
    %m = aie.tile(0, 1)
    %buf = aie.buffer(%m) {address = 0 : i32} : memref<64xi32>
    aie.runtime_sequence(%a: memref<16xi32>) {
      aiex.npu.load_pdi {device_ref = @two}
      // expected-note @+2 {{unfinished transfer (1 pending)}}
      // expected-note @+1 {{the transfer is configured here}}
      %0 = aiex.dma_configure_task(%m, MM2S, 0) {
        aie.dma_bd(%buf : memref<64xi32> offset = 32 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%0)
      // expected-warning @+2 {{configures a device while runtime DMA transfers may still be in flight}}
      // expected-warning @+1 {{whose static DMAs take buffer descriptor ID 0 on tile (0,1), which a transfer not known to be finished holds}}
      aiex.npu.load_pdi {device_ref = @three}
      aiex.dma_await_task(%0)
    }
  } {overlay = @ctrl_pkt_overlay}
}

// -----

// A task freed with no completion guarantee may still be running when the
// control packets reprogram its BD for @three's static program, and warns.
module {
  aie.device(npu2_1col) @ctrl_pkt_overlay {
    %t = aie.tile(0, 0)
    %m = aie.tile(0, 1)
    aie.switchbox(%m) {
      aie.connect<South : 0, TileControl : 0>
    }
  }
  aie.device(npu2_1col) @two {
    %t = aie.tile(0, 0)
    %m = aie.tile(0, 1)
  } {overlay = @ctrl_pkt_overlay}
  aie.device(npu2_1col) @three {
    %t = aie.tile(0, 0)
    %m = aie.tile(0, 1)
    %buf = aie.buffer(%m) {address = 0 : i32, sym_name = "pool"} : memref<64xi32>
    %dma = aie.memtile_dma(%m) {
      %s = aie.dma_start(S2MM, 0, ^bd0, ^end)
    ^bd0:
      aie.dma_bd(%buf : memref<64xi32> offset = 0 len = 16) {bd_id = 0 : i32}
      aie.next_bd ^end
    ^end:
      aie.end
    }
  } {overlay = @ctrl_pkt_overlay}
  aie.device(npu2_1col) @main {
    %t = aie.tile(0, 0)
    %m = aie.tile(0, 1)
    %buf = aie.buffer(%m) {address = 0 : i32} : memref<64xi32>
    aie.runtime_sequence(%a: memref<16xi32>) {
      aiex.npu.load_pdi {device_ref = @two}
      // expected-note @+1 {{unfinished transfer (1 pending)}}
      %0 = aiex.dma_configure_task(%m, MM2S, 0) {
        aie.dma_bd(%buf : memref<64xi32> offset = 32 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%0)
      aiex.dma_free_task(%0)
      // expected-warning @+1 {{configures a device while runtime DMA transfers may still be in flight}}
      aiex.npu.load_pdi {device_ref = @three}
    }
  } {overlay = @ctrl_pkt_overlay}
}

// -----

// A reset before the configuration does not drain @three's static program,
// which starts with it and loops on (0, 1) MM2S 0.
module {
  aie.device(npu2_1col) @ctrl_pkt_overlay {
    %t = aie.tile(0, 0)
    %m = aie.tile(0, 1)
    aie.switchbox(%m) {
      aie.connect<South : 0, TileControl : 0>
    }
  }
  aie.device(npu2_1col) @two {
    %t = aie.tile(0, 0)
    %m = aie.tile(0, 1)
  } {overlay = @ctrl_pkt_overlay}
  aie.device(npu2_1col) @three {
    %t = aie.tile(0, 0)
    %m = aie.tile(0, 1)
    %buf = aie.buffer(%m) {address = 0 : i32, sym_name = "pool"} : memref<64xi32>
    %dma = aie.memtile_dma(%m) {
      // expected-note @+1 {{the program starts here}}
      %s = aie.dma_start(MM2S, 0, ^bd0, ^end)
    ^bd0:
      aie.dma_bd(%buf : memref<64xi32> offset = 0 len = 16) {bd_id = 0 : i32, next_bd_id = 0 : i32}
      aie.next_bd ^bd0
    ^end:
      aie.end
    }
  } {overlay = @ctrl_pkt_overlay}
  aie.device(npu2_1col) @main {
    %t = aie.tile(0, 0)
    %m = aie.tile(0, 1)
    %buf = aie.buffer(%m) {address = 0 : i32} : memref<64xi32>
    aie.runtime_sequence(%a: memref<16xi32>) {
      aiex.npu.load_pdi {device_ref = @two}
      aiex.dma_channel_reset(%m, MM2S, 0)
      aiex.npu.load_pdi {device_ref = @three}
      %0 = aiex.dma_configure_task(%m, MM2S, 0) {
        aie.dma_bd(%buf : memref<64xi32> offset = 32 len = 16)
        aie.end
      } {issue_token = true}
      // expected-error @+1 {{starts a task on a channel whose static DMA program loops forever}}
      aiex.dma_start_task(%0)
      aiex.dma_await_task(%0)
    }
  } {overlay = @ctrl_pkt_overlay}
}
