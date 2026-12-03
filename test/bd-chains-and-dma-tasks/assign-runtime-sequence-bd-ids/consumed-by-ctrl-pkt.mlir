//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//

// RUN: aie-opt --split-input-file --aie-expand-load-pdi='ctrl-pkt=true teardown=true' \
// RUN:         --aie-substitute-shim-dma-allocations \
// RUN:         --aie-assign-runtime-sequence-bd-ids='warn-unsafe-bd-reuse=true warn-unreleased-transfers=false' \
// RUN:         --verify-diagnostics %s

// Two configurations loaded as control packets with teardown, as
// materialization leaves them: each one's shim allocations, copied into @main,
// keep the proof of the device that holds them. The array loads only the
// overlay's PDI, then control packets configure @two, tear it down and
// configure @three, with no reset between. Each proof holds where its
// configuration runs, so @three's input reuses the BD @two's input freed once
// its output was awaited, and no reuse warns.
module {
  aie.device(npu2_1col) @ctrl_pkt_overlay {
    %t = aie.tile(0, 0)
  }
  aie.device(npu2_1col) @two {
    %t = aie.tile(0, 0)
  } {overlay = @ctrl_pkt_overlay}
  aie.device(npu2_1col) @three {
    %t = aie.tile(0, 0)
  } {overlay = @ctrl_pkt_overlay}
  aie.device(npu2_1col) @main {
    %t = aie.tile(0, 0)
    aie.shim_dma_allocation @two_in(%t, MM2S, 1) {consumed_by = [#aie.consumed_by<output = @two_out, input_bytes = 1, output_bytes = 1, device = @two>]}
    aie.shim_dma_allocation @two_out(%t, S2MM, 0)
    aie.shim_dma_allocation @three_in(%t, MM2S, 1) {consumed_by = [#aie.consumed_by<output = @three_out, input_bytes = 1, output_bytes = 1, device = @three>]}
    aie.shim_dma_allocation @three_out(%t, S2MM, 0)
    aie.runtime_sequence(%a: memref<16xi32>) {
      aiex.npu.load_pdi {device_ref = @two}
      %0 = aiex.dma_configure_task_for @two_in {
        aie.dma_bd(%a : memref<16xi32> offset = 0 len = 4)
        aie.end
      }
      aiex.dma_start_task(%0)
      %1 = aiex.dma_configure_task_for @two_out {
        aie.dma_bd(%a : memref<16xi32> offset = 0 len = 4)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%1)
      aiex.dma_await_task(%1)
      aiex.dma_free_task(%0)
      aiex.dma_free_task(%1)
      aiex.npu.load_pdi {device_ref = @three}
      %2 = aiex.dma_configure_task_for @three_in {
        aie.dma_bd(%a : memref<16xi32> offset = 4 len = 4)
        aie.end
      }
      aiex.dma_start_task(%2)
      %3 = aiex.dma_configure_task_for @three_out {
        aie.dma_bd(%a : memref<16xi32> offset = 4 len = 4)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%3)
      aiex.dma_await_task(%3)
      aiex.dma_free_task(%2)
      aiex.dma_free_task(%3)
    }
  } {overlay = @ctrl_pkt_overlay}
}

// -----

// The input is freed before its output is awaited, which no proof covers, so
// the reuse in the same configuration still warns.
module {
  aie.device(npu2_1col) @ctrl_pkt_overlay {
    %t = aie.tile(0, 0)
  }
  aie.device(npu2_1col) @two {
    %t = aie.tile(0, 0)
  } {overlay = @ctrl_pkt_overlay}
  aie.device(npu2_1col) @main {
    %t = aie.tile(0, 0)
    aie.shim_dma_allocation @two_in(%t, MM2S, 1) {consumed_by = [#aie.consumed_by<output = @two_out, input_bytes = 1, output_bytes = 1, device = @two>]}
    aie.shim_dma_allocation @two_out(%t, S2MM, 0)
    aie.runtime_sequence(%a: memref<16xi32>) {
      aiex.npu.load_pdi {device_ref = @two}
      %0 = aiex.dma_configure_task_for @two_in {
        aie.dma_bd(%a : memref<16xi32> offset = 0 len = 4)
        aie.end
      }
      aiex.dma_start_task(%0)
      // expected-note@+1 {{released here}}
      aiex.dma_free_task(%0)
      %1 = aiex.dma_configure_task_for @two_in {
        // expected-warning@+2 {{reuses buffer descriptor ID 0}}
      // expected-note@+1 {{no await on it has retired a transfer yet}}
        aie.dma_bd(%a : memref<16xi32> offset = 4 len = 4)
        aie.end
      }
      aiex.dma_start_task(%1)
      %2 = aiex.dma_configure_task_for @two_out {
        aie.dma_bd(%a : memref<16xi32> offset = 0 len = 8)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%2)
      aiex.dma_await_task(%2)
      aiex.dma_free_task(%1)
      aiex.dma_free_task(%2)
    }
  } {overlay = @ctrl_pkt_overlay}
}
