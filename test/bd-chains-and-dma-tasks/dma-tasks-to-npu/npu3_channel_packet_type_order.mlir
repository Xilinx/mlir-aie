//===- npu3_channel_packet_type_order.mlir ---------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// On AIE4 memtiles and shims the packet type is a setting of the MM2S channel,
// applied to a transfer's packet headers when it starts. It is written just
// before each start's queue push, only when it changes, and changing it while
// an earlier transfer on the channel may not have finished is an error.

// RUN: aie-opt --split-input-file --verify-diagnostics --aie-dma-tasks-to-npu %s | FileCheck %s

// Configuring both tasks before starting either: BD 0 would run with type 4.
aie.device(npu3) {
  %mem = aie.tile(1, 1)
  %buf = aie.buffer(%mem) {address = 0 : i32} : memref<64xi32>
  aie.runtime_sequence @configure_both_then_start() {
    %0 = aiex.dma_configure_task(%mem, MM2S, 2) {
      aie.dma_bd(%buf : memref<64xi32> offset = 0 len = 32) {bd_id = 0 : i32, packet = #aie.packet_info<pkt_type = 3, pkt_id = 5>}
      aie.end
    }
    %1 = aiex.dma_configure_task(%mem, MM2S, 2) {
      aie.dma_bd(%buf : memref<64xi32> offset = 32 len = 32) {bd_id = 1 : i32, packet = #aie.packet_info<pkt_type = 4, pkt_id = 5>}
      aie.end
    }
    // expected-note@+1 {{earlier transfer here}}
    aiex.dma_start_task(%0)
    // expected-error@+1 {{sets the packet type of tile (1, 1) MM2S channel 2 to 4 while an earlier transfer on that channel with packet type 3 may not have finished}}
    aiex.dma_start_task(%1)
  }
}

// -----

// Started, but not awaited, before the next configure.
aie.device(npu3) {
  %mem = aie.tile(1, 1)
  %buf = aie.buffer(%mem) {address = 0 : i32} : memref<64xi32>
  aie.runtime_sequence @interleaved_no_await() {
    %0 = aiex.dma_configure_task(%mem, MM2S, 2) {
      aie.dma_bd(%buf : memref<64xi32> offset = 0 len = 32) {bd_id = 0 : i32, packet = #aie.packet_info<pkt_type = 3, pkt_id = 5>}
      aie.end
    } {issue_token = true}
    // expected-note@+1 {{earlier transfer here}}
    aiex.dma_start_task(%0)
    %1 = aiex.dma_configure_task(%mem, MM2S, 2) {
      aie.dma_bd(%buf : memref<64xi32> offset = 32 len = 32) {bd_id = 1 : i32, packet = #aie.packet_info<pkt_type = 4, pkt_id = 5>}
      aie.end
    }
    // expected-error@+1 {{to 4 while an earlier transfer on that channel with packet type 3 may not have finished}}
    aiex.dma_start_task(%1)
    aiex.dma_await_task(%0)
  }
}

// -----

// Awaiting the first task first makes the change safe; each type is written
// just before its own push.
// CHECK-LABEL: @await_between
// CHECK: aiex.npu.writebd {bd_id = 0 : i32
// CHECK: %[[R3:.*]] = arith.constant 40560 : i32
// CHECK-NEXT: %[[V3:.*]] = arith.constant 12 : i32
// CHECK-NEXT: arith.constant
// CHECK-NEXT: aiex.npu.maskwrite32(%[[R3]], %[[V3]], %{{.*}}) {column = 1 : i32, row = 1 : i32}
// CHECK-NEXT: arith.constant
// CHECK-NEXT: arith.constant
// CHECK-NEXT: aiex.npu.push_queue(1, 1, MM2S : 2)
// CHECK: aiex.npu.sync
// CHECK: aiex.npu.writebd {bd_id = 1 : i32
// CHECK: %[[R4:.*]] = arith.constant 40560 : i32
// CHECK-NEXT: %[[V4:.*]] = arith.constant 16 : i32
// CHECK-NEXT: arith.constant
// CHECK-NEXT: aiex.npu.maskwrite32(%[[R4]], %[[V4]], %{{.*}}) {column = 1 : i32, row = 1 : i32}
// CHECK-NEXT: arith.constant
// CHECK-NEXT: arith.constant
// CHECK-NEXT: aiex.npu.push_queue(1, 1, MM2S : 2)
aie.device(npu3) {
  %mem = aie.tile(1, 1)
  %buf = aie.buffer(%mem) {address = 0 : i32} : memref<64xi32>
  aie.runtime_sequence @await_between() {
    %0 = aiex.dma_configure_task(%mem, MM2S, 2) {
      aie.dma_bd(%buf : memref<64xi32> offset = 0 len = 32) {bd_id = 0 : i32, packet = #aie.packet_info<pkt_type = 3, pkt_id = 5>}
      aie.end
    } {issue_token = true}
    aiex.dma_start_task(%0)
    aiex.dma_await_task(%0)
    %1 = aiex.dma_configure_task(%mem, MM2S, 2) {
      aie.dma_bd(%buf : memref<64xi32> offset = 32 len = 32) {bd_id = 1 : i32, packet = #aie.packet_info<pkt_type = 4, pkt_id = 5>}
      aie.end
    }
    aiex.dma_start_task(%1)
  }
}

// -----

// The same type twice needs one write and no await.
// CHECK-LABEL: @same_type
// CHECK: aiex.npu.maskwrite32({{.*}}) {column = 1 : i32, row = 1 : i32}
// CHECK-NOT: aiex.npu.maskwrite32({{.*}}) {column = 1 : i32, row = 1 : i32}
// CHECK: aiex.npu.push_queue(1, 1, MM2S : 2)
// CHECK-NOT: aiex.npu.maskwrite32({{.*}}) {column = 1 : i32, row = 1 : i32}
// CHECK: aiex.npu.push_queue(1, 1, MM2S : 2)
aie.device(npu3) {
  %mem = aie.tile(1, 1)
  %buf = aie.buffer(%mem) {address = 0 : i32} : memref<64xi32>
  aie.runtime_sequence @same_type() {
    %0 = aiex.dma_configure_task(%mem, MM2S, 2) {
      aie.dma_bd(%buf : memref<64xi32> offset = 0 len = 32) {bd_id = 0 : i32, packet = #aie.packet_info<pkt_type = 3, pkt_id = 5>}
      aie.end
    }
    %1 = aiex.dma_configure_task(%mem, MM2S, 2) {
      aie.dma_bd(%buf : memref<64xi32> offset = 32 len = 32) {bd_id = 1 : i32, packet = #aie.packet_info<pkt_type = 3, pkt_id = 6>}
      aie.end
    }
    aiex.dma_start_task(%0)
    aiex.dma_start_task(%1)
  }
}

// -----

// A transfer still queued when a loop starts.
aie.device(npu3) {
  %mem = aie.tile(1, 1)
  %buf = aie.buffer(%mem) {address = 0 : i32} : memref<64xi32>
  aie.runtime_sequence @into_loop() {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %0 = aiex.dma_configure_task(%mem, MM2S, 2) {
      aie.dma_bd(%buf : memref<64xi32> offset = 0 len = 32) {bd_id = 0 : i32, packet = #aie.packet_info<pkt_type = 3, pkt_id = 5>}
      aie.end
    }
    // expected-note@+1 {{earlier transfer here}}
    aiex.dma_start_task(%0)
    scf.for %i = %c0 to %c4 step %c1 {
      %1 = aiex.dma_configure_task(%mem, MM2S, 2) {
        aie.dma_bd(%buf : memref<64xi32> offset = 32 len = 32) {bd_id = 1 : i32, packet = #aie.packet_info<pkt_type = 4, pkt_id = 5>}
        aie.end
      } {issue_token = true}
      // expected-error@+1 {{to 4 while an earlier transfer on that channel with packet type 3 may not have finished}}
      aiex.dma_start_task(%1)
      aiex.dma_await_task(%1)
    }
  }
}

// -----

// A loop that awaits its own transfers leaves none running, and the type it
// left is written again after it.
// CHECK-LABEL: @after_loop
// CHECK: scf.for
// CHECK: aiex.npu.maskwrite32({{.*}}) {column = 1 : i32, row = 1 : i32}
// CHECK-NEXT: arith.constant
// CHECK-NEXT: arith.constant
// CHECK-NEXT: aiex.npu.push_queue(1, 1, MM2S : 2)
// CHECK: aiex.npu.sync
// CHECK: }
// CHECK: %[[R4:.*]] = arith.constant 40560 : i32
// CHECK-NEXT: %[[V4:.*]] = arith.constant 16 : i32
// CHECK-NEXT: arith.constant
// CHECK-NEXT: aiex.npu.maskwrite32(%[[R4]], %[[V4]], %{{.*}}) {column = 1 : i32, row = 1 : i32}
// CHECK-NEXT: arith.constant
// CHECK-NEXT: arith.constant
// CHECK-NEXT: aiex.npu.push_queue(1, 1, MM2S : 2)
aie.device(npu3) {
  %mem = aie.tile(1, 1)
  %buf = aie.buffer(%mem) {address = 0 : i32} : memref<64xi32>
  aie.runtime_sequence @after_loop() {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    scf.for %i = %c0 to %c4 step %c1 {
      %0 = aiex.dma_configure_task(%mem, MM2S, 2) {
        aie.dma_bd(%buf : memref<64xi32> offset = 0 len = 32) {bd_id = 0 : i32, packet = #aie.packet_info<pkt_type = 3, pkt_id = 5>}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%0)
      aiex.dma_await_task(%0)
    }
    %1 = aiex.dma_configure_task(%mem, MM2S, 2) {
      aie.dma_bd(%buf : memref<64xi32> offset = 32 len = 32) {bd_id = 1 : i32, packet = #aie.packet_info<pkt_type = 4, pkt_id = 5>}
      aie.end
    }
    aiex.dma_start_task(%1)
  }
}

// -----

// Without the await, an earlier iteration's transfer may still be running.
aie.device(npu3) {
  %mem = aie.tile(1, 1)
  %buf = aie.buffer(%mem) {address = 0 : i32} : memref<64xi32>
  aie.runtime_sequence @loop_no_await() {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    scf.for %i = %c0 to %c4 step %c1 {
      %0 = aiex.dma_configure_task(%mem, MM2S, 2) {
        aie.dma_bd(%buf : memref<64xi32> offset = 0 len = 32) {bd_id = 0 : i32, packet = #aie.packet_info<pkt_type = 3, pkt_id = 5>}
        aie.end
      }
      // expected-note@+1 {{earlier transfer here}}
      aiex.dma_start_task(%0)
      %1 = aiex.dma_configure_task(%mem, MM2S, 2) {
        aie.dma_bd(%buf : memref<64xi32> offset = 32 len = 32) {bd_id = 1 : i32, packet = #aie.packet_info<pkt_type = 4, pkt_id = 5>}
        aie.end
      } {issue_token = true}
      // expected-error@+1 {{to 4 while an earlier transfer on that channel with packet type 3 may not have finished}}
      aiex.dma_start_task(%1)
      aiex.dma_await_task(%1)
    }
  }
}
