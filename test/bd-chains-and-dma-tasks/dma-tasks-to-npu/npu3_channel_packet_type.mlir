//===- npu3_channel_packet_type.mlir ---------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// AIE4 memtile and shim BDs have no packet type field: the runtime sequence
// writes the packet type into the Packet_Type field of the MM2S channel's
// control register (a masked write just before the task's queue push), and the
// BDs carry 0. Register addresses and masks are those aie-codegen's
// XAie_DmaChannelWritePktType writes.

// RUN: aie-opt --split-input-file --verify-diagnostics --aie-dma-tasks-to-npu %s | FileCheck %s

// Memtile (1,1) DMA_MM2S_2_CTRL (tile offset 0x9E70) Packet_Type [4:2] = 3.
// CHECK-LABEL: @memtile_task
// CHECK: aiex.npu.writebd
// CHECK-SAME: enable_packet = 1 : i32
// CHECK-SAME: packet_id = 5 : i32, packet_type = 0 : i32
// CHECK: %[[REG:.*]] = arith.constant 40560 : i32
// CHECK-NEXT: %[[VAL:.*]] = arith.constant 12 : i32
// CHECK-NEXT: %[[MASK:.*]] = arith.constant 28 : i32
// CHECK-NEXT: aiex.npu.maskwrite32(%[[REG]], %[[VAL]], %[[MASK]]) {column = 1 : i32, row = 1 : i32}
// CHECK-NEXT: arith.constant
// CHECK-NEXT: arith.constant
// CHECK-NEXT: aiex.npu.push_queue(1, 1, MM2S : 2)
aie.device(npu3) {
  %mem = aie.tile(1, 1)
  %buf = aie.buffer(%mem) {address = 0 : i32} : memref<64xi32>
  aie.runtime_sequence @memtile_task() {
    %0 = aiex.dma_configure_task(%mem, MM2S, 2) {
      aie.dma_bd(%buf : memref<64xi32> offset = 0 len = 64) {bd_id = 0 : i32, packet = #aie.packet_info<pkt_type = 3, pkt_id = 5>}
      aie.end
    }
    aiex.dma_start_task(%0)
  }
}

// -----

// The task's packet header applies to its BDs.
// Shim DMA_MM2S_3_CTRL (0x58558, the upper bank's) Packet_Type [5:3] = 7.
// CHECK-LABEL: @shim_task
// CHECK: aiex.npu.writebd
// CHECK-SAME: bd_id = 17 : i32
// CHECK-SAME: packet_id = 1 : i32, packet_type = 0 : i32
// CHECK: aiex.npu.address_patch
// CHECK-NEXT: %[[REG:.*]] = arith.constant 361816 : i32
// CHECK-NEXT: %[[VAL:.*]] = arith.constant 56 : i32
// CHECK-NEXT: %[[MASK:.*]] = arith.constant 56 : i32
// CHECK-NEXT: aiex.npu.maskwrite32(%[[REG]], %[[VAL]], %[[MASK]]) {column = 0 : i32, row = 0 : i32}
// CHECK-NEXT: arith.constant
// CHECK-NEXT: arith.constant
// CHECK-NEXT: aiex.npu.push_queue(0, 0, MM2S : 3)
aie.device(npu3) {
  %shim = aie.tile(0, 0)
  aie.runtime_sequence @shim_task(%arg0: memref<64xi32>) {
    %0 = aiex.dma_configure_task(%shim, MM2S, 3, #aie.packet_info<pkt_type = 7, pkt_id = 1>) {
      aie.dma_bd(%arg0 : memref<64xi32> offset = 0 len = 64) {bd_id = 17 : i32}
      aie.end
    }
    aiex.dma_start_task(%0)
  }
}

// -----

aie.device(npu3) {
  %mem = aie.tile(1, 1)
  %buf = aie.buffer(%mem) {address = 0 : i32} : memref<64xi32>
  aie.runtime_sequence @conflict() {
    %0 = aiex.dma_configure_task(%mem, MM2S, 2) {
      aie.dma_bd(%buf : memref<64xi32> offset = 0 len = 32) {bd_id = 0 : i32, next_bd_id = 1 : i32, packet = #aie.packet_info<pkt_type = 3, pkt_id = 5>}
      aie.next_bd ^bd1
    ^bd1:
      // expected-error@+1 {{has packet type 4, but another BD of the task has 3: the packet type is a setting of the channel on tile (1, 1)}}
      aie.dma_bd(%buf : memref<64xi32> offset = 32 len = 32) {bd_id = 1 : i32, packet = #aie.packet_info<pkt_type = 4, pkt_id = 5>}
      aie.end
    }
    aiex.dma_start_task(%0)
  }
}

// -----

aie.device(npu3) {
  %mem = aie.tile(1, 1)
  %buf = aie.buffer(%mem) {address = 0 : i32} : memref<64xi32>
  aie.runtime_sequence @s2mm() {
    // expected-error@+1 {{packet type 2 on S2MM channel 1 of tile (1, 1): the packet type is a setting of the MM2S channels that send the packets on this tile}}
    %0 = aiex.dma_configure_task(%mem, S2MM, 1) {
      aie.dma_bd(%buf : memref<64xi32> offset = 0 len = 64) {bd_id = 0 : i32, packet = #aie.packet_info<pkt_type = 2, pkt_id = 5>}
      aie.end
    }
    aiex.dma_start_task(%0)
  }
}

// -----

// A pinned shim BD id names a BD of its bank: MM2S 2 runs BDs 16-31.
aie.device(npu3) {
  %shim = aie.tile(0, 0)
  aie.runtime_sequence @shim_bank(%arg0: memref<64xi32>) {
    %0 = aiex.dma_configure_task(%shim, MM2S, 2) {
      // expected-error@+1 {{BD ID 3 is not in the BD pool of MM2S channel 2}}
      aie.dma_bd(%arg0 : memref<64xi32> offset = 0 len = 64) {bd_id = 3 : i32}
      aie.end
    }
    aiex.dma_start_task(%0)
  }
}
