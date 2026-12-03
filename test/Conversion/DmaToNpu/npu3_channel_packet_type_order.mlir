//===- npu3_channel_packet_type_order.mlir ---------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// The packet type of an AIE4 shim MM2S channel is written before a
// dma_memcpy_nd only when it changes, and changing it while an earlier
// transfer on the channel may not have finished is an error.

// RUN: aie-opt --split-input-file --verify-diagnostics --aie-dma-to-npu %s | FileCheck %s

aie.device(npu3) {
  %shim = aie.tile(0, 0)
  aie.shim_dma_allocation @in0(%shim, MM2S, 0)
  aie.runtime_sequence @no_wait(%arg0 : memref<64xi32>) {
    // expected-note@+1 {{earlier transfer here}}
    aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 0][1, 1, 1, 32][0, 0, 0, 1], packet = <pkt_type = 3, pkt_id = 2>) {id = 0 : i64, metadata = @in0} : memref<64xi32>
    // expected-error@+1 {{sets the packet type of tile (0, 0) MM2S channel 0 to 4 while an earlier transfer on that channel with packet type 3 may not have finished}}
    aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 32][1, 1, 1, 32][0, 0, 0, 1], packet = <pkt_type = 4, pkt_id = 2>) {id = 1 : i64, metadata = @in0} : memref<64xi32>
  }
}

// -----

// A dma_wait on the channel retires the first transfer. Shim DMA_MM2S_0_CTRL
// (0x18550) Packet_Type [5:3]: 3 is 24, 4 is 32.
// CHECK-LABEL: @dma_wait
// CHECK: %[[R3:.*]] = arith.constant 99664 : i32
// CHECK-NEXT: %[[V3:.*]] = arith.constant 24 : i32
// CHECK-NEXT: arith.constant
// CHECK-NEXT: aiex.npu.maskwrite32(%[[R3]], %[[V3]], %{{.*}}) {column = 0 : i32, row = 0 : i32}
// CHECK: aiex.npu.blockwrite
// CHECK: aiex.npu.write32
// CHECK: aiex.npu.sync
// CHECK: %[[R4:.*]] = arith.constant 99664 : i32
// CHECK-NEXT: %[[V4:.*]] = arith.constant 32 : i32
// CHECK-NEXT: arith.constant
// CHECK-NEXT: aiex.npu.maskwrite32(%[[R4]], %[[V4]], %{{.*}}) {column = 0 : i32, row = 0 : i32}
// CHECK: aiex.npu.blockwrite
// CHECK: aiex.npu.write32
aie.device(npu3) {
  %shim = aie.tile(0, 0)
  aie.shim_dma_allocation @in0(%shim, MM2S, 0)
  aie.runtime_sequence @dma_wait(%arg0 : memref<64xi32>) {
    aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 0][1, 1, 1, 32][0, 0, 0, 1], packet = <pkt_type = 3, pkt_id = 2>) {id = 0 : i64, issue_token = true, metadata = @in0} : memref<64xi32>
    aiex.npu.dma_wait {symbol = @in0}
    aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 32][1, 1, 1, 32][0, 0, 0, 1], packet = <pkt_type = 4, pkt_id = 2>) {id = 1 : i64, metadata = @in0} : memref<64xi32>
  }
}

// -----

// So does an npu.sync on the tile, direction (MM2S = 1) and channel.
// CHECK-LABEL: @sync
// CHECK: aiex.npu.maskwrite32({{.*}}) {column = 0 : i32, row = 0 : i32}
// CHECK: aiex.npu.sync
// CHECK: aiex.npu.maskwrite32({{.*}}) {column = 0 : i32, row = 0 : i32}
aie.device(npu3) {
  %shim = aie.tile(0, 0)
  aie.shim_dma_allocation @in0(%shim, MM2S, 0)
  aie.runtime_sequence @sync(%arg0 : memref<64xi32>) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 0][1, 1, 1, 32][0, 0, 0, 1], packet = <pkt_type = 3, pkt_id = 2>) {id = 0 : i64, issue_token = true, metadata = @in0} : memref<64xi32>
    aiex.npu.sync(%c0, %c0, %c1, %c0, %c1, %c1) : i32, i32, i32, i32, i32, i32
    aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 32][1, 1, 1, 32][0, 0, 0, 1], packet = <pkt_type = 4, pkt_id = 2>) {id = 1 : i64, metadata = @in0} : memref<64xi32>
  }
}

// -----

// A wait on another channel does not.
aie.device(npu3) {
  %shim = aie.tile(0, 0)
  aie.shim_dma_allocation @in0(%shim, MM2S, 0)
  aie.shim_dma_allocation @in1(%shim, MM2S, 1)
  aie.runtime_sequence @other_channel(%arg0 : memref<64xi32>) {
    // expected-note@+1 {{earlier transfer here}}
    aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 0][1, 1, 1, 32][0, 0, 0, 1], packet = <pkt_type = 3, pkt_id = 2>) {id = 0 : i64, issue_token = true, metadata = @in0} : memref<64xi32>
    aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 0][1, 1, 1, 32][0, 0, 0, 1]) {id = 2 : i64, issue_token = true, metadata = @in1} : memref<64xi32>
    aiex.npu.dma_wait {symbol = @in1}
    // expected-error@+1 {{to 4 while an earlier transfer on that channel with packet type 3 may not have finished}}
    aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 32][1, 1, 1, 32][0, 0, 0, 1], packet = <pkt_type = 4, pkt_id = 2>) {id = 1 : i64, metadata = @in0} : memref<64xi32>
    aiex.npu.dma_wait {symbol = @in0}
  }
}

// -----

// The same type twice needs one write.
// CHECK-LABEL: @same_type
// CHECK: aiex.npu.maskwrite32({{.*}}) {column = 0 : i32, row = 0 : i32}
// CHECK-NOT: aiex.npu.maskwrite32({{.*}}) {column = 0 : i32, row = 0 : i32}
// CHECK: aiex.npu.write32
// CHECK-NOT: aiex.npu.maskwrite32({{.*}}) {column = 0 : i32, row = 0 : i32}
// CHECK: aiex.npu.write32
aie.device(npu3) {
  %shim = aie.tile(0, 0)
  aie.shim_dma_allocation @in0(%shim, MM2S, 0)
  aie.runtime_sequence @same_type(%arg0 : memref<64xi32>) {
    aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 0][1, 1, 1, 32][0, 0, 0, 1], packet = <pkt_type = 3, pkt_id = 2>) {id = 0 : i64, metadata = @in0} : memref<64xi32>
    aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 32][1, 1, 1, 32][0, 0, 0, 1], packet = <pkt_type = 3, pkt_id = 4>) {id = 1 : i64, metadata = @in0} : memref<64xi32>
  }
}
