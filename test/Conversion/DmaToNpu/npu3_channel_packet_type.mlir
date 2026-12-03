//===- npu3_channel_packet_type.mlir ---------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// An AIE4 shim BD has no packet type field: dma_memcpy_nd writes the packet
// type into the Packet_Type field of the MM2S channel's control register,
// and the BD carries 0.

// RUN: aie-opt --aie-dma-to-npu %s | FileCheck %s

// The BD has Enable_Packet (word 5 [31]) and packet id 2 (word 8 [4:0]).
// CHECK-LABEL: aie.device(npu3)
// CHECK: memref.global "private" constant @blockwrite_data_0 : memref<9xi32> = dense<[0, 0, 256, 50331648, 0, -2147483648, 0, 0, 2]>
// Shim DMA_MM2S_1_CTRL (0x18558) Packet_Type [5:3] = 6, before the BD.
// CHECK: %[[REG:.*]] = arith.constant 99672 : i32
// CHECK-NEXT: %[[VAL:.*]] = arith.constant 48 : i32
// CHECK-NEXT: %[[MASK:.*]] = arith.constant 56 : i32
// CHECK-NEXT: aiex.npu.maskwrite32(%[[REG]], %[[VAL]], %[[MASK]]) {column = 0 : i32, row = 0 : i32}
// CHECK-NEXT: memref.get_global @blockwrite_data_0
// CHECK-NEXT: aiex.npu.blockwrite(%{{.*}}) {address = 98304 : ui32}
aie.device(npu3) {
  %shim = aie.tile(0, 0)
  aie.shim_dma_allocation @in(%shim, MM2S, 1)
  aie.runtime_sequence @memcpy(%arg0 : memref<256xi32>) {
    aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 0][1, 1, 1, 256][0, 0, 0, 1], packet = <pkt_type = 6, pkt_id = 2>) {id = 0 : i64, metadata = @in} : memref<256xi32>
  }
}
