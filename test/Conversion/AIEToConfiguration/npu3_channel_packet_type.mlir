//===- npu3_channel_packet_type.mlir ---------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// AIE4 memtile and shim BDs have no packet type field: the packet type of the
// headers an MM2S channel inserts is the Packet_Type field of the channel's
// control register. The static configuration writes it with the channel's
// first packet BD, as aie-codegen's XAie_DmaChannelWritePktType does.

// RUN: aie-opt --split-input-file --verify-diagnostics --convert-aie-to-transaction %s | FileCheck %s

// The BDs carry their packet ids (memtile word 7 [20:16], shim word 8
// [4:0]) and enables, and no type.
// CHECK-LABEL: aie.device(npu3)
// CHECK: dense<[8388608, 64, 0, 1, 1, 1, 1, 2424832, 0, 0, 0]>
// CHECK: dense<[8388608, 64, 0, 1, 1, 1, 1, 2490368, 0, 0, 0]>
// CHECK: dense<[0, 0, 64, 50331648, 0, -2147483647, 1, 1, 1028]>
// Memtile (1,1) DMA_MM2S_2_CTRL (0x2109E70) Packet_Type [4:2] = 3, written
// once for the channel, after its first BD.
// CHECK: aiex.npu.blockwrite
// CHECK-NEXT: %[[REG:.*]] = arith.constant 34643568 : i32
// CHECK-NEXT: %[[VAL:.*]] = arith.constant 12 : i32
// CHECK-NEXT: %[[MASK:.*]] = arith.constant 28 : i32
// CHECK-NEXT: aiex.npu.maskwrite32(%[[REG]], %[[VAL]], %[[MASK]])
// CHECK-NEXT: memref.get_global
// CHECK-NEXT: aiex.npu.blockwrite
// CHECK-NOT: aiex.npu.maskwrite32(%{{.*}}, %{{.*}}, %[[MASK]])
// Shim DMA_MM2S_1_CTRL (0x18558) Packet_Type [5:3] = 6.
// CHECK: %[[SREG:.*]] = arith.constant 99672 : i32
// CHECK-NEXT: %[[SVAL:.*]] = arith.constant 48 : i32
// CHECK-NEXT: %[[SMASK:.*]] = arith.constant 56 : i32
// CHECK-NEXT: aiex.npu.maskwrite32(%[[SREG]], %[[SVAL]], %[[SMASK]])
aie.device(npu3) {
  %shim = aie.tile(0, 0)
  %mem = aie.tile(1, 1)
  %ext = aie.external_buffer {sym_name = "ext"} : memref<64xi32>
  %buf = aie.buffer(%mem) {address = 0 : i32, sym_name = "buf"} : memref<64xi32>

  aie.memtile_dma(%mem) {
    %0 = aie.dma_start(MM2S, 2, ^bd0, ^end)
  ^bd0:
    aie.dma_bd(%buf : memref<64xi32> offset = 0 len = 64) {bd_id = 0 : i32, packet = #aie.packet_info<pkt_type = 3, pkt_id = 5>}
    aie.next_bd ^bd1
  ^bd1:
    aie.dma_bd(%buf : memref<64xi32> offset = 0 len = 64) {bd_id = 1 : i32, packet = #aie.packet_info<pkt_type = 3, pkt_id = 6>}
    aie.next_bd ^end
  ^end:
    aie.end
  }

  aie.shim_dma(%shim) {
    %0 = aie.dma_start(MM2S, 1, ^bd0, ^end)
  ^bd0:
    aie.dma_bd(%ext : memref<64xi32> offset = 0 len = 64) {bd_id = 2 : i32, packet = #aie.packet_info<pkt_type = 6, pkt_id = 4>}
    aie.next_bd ^end
  ^end:
    aie.end
  }
}

// -----

// Two shim MM2S channels running one BD: the BD is one register block,
// written once, and each channel's DMA_MM2S_<n>_CTRL (0x18550, 0x18558) gets
// the packet type.
// CHECK-LABEL: aie.device(npu3)
// CHECK: aiex.npu.blockwrite
// CHECK-NOT: aiex.npu.blockwrite
// CHECK: %[[R0:.*]] = arith.constant 99664 : i32
// CHECK-NEXT: %[[V0:.*]] = arith.constant 48 : i32
// CHECK-NEXT: %[[M0:.*]] = arith.constant 56 : i32
// CHECK-NEXT: aiex.npu.maskwrite32(%[[R0]], %[[V0]], %[[M0]])
// CHECK-NEXT: %[[R1:.*]] = arith.constant 99672 : i32
// CHECK-NEXT: aiex.npu.maskwrite32(%[[R1]], %[[V0]], %[[M0]])
// CHECK-NOT: aiex.npu.blockwrite
aie.device(npu3) {
  %shim = aie.tile(0, 0)
  %ext = aie.external_buffer {sym_name = "ext"} : memref<64xi32>
  aie.shim_dma(%shim) {
    %0 = aie.dma_start(MM2S, 0, ^bd0, ^next)
  ^next:
    %1 = aie.dma_start(MM2S, 1, ^bd0, ^end)
  ^bd0:
    aie.dma_bd(%ext : memref<64xi32> offset = 0 len = 64) {bd_id = 2 : i32, packet = #aie.packet_info<pkt_type = 6, pkt_id = 4>}
    aie.next_bd ^end
  ^end:
    aie.end
  }
}

// -----

aie.device(npu3) {
  %mem = aie.tile(1, 1)
  %buf = aie.buffer(%mem) {address = 0 : i32, sym_name = "buf"} : memref<64xi32>
  aie.memtile_dma(%mem) {
    %0 = aie.dma_start(MM2S, 2, ^bd0, ^end)
  ^bd0:
    aie.dma_bd(%buf : memref<64xi32> offset = 0 len = 64) {bd_id = 0 : i32, packet = #aie.packet_info<pkt_type = 3, pkt_id = 5>}
    aie.next_bd ^bd1
  ^bd1:
    // expected-error@+1 {{has packet type 4, but another BD of MM2S channel 2 has 3: the packet type is a setting of the channel on tile (1, 1)}}
    aie.dma_bd(%buf : memref<64xi32> offset = 0 len = 64) {bd_id = 1 : i32, packet = #aie.packet_info<pkt_type = 4, pkt_id = 6>}
    aie.next_bd ^end
  ^end:
    aie.end
  }
}

// -----

aie.device(npu3) {
  %mem = aie.tile(1, 1)
  %buf = aie.buffer(%mem) {address = 0 : i32, sym_name = "buf"} : memref<64xi32>
  aie.memtile_dma(%mem) {
    %0 = aie.dma_start(S2MM, 1, ^bd0, ^end)
  ^bd0:
    // expected-error@+1 {{packet type 2 on S2MM channel 1 of tile (1, 1): the packet type is a setting of the MM2S channels that send the packets on this tile}}
    aie.dma_bd(%buf : memref<64xi32> offset = 0 len = 64) {bd_id = 0 : i32, packet = #aie.packet_info<pkt_type = 2, pkt_id = 5>}
    aie.next_bd ^end
  ^end:
    aie.end
  }
}
