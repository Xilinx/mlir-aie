//===- npu3_ctrl_pkts.mlir -------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// Control-packet configuration splits a block write into packets of as many
// words as one packet carries: the 11-word AIE4 memtile BD is one packet
// (AIE2 would split it into 4 + 4 + 3).

// RUN: aie-opt -convert-aie-to-control-packets %s | FileCheck %s

// CHECK-LABEL: aie.runtime_sequence @configure
// Lock 0 of memtile (0, 1), initial value 1.
// CHECK: aiex.control_packet {address = 1114112 : ui32, data = array<i32: 1>, opcode = 0 : i32, stream_id = 0 : i32}
// CHECK-NEXT: aiex.control_packet {address = 1084416 : ui32, data = array<i32: 8388608, -33554368, 469764993, 1, 1, 1, 1, 0, 0, 0, 67108864>, opcode = 0 : i32, stream_id = 0 : i32}
// CHECK-NEXT: aiex.control_packet_barrier {independent}
// CHECK-NEXT: aiex.control_packet {address = 1089124 : ui32, data = array<i32: 0>, opcode = 0 : i32, stream_id = 0 : i32}
aie.device(npu3) {
  %mem = aie.tile(0, 1)
  %buf = aie.buffer(%mem) {address = 0 : i32, sym_name = "buf"} : memref<64xi32>
  %lock = aie.lock(%mem, 0) {init = 1 : i32}
  %m = aie.memtile_dma(%mem) {
    %0 = aie.dma_start(MM2S, 0, ^bd0, ^end)
  ^bd0:
    %c1 = arith.constant 1 : i32
    aie.use_lock(%lock, AcquireGreaterEqual, %c1)
    aie.dma_bd(%buf : memref<64xi32> offset = 0 len = 64) {bd_id = 0 : i32, next_bd_id = 0 : i32}
    aie.use_lock(%lock, Release, %c1)
    aie.next_bd ^bd0
  ^end:
    aie.end
  }
}
