// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// RUN: aie-opt %s -aie-ctrl-packet-infer-tiles -aie-generate-column-control-overlay="configuration=true adaptive=false" --aie-import-overlay -o %t
// RUN: aie-opt %t -aie-ctrl-packet-to-dma | FileCheck %s
// RUN: aie-translate %t --aie-ctrlpkt-to-bin -aie-output-binary=false | FileCheck %s --check-prefix=BIN

// One routing header, two control words and eight data words. A second
// routing header inside the transfer would be interpreted as a write.
// CHECK: aie.dma_bd({{.*}} offset = 0 len = 11)
// CHECK: aiex.dma_start_task
// CHECK-NEXT: aiex.dma_await_task
// CHECK: aie.dma_bd({{.*}} offset = 11 len = 3)
// CHECK: aie.dma_bd({{.*}} offset = 14 len = 3)
// CHECK: aie.dma_bd({{.*}} offset = 17 len = 2)
// CHECK: aie.dma_bd({{.*}} offset = 19 len = 3)
// CHECK: aie.dma_bd({{.*}} offset = 22 len = 3)
// CHECK: aie.dma_bd({{.*}} offset = 25 len = 3)
// CHECK: aie.dma_bd({{.*}} offset = 28 len = 3)
// CHECK-NOT: aie.dma_bd

// BIN:      0000001B
// BIN-NEXT: 00600100
// BIN-NEXT: 00000001
// BIN-NEXT: 00000002
// BIN-NEXT: 00000003
// BIN-NEXT: 00000004
// BIN-NEXT: 00600104
// BIN-NEXT: 00000005
// BIN-NEXT: 00000006
// BIN-NEXT: 00000007
// BIN-NEXT: 00000008
// BIN-NEXT: 0000001E
// BIN-NEXT: 00000100
// BIN-NEXT: 00000009
// BIN-NEXT: 0000001E

aie.device(npu3) {
  aie.runtime_sequence() attributes {aiex.batch_control_packets} {
    aiex.control_packet {address = 0x600400 : ui32, data = array<i32: 1, 2, 3, 4>, opcode = 0 : i32, stream_id = 0 : i32}
    aiex.control_packet {address = 0x600410 : ui32, data = array<i32: 5, 6, 7, 8>, opcode = 0 : i32, stream_id = 0 : i32}
    aiex.control_packet {address = 0x800400 : ui32, data = array<i32: 9>, opcode = 0 : i32, stream_id = 0 : i32}
    aiex.control_packet_barrier {compiler_only}
    aiex.control_packet {address = 0x800404 : ui32, data = array<i32: 10>, opcode = 0 : i32, stream_id = 0 : i32}
    aiex.control_packet {address = 0x800408 : ui32, length = 4 : i32, opcode = 1 : i32, stream_id = 2 : i32}
    aiex.control_packet {address = 0x80040C : ui32, data = array<i32: 11>, opcode = 0 : i32, stream_id = 0 : i32}
    aiex.control_packet {address = 0x800410 : ui32, data = array<i32: 12>, opcode = 2 : i32, stream_id = 1 : i32}
    aiex.control_packet {address = 0x8AE000 : ui32, data = array<i32: 0>, opcode = 0 : i32, stream_id = 0 : i32}
    aiex.control_packet {address = 0x8AE010 : ui32, data = array<i32: 0>, opcode = 0 : i32, stream_id = 0 : i32}
  }
}
