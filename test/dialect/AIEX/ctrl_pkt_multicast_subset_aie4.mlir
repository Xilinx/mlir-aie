// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// RUN: aie-opt %s -aie-generate-column-control-overlay="configuration=true adaptive=false multicast-span=1" -aie-import-overlay -aie-dedup-ctrl-packet-multicast | FileCheck %s

// The overlay spans the union of the two configurations. Identical writes
// to both active cores of @pair must not reach the third core of @single,
// even when the next configuration writes the same value there.
// CHECK-LABEL: aie.runtime_sequence
// CHECK: aiex.set_device @pair
// CHECK: aiex.control_packet {address = 6292480 : ui32, data = array<i32: 7>, opcode
// CHECK: aiex.control_packet {address = 7341056 : ui32, data = array<i32: 7>, opcode
// CHECK: aiex.set_device @single
// CHECK: aiex.control_packet {address = 8389632 : ui32, data = array<i32: 7>, opcode
// CHECK: tiles = [#aie.tile<0, 2>, #aie.tile<0, 3>, #aie.tile<0, 4>]
module {
  aie.device(npu3_1col) @main {
    aie.runtime_sequence() {
      aiex.set_device @pair
      aiex.control_packet_barrier {independent}
      aiex.control_packet {address = 0x600400 : ui32, data = array<i32: 7>, opcode = 0 : i32, stream_id = 0 : i32}
      aiex.control_packet {address = 0x700400 : ui32, data = array<i32: 7>, opcode = 0 : i32, stream_id = 0 : i32}
      aiex.set_device @single
      aiex.control_packet_barrier {independent}
      aiex.control_packet {address = 0x800400 : ui32, data = array<i32: 7>, opcode = 0 : i32, stream_id = 0 : i32}
    }
  }
  aie.device(npu3_1col) @pair {
    %a = aie.tile(0, 2)
    %b = aie.tile(0, 3)
    aie.core(%a) { aie.end }
    aie.core(%b) { aie.end }
  }
  aie.device(npu3_1col) @single {
    %c = aie.tile(0, 4)
    aie.core(%c) { aie.end }
  }
}
