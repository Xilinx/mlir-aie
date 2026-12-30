//===- write_teardown_resident.mlir ----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// A switch from @a, which the array holds, to @b (`write_teardown @a
// {resident}; write_config @b`) writes what the same two ops write after @a
// is configured in the sequence: @full less its first ops, @configure_a's.

// RUN: aie-translate --aie-npu-to-binary --aie-output-binary --aie-device-name=main --aie-sequence-name=full %s -o %t.full.bin
// RUN: aie-translate --aie-npu-to-binary --aie-output-binary --aie-device-name=main --aie-sequence-name=configure_a %s -o %t.a.bin
// RUN: aie-translate --aie-npu-to-binary --aie-output-binary --aie-device-name=main --aie-sequence-name=switch %s -o %t.switch.bin
// RUN: %python %S/Inputs/txn_suffix.py %t.full.bin %t.a.bin %t.switch.bin | FileCheck %s
// CHECK: switch == full less configure_a: {{[1-9][0-9]*}} ops

module {
  aie.device(npu2_1col) @empty_0 {
  }
  aie.device(npu2_1col) @empty_1 {
  }
  aie.device(npu2_1col) @a {
    %mem = aie.tile(0, 1)
    %compute = aie.tile(0, 2)
    aie.switchbox(%compute) {
      aie.connect<South : 1, DMA : 0>
    }
    %lock = aie.lock(%compute, 3) {init = 1 : i32}
    %buf = aie.buffer(%mem) {address = 0 : i32, sym_name = "buf_a"} : memref<16xi32>
    %memdma = aie.memtile_dma(%mem) {
      %0 = aie.dma_start(MM2S, 1, ^bb1, ^bb2)
    ^bb1:
      aie.dma_bd(%buf : memref<16xi32> offset = 0 len = 16) {bd_id = 24 : i32, next_bd_id = 24 : i32}
      aie.next_bd ^bb1
    ^bb2:
      aie.end
    }
  }
  aie.device(npu2_1col) @b {
    %mem = aie.tile(0, 1)
    %compute = aie.tile(0, 2)
    aie.switchbox(%compute) {
      aie.connect<South : 3, DMA : 1>
    }
    %lock = aie.lock(%compute, 5) {init = 2 : i32}
    %buf = aie.buffer(%mem) {address = 64 : i32, sym_name = "buf_b"} : memref<8xi32>
    %memdma = aie.memtile_dma(%mem) {
      %0 = aie.dma_start(MM2S, 0, ^bb1, ^bb2)
    ^bb1:
      aie.dma_bd(%buf : memref<8xi32> offset = 0 len = 8) {bd_id = 0 : i32, next_bd_id = 0 : i32}
      aie.next_bd ^bb1
    ^bb2:
      aie.end
    }
  }
  aie.device(npu2_1col) @main {
    aie.runtime_sequence @full() {
      aiex.npu.load_pdi {device_ref = @empty_0}
      aiex.npu.load_pdi {device_ref = @empty_1}
      aiex.npu.write_config @a
      aiex.npu.write_teardown @a
      aiex.npu.write_config @b
    }
    aie.runtime_sequence @configure_a() {
      aiex.npu.load_pdi {device_ref = @empty_0}
      aiex.npu.load_pdi {device_ref = @empty_1}
      aiex.npu.write_config @a
    }
    aie.runtime_sequence @switch() {
      aiex.npu.write_teardown @a {resident}
      aiex.npu.write_config @b
    }
  }
}
