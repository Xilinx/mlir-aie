//===- wait_tcts_actors_aie4.mlir -------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-npu-to-cert -split-input-file %s | FileCheck %s

// DMA channel TCT actors come from the target model. The xcve3858 cases at the
// end pin the earlier memtile S2MM numbering (channel n is actor n + 1).

// Memtile (0, 1), S2MM channel 0: tile id 1, actor 0.
// CHECK-LABEL: aie.device(npu3)
// CHECK: aiex.cert.wait_tcts(1, 0, 1)
aie.device(npu3) {
  aie.runtime_sequence @mem_s2mm_chan0() {
    %col = arith.constant 0 : i32
    %row = arith.constant 1 : i32
    %dir = arith.constant 0 : i32
    %chan = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    aiex.npu.sync(%col, %row, %dir, %chan, %one, %one) : i32, i32, i32, i32, i32, i32
  }
}

// -----

// Memtile (2, 1), S2MM channel 7: tile id 65, actor 7.
// CHECK-LABEL: aie.device(npu3)
// CHECK: aiex.cert.wait_tcts(65, 7, 1)
aie.device(npu3) {
  aie.runtime_sequence @mem_s2mm_chan7() {
    %col = arith.constant 2 : i32
    %row = arith.constant 1 : i32
    %dir = arith.constant 0 : i32
    %chan = arith.constant 7 : i32
    %one = arith.constant 1 : i32
    aiex.npu.sync(%col, %row, %dir, %chan, %one, %one) : i32, i32, i32, i32, i32, i32
  }
}

// -----

// Memtile (1, 1), MM2S channel 5: tile id 33, actor 22 (as on earlier targets).
// CHECK-LABEL: aie.device(npu3)
// CHECK: aiex.cert.wait_tcts(33, 22, 1)
aie.device(npu3) {
  aie.runtime_sequence @mem_mm2s_chan5() {
    %col = arith.constant 1 : i32
    %row = arith.constant 1 : i32
    %dir = arith.constant 1 : i32
    %chan = arith.constant 5 : i32
    %one = arith.constant 1 : i32
    aiex.npu.sync(%col, %row, %dir, %chan, %one, %one) : i32, i32, i32, i32, i32, i32
  }
}

// -----

// Shim (0, 0): S2MM 1 -> actor 2, MM2S 1 -> 7, ControlMM2S 0/1 -> 16/17,
// TraceS2MM 0 -> 1.
// CHECK-LABEL: aie.device(npu3)
// CHECK: aiex.cert.wait_tcts(0, 2, 1)
// CHECK: aiex.cert.wait_tcts(0, 7, 1)
// CHECK: aiex.cert.wait_tcts(0, 16, 1)
// CHECK: aiex.cert.wait_tcts(0, 17, 1)
// CHECK: aiex.cert.wait_tcts(0, 1, 1)
aie.device(npu3) {
  aie.runtime_sequence @shim_channels() {
    %col = arith.constant 0 : i32
    %row = arith.constant 0 : i32
    %s2mm = arith.constant 0 : i32
    %mm2s = arith.constant 1 : i32
    %ctrl = arith.constant 2 : i32
    %trace = arith.constant 3 : i32
    %c0 = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    aiex.npu.sync(%col, %row, %s2mm, %one, %one, %one) : i32, i32, i32, i32, i32, i32
    aiex.npu.sync(%col, %row, %mm2s, %one, %one, %one) : i32, i32, i32, i32, i32, i32
    aiex.npu.sync(%col, %row, %ctrl, %c0, %one, %one) : i32, i32, i32, i32, i32, i32
    aiex.npu.sync(%col, %row, %ctrl, %one, %one, %one) : i32, i32, i32, i32, i32, i32
    aiex.npu.sync(%col, %row, %trace, %c0, %one, %one) : i32, i32, i32, i32, i32, i32
  }
}

// -----

// xcve3858 memtile (0, 1), S2MM channel 0: tile id 1, actor 1.
// CHECK-LABEL: aie.device(xcve3858)
// CHECK: aiex.cert.wait_tcts(1, 1, 1)
aie.device(xcve3858) {
  aie.runtime_sequence @xcve_mem_s2mm_chan0() {
    %col = arith.constant 0 : i32
    %row = arith.constant 1 : i32
    %dir = arith.constant 0 : i32
    %chan = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    aiex.npu.sync(%col, %row, %dir, %chan, %one, %one) : i32, i32, i32, i32, i32, i32
  }
}

// -----

// xcve3858 memtile (1, 1), S2MM channel 5: tile id 33, actor 6.
// CHECK-LABEL: aie.device(xcve3858)
// CHECK: aiex.cert.wait_tcts(33, 6, 1)
aie.device(xcve3858) {
  aie.runtime_sequence @xcve_mem_s2mm_chan5() {
    %col = arith.constant 1 : i32
    %row = arith.constant 1 : i32
    %dir = arith.constant 0 : i32
    %chan = arith.constant 5 : i32
    %one = arith.constant 1 : i32
    aiex.npu.sync(%col, %row, %dir, %chan, %one, %one) : i32, i32, i32, i32, i32, i32
  }
}
