//===- wait_tcts_actors_errors.mlir -----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: not aie-opt --aie-npu-to-cert -split-input-file %s 2>&1 | FileCheck %s

// An aiex.npu.sync on a channel the target model gives no TCT actor is an
// error rather than a wait on some other channel's actor.

// AIE4 memtiles number S2MM channels 0-7 only.
// CHECK: error: invalid DMA channel 8 for S2MM direction in NpuSyncToCertWaitTCTS conversion
aie.device(npu3) {
  aie.runtime_sequence @mem_s2mm_chan8() {
    %col = arith.constant 0 : i32
    %row = arith.constant 1 : i32
    %dir = arith.constant 0 : i32
    %chan = arith.constant 8 : i32
    %one = arith.constant 1 : i32
    aiex.npu.sync(%col, %row, %dir, %chan, %one, %one) : i32, i32, i32, i32, i32, i32
  }
}

// -----

// The shim has two ControlMM2S channels.
// CHECK: error: invalid DMA channel 2 for ControlMM2S direction in NpuSyncToCertWaitTCTS conversion
aie.device(npu3) {
  aie.runtime_sequence @shim_ctrl_chan2() {
    %col = arith.constant 0 : i32
    %row = arith.constant 0 : i32
    %dir = arith.constant 2 : i32
    %chan = arith.constant 2 : i32
    %one = arith.constant 1 : i32
    aiex.npu.sync(%col, %row, %dir, %chan, %one, %one) : i32, i32, i32, i32, i32, i32
  }
}

// -----

// Only the shim has a TraceS2MM channel.
// CHECK: error: invalid DMA channel 0 for TraceS2MM direction in NpuSyncToCertWaitTCTS conversion
aie.device(npu3) {
  aie.runtime_sequence @mem_trace() {
    %col = arith.constant 0 : i32
    %row = arith.constant 1 : i32
    %dir = arith.constant 3 : i32
    %chan = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    aiex.npu.sync(%col, %row, %dir, %chan, %one, %one) : i32, i32, i32, i32, i32, i32
  }
}

// -----

// xcve3858 has no ControlMM2S channel.
// CHECK: error: invalid DMA channel 0 for ControlMM2S direction in NpuSyncToCertWaitTCTS conversion
aie.device(xcve3858) {
  aie.runtime_sequence @xcve_shim_ctrl() {
    %col = arith.constant 0 : i32
    %row = arith.constant 0 : i32
    %dir = arith.constant 2 : i32
    %chan = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    aiex.npu.sync(%col, %row, %dir, %chan, %one, %one) : i32, i32, i32, i32, i32, i32
  }
}

// -----

// A direction that is not a DMAChannelDir.
// CHECK: error: 'aiex.npu.sync' op invalid DMA channel direction 7 in NpuSyncToCertWaitTCTS conversion
aie.device(xcve3858) {
  aie.runtime_sequence @xcve_bad_dir() {
    %col = arith.constant 0 : i32
    %row = arith.constant 0 : i32
    %dir = arith.constant 7 : i32
    %chan = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    aiex.npu.sync(%col, %row, %dir, %chan, %one, %one) : i32, i32, i32, i32, i32, i32
  }
}
