// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// RUN: aie-opt --split-input-file --aie-objectfifo-lower-dmas --verify-diagnostics %s | FileCheck %s

// Both segments must be sent before the producer can reuse the object. The
// core pushes onto one queue, so segments sent on two channels are refused.
module {
  aie.device(npu2) {
    %tile = aie.tile(0, 2)
    %buffer = aie.buffer(%tile) {sym_name = "buffer"} : memref<16xi32>
    aie.objectfifo.pool @p(%tile) {depth = 1 : i32, buffers = [@buffer]} : memref<16xi32> {
      aie.objectfifo.segment @lo {offset = 0 : i32, size = 8 : i32}
      aie.objectfifo.segment @hi {offset = 8 : i32, size = 8 : i32}
    }
    aie.objectfifo.core_endpoint @fill(%tile) fills @p {segments = [@lo, @hi]}
    // expected-note @+1 {{first core-pushed drainer is here}}
    aie.objectfifo.dma_endpoint @send_lo(%tile) drains @p {segments = [@lo], channelIndex = 0 : i32, release_strategy = #aie.release_strategy<push_queue>}
    // expected-error @+1 {{push_queue sends a pool's segments on different channels}}
    aie.objectfifo.dma_endpoint @send_hi(%tile) drains @p {segments = [@hi], channelIndex = 1 : i32, release_strategy = #aie.release_strategy<push_queue>}
    %core = aie.core(%tile) {
      %obj = aie.objectfifo.acquire @fill(1) : memref<16xi32>
      aie.objectfifo.release @fill(1)
      aie.end
    }
  }
}

// -----

// On one channel, the core's release pushes a descriptor of each segment: the
// filler's tags, grouped by buffer, name both senders' descriptors.

// CHECK-LABEL: @one_channel
// CHECK: aie.objectfifo.core_endpoint @fill(%{{.*}}) fills @p {core_push = #aie.core_push<channel = 0, bd_tags = [[[LO:[0-9]+]], [[HI:[0-9]+]]]>
// CHECK: aie.dma_start(MM2S, 0, {{.*}}) {core_pushes}
// CHECK: aie.dma_bd(%buffer : memref<16xi32> offset = 0 len = 8) {bd_tag = [[LO]] : i32}
// CHECK: aie.dma_start(MM2S, 0, {{.*}}) {core_pushes}
// CHECK: aie.dma_bd(%buffer : memref<16xi32> offset = 8 len = 8) {bd_tag = [[HI]] : i32}
module @one_channel {
  aie.device(npu2) {
    %tile = aie.tile(0, 2)
    %buffer = aie.buffer(%tile) {sym_name = "buffer"} : memref<16xi32>
    aie.objectfifo.pool @p(%tile) {depth = 1 : i32, buffers = [@buffer]} : memref<16xi32> {
      aie.objectfifo.segment @lo {offset = 0 : i32, size = 8 : i32}
      aie.objectfifo.segment @hi {offset = 8 : i32, size = 8 : i32}
    }
    aie.objectfifo.core_endpoint @fill(%tile) fills @p {segments = [@lo, @hi]}
    aie.objectfifo.dma_endpoint @send_lo(%tile) drains @p {segments = [@lo], channelIndex = 0 : i32, release_strategy = #aie.release_strategy<push_queue>}
    aie.objectfifo.dma_endpoint @send_hi(%tile) drains @p {segments = [@hi], channelIndex = 0 : i32, release_strategy = #aie.release_strategy<push_queue>}
    %core = aie.core(%tile) {
      %obj = aie.objectfifo.acquire @fill(1) : memref<16xi32>
      aie.objectfifo.release @fill(1)
      aie.end
    }
  }
}

// -----

// Two pushed drainers of one segment are refused.
module {
  aie.device(npu2) {
    %tile = aie.tile(0, 2)
    %buffer = aie.buffer(%tile) {sym_name = "buffer"} : memref<16xi32>
    aie.objectfifo.pool @p(%tile) {depth = 1 : i32, buffers = [@buffer]} : memref<16xi32> {
      aie.objectfifo.segment @all {offset = 0 : i32, size = 16 : i32}
    }
    aie.objectfifo.core_endpoint @fill(%tile) fills @p {segments = [@all]}
    // expected-note @+1 {{first core-pushed drainer is here}}
    aie.objectfifo.dma_endpoint @send_a(%tile) drains @p {segments = [@all], channelIndex = 0 : i32, release_strategy = #aie.release_strategy<push_queue>}
    // expected-error @+1 {{a pool segment supports only one core-pushed DMA drainer}}
    aie.objectfifo.dma_endpoint @send_b(%tile) drains @p {segments = [@all], channelIndex = 0 : i32, release_strategy = #aie.release_strategy<push_queue>}
    %core = aie.core(%tile) {
      %obj = aie.objectfifo.acquire @fill(1) : memref<16xi32>
      aie.objectfifo.release @fill(1)
      aie.end
    }
  }
}
