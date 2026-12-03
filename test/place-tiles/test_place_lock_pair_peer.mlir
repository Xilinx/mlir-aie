//===- test_place_lock_pair_peer.mlir --------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --pass-pipeline='builtin.module(aie-place-tiles,aie.device(aie-objectFifo-stateful-transform))' %s | FileCheck %s
// RUN: aie-opt --pass-pipeline='builtin.module(aie-place-tiles{placer=sa_placer sa-seed=1},aie.device(aie-objectFifo-stateful-transform))' %s | FileCheck %s

// A pool only its core uses (@self) keeps its buffer on the core's tile, and
// its lock pair, like a core-only barrier, takes another tile the core reaches
// when its own is full: here the tile of a peer core, which has room beside its
// own fifo's pair. The core's tile holds its 14 declared locks and the pair of
// @out, which its own DMA channel uses and so cannot move
// (test_place_lock_pair_peer_full.mlir has one lock more).
// CHECK-LABEL: module @pair_floats_to_a_peer_core
// CHECK:       %self__prodlock0 = aie.lock(%[[PEER:.*]]) {init = 1 : i32, sym_name = "self__prodlock0"}
// CHECK:       %dout__prodlock0 = aie.lock(%[[PEER]]) {init = 2 : i32, sym_name = "dout__prodlock0"}
// CHECK:       %self__buf0 = aie.buffer(%[[HOME:.*]]) {sym_name = "self__buf0"}
// CHECK:       %out__prodlock0 = aie.lock(%[[HOME]]) {init = 2 : i32, sym_name = "out__prodlock0"}
// CHECK:       aie.core(%[[PEER]])
// CHECK:       aie.core(%[[HOME]])

module @pair_floats_to_a_peer_core {
  aie.device(npu2) {
    %shim = aie.logical_tile<ShimNOCTile>(?, ?)
    %c = aie.logical_tile<CoreTile>(?, ?)
    %pin0 = aie.lock(%c, 0) {init = 0 : i32}
    %pin1 = aie.lock(%c, 1) {init = 0 : i32}
    %pin2 = aie.lock(%c, 2) {init = 0 : i32}
    %pin3 = aie.lock(%c, 3) {init = 0 : i32}
    %pin4 = aie.lock(%c, 4) {init = 0 : i32}
    %pin5 = aie.lock(%c, 5) {init = 0 : i32}
    %pin6 = aie.lock(%c, 6) {init = 0 : i32}
    %pin7 = aie.lock(%c, 7) {init = 0 : i32}
    %pin8 = aie.lock(%c, 8) {init = 0 : i32}
    %pin9 = aie.lock(%c, 9) {init = 0 : i32}
    %pin10 = aie.lock(%c, 10) {init = 0 : i32}
    %pin11 = aie.lock(%c, 11) {init = 0 : i32}
    %pin12 = aie.lock(%c, 12) {init = 0 : i32}
    %pin13 = aie.lock(%c, 13) {init = 0 : i32}
    %barrier = aie.lock(%c) {init = 0 : i32}
    %d = aie.logical_tile<CoreTile>(?, ?)
    %shim2 = aie.logical_tile<ShimNOCTile>(?, ?)
    aie.objectfifo @dout(%d, {%shim2}, 2 : i32) : !aie.objectfifo<memref<32xi32>>
    %dcore = aie.core(%d) {
      %c0i = arith.constant 0 : index
      %c1i = arith.constant 1 : index
      %c4i = arith.constant 4 : index
      scf.for %i = %c0i to %c4i step %c1i {
        %o = aie.objectfifo.acquire @dout(Produce, 1) : memref<32xi32>
        %v = arith.index_cast %i : index to i32
        memref.store %v, %o[%c1i] : memref<32xi32>
        aie.objectfifo.release @dout(Produce, 1)
      }
      aie.end
    }
    aie.objectfifo @self(%c, {%c}, 1 : i32) : !aie.objectfifo<memref<32xi32>>
    aie.objectfifo @out(%c, {%shim}, 2 : i32) : !aie.objectfifo<memref<32xi32>>
    %core = aie.core(%c) {
      %one = arith.constant 1 : i32
      aie.use_lock(%barrier, AcquireGreaterEqual, %one)
      aie.use_lock(%barrier, Release, %one)
      %c0i = arith.constant 0 : index
      %c1i = arith.constant 1 : index
      %c4i = arith.constant 4 : index
      scf.for %i = %c0i to %c4i step %c1i {
        %s = aie.objectfifo.acquire @self(Produce, 1) : memref<32xi32>
        %v = arith.index_cast %i : index to i32
        memref.store %v, %s[%c1i] : memref<32xi32>
        aie.objectfifo.release @self(Produce, 1)
        %r = aie.objectfifo.acquire @self(Consume, 1) : memref<32xi32>
        %o = aie.objectfifo.acquire @out(Produce, 1) : memref<32xi32>
        %y = memref.load %r[%c1i] : memref<32xi32>
        memref.store %y, %o[%c1i] : memref<32xi32>
        aie.objectfifo.release @self(Consume, 1)
        aie.objectfifo.release @out(Produce, 1)
      }
      aie.end
    }
    aie.runtime_sequence @seq(%a: memref<128xi32>, %b: memref<128xi32>) {
      %tb = aiex.dma_configure_task_for @dout {
        aie.dma_bd(%b : memref<128xi32> offset = 0 len = 128)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%tb)
      aiex.dma_await_task(%tb)
      %ta = aiex.dma_configure_task_for @out {
        aie.dma_bd(%a : memref<128xi32> offset = 0 len = 128)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%ta)
      aiex.dma_await_task(%ta)
    }
  }
}
