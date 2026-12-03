//===- test_place_lock_pair_peer_full.mlir ---------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: not aie-opt --split-input-file --pass-pipeline='builtin.module(aie-place-tiles,aie.device(aie-objectFifo-stateful-transform))' %s 2>&1 | FileCheck %s --check-prefix=SEQ
// RUN: not aie-opt --split-input-file --pass-pipeline='builtin.module(aie-place-tiles{placer=sa_placer sa-seed=1},aie.device(aie-objectFifo-stateful-transform))' %s 2>&1 | FileCheck %s --check-prefix=SA

// As test_place_lock_pair_peer.mlir, with 15 locks declared on the core's
// tile: with @out's pair, which its own DMA channel uses, 17 locks cannot leave
// it, against its 16, wherever @self's pair and the barrier go.
// SEQ:      error: no available compute tiles for placement (lock capacity unsatisfiable)
// SEQ:      note: locks that cannot leave this tile: 17 of its 16 (15 pinned, 2 in pools only it can hold, such as its own DMA channels')
// SA:  error: 'aie.tile' op could not place locks within tile lock capacity
// SA:  note: locks that cannot leave this tile: 17 of its 16 (15 pinned, 2 in pools only it can hold, such as its own DMA channels')

module @dma_pair_keeps_the_tile_full {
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
    %pin14 = aie.lock(%c, 14) {init = 0 : i32}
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

// -----

// The same core pinned to (0, 2).
// SEQ:      error: tile (0, 2) and the tiles its cores reach have too few locks left for it (lock capacity unsatisfiable)
// SEQ:      note: locks that cannot leave this tile: 17 of its 16 (15 pinned, 2 in pools only it can hold, such as its own DMA channels')
// SA:       note: locks that cannot leave this tile: 17 of its 16 (15 pinned, 2 in pools only it can hold, such as its own DMA channels')

module @dma_pair_keeps_the_pinned_tile_full {
  aie.device(npu2) {
    %shim = aie.logical_tile<ShimNOCTile>(?, ?)
    %c = aie.logical_tile<CoreTile>(0, 2)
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
    %pin14 = aie.lock(%c, 14) {init = 0 : i32}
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
