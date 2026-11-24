//===- test_sa_bd_plan_chain.mlir ------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: not aie-opt --split-input-file --aie-place-tiles="placer=sa_placer sa-seed=1" --aie-objectfifo-split --aie-objectfifo-verify --aie-assign-packet-ids --aie-objectfifo-allocate --aie-objectfifo-lower-dmas --aie-assign-bd-ids %s > %t 2> %t.err
// RUN: FileCheck %s --input-file=%t
// RUN: FileCheck %s --check-prefix=ERR --input-file=%t.err

// A mem tile producer with no link sends one 262144-element bf16 object
// (131072 words, past npu2's 131071-word BD length) as a chain of two BDs on
// its pinned MM2S channel 0. A hand DMA program on the tile holds the other
// BD ids of channel 0's half, its buffer on the neighbouring mem tile. The SA
// placer counts the chain's two ids as aie-objectfifo-allocate spends them.

// One id left: the SA placer charges the shortfall, and allocation fails.
// ERR: warning: SA placer's resource estimate is over capacity
// ERR: note: BD ids penalty={{[0-9]+}} on (1, 1)
// ERR: error: {{.*}}needs 2 buffer descriptors, but pinned MM2S DMA channel 0
// ERR-NOT: warning:

module @one_left {
  aie.device(npu2) {
    %sh = aie.logical_tile<ShimNOCTile>(?, ?)
    %mt = aie.logical_tile<MemTile>(1, 1)
    %nb = aie.logical_tile<MemTile>(2, 1)
    %hb = aie.buffer(%nb) {sym_name = "hand"} : memref<16xi32>
    aie.objectfifo @w(%mt, {%sh}, 1 : i32) {prod_port = #aie.end_port<DMA : 0>} : !aie.objectfifo<memref<262144xbf16>> = [dense<1.0> : memref<262144xbf16>]
    %md = aie.memtile_dma(%mt) {
      %s0 = aie.dma_start(S2MM, 0, ^S2MM0_0, ^end)
    ^S2MM0_0: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 0 : i32, next_bd_id = 1 : i32} aie.next_bd ^S2MM0_1
    ^S2MM0_1: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 1 : i32, next_bd_id = 2 : i32} aie.next_bd ^S2MM0_2
    ^S2MM0_2: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 2 : i32, next_bd_id = 3 : i32} aie.next_bd ^S2MM0_3
    ^S2MM0_3: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 3 : i32, next_bd_id = 4 : i32} aie.next_bd ^S2MM0_4
    ^S2MM0_4: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 4 : i32, next_bd_id = 5 : i32} aie.next_bd ^S2MM0_5
    ^S2MM0_5: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 5 : i32, next_bd_id = 6 : i32} aie.next_bd ^S2MM0_6
    ^S2MM0_6: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 6 : i32, next_bd_id = 7 : i32} aie.next_bd ^S2MM0_7
    ^S2MM0_7: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 7 : i32, next_bd_id = 8 : i32} aie.next_bd ^S2MM0_8
    ^S2MM0_8: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 8 : i32, next_bd_id = 9 : i32} aie.next_bd ^S2MM0_9
    ^S2MM0_9: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 9 : i32, next_bd_id = 10 : i32} aie.next_bd ^S2MM0_10
    ^S2MM0_10: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 10 : i32, next_bd_id = 11 : i32} aie.next_bd ^S2MM0_11
    ^S2MM0_11: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 11 : i32, next_bd_id = 12 : i32} aie.next_bd ^S2MM0_12
    ^S2MM0_12: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 12 : i32, next_bd_id = 13 : i32} aie.next_bd ^S2MM0_13
    ^S2MM0_13: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 13 : i32, next_bd_id = 14 : i32} aie.next_bd ^S2MM0_14
    ^S2MM0_14: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 14 : i32, next_bd_id = 15 : i32} aie.next_bd ^S2MM0_15
    ^S2MM0_15: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 15 : i32, next_bd_id = 16 : i32} aie.next_bd ^S2MM0_16
    ^S2MM0_16: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 16 : i32, next_bd_id = 17 : i32} aie.next_bd ^S2MM0_17
    ^S2MM0_17: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 17 : i32, next_bd_id = 18 : i32} aie.next_bd ^S2MM0_18
    ^S2MM0_18: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 18 : i32, next_bd_id = 19 : i32} aie.next_bd ^S2MM0_19
    ^S2MM0_19: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 19 : i32, next_bd_id = 20 : i32} aie.next_bd ^S2MM0_20
    ^S2MM0_20: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 20 : i32, next_bd_id = 21 : i32} aie.next_bd ^S2MM0_21
    ^S2MM0_21: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 21 : i32, next_bd_id = 22 : i32} aie.next_bd ^S2MM0_22
    ^S2MM0_22: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 22 : i32, next_bd_id = 0 : i32} aie.next_bd ^S2MM0_0
    ^end:
      aie.end
    }
  }
}

// -----

// Two ids left: the chain takes both.
// CHECK-LABEL: module @two_left
// CHECK:       aie.dma_start(MM2S, 0, ^[[D0:bb[0-9]+]], ^{{bb[0-9]+}})
// CHECK:       ^[[D0]]:
// CHECK:         aie.dma_bd(%w__buf0 : memref<262144xbf16> offset = 0 len = 131072) {bd_id = 22 : i32, next_bd_id = 23 : i32}
// CHECK:         aie.dma_bd(%w__buf0 : memref<262144xbf16> offset = 131072 len = 131072) {bd_id = 23 : i32, next_bd_id = 22 : i32}

module @two_left {
  aie.device(npu2) {
    %sh = aie.logical_tile<ShimNOCTile>(?, ?)
    %mt = aie.logical_tile<MemTile>(1, 1)
    %nb = aie.logical_tile<MemTile>(2, 1)
    %hb = aie.buffer(%nb) {sym_name = "hand"} : memref<16xi32>
    aie.objectfifo @w(%mt, {%sh}, 1 : i32) {prod_port = #aie.end_port<DMA : 0>} : !aie.objectfifo<memref<262144xbf16>> = [dense<1.0> : memref<262144xbf16>]
    %md = aie.memtile_dma(%mt) {
      %s0 = aie.dma_start(S2MM, 0, ^S2MM0_0, ^end)
    ^S2MM0_0: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 0 : i32, next_bd_id = 1 : i32} aie.next_bd ^S2MM0_1
    ^S2MM0_1: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 1 : i32, next_bd_id = 2 : i32} aie.next_bd ^S2MM0_2
    ^S2MM0_2: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 2 : i32, next_bd_id = 3 : i32} aie.next_bd ^S2MM0_3
    ^S2MM0_3: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 3 : i32, next_bd_id = 4 : i32} aie.next_bd ^S2MM0_4
    ^S2MM0_4: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 4 : i32, next_bd_id = 5 : i32} aie.next_bd ^S2MM0_5
    ^S2MM0_5: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 5 : i32, next_bd_id = 6 : i32} aie.next_bd ^S2MM0_6
    ^S2MM0_6: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 6 : i32, next_bd_id = 7 : i32} aie.next_bd ^S2MM0_7
    ^S2MM0_7: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 7 : i32, next_bd_id = 8 : i32} aie.next_bd ^S2MM0_8
    ^S2MM0_8: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 8 : i32, next_bd_id = 9 : i32} aie.next_bd ^S2MM0_9
    ^S2MM0_9: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 9 : i32, next_bd_id = 10 : i32} aie.next_bd ^S2MM0_10
    ^S2MM0_10: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 10 : i32, next_bd_id = 11 : i32} aie.next_bd ^S2MM0_11
    ^S2MM0_11: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 11 : i32, next_bd_id = 12 : i32} aie.next_bd ^S2MM0_12
    ^S2MM0_12: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 12 : i32, next_bd_id = 13 : i32} aie.next_bd ^S2MM0_13
    ^S2MM0_13: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 13 : i32, next_bd_id = 14 : i32} aie.next_bd ^S2MM0_14
    ^S2MM0_14: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 14 : i32, next_bd_id = 15 : i32} aie.next_bd ^S2MM0_15
    ^S2MM0_15: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 15 : i32, next_bd_id = 16 : i32} aie.next_bd ^S2MM0_16
    ^S2MM0_16: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 16 : i32, next_bd_id = 17 : i32} aie.next_bd ^S2MM0_17
    ^S2MM0_17: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 17 : i32, next_bd_id = 18 : i32} aie.next_bd ^S2MM0_18
    ^S2MM0_18: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 18 : i32, next_bd_id = 19 : i32} aie.next_bd ^S2MM0_19
    ^S2MM0_19: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 19 : i32, next_bd_id = 20 : i32} aie.next_bd ^S2MM0_20
    ^S2MM0_20: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 20 : i32, next_bd_id = 21 : i32} aie.next_bd ^S2MM0_21
    ^S2MM0_21: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 21 : i32, next_bd_id = 0 : i32} aie.next_bd ^S2MM0_0
    ^end:
      aie.end
    }
  }
}
