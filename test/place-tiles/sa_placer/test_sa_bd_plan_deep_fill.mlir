//===- test_sa_bd_plan_deep_fill.mlir --------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: not aie-opt --split-input-file --aie-place-tiles="placer=sa_placer sa-seed=1" --aie-objectfifo-split --aie-objectfifo-verify --aie-assign-packet-ids --aie-objectfifo-allocate --aie-objectfifo-lower-dmas --aie-assign-bd-ids %s > %t 2> %t.err
// RUN: FileCheck %s --input-file=%t
// RUN: FileCheck %s --check-prefix=ERR --input-file=%t.err

// A mem tile forwards objects it receives by a five-dimensional walk (its
// two outer dimensions transposed, so not in order), one more than its BDs
// take, so each object is a chain of two BDs on the fill's
// pinned S2MM channel 0. A hand DMA program on the tile holds the other BD
// ids of channel 0's half. A pool walked whole would need one BD, but its
// fill's walk would not fit it, so the placer plans and allocation spends
// the fill's chains, and never walks the pool whole.

// Two ids left: the BD shortage is named.
// ERR: warning: SA placer's resource estimate is over capacity
// ERR: note: BD ids penalty={{[0-9]+}} on (1, 1)
// ERR: error: {{.*}}needs 4 buffer descriptors, but pinned S2MM DMA channel 0 of its tile has 2 left
// ERR-NOT: lays its objects out in one buffer

module @two_left {
  aie.device(npu2) {
    %sh = aie.logical_tile<ShimNOCTile>(?, ?)
    %mt = aie.logical_tile<MemTile>(1, 1)
    %nb = aie.logical_tile<MemTile>(2, 1)
    %hb = aie.buffer(%nb) {sym_name = "hand"} : memref<16xi32>
    aie.objectfifo @in(%sh, {%mt dimensionsFromStream [<size = 2, stride = 256>, <size = 2, stride = 512>, <size = 4, stride = 64>, <size = 8, stride = 8>, <size = 8, stride = 1>]}, 2 : i32) {cons_ports = [#aie.end_port<DMA : 0>]} : !aie.objectfifo<memref<1024xi32>>
    aie.objectfifo @out(%mt, {%sh}, 2 : i32) {prod_port = #aie.end_port<DMA : 1>} : !aie.objectfifo<memref<1024xi32>>
    aie.objectfifo.link [@in] -> [@out] ([] [])
    %md = aie.memtile_dma(%mt) {
      %s0 = aie.dma_start(MM2S, 0, ^MM2S0_0, ^end)
    ^MM2S0_0: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 0 : i32, next_bd_id = 1 : i32} aie.next_bd ^MM2S0_1
    ^MM2S0_1: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 1 : i32, next_bd_id = 2 : i32} aie.next_bd ^MM2S0_2
    ^MM2S0_2: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 2 : i32, next_bd_id = 3 : i32} aie.next_bd ^MM2S0_3
    ^MM2S0_3: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 3 : i32, next_bd_id = 4 : i32} aie.next_bd ^MM2S0_4
    ^MM2S0_4: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 4 : i32, next_bd_id = 5 : i32} aie.next_bd ^MM2S0_5
    ^MM2S0_5: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 5 : i32, next_bd_id = 6 : i32} aie.next_bd ^MM2S0_6
    ^MM2S0_6: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 6 : i32, next_bd_id = 7 : i32} aie.next_bd ^MM2S0_7
    ^MM2S0_7: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 7 : i32, next_bd_id = 8 : i32} aie.next_bd ^MM2S0_8
    ^MM2S0_8: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 8 : i32, next_bd_id = 9 : i32} aie.next_bd ^MM2S0_9
    ^MM2S0_9: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 9 : i32, next_bd_id = 10 : i32} aie.next_bd ^MM2S0_10
    ^MM2S0_10: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 10 : i32, next_bd_id = 11 : i32} aie.next_bd ^MM2S0_11
    ^MM2S0_11: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 11 : i32, next_bd_id = 12 : i32} aie.next_bd ^MM2S0_12
    ^MM2S0_12: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 12 : i32, next_bd_id = 13 : i32} aie.next_bd ^MM2S0_13
    ^MM2S0_13: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 13 : i32, next_bd_id = 14 : i32} aie.next_bd ^MM2S0_14
    ^MM2S0_14: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 14 : i32, next_bd_id = 15 : i32} aie.next_bd ^MM2S0_15
    ^MM2S0_15: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 15 : i32, next_bd_id = 16 : i32} aie.next_bd ^MM2S0_16
    ^MM2S0_16: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 16 : i32, next_bd_id = 17 : i32} aie.next_bd ^MM2S0_17
    ^MM2S0_17: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 17 : i32, next_bd_id = 18 : i32} aie.next_bd ^MM2S0_18
    ^MM2S0_18: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 18 : i32, next_bd_id = 19 : i32} aie.next_bd ^MM2S0_19
    ^MM2S0_19: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 19 : i32, next_bd_id = 20 : i32} aie.next_bd ^MM2S0_20
    ^MM2S0_20: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 20 : i32, next_bd_id = 21 : i32} aie.next_bd ^MM2S0_21
    ^MM2S0_21: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 21 : i32, next_bd_id = 0 : i32} aie.next_bd ^MM2S0_0
    ^end:
      aie.end
    }
  }
}

// -----

// Four ids left: each object's chain of two takes two of them.
// CHECK-LABEL: module @four_left
// CHECK:       aie.dma_start(S2MM, 0, ^[[F:bb[0-9]+]], ^{{bb[0-9]+}})
// CHECK:       ^[[F]]:
// CHECK:         aie.dma_bd(%in__cons__buf0 : memref<1024xi32> offset = 0 len = 512 sizes = [2, 4, 8, 8] strides = [512, 64, 8, 1]) {bd_id = 20 : i32, next_bd_id = 21 : i32}
// CHECK:         aie.dma_bd(%in__cons__buf0 : memref<1024xi32> offset = 256 len = 512 sizes = [2, 4, 8, 8] strides = [512, 64, 8, 1]) {bd_id = 21 : i32, next_bd_id = 22 : i32}
// CHECK:         aie.dma_bd(%in__cons__buf1 : memref<1024xi32> offset = 0 len = 512 sizes = [2, 4, 8, 8] strides = [512, 64, 8, 1]) {bd_id = 22 : i32, next_bd_id = 23 : i32}
// CHECK:         aie.dma_bd(%in__cons__buf1 : memref<1024xi32> offset = 256 len = 512 sizes = [2, 4, 8, 8] strides = [512, 64, 8, 1]) {bd_id = 23 : i32, next_bd_id = 20 : i32}
module @four_left {
  aie.device(npu2) {
    %sh = aie.logical_tile<ShimNOCTile>(?, ?)
    %mt = aie.logical_tile<MemTile>(1, 1)
    %nb = aie.logical_tile<MemTile>(2, 1)
    %hb = aie.buffer(%nb) {sym_name = "hand"} : memref<16xi32>
    aie.objectfifo @in(%sh, {%mt dimensionsFromStream [<size = 2, stride = 256>, <size = 2, stride = 512>, <size = 4, stride = 64>, <size = 8, stride = 8>, <size = 8, stride = 1>]}, 2 : i32) {cons_ports = [#aie.end_port<DMA : 0>]} : !aie.objectfifo<memref<1024xi32>>
    aie.objectfifo @out(%mt, {%sh}, 2 : i32) {prod_port = #aie.end_port<DMA : 1>} : !aie.objectfifo<memref<1024xi32>>
    aie.objectfifo.link [@in] -> [@out] ([] [])
    %md = aie.memtile_dma(%mt) {
      %s0 = aie.dma_start(MM2S, 0, ^MM2S0_0, ^end)
    ^MM2S0_0: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 0 : i32, next_bd_id = 1 : i32} aie.next_bd ^MM2S0_1
    ^MM2S0_1: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 1 : i32, next_bd_id = 2 : i32} aie.next_bd ^MM2S0_2
    ^MM2S0_2: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 2 : i32, next_bd_id = 3 : i32} aie.next_bd ^MM2S0_3
    ^MM2S0_3: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 3 : i32, next_bd_id = 4 : i32} aie.next_bd ^MM2S0_4
    ^MM2S0_4: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 4 : i32, next_bd_id = 5 : i32} aie.next_bd ^MM2S0_5
    ^MM2S0_5: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 5 : i32, next_bd_id = 6 : i32} aie.next_bd ^MM2S0_6
    ^MM2S0_6: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 6 : i32, next_bd_id = 7 : i32} aie.next_bd ^MM2S0_7
    ^MM2S0_7: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 7 : i32, next_bd_id = 8 : i32} aie.next_bd ^MM2S0_8
    ^MM2S0_8: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 8 : i32, next_bd_id = 9 : i32} aie.next_bd ^MM2S0_9
    ^MM2S0_9: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 9 : i32, next_bd_id = 10 : i32} aie.next_bd ^MM2S0_10
    ^MM2S0_10: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 10 : i32, next_bd_id = 11 : i32} aie.next_bd ^MM2S0_11
    ^MM2S0_11: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 11 : i32, next_bd_id = 12 : i32} aie.next_bd ^MM2S0_12
    ^MM2S0_12: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 12 : i32, next_bd_id = 13 : i32} aie.next_bd ^MM2S0_13
    ^MM2S0_13: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 13 : i32, next_bd_id = 14 : i32} aie.next_bd ^MM2S0_14
    ^MM2S0_14: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 14 : i32, next_bd_id = 15 : i32} aie.next_bd ^MM2S0_15
    ^MM2S0_15: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 15 : i32, next_bd_id = 16 : i32} aie.next_bd ^MM2S0_16
    ^MM2S0_16: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 16 : i32, next_bd_id = 17 : i32} aie.next_bd ^MM2S0_17
    ^MM2S0_17: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 17 : i32, next_bd_id = 18 : i32} aie.next_bd ^MM2S0_18
    ^MM2S0_18: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 18 : i32, next_bd_id = 19 : i32} aie.next_bd ^MM2S0_19
    ^MM2S0_19: aie.dma_bd(%hb : memref<16xi32> offset = 0 len = 16) {bd_id = 19 : i32, next_bd_id = 0 : i32} aie.next_bd ^MM2S0_0
    ^end:
      aie.end
    }
  }
}
