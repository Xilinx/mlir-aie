//===- out_of_order_join_multi_object_drain.mlir ----------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A mem tile joins two sources out of order, each giving two of its objects a
// round, and drains the joined object to a core. The drain takes the pieces
// in the order each source's packets arrive in, one descriptor a piece,
// taking a count of its source's pair each. A mem tile has no core to
// replenish an out-of-order channel, so both sources are bounded.

// RUN: aie-opt --aie-objectfifo-split %s | FileCheck %s --check-prefix=SPLIT
// RUN: aie-opt --aie-objectfifo-split --aie-assign-packet-ids --aie-objectfifo-allocate --aie-objectfifo-insert-core-queue-pushes --aie-objectfifo-lower-cores --aie-objectfifo-lower-dmas --aie-assign-lock-ids --aie-assign-buffer-addresses --aie-assign-bd-ids %s | FileCheck %s

// SPLIT: aie.objectfifo.dma_endpoint @a__cons__dma(%{{.*}}) fills @j__pool {{{.*}}segments = [@s0, @s1]}
// SPLIT: aie.objectfifo.dma_endpoint @b__cons__dma(%{{.*}}) fills @j__pool {{{.*}}segments = [@s2, @s3]}
// SPLIT: aie.objectfifo.segment @s1 {locksOf = @s0, offset = 16 : i32, size = 16 : i32}
// SPLIT: aie.objectfifo.segment @s3 {locksOf = @s2, offset = 48 : i32, size = 16 : i32}
// SPLIT: aie.objectfifo.dma_endpoint @j__prod__dma(%{{.*}}) drains @j__pool {fifoName = "j", segments = [@s0, @s1, @s2, @s3]}

// Two sources, two bounded passes, two objects each: eight packets.
// CHECK: aie.lock(%{{.*}}, 0) {init = 2 : i32, sym_name = "j__prodlock0"}
// CHECK: aie.lock(%{{.*}}, 2) {init = 2 : i32, sym_name = "j__prodlock2"}
// CHECK: aie.dma_start(S2MM, 0, ^{{.*}}, ^{{.*}}, repeat_count = 7) {out_of_order}
// CHECK: aie.dma_start(MM2S, 0,
// CHECK: aie.use_lock(%j__conslock0, AcquireGreaterEqual
// CHECK-NEXT: aie.dma_bd(%j__buf0 : memref<64xi32> offset = 0 len = 16)
// CHECK: aie.use_lock(%j__conslock0, AcquireGreaterEqual
// CHECK-NEXT: aie.dma_bd(%j__buf0 : memref<64xi32> offset = 16 len = 16)
// CHECK: aie.use_lock(%j__conslock2, AcquireGreaterEqual
// CHECK-NEXT: aie.dma_bd(%j__buf0 : memref<64xi32> offset = 32 len = 16)
// CHECK: aie.use_lock(%j__conslock2, AcquireGreaterEqual
// CHECK-NEXT: aie.dma_bd(%j__buf0 : memref<64xi32> offset = 48 len = 16)

module @join_drained_by_dma {
  aie.device(npu2) {
    %tile_0_1 = aie.tile(0, 1)
    %tile_0_2 = aie.tile(0, 2)
    %tile_1_2 = aie.tile(1, 2)
    %tile_0_3 = aie.tile(0, 3)
    aie.objectfifo @a(%tile_0_2, {%tile_0_1}, 2 : i32) {cons_ports = [#aie.end_port<DMA : 0>], iter_count = 2 : i32, transport = #aie.transport<dma, packet = #aie.packet_info<>, out_of_order = true>} : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @b(%tile_1_2, {%tile_0_1}, 2 : i32) {cons_ports = [#aie.end_port<DMA : 0>], iter_count = 2 : i32, transport = #aie.transport<dma, packet = #aie.packet_info<>, out_of_order = true>} : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @j(%tile_0_1, {%tile_0_3}, 1 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.link [@a, @b] -> [@j]([0, 32] [])
    %core_0_2 = aie.core(%tile_0_2) {
      %1 = aie.objectfifo.acquire @a(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @a(Produce, 1)
      aie.end
    }
    %core_1_2 = aie.core(%tile_1_2) {
      %1 = aie.objectfifo.acquire @b(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @b(Produce, 1)
      aie.end
    }
    %core_0_3 = aie.core(%tile_0_3) {
      %1 = aie.objectfifo.acquire @j(Consume, 1) : memref<64xi32>
      aie.objectfifo.release @j(Consume, 1)
      aie.end
    }
  }
}
