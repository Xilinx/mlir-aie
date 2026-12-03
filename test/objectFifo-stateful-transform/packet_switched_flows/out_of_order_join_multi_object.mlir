//===- out_of_order_join_multi_object.mlir ----------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Two cores join out of order on a third, each giving two of its objects a
// round into its half of the joined object. An out-of-order sender's
// descriptor fills one whole receiving descriptor, so each half is two
// object-sized segments, one receiving descriptor each, the second counting
// on the first's lock pair (locksOf): the join tile holds a pair per source,
// each counting two objects, and the reader takes two counts of each.

// RUN: aie-opt --aie-objectfifo-split %s | FileCheck %s --check-prefix=SPLIT
// RUN: aie-opt --aie-objectfifo-split --aie-assign-packet-ids --aie-objectfifo-allocate --aie-objectfifo-insert-core-queue-pushes --aie-objectfifo-lower-cores --aie-objectfifo-lower-dmas --aie-assign-lock-ids --aie-assign-buffer-addresses --aie-assign-bd-ids %s | FileCheck %s

// SPLIT:       aie.objectfifo.dma_endpoint @a__cons__dma(%{{.*}}) fills @j__pool {{.*}}segments = [@s0, @s1]}
// SPLIT:       aie.objectfifo.dma_endpoint @b__cons__dma(%{{.*}}) fills @j__pool {{.*}}segments = [@s2, @s3]}
// SPLIT:       aie.objectfifo.pool @j__pool(%{{.*}}) {depth = 1 : i32, fifoName = "j"} : memref<64xi32> {
// SPLIT-NEXT:    aie.objectfifo.segment @s0 {offset = 0 : i32, size = 16 : i32}
// SPLIT-NEXT:    aie.objectfifo.segment @s1 {locksOf = @s0, offset = 16 : i32, size = 16 : i32}
// SPLIT-NEXT:    aie.objectfifo.segment @s2 {offset = 32 : i32, size = 16 : i32}
// SPLIT-NEXT:    aie.objectfifo.segment @s3 {locksOf = @s2, offset = 48 : i32, size = 16 : i32}
// SPLIT:       aie.objectfifo.core_endpoint @j__cons(%{{.*}}) drains @j__pool {segments = [@s0, @s1, @s2, @s3]}

// One pair per source, each counting both of its objects.
// CHECK-DAG:   %j__prodlock0 = aie.lock(%tile_2_5, {{[0-9]+}}) {init = 2 : i32, sym_name = "j__prodlock0"}
// CHECK-DAG:   %j__conslock0 = aie.lock(%tile_2_5, {{[0-9]+}}) {init = 0 : i32, sym_name = "j__conslock0"}
// CHECK-DAG:   %j__prodlock2 = aie.lock(%tile_2_5, {{[0-9]+}}) {init = 2 : i32, sym_name = "j__prodlock2"}
// CHECK-DAG:   %j__conslock2 = aie.lock(%tile_2_5, {{[0-9]+}}) {init = 0 : i32, sym_name = "j__conslock2"}
// CHECK-NOT:   j__prodlock1
// CHECK-NOT:   j__prodlock3
// The reader takes a count per segment, and frees four receiving
// descriptors a joined object toward replenishing the channel.
// CHECK:       %core_2_5 = aie.core(%tile_2_5) {
// CHECK:         aie.use_lock(%j__conslock0, AcquireGreaterEqual
// CHECK-NEXT:    aie.use_lock(%j__conslock0, AcquireGreaterEqual
// CHECK-NEXT:    aie.use_lock(%j__conslock2, AcquireGreaterEqual
// CHECK-NEXT:    aie.use_lock(%j__conslock2, AcquireGreaterEqual
// CHECK:         aie.use_lock(%j__prodlock0, Release
// CHECK-NEXT:    aie.use_lock(%j__prodlock0, Release
// CHECK-NEXT:    aie.use_lock(%j__prodlock2, Release
// CHECK-NEXT:    aie.use_lock(%j__prodlock2, Release
// CHECK:         %[[FOUR:.*]] = arith.constant 4 : i32
// CHECK:         arith.subi %{{.*}}, %[[FOUR]]
// @a's sender names its two receiving descriptors, one per object.
// CHECK:       aie.dma_bd(%a__buf0{{.*}}out_of_order_id = [[A0:[0-9]+]] : i32}
// CHECK:       aie.dma_bd(%a__buf1{{.*}}out_of_order_id = [[A1:[0-9]+]] : i32}
// Four object-sized receiving descriptors on one out-of-order channel, each
// taking and giving one count of its source's pair.
// CHECK:       aie.dma_start(S2MM, 0, {{.*}}) {out_of_order}
// CHECK:       aie.use_lock(%j__prodlock0, AcquireGreaterEqual, %{{.*}})
// CHECK:       aie.dma_bd(%j__buf0 : memref<64xi32> offset = 0 len = 16) {bd_id = [[A0]] : i32
// CHECK:       aie.use_lock(%j__conslock0, Release, %{{.*}})
// CHECK:       aie.use_lock(%j__prodlock0, AcquireGreaterEqual, %{{.*}})
// CHECK:       aie.dma_bd(%j__buf0 : memref<64xi32> offset = 16 len = 16) {bd_id = [[A1]] : i32
// CHECK:       aie.use_lock(%j__conslock0, Release, %{{.*}})
// CHECK:       aie.use_lock(%j__prodlock2, AcquireGreaterEqual, %{{.*}})
// CHECK:       aie.dma_bd(%j__buf0 : memref<64xi32> offset = 32 len = 16) {bd_id = [[B0:[0-9]+]] : i32
// CHECK:       aie.use_lock(%j__conslock2, Release, %{{.*}})
// CHECK:       aie.use_lock(%j__prodlock2, AcquireGreaterEqual, %{{.*}})
// CHECK:       aie.dma_bd(%j__buf0 : memref<64xi32> offset = 48 len = 16) {bd_id = [[B1:[0-9]+]] : i32
// CHECK:       aie.use_lock(%j__conslock2, Release, %{{.*}})
// CHECK-NOT:   aie.dma_start(S2MM
// CHECK:       aie.dma_bd(%b__buf0{{.*}}out_of_order_id = [[B0]] : i32}
// CHECK:       aie.dma_bd(%b__buf1{{.*}}out_of_order_id = [[B1]] : i32}
module @join_two_objects_a_round {
  aie.device(npu2) {
    %tile_0_2 = aie.tile(0, 2)
    %tile_1_3 = aie.tile(1, 3)
    %tile_2_5 = aie.tile(2, 5)
    aie.objectfifo @a(%tile_0_2, {%tile_2_5}, 2 : i32) {cons_ports = [#aie.end_port<DMA : 0>], transport = #aie.transport<dma, packet = #aie.packet_info<>, out_of_order = true>} : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @b(%tile_1_3, {%tile_2_5}, 2 : i32) {cons_ports = [#aie.end_port<DMA : 0>], transport = #aie.transport<dma, packet = #aie.packet_info<>, out_of_order = true>} : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @j(%tile_2_5, {%tile_2_5}, 1 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.allocate @j(%tile_2_5)
    aie.objectfifo.link [@a, @b] -> [@j]([0, 32] [])
    %core_0_2 = aie.core(%tile_0_2) {
      %1 = aie.objectfifo.acquire @a(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @a(Produce, 1)
      %2 = aie.objectfifo.acquire @a(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @a(Produce, 1)
      aie.end
    }
    %core_1_3 = aie.core(%tile_1_3) {
      %1 = aie.objectfifo.acquire @b(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @b(Produce, 1)
      %2 = aie.objectfifo.acquire @b(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @b(Produce, 1)
      aie.end
    }
    %core_2_5 = aie.core(%tile_2_5) {
      %1 = aie.objectfifo.acquire @j(Consume, 1) : memref<64xi32>
      aie.objectfifo.release @j(Consume, 1)
      aie.end
    }
  }
}
