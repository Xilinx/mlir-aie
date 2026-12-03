//===- fill_in_pieces_pushed.mlir ------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-place-tiles --aie-objectfifo-split --aie-assign-packet-ids --aie-objectfifo-allocate --aie-objectfifo-lower-dmas %s | FileCheck %s --check-prefix=TAGS
// RUN: aie-opt --aie-place-tiles --aie-objectfifo-split --aie-assign-packet-ids --aie-objectfifo-allocate --aie-objectfifo-lower-dmas --aie-objectfifo-lower-cores %s | FileCheck %s --check-prefix=PUSH

// A core fills a lane in pieces on its own tile, a distribute there sending
// the lane's three segments to three cores, pinned to one MM2S as packet
// flows, which the core pushes. The release of a lane object's last piece
// pushes the descriptors of its three segments, as a whole object's release
// does; the other pieces' releases push nothing. The slot naming the next
// buffer to push moves on only with the last piece, outside the branch.

// TAGS: aie.objectfifo.core_endpoint @lane__prod({{.*}}core_push = #aie.core_push<channel = 0, bd_tags = [0, 2, 4, 1, 3, 5]>, parts = 12 : i64
// PUSH-LABEL: module @pushed_pieces
// PUSH:      aie.core
// PUSH:        scf.for
// PUSH:          %[[LAST:.*]] = arith.cmpi eq, %{{.*}}, %c12_i32
// PUSH:          scf.if %[[LAST]] {
// PUSH-NEXT:       aie.use_lock(%lane__cons__conslock0, Release,
// PUSH:          scf.if %[[LAST]] {
// PUSH:            scf.index_switch
// PUSH:            aie.dma_push_queue(MM2S : 0) {bd_tag = 0 : i32}
// PUSH:            aie.dma_push_queue(MM2S : 0) {bd_tag = 1 : i32}
// PUSH:            scf.index_switch
// PUSH:            aie.dma_push_queue(MM2S : 0) {bd_tag = 2 : i32}
// PUSH:            aie.dma_push_queue(MM2S : 0) {bd_tag = 3 : i32}
// PUSH:            scf.index_switch
// PUSH:            aie.dma_push_queue(MM2S : 0) {bd_tag = 4 : i32}
// PUSH:            aie.dma_push_queue(MM2S : 0) {bd_tag = 5 : i32}
// PUSH:          arith.select %[[LAST]], %{{.*}}, %{{.*}} : index

module @pushed_pieces {
  aie.device(npu2) {
    %shim = aie.logical_tile<ShimNOCTile>(?, ?)
    %source = aie.logical_tile<CoreTile>(?, ?)
    %c0 = aie.logical_tile<CoreTile>(?, ?)
    %c1 = aie.logical_tile<CoreTile>(?, ?)
    %c2 = aie.logical_tile<CoreTile>(?, ?)
    aie.objectfifo @in(%shim, {%source}, 2 : i32) : !aie.objectfifo<memref<4xi32>>
    aie.objectfifo @lane(%source, {%source}, 2 : i32) : !aie.objectfifo<memref<4xi32>> -> !aie.objectfifo<memref<48xi32>>
    aie.objectfifo.allocate @lane(%source)
    aie.objectfifo @p0(%source, {%c0}, 2 : i32) {transport = #aie.transport<dma, packet = #aie.packet_info<>>, prod_port = #aie.end_port<DMA : 0>} : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @p1(%source, {%c1}, 2 : i32) {transport = #aie.transport<dma, packet = #aie.packet_info<>>, prod_port = #aie.end_port<DMA : 0>} : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @p2(%source, {%c2}, 2 : i32) {transport = #aie.transport<dma, packet = #aie.packet_info<>>, prod_port = #aie.end_port<DMA : 0>} : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo.link [@lane] -> [@p0, @p1, @p2]([] [0, 16, 32])
    %core = aie.core(%source) {
      %c0_ = arith.constant 0 : index
      %c1_ = arith.constant 1 : index
      %c12 = arith.constant 12 : index
      scf.for %k = %c0_ to %c12 step %c1_ {
        %i = aie.objectfifo.acquire @in(Consume, 1) : memref<4xi32>
        %l = aie.objectfifo.acquire @lane(Produce, 1) : memref<4xi32>
        %v = memref.load %i[%c0_] : memref<4xi32>
        memref.store %v, %l[%c0_] : memref<4xi32>
        aie.objectfifo.release @in(Consume, 1)
        aie.objectfifo.release @lane(Produce, 1)
      }
      aie.end
    }
    %core0 = aie.core(%c0) {
      %x = aie.objectfifo.acquire @p0(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @p0(Consume, 1)
      aie.end
    }
    %core1 = aie.core(%c1) {
      %x = aie.objectfifo.acquire @p1(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @p1(Consume, 1)
      aie.end
    }
    %core2 = aie.core(%c2) {
      %x = aie.objectfifo.acquire @p2(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @p2(Consume, 1)
      aie.end
    }
  }
}
