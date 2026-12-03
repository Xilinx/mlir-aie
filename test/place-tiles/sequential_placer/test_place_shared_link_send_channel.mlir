// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// RUN: aie-opt --verify-diagnostics --aie-place-tiles --aie-objectfifo-split --aie-assign-packet-ids --aie-objectfifo-allocate %s | FileCheck %s
// RUN: aie-opt --verify-diagnostics --aie-place-tiles='placer=sa_placer sa-seed=1' --aie-objectfifo-split --aie-assign-packet-ids --aie-objectfifo-allocate %s | FileCheck %s
// RUN: aie-opt --aie-place-tiles --aie-objectfifo-split --aie-assign-packet-ids --aie-objectfifo-allocate --aie-objectfifo-lower-dmas %s | FileCheck %s --check-prefix=TAGS
// RUN: aie-opt --aie-place-tiles --aie-objectfifo-split --aie-assign-packet-ids --aie-objectfifo-allocate --aie-objectfifo-lower-dmas --aie-objectfifo-lower-cores %s | FileCheck %s --check-prefix=PUSH

// A core's lane distributed on its own tile, the pool written in place, sends
// three pieces to three cores. Pinned to one MM2S as packet flows, the pieces
// take one output channel: the core's release of the lane pushes a descriptor
// of each piece, so the core, not a fifo of its own, submits their sends.
// CHECK-LABEL: module @shared_link_send_channel
// CHECK-DAG: aie.objectfifo.dma_endpoint @p0__prod__dma{{.*}}channelIndex = 0{{.*}}release_strategy = #aie.release_strategy<push_queue>
// CHECK-DAG: aie.objectfifo.dma_endpoint @p1__prod__dma{{.*}}channelIndex = 0{{.*}}release_strategy = #aie.release_strategy<push_queue>
// CHECK-DAG: aie.objectfifo.dma_endpoint @p2__prod__dma{{.*}}channelIndex = 0{{.*}}release_strategy = #aie.release_strategy<push_queue>

// The lane's filler names each buffer's three descriptors, one a piece, and
// each release of the lane's object pushes the three for the buffer it frees.
// TAGS: aie.objectfifo.core_endpoint {{.*}}core_push = #aie.core_push<channel = 0, bd_tags = [0, 2, 4, 1, 3, 5]>
// PUSH-LABEL: module @shared_link_send_channel
// PUSH: aie.core
// PUSH: scf.index_switch
// PUSH: aie.dma_push_queue(MM2S : 0) {bd_tag = 0 : i32}
// PUSH: aie.dma_push_queue(MM2S : 0) {bd_tag = 1 : i32}
// PUSH: scf.index_switch
// PUSH: aie.dma_push_queue(MM2S : 0) {bd_tag = 2 : i32}
// PUSH: aie.dma_push_queue(MM2S : 0) {bd_tag = 3 : i32}
// PUSH: scf.index_switch
// PUSH: aie.dma_push_queue(MM2S : 0) {bd_tag = 4 : i32}
// PUSH: aie.dma_push_queue(MM2S : 0) {bd_tag = 5 : i32}

module @shared_link_send_channel {
  aie.device(npu2) {
    %shim = aie.logical_tile<ShimNOCTile>(?, ?)
    %source = aie.logical_tile<CoreTile>(?, ?)
    %c0 = aie.logical_tile<CoreTile>(?, ?)
    %c1 = aie.logical_tile<CoreTile>(?, ?)
    %c2 = aie.logical_tile<CoreTile>(?, ?)
    aie.objectfifo @in(%shim, {%source}, 2 : i32) : !aie.objectfifo<memref<48xi32>>
    aie.objectfifo @lane(%source, {%source}, 2 : i32) : !aie.objectfifo<memref<48xi32>>
    aie.objectfifo.allocate @lane(%source)
    aie.objectfifo @p0(%source, {%c0}, 2 : i32) {transport = #aie.transport<dma, packet = #aie.packet_info<>>, prod_port = #aie.end_port<DMA : 0>} : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @p1(%source, {%c1}, 2 : i32) {transport = #aie.transport<dma, packet = #aie.packet_info<>>, prod_port = #aie.end_port<DMA : 0>} : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @p2(%source, {%c2}, 2 : i32) {transport = #aie.transport<dma, packet = #aie.packet_info<>>, prod_port = #aie.end_port<DMA : 0>} : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo.link [@lane] -> [@p0, @p1, @p2]([] [0, 16, 32])
    %core = aie.core(%source) {
      %i = aie.objectfifo.acquire @in(Consume, 1) : memref<48xi32>
      %l = aie.objectfifo.acquire @lane(Produce, 1) : memref<48xi32>
      aie.objectfifo.release @in(Consume, 1)
      aie.objectfifo.release @lane(Produce, 1)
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
