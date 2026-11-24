//===- long_object_chains.mlir ---------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --split-input-file --aie-objectFifo-stateful-transform %s | FileCheck %s

// A mem tile drain of a 262144-element bf16 object (131072 words, past npu2's
// 131071-word BD length) moves it as a chain of two BDs also where it repeats
// the object or sends it as packets: a repeat replays the whole chain, and
// every BD of the chain carries the packet header, its turn's in a dispatch.

// CHECK-LABEL: module @repeating_drain
// CHECK:       aie.dma_start(MM2S, 0, ^[[R0:bb[0-9]+]], ^{{bb[0-9]+}})
// CHECK:       ^[[R0]]:
// CHECK:         aie.dma_bd(%[[BUF:.*]] : memref<262144xbf16> offset = 0 len = 131072)
// CHECK:         aie.next_bd ^[[R1:bb[0-9]+]]
// CHECK:       ^[[R1]]:
// CHECK:         aie.dma_bd(%[[BUF]] : memref<262144xbf16> offset = 131072 len = 131072)
// CHECK:         aie.next_bd ^[[R2:bb[0-9]+]]
// CHECK:       ^[[R2]]:
// CHECK:         aie.dma_bd(%[[BUF]] : memref<262144xbf16> offset = 0 len = 131072)
// CHECK:         aie.next_bd ^[[R3:bb[0-9]+]]
// CHECK:       ^[[R3]]:
// CHECK:         aie.dma_bd(%[[BUF]] : memref<262144xbf16> offset = 131072 len = 131072)
// CHECK:         aie.next_bd ^[[R0]]
module @repeating_drain {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    %mem = aie.tile(0, 1)
    aie.objectfifo @in(%shim, {%mem}, 1 : i32) : !aie.objectfifo<memref<262144xbf16>>
    aie.objectfifo @in_fwd(%mem, {%shim}, 1 : i32) {repeat_count = 2 : i32} : !aie.objectfifo<memref<262144xbf16>>
    aie.objectfifo.link [@in] -> [@in_fwd]([] [])
  }
}

// -----

// CHECK-LABEL: module @packet_source
// CHECK:       aie.dma_start(MM2S, 0, ^[[P0:bb[0-9]+]], ^{{bb[0-9]+}})
// CHECK:       ^[[P0]]:
// CHECK:         aie.dma_bd_packet(0, 3)
// CHECK-NEXT:    aie.dma_bd(%[[BUF:.*]] : memref<262144xbf16> offset = 0 len = 131072)
// CHECK:         aie.next_bd ^[[P1:bb[0-9]+]]
// CHECK:       ^[[P1]]:
// CHECK:         aie.dma_bd_packet(0, 3)
// CHECK-NEXT:    aie.dma_bd(%[[BUF]] : memref<262144xbf16> offset = 131072 len = 131072)
// CHECK:         aie.next_bd ^[[P0]]
module @packet_source {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    %mem = aie.tile(0, 1)
    aie.objectfifo @in(%shim, {%mem}, 1 : i32) : !aie.objectfifo<memref<262144xbf16>>
    aie.objectfifo @in_fwd(%mem, {%shim}, 1 : i32) {transport = #aie.transport<dma, packet = #aie.packet_info<pkt_id = 3>>} : !aie.objectfifo<memref<262144xbf16>>
    aie.objectfifo.link [@in] -> [@in_fwd]([] [])
  }
}

// -----

// CHECK-LABEL: module @dispatch
// CHECK:       aie.dma_start(MM2S, 0, ^[[D0:bb[0-9]+]], ^{{bb[0-9]+}})
// CHECK:       ^[[D0]]:
// CHECK:         aie.dma_bd_packet(0, [[X:[0-9]+]])
// CHECK-NEXT:    aie.dma_bd(%[[BUF:.*]] : memref<262144xbf16> offset = 0 len = 131072)
// CHECK:         aie.dma_bd_packet(0, [[X]])
// CHECK-NEXT:    aie.dma_bd(%[[BUF]] : memref<262144xbf16> offset = 131072 len = 131072)
// CHECK:         aie.dma_bd_packet(0, [[Y:[0-9]+]])
// CHECK-NEXT:    aie.dma_bd(%[[BUF]] : memref<262144xbf16> offset = 0 len = 131072)
// CHECK:         aie.dma_bd_packet(0, [[Y]])
// CHECK-NEXT:    aie.dma_bd(%[[BUF]] : memref<262144xbf16> offset = 131072 len = 131072)
// CHECK:         aie.next_bd ^[[D0]]
module @dispatch {
  aie.device(npu2) {
    %shim0 = aie.tile(0, 0)
    %shim1 = aie.tile(1, 0)
    %mem = aie.tile(0, 1)
    aie.objectfifo @in(%shim0, {%mem}, 1 : i32) : !aie.objectfifo<memref<262144xbf16>>
    aie.objectfifo @x(%mem, {%shim0}, 1 : i32) : !aie.objectfifo<memref<262144xbf16>>
    aie.objectfifo @y(%mem, {%shim1}, 1 : i32) : !aie.objectfifo<memref<262144xbf16>>
    aie.objectfifo.link [@in] -> [@x, @y]([] []) {mode = #aie.link_mode<time>}
  }
}

// -----

// A dispatch walking its outputs' layout over an object past one BD's length
// peels the walk's outer dimension: each turn is two BDs, 64 elements apart,
// each walking the rest under the turn's header.
// CHECK-LABEL: module @dispatch_walk
// CHECK:       aie.dma_start(MM2S, 0, ^[[W0:bb[0-9]+]], ^{{bb[0-9]+}})
// CHECK:       ^[[W0]]:
// CHECK:         aie.dma_bd_packet(0, [[X:[0-9]+]])
// CHECK-NEXT:    aie.dma_bd(%[[BUF:.*]] : memref<262144xbf16> offset = 0 len = 131072 sizes = [4, 512, 64] strides = [65536, 128, 1])
// CHECK:         aie.dma_bd_packet(0, [[X]])
// CHECK-NEXT:    aie.dma_bd(%[[BUF]] : memref<262144xbf16> offset = 64 len = 131072 sizes = [4, 512, 64] strides = [65536, 128, 1])
// CHECK:         aie.dma_bd_packet(0, [[Y:[0-9]+]])
// CHECK-NEXT:    aie.dma_bd(%[[BUF]] : memref<262144xbf16> offset = 0 len = 131072 sizes = [4, 512, 64] strides = [65536, 128, 1])
module @dispatch_walk {
  aie.device(npu2) {
    %shim0 = aie.tile(0, 0)
    %shim1 = aie.tile(1, 0)
    %mem = aie.tile(0, 1)
    aie.objectfifo @in(%shim0, {%mem}, 1 : i32) : !aie.objectfifo<memref<262144xbf16>>
    aie.objectfifo @x(%mem dimensionsToStream [<size = 2, stride = 64>, <size = 4, stride = 65536>, <size = 512, stride = 128>, <size = 64, stride = 1>], {%shim0}, 1 : i32) : !aie.objectfifo<memref<262144xbf16>>
    aie.objectfifo @y(%mem dimensionsToStream [<size = 2, stride = 64>, <size = 4, stride = 65536>, <size = 512, stride = 128>, <size = 64, stride = 1>], {%shim1}, 1 : i32) : !aie.objectfifo<memref<262144xbf16>>
    aie.objectfifo.link [@in] -> [@x, @y]([] []) {mode = #aie.link_mode<time>}
  }
}
