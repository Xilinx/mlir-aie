//===- resident.mlir -------------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-objectfifo-split %s | FileCheck %s
// RUN: aie-opt --aie-objectFifo-stateful-transform %s | FileCheck %s --check-prefix=STATEFUL

// A resident fifo's producer pool is the buffer resident for its global, which
// an earlier configuration filled: it starts full, like initialized objects,
// and nothing writes it. With no producer, the memtile sends it again whenever
// the core has room: one looping BD, no locks.

// CHECK: aie.objectfifo.pool @wts__pool(%{{.*}}) {buffers = [@weights], depth = 1 : i32, fifoName = "wts", resident = @w}
// CHECK: aie.objectfifo.pool @wts__cons__pool(%{{.*}}) {depth = 1 : i32, fifoName = "wts"}

// STATEFUL: %[[MEM:.*]] = aie.tile(0, 1)
// STATEFUL-NOT: wts__buf
// STATEFUL-NOT: aie.lock(%[[MEM]])
// STATEFUL: %weights = aie.buffer(%[[MEM]]) {resident = @w, sym_name = "weights"} : memref<256xi32>
// STATEFUL: aie.memtile_dma(%[[MEM]]) {
// STATEFUL-NEXT: aie.dma_start(MM2S, 0, ^bb1, ^bb2)
// STATEFUL-NEXT: ^bb1:
// STATEFUL-NEXT: aie.dma_bd(%weights : memref<256xi32> offset = 0 len = 256)
// STATEFUL-NEXT: aie.next_bd ^bb1
module @resident_fifo {
  memref.global "private" @w : memref<256xi32>
  aie.device(npu2) @read {
    %shim = aie.tile(0, 0)
    %mem = aie.tile(0, 1)
    %core = aie.tile(0, 2)
    %held = aie.buffer(%mem) {sym_name = "weights", resident = @w} : memref<256xi32>
    aie.objectfifo @wts(%mem, {%core}, 1 : i32) {resident = @w} : !aie.objectfifo<memref<256xi32>>
    aie.objectfifo @out(%core, {%shim}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.core(%core) {
      %w = aie.objectfifo.acquire @wts(Consume, 1) : memref<256xi32>
      %o = aie.objectfifo.acquire @out(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @out(Produce, 1)
      aie.objectfifo.release @wts(Consume, 1)
      aie.end
    }
  }
}
