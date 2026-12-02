//===- fill_in_pieces_readers.mlir -----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --split-input-file --aie-objectfifo-split %s | FileCheck %s --check-prefix=SPLIT
// RUN: aie-opt --split-input-file --aie-objectFifo-stateful-transform %s | FileCheck %s

// A producer core filling its consumers' objects in pieces serves several
// consumers once its pool is allocated on its own tile: it fills each whole
// object of the pool a piece at a time, and every reader takes whole objects,
// in place where it reaches the pool and by the broadcast otherwise. Each
// reader's whole-object segment has its own lock pair; the producer takes all
// their produce locks on an object's first piece and releases all their
// consume locks on its last.

// SPLIT-LABEL: module @readers
// SPLIT:      aie.objectfifo.pool @L__pool(%{{.*}}tile_0_2) {depth = 2 : i32, fifoName = "L"} : memref<768xbf16> {
// SPLIT-NEXT:   aie.objectfifo.segment @s0 {offset = 0 : i32, size = 768 : i32}
// SPLIT-NEXT:   aie.objectfifo.segment @s1 {offset = 0 : i32, size = 768 : i32}
// SPLIT:      aie.objectfifo.core_endpoint @L__prod(%{{.*}}tile_0_2) fills @L__pool {parts = 2 : i64, segments = [@s0, @s1]}
// SPLIT:      aie.objectfifo.dma_endpoint @L__prod__dma(%{{.*}}tile_0_2) drains @L__pool {fifoName = "L", segments = [@s0]}
// SPLIT:      aie.objectfifo.core_endpoint @L__cons0(%{{.*}}tile_0_2) drains @L__pool {segments = [@s1]}
// SPLIT:      aie.objectfifo.pool @L__cons1__pool(%{{.*}}tile_3_2) {depth = 2 : i32, fifoName = "L"} : memref<768xbf16>
// SPLIT:      aie.objectfifo.acquire @L__prod(1) : memref<384xbf16>
// SPLIT:      aie.objectfifo.acquire @L__cons0(1) : memref<768xbf16>

// CHECK-LABEL: module @readers
// CHECK-DAG:   %[[P0:.*]] = aie.lock(%{{.*}}tile_0_2) {init = 2 : i32, sym_name = "L__prodlock0"}
// CHECK-DAG:   %[[C0:.*]] = aie.lock(%{{.*}}tile_0_2) {init = 0 : i32, sym_name = "L__conslock0"}
// CHECK-DAG:   %[[P1:.*]] = aie.lock(%{{.*}}tile_0_2) {init = 2 : i32, sym_name = "L__prodlock1"}
// CHECK-DAG:   %[[C1:.*]] = aie.lock(%{{.*}}tile_0_2) {init = 0 : i32, sym_name = "L__conslock1"}
// CHECK:       aie.core(%{{.*}}tile_0_2)
// CHECK:         scf.if
// CHECK-NEXT:      aie.use_lock(%[[P0]], AcquireGreaterEqual
// CHECK-NEXT:      aie.use_lock(%[[P1]], AcquireGreaterEqual
// CHECK:         func.call @fill
// CHECK:         scf.if
// CHECK-NEXT:      aie.use_lock(%[[C0]], Release
// CHECK-NEXT:      aie.use_lock(%[[C1]], Release
// CHECK:         aie.use_lock(%[[C1]], AcquireGreaterEqual
// CHECK:         func.call @use
// CHECK:         aie.use_lock(%[[P1]], Release

module @readers {
  aie.device(npu2) {
    %cp = aie.tile(0, 2)
    %c3 = aie.tile(3, 2)
    aie.objectfifo @L(%cp, {%cp, %c3}, 2 : i32) : !aie.objectfifo<memref<384xbf16>> -> !aie.objectfifo<memref<768xbf16>>
    aie.objectfifo.allocate @L(%cp)
    func.func private @fill(memref<384xbf16>)
    func.func private @use(memref<768xbf16>)
    aie.core(%cp) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      scf.for %i = %c0 to %c2 step %c1 {
        %p = aie.objectfifo.acquire @L(Produce, 1) : memref<384xbf16>
        func.call @fill(%p) : (memref<384xbf16>) -> ()
        aie.objectfifo.release @L(Produce, 1)
      }
      %o = aie.objectfifo.acquire @L(Consume, 1) : memref<768xbf16>
      func.call @use(%o) : (memref<768xbf16>) -> ()
      aie.objectfifo.release @L(Consume, 1)
      aie.end
    }
    aie.core(%c3) {
      %o = aie.objectfifo.acquire @L(Consume, 1) : memref<768xbf16>
      func.call @use(%o) : (memref<768xbf16>) -> ()
      aie.objectfifo.release @L(Consume, 1)
      aie.end
    }
  }
}

// -----

// Its readers may be links too: an in-place distribute on the producer's tile
// (to d1 there and d2 on %c2) takes its pieces of each object, and a join on
// a mem tile takes whole objects by the broadcast. The pool leads with the
// broadcast's whole-object segment, ahead of the distribute's pieces.

// SPLIT-LABEL: module @linked_readers
// SPLIT:      aie.objectfifo.pool @L__cons0__pool(%{{.*}}tile_0_2) {depth = 2 : i32, fifoName = "L"} : memref<768xbf16> {
// SPLIT-NEXT:   aie.objectfifo.segment @s0 {offset = 0 : i32, size = 768 : i32}
// SPLIT-NEXT:   aie.objectfifo.segment @s1 {offset = 0 : i32, size = 384 : i32}
// SPLIT-NEXT:   aie.objectfifo.segment @s2 {offset = 384 : i32, size = 384 : i32}
// SPLIT:      aie.objectfifo.core_endpoint @L__prod(%{{.*}}tile_0_2) fills @L__cons0__pool {parts = 2 : i64, segments = [@s0, @s1, @s2]}
// SPLIT:      aie.objectfifo.dma_endpoint @L__prod__dma(%{{.*}}tile_0_2) drains @L__cons0__pool {fifoName = "L", segments = [@s0]}
// SPLIT:      aie.objectfifo.core_endpoint @d1__cons(%{{.*}}tile_0_2) drains @L__cons0__pool {segments = [@s1]}
// SPLIT:      aie.objectfifo.dma_endpoint @d2__prod__dma(%{{.*}}tile_0_2) drains @L__cons0__pool {fifoName = "d2", segments = [@s2]}

// CHECK-LABEL: module @linked_readers
// CHECK-DAG:   %[[P0:.*]] = aie.lock(%{{.*}}tile_0_2) {init = 2 : i32, sym_name = "L__cons0__prodlock0"}
// CHECK-DAG:   %[[C0:.*]] = aie.lock(%{{.*}}tile_0_2) {init = 0 : i32, sym_name = "L__cons0__conslock0"}
// CHECK-DAG:   %[[P1:.*]] = aie.lock(%{{.*}}tile_0_2) {init = 2 : i32, sym_name = "L__cons0__prodlock1"}
// CHECK-DAG:   %[[C1:.*]] = aie.lock(%{{.*}}tile_0_2) {init = 0 : i32, sym_name = "L__cons0__conslock1"}
// CHECK-DAG:   %[[P2:.*]] = aie.lock(%{{.*}}tile_0_2) {init = 2 : i32, sym_name = "L__cons0__prodlock2"}
// CHECK-DAG:   %[[C2:.*]] = aie.lock(%{{.*}}tile_0_2) {init = 0 : i32, sym_name = "L__cons0__conslock2"}
// CHECK:       aie.core(%{{.*}}tile_0_2)
// CHECK:         scf.if
// CHECK-NEXT:      aie.use_lock(%[[P0]], AcquireGreaterEqual
// CHECK-NEXT:      aie.use_lock(%[[P1]], AcquireGreaterEqual
// CHECK-NEXT:      aie.use_lock(%[[P2]], AcquireGreaterEqual
// CHECK:         func.call @fill
// CHECK:         scf.if
// CHECK-NEXT:      aie.use_lock(%[[C0]], Release
// CHECK-NEXT:      aie.use_lock(%[[C1]], Release
// CHECK-NEXT:      aie.use_lock(%[[C2]], Release
// CHECK:         aie.use_lock(%[[C1]], AcquireGreaterEqual
// CHECK:         func.call @use
// CHECK:         aie.use_lock(%[[P1]], Release

module @linked_readers {
  aie.device(npu2) {
    %cp = aie.tile(0, 2)
    %c1 = aie.tile(1, 2)
    %c2 = aie.tile(2, 2)
    %c3 = aie.tile(3, 2)
    %c4 = aie.tile(4, 2)
    %mem = aie.tile(0, 1)
    aie.objectfifo @L(%cp, {%cp, %mem}, [0 : i32, 2 : i32, 2 : i32]) : !aie.objectfifo<memref<384xbf16>> -> !aie.objectfifo<memref<768xbf16>>
    aie.objectfifo.allocate @L(%cp)
    aie.objectfifo @d1(%cp, {%cp}, [1 : i32, 2 : i32]) : !aie.objectfifo<memref<384xbf16>>
    aie.objectfifo.allocate @d1(%cp)
    aie.objectfifo @d2(%cp, {%c2}, 2 : i32) : !aie.objectfifo<memref<384xbf16>>
    aie.objectfifo.link [@L] -> [@d1, @d2]([] [0, 384])
    aie.objectfifo @K(%c4, {%mem}, 2 : i32) : !aie.objectfifo<memref<768xbf16>>
    aie.objectfifo @m(%mem, {%c3}, 2 : i32) : !aie.objectfifo<memref<1536xbf16>>
    aie.objectfifo.link [@L, @K] -> [@m]([0, 768] [])
    func.func private @fill(memref<384xbf16>)
    func.func private @use(memref<384xbf16>)
    func.func private @use2(memref<1536xbf16>)
    func.func private @fill2(memref<768xbf16>)
    aie.core(%cp) {
      %c0 = arith.constant 0 : index
      %c1i = arith.constant 1 : index
      %n4 = arith.constant 4 : index
      scf.for %i = %c0 to %n4 step %c1i {
        %p = aie.objectfifo.acquire @L(Produce, 1) : memref<384xbf16>
        func.call @fill(%p) : (memref<384xbf16>) -> ()
        aie.objectfifo.release @L(Produce, 1)
      }
      scf.for %j = %c0 to %c1i step %c1i {
        %o = aie.objectfifo.acquire @d1(Consume, 1) : memref<384xbf16>
        func.call @use(%o) : (memref<384xbf16>) -> ()
        aie.objectfifo.release @d1(Consume, 1)
      }
      aie.end
    }
    aie.core(%c2) {
      %o = aie.objectfifo.acquire @d2(Consume, 1) : memref<384xbf16>
      func.call @use(%o) : (memref<384xbf16>) -> ()
      aie.objectfifo.release @d2(Consume, 1)
      aie.end
    }
    aie.core(%c4) {
      %k = aie.objectfifo.acquire @K(Produce, 1) : memref<768xbf16>
      func.call @fill2(%k) : (memref<768xbf16>) -> ()
      aie.objectfifo.release @K(Produce, 1)
      aie.end
    }
    aie.core(%c3) {
      %o = aie.objectfifo.acquire @m(Consume, 1) : memref<1536xbf16>
      func.call @use2(%o) : (memref<1536xbf16>) -> ()
      aie.objectfifo.release @m(Consume, 1)
      aie.end
    }
  }
}
