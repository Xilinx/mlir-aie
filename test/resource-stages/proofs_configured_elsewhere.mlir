//===- proofs_configured_elsewhere.mlir ------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --split-input-file --aie-resource-stages %s | FileCheck %s

// @dev's core reads its row count from an RTP word its own sequence @seq
// writes, so aie-objectfifo-verify, which sees only @dev, proves angle's
// ratio to that count (1 to 24). @host's sequence configures @dev and runs
// @seq.

// @written: @host also writes @dev's RTP word itself, with another count, so
// the count need not hold; aie-annotate-shim-sharing drops every proof of
// @dev, and allocation gets none.
// CHECK-LABEL: module @written {
// CHECK: aie.shim_dma_allocation @angle__shim_alloc(%shim_noc_tile_1_0, MM2S, 0){{$}}

// @written_after: @host writes @dev's core tile after the configure region,
// where the array still holds @dev; the same holds.
// CHECK-LABEL: module @written_after
// CHECK: aie.shim_dma_allocation @angle__shim_alloc(%shim_noc_tile_1_0, MM2S, 0){{$}}

// @written_by_another_sequence: @host's @poke never configures @dev, but runs
// after @drive did, so the array may still hold @dev; the same holds.
// CHECK-LABEL: module @written_by_another_sequence
// CHECK: aie.shim_dma_allocation @angle__shim_alloc(%shim_noc_tile_1_0, MM2S, 0){{$}}

// @another_written: @host writes a word of another device, @other, and only
// runs @dev's sequence, so @dev keeps its proofs: the drop is per device.
// CHECK-LABEL: module @another_written
// CHECK: aie.shim_dma_allocation @angle__shim_alloc(%shim_noc_tile_1_0, MM2S, 0) {consumed_by = [#aie.consumed_by<output = @out__shim_alloc, input_bytes = 1, output_bytes = 24>]}

module @written {
  aie.device(npu2) @dev {
    %shim = aie.tile(0, 0)
    %shim1 = aie.tile(1, 0)
    %core = aie.tile(0, 2)
    aie.objectfifo @x(%shim, {%core}, 2 : i32) : !aie.objectfifo<memref<128xbf16>>
    aie.objectfifo @angle(%shim1, {%core}, 2 : i32) : !aie.objectfifo<memref<128xbf16>>
    aie.objectfifo @out(%core, {%shim}, 2 : i32) : !aie.objectfifo<memref<128xbf16>>
    %rtp = aie.buffer(%core) {sym_name = "rtp"} : memref<1xi32>
    %barrier = aie.lock(%core)
    aie.core(%core) {
      %c0 = arith.constant 0 : index
      %wait = arith.constant 1 : i32
      %c1 = arith.constant 1 : index
      scf.while : () -> () {
        %true = arith.constant true
        scf.condition(%true)
      } do {
        aie.use_lock(%barrier, Acquire, %wait)
        %n = memref.load %rtp[%c0] : memref<1xi32>
        aie.use_lock(%barrier, Release, %wait)
        %cols = arith.index_cast %n : i32 to index
        %a = aie.objectfifo.acquire @angle(Consume, 1) : memref<128xbf16>
        scf.for %j = %c0 to %cols step %c1 {
          %i = aie.objectfifo.acquire @x(Consume, 1) : memref<128xbf16>
          %o = aie.objectfifo.acquire @out(Produce, 1) : memref<128xbf16>
          aie.objectfifo.release @x(Consume, 1)
          aie.objectfifo.release @out(Produce, 1)
        }
        aie.objectfifo.release @angle(Consume, 1)
        scf.yield
      }
      aie.end
    }
    aie.runtime_sequence @seq(%a: memref<128xbf16>) {
      %c24 = arith.constant 24 : i32
      aiex.npu.rtp_write(@rtp, 0, %c24) : i32
      %c1 = arith.constant 1 : i32
      aiex.set_lock(%barrier, %c1)
    }
  }
  aie.device(npu2) @host {
    aie.runtime_sequence @drive(%a: memref<128xbf16>) {
      aiex.configure @dev {
        aiex.run @seq (%a) : (memref<128xbf16>)
        %c99 = arith.constant 99 : i32
        aiex.npu.rtp_write(@rtp, 0, %c99) : i32
      }
    }
  }
}

// -----

module @written_after {
  aie.device(npu2) @dev {
    %shim = aie.tile(0, 0)
    %shim1 = aie.tile(1, 0)
    %core = aie.tile(0, 2)
    aie.objectfifo @x(%shim, {%core}, 2 : i32) : !aie.objectfifo<memref<128xbf16>>
    aie.objectfifo @angle(%shim1, {%core}, 2 : i32) : !aie.objectfifo<memref<128xbf16>>
    aie.objectfifo @out(%core, {%shim}, 2 : i32) : !aie.objectfifo<memref<128xbf16>>
    %rtp = aie.buffer(%core) {sym_name = "rtp"} : memref<1xi32>
    %barrier = aie.lock(%core)
    aie.core(%core) {
      %c0 = arith.constant 0 : index
      %wait = arith.constant 1 : i32
      %c1 = arith.constant 1 : index
      scf.while : () -> () {
        %true = arith.constant true
        scf.condition(%true)
      } do {
        aie.use_lock(%barrier, Acquire, %wait)
        %n = memref.load %rtp[%c0] : memref<1xi32>
        aie.use_lock(%barrier, Release, %wait)
        %cols = arith.index_cast %n : i32 to index
        %a = aie.objectfifo.acquire @angle(Consume, 1) : memref<128xbf16>
        scf.for %j = %c0 to %cols step %c1 {
          %i = aie.objectfifo.acquire @x(Consume, 1) : memref<128xbf16>
          %o = aie.objectfifo.acquire @out(Produce, 1) : memref<128xbf16>
          aie.objectfifo.release @x(Consume, 1)
          aie.objectfifo.release @out(Produce, 1)
        }
        aie.objectfifo.release @angle(Consume, 1)
        scf.yield
      }
      aie.end
    }
    aie.runtime_sequence @seq(%a: memref<128xbf16>) {
      %c24 = arith.constant 24 : i32
      aiex.npu.rtp_write(@rtp, 0, %c24) : i32
      %c1 = arith.constant 1 : i32
      aiex.set_lock(%barrier, %c1)
    }
  }
  aie.device(npu2) @host {
    aie.runtime_sequence @drive(%a: memref<128xbf16>) {
      aiex.configure @dev {
        aiex.run @seq (%a) : (memref<128xbf16>)
      }
      %addr = arith.constant 1024 : i32
      %c99 = arith.constant 99 : i32
      aiex.npu.write32(%addr, %c99) {column = 0 : i32, row = 2 : i32} : i32, i32
    }
  }
}

// -----

module @written_by_another_sequence {
  aie.device(npu2) @dev {
    %shim = aie.tile(0, 0)
    %shim1 = aie.tile(1, 0)
    %core = aie.tile(0, 2)
    aie.objectfifo @x(%shim, {%core}, 2 : i32) : !aie.objectfifo<memref<128xbf16>>
    aie.objectfifo @angle(%shim1, {%core}, 2 : i32) : !aie.objectfifo<memref<128xbf16>>
    aie.objectfifo @out(%core, {%shim}, 2 : i32) : !aie.objectfifo<memref<128xbf16>>
    %rtp = aie.buffer(%core) {sym_name = "rtp"} : memref<1xi32>
    %barrier = aie.lock(%core)
    aie.core(%core) {
      %c0 = arith.constant 0 : index
      %wait = arith.constant 1 : i32
      %c1 = arith.constant 1 : index
      scf.while : () -> () {
        %true = arith.constant true
        scf.condition(%true)
      } do {
        aie.use_lock(%barrier, Acquire, %wait)
        %n = memref.load %rtp[%c0] : memref<1xi32>
        aie.use_lock(%barrier, Release, %wait)
        %cols = arith.index_cast %n : i32 to index
        %a = aie.objectfifo.acquire @angle(Consume, 1) : memref<128xbf16>
        scf.for %j = %c0 to %cols step %c1 {
          %i = aie.objectfifo.acquire @x(Consume, 1) : memref<128xbf16>
          %o = aie.objectfifo.acquire @out(Produce, 1) : memref<128xbf16>
          aie.objectfifo.release @x(Consume, 1)
          aie.objectfifo.release @out(Produce, 1)
        }
        aie.objectfifo.release @angle(Consume, 1)
        scf.yield
      }
      aie.end
    }
    aie.runtime_sequence @seq(%a: memref<128xbf16>) {
      %c24 = arith.constant 24 : i32
      aiex.npu.rtp_write(@rtp, 0, %c24) : i32
      %c1 = arith.constant 1 : i32
      aiex.set_lock(%barrier, %c1)
    }
  }
  aie.device(npu2) @host {
    aie.runtime_sequence @drive(%a: memref<128xbf16>) {
      aiex.configure @dev {
        aiex.run @seq (%a) : (memref<128xbf16>)
      }
    }
    aie.runtime_sequence @poke() {
      %addr = arith.constant 1024 : i32
      %c99 = arith.constant 99 : i32
      aiex.npu.write32(%addr, %c99) {column = 0 : i32, row = 2 : i32} : i32, i32
    }
  }
}

// -----

module @another_written {
  aie.device(npu2) @dev {
    %shim = aie.tile(0, 0)
    %shim1 = aie.tile(1, 0)
    %core = aie.tile(0, 2)
    aie.objectfifo @x(%shim, {%core}, 2 : i32) : !aie.objectfifo<memref<128xbf16>>
    aie.objectfifo @angle(%shim1, {%core}, 2 : i32) : !aie.objectfifo<memref<128xbf16>>
    aie.objectfifo @out(%core, {%shim}, 2 : i32) : !aie.objectfifo<memref<128xbf16>>
    %rtp = aie.buffer(%core) {sym_name = "rtp"} : memref<1xi32>
    %barrier = aie.lock(%core)
    aie.core(%core) {
      %c0 = arith.constant 0 : index
      %wait = arith.constant 1 : i32
      %c1 = arith.constant 1 : index
      scf.while : () -> () {
        %true = arith.constant true
        scf.condition(%true)
      } do {
        aie.use_lock(%barrier, Acquire, %wait)
        %n = memref.load %rtp[%c0] : memref<1xi32>
        aie.use_lock(%barrier, Release, %wait)
        %cols = arith.index_cast %n : i32 to index
        %a = aie.objectfifo.acquire @angle(Consume, 1) : memref<128xbf16>
        scf.for %j = %c0 to %cols step %c1 {
          %i = aie.objectfifo.acquire @x(Consume, 1) : memref<128xbf16>
          %o = aie.objectfifo.acquire @out(Produce, 1) : memref<128xbf16>
          aie.objectfifo.release @x(Consume, 1)
          aie.objectfifo.release @out(Produce, 1)
        }
        aie.objectfifo.release @angle(Consume, 1)
        scf.yield
      }
      aie.end
    }
    aie.runtime_sequence @seq(%a: memref<128xbf16>) {
      %c24 = arith.constant 24 : i32
      aiex.npu.rtp_write(@rtp, 0, %c24) : i32
      %c1 = arith.constant 1 : i32
      aiex.set_lock(%barrier, %c1)
    }
  }
  aie.device(npu2) @other {
    %core = aie.tile(0, 2)
    %word = aie.buffer(%core) {sym_name = "word"} : memref<1xi32>
  }
  aie.device(npu2) @host {
    aie.runtime_sequence @drive(%a: memref<128xbf16>) {
      aiex.configure @other {
        %c99 = arith.constant 99 : i32
        aiex.npu.rtp_write(@word, 0, %c99) : i32
      }
      aiex.configure @dev {
        aiex.run @seq (%a) : (memref<128xbf16>)
      }
    }
  }
}
