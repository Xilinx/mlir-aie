//===- consumed_by_dispatch.mlir -------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --split-input-file --aie-objectfifo-split --aie-objectfifo-verify %s | FileCheck %s

// A GEMV-shaped core: each pass waits on an IRON barrier (an Acquire that
// leaves the lock, given back 1), reads its row count from an RTP word, takes
// a head object (GEMV's vector) and then 4 objects of @in for each of the
// rows' @out objects. @wide writes 8 rows and @narrow 2, so no one count holds
// and the unscoped proof keeps the rows' 4 to 1, which leaves the head over.
// Within each dispatch the sequence's own count holds: 33 to 8 in @wide's,
// 9 to 2 in @narrow's, the head counted.
// CHECK-LABEL: module @two_row_counts
// CHECK: aie.route_endpoint @in__prod__dma({{.*}}) DMA {consumed_by = [#aie.consumed_by<output = @out__cons__dma, input_bytes = 4, output_bytes = 1>, #aie.consumed_by<output = @out__cons__dma, input_bytes = 33, output_bytes = 8, sequence = @wide>, #aie.consumed_by<output = @out__cons__dma, input_bytes = 9, output_bytes = 2, sequence = @narrow>], fifoName = "in"}

// @narrow sets the lock before it writes its word, so its pass may read a
// stale count: no proof within @narrow's dispatches, and so none within
// @wide's either. A window counts from a dispatch's start only where every
// dispatch's pass ends within it, which each sequence balancing under a
// proof of its own guarantees.
// CHECK-LABEL: module @written_after_set
// CHECK: aie.route_endpoint @in__prod__dma({{.*}}) DMA {consumed_by = [#aie.consumed_by<output = @out__cons__dma, input_bytes = 4, output_bytes = 1>], fifoName = "in"}

// @narrow writes its word in a loop, which need not run: the same.
// CHECK-LABEL: module @written_in_a_loop
// CHECK: aie.route_endpoint @in__prod__dma({{.*}}) DMA {consumed_by = [#aie.consumed_by<output = @out__cons__dma, input_bytes = 4, output_bytes = 1>], fifoName = "in"}

// The pass gives the barrier back nothing, so the lock stays at the value
// it waits for and one set_lock admits any number of passes: no proof within
// a dispatch.
// CHECK-LABEL: module @given_back_nothing
// CHECK: aie.route_endpoint @in__prod__dma({{.*}}) DMA {consumed_by = [#aie.consumed_by<output = @out__cons__dma, input_bytes = 4, output_bytes = 1>], fifoName = "in"}

// @narrow never awaits a drain of @out, so its pass need not have read its
// count before @wide's next dispatch writes another: no proof within either.
// This is the no-overlap rule verify checks (everySetterAwaits): every
// sequence that sets the barrier awaits a drain its pass makes only after
// reading its words, so whatever the host does next, the next dispatch's
// writes or a configuration load sent as control packets, comes after.
// CHECK-LABEL: module @drain_not_awaited
// CHECK: aie.route_endpoint @in__prod__dma({{.*}}) DMA {consumed_by = [#aie.consumed_by<output = @out__cons__dma, input_bytes = 4, output_bytes = 1>], fifoName = "in"}

// A pass whose least ratio falls mid-pass: a head, n rows of 4 in for 1 out,
// then m rounds of 9 in for 2 out. @s (8 rows, 5 rounds) reaches its least,
// 33:8, at the end of its rows, so a drain balanced under it would end @s's
// dispatch with 5 rounds of the pass left to run in the next one. A ratio
// within a dispatch is the whole pass's, strictly below every earlier
// output prefix's; @s's is not, so neither sequence gets one.
// CHECK-LABEL: module @straddle
// CHECK: aie.route_endpoint @in__prod__dma({{.*}}) DMA {consumed_by = [#aie.consumed_by<output = @out__cons__dma, input_bytes = 4, output_bytes = 1>], fifoName = "in"}

// The pass reads its row count after it takes the head, past the barrier's
// release: the read must fall between the barrier's wait and release, before
// any fifo access, so the drain the sequence awaits proves it done.
// CHECK-LABEL: module @load_after_head
// CHECK: aie.route_endpoint @in__prod__dma({{.*}}) DMA {consumed_by = [#aie.consumed_by<output = @out__cons__dma, input_bytes = 4, output_bytes = 1>], fifoName = "in"}

// The barrier lock sits on the tile above, which a sequence writes raw: the
// lock may be set there unseen, so no proof within a dispatch.
// CHECK-LABEL: module @raw_neighbour_lock
// CHECK: aie.route_endpoint @in__prod__dma({{.*}}) DMA {consumed_by = [#aie.consumed_by<output = @out__cons__dma, input_bytes = 4, output_bytes = 1>], fifoName = "in"}

// @wide programs a BD on the barrier's tile with aiex.npu.writebd, whose lock
// fields may release the barrier unseen: no proof within a dispatch.
// CHECK-LABEL: module @writebd_on_barrier_tile
// CHECK: aie.route_endpoint @in__prod__dma({{.*}}) DMA {consumed_by = [#aie.consumed_by<output = @out__cons__dma, input_bytes = 4, output_bytes = 1>], fifoName = "in"}

module @two_row_counts {
  aie.device(npu2_1col) {
    %shim = aie.tile(0, 0)
    %core = aie.tile(0, 2)
    aie.objectfifo @in(%shim, {%core}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out(%core, {%shim}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    %rtp = aie.buffer(%core) {sym_name = "rtp"} : memref<1xi32>
    %barrier = aie.lock(%core)
    aie.core(%core) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      %wait = arith.constant 1 : i32
      %give = arith.constant 1 : i32
      scf.while : () -> () {
        %true = arith.constant true
        scf.condition(%true)
      } do {
        aie.use_lock(%barrier, Acquire, %wait)
        %n = memref.load %rtp[%c0] : memref<1xi32>
        aie.use_lock(%barrier, Release, %give)
        %rows = arith.index_cast %n : i32 to index
        %h = aie.objectfifo.acquire @in(Consume, 1) : memref<16xi32>
        aie.objectfifo.release @in(Consume, 1)
        scf.for %j = %c0 to %rows step %c1 {
          %o = aie.objectfifo.acquire @out(Produce, 1) : memref<16xi32>
          scf.for %k = %c0 to %c4 step %c1 {
            %i = aie.objectfifo.acquire @in(Consume, 1) : memref<16xi32>
            aie.objectfifo.release @in(Consume, 1)
          }
          aie.objectfifo.release @out(Produce, 1)
        }
        scf.yield
      }
      aie.end
    }
    aie.runtime_sequence @wide(%a: memref<528xi32>, %b: memref<128xi32>) {
      %rows = arith.constant 8 : i32
      %go = arith.constant 1 : i32
      aiex.npu.rtp_write(@rtp, 0, %rows) : i32
      aiex.set_lock(%barrier, %go)
      %ti0 = aiex.dma_configure_task_for @in {
        aie.dma_bd(%a : memref<528xi32> offset = 0 len = 528)
        aie.end
      } {issue_token = true}
      %to0 = aiex.dma_configure_task_for @out {
        aie.dma_bd(%b : memref<128xi32> offset = 0 len = 128)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%to0)
      aiex.dma_start_task(%ti0)
      aiex.dma_await_task(%to0)
      aiex.dma_await_task(%ti0)
    }
    aie.runtime_sequence @narrow(%a: memref<144xi32>, %b: memref<32xi32>) {
      %rows = arith.constant 2 : i32
      %go = arith.constant 1 : i32
      aiex.npu.rtp_write(@rtp, 0, %rows) : i32
      aiex.set_lock(%barrier, %go)
      %ti0 = aiex.dma_configure_task_for @in {
        aie.dma_bd(%a : memref<144xi32> offset = 0 len = 144)
        aie.end
      } {issue_token = true}
      %to0 = aiex.dma_configure_task_for @out {
        aie.dma_bd(%b : memref<32xi32> offset = 0 len = 32)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%to0)
      aiex.dma_start_task(%ti0)
      aiex.dma_await_task(%to0)
      aiex.dma_await_task(%ti0)
    }
  }
}

// -----

module @written_after_set {
  aie.device(npu2_1col) {
    %shim = aie.tile(0, 0)
    %core = aie.tile(0, 2)
    aie.objectfifo @in(%shim, {%core}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out(%core, {%shim}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    %rtp = aie.buffer(%core) {sym_name = "rtp"} : memref<1xi32>
    %barrier = aie.lock(%core)
    aie.core(%core) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      %wait = arith.constant 1 : i32
      %give = arith.constant 1 : i32
      scf.while : () -> () {
        %true = arith.constant true
        scf.condition(%true)
      } do {
        aie.use_lock(%barrier, Acquire, %wait)
        %n = memref.load %rtp[%c0] : memref<1xi32>
        aie.use_lock(%barrier, Release, %give)
        %rows = arith.index_cast %n : i32 to index
        %h = aie.objectfifo.acquire @in(Consume, 1) : memref<16xi32>
        aie.objectfifo.release @in(Consume, 1)
        scf.for %j = %c0 to %rows step %c1 {
          %o = aie.objectfifo.acquire @out(Produce, 1) : memref<16xi32>
          scf.for %k = %c0 to %c4 step %c1 {
            %i = aie.objectfifo.acquire @in(Consume, 1) : memref<16xi32>
            aie.objectfifo.release @in(Consume, 1)
          }
          aie.objectfifo.release @out(Produce, 1)
        }
        scf.yield
      }
      aie.end
    }
    aie.runtime_sequence @wide(%a: memref<528xi32>, %b: memref<128xi32>) {
      %rows = arith.constant 8 : i32
      %go = arith.constant 1 : i32
      aiex.npu.rtp_write(@rtp, 0, %rows) : i32
      aiex.set_lock(%barrier, %go)
      %ti0 = aiex.dma_configure_task_for @in {
        aie.dma_bd(%a : memref<528xi32> offset = 0 len = 528)
        aie.end
      } {issue_token = true}
      %to0 = aiex.dma_configure_task_for @out {
        aie.dma_bd(%b : memref<128xi32> offset = 0 len = 128)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%to0)
      aiex.dma_start_task(%ti0)
      aiex.dma_await_task(%to0)
      aiex.dma_await_task(%ti0)
    }
    aie.runtime_sequence @narrow(%a: memref<144xi32>, %b: memref<32xi32>) {
      %rows = arith.constant 2 : i32
      %go = arith.constant 1 : i32
      aiex.set_lock(%barrier, %go)
      aiex.npu.rtp_write(@rtp, 0, %rows) : i32
      %ti0 = aiex.dma_configure_task_for @in {
        aie.dma_bd(%a : memref<144xi32> offset = 0 len = 144)
        aie.end
      } {issue_token = true}
      %to0 = aiex.dma_configure_task_for @out {
        aie.dma_bd(%b : memref<32xi32> offset = 0 len = 32)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%to0)
      aiex.dma_start_task(%ti0)
      aiex.dma_await_task(%to0)
      aiex.dma_await_task(%ti0)
    }
  }
}

// -----

module @written_in_a_loop {
  aie.device(npu2_1col) {
    %shim = aie.tile(0, 0)
    %core = aie.tile(0, 2)
    aie.objectfifo @in(%shim, {%core}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out(%core, {%shim}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    %rtp = aie.buffer(%core) {sym_name = "rtp"} : memref<1xi32>
    %barrier = aie.lock(%core)
    aie.core(%core) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      %wait = arith.constant 1 : i32
      %give = arith.constant 1 : i32
      scf.while : () -> () {
        %true = arith.constant true
        scf.condition(%true)
      } do {
        aie.use_lock(%barrier, Acquire, %wait)
        %n = memref.load %rtp[%c0] : memref<1xi32>
        aie.use_lock(%barrier, Release, %give)
        %rows = arith.index_cast %n : i32 to index
        %h = aie.objectfifo.acquire @in(Consume, 1) : memref<16xi32>
        aie.objectfifo.release @in(Consume, 1)
        scf.for %j = %c0 to %rows step %c1 {
          %o = aie.objectfifo.acquire @out(Produce, 1) : memref<16xi32>
          scf.for %k = %c0 to %c4 step %c1 {
            %i = aie.objectfifo.acquire @in(Consume, 1) : memref<16xi32>
            aie.objectfifo.release @in(Consume, 1)
          }
          aie.objectfifo.release @out(Produce, 1)
        }
        scf.yield
      }
      aie.end
    }
    aie.runtime_sequence @wide(%a: memref<528xi32>, %b: memref<128xi32>) {
      %rows = arith.constant 8 : i32
      %go = arith.constant 1 : i32
      aiex.npu.rtp_write(@rtp, 0, %rows) : i32
      aiex.set_lock(%barrier, %go)
      %ti0 = aiex.dma_configure_task_for @in {
        aie.dma_bd(%a : memref<528xi32> offset = 0 len = 528)
        aie.end
      } {issue_token = true}
      %to0 = aiex.dma_configure_task_for @out {
        aie.dma_bd(%b : memref<128xi32> offset = 0 len = 128)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%to0)
      aiex.dma_start_task(%ti0)
      aiex.dma_await_task(%to0)
      aiex.dma_await_task(%ti0)
    }
    aie.runtime_sequence @narrow(%a: memref<144xi32>, %b: memref<32xi32>) {
      %rows = arith.constant 2 : i32
      %go = arith.constant 1 : i32
      %l0 = arith.constant 0 : index
      %l1 = arith.constant 1 : index
      scf.for %l = %l0 to %l1 step %l1 {
        aiex.npu.rtp_write(@rtp, 0, %rows) : i32
      }
      aiex.set_lock(%barrier, %go)
      %ti0 = aiex.dma_configure_task_for @in {
        aie.dma_bd(%a : memref<144xi32> offset = 0 len = 144)
        aie.end
      } {issue_token = true}
      %to0 = aiex.dma_configure_task_for @out {
        aie.dma_bd(%b : memref<32xi32> offset = 0 len = 32)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%to0)
      aiex.dma_start_task(%ti0)
      aiex.dma_await_task(%to0)
      aiex.dma_await_task(%ti0)
    }
  }
}

// -----

module @given_back_nothing {
  aie.device(npu2_1col) {
    %shim = aie.tile(0, 0)
    %core = aie.tile(0, 2)
    aie.objectfifo @in(%shim, {%core}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out(%core, {%shim}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    %rtp = aie.buffer(%core) {sym_name = "rtp"} : memref<1xi32>
    %barrier = aie.lock(%core)
    aie.core(%core) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      %wait = arith.constant 1 : i32
      %give = arith.constant 0 : i32
      scf.while : () -> () {
        %true = arith.constant true
        scf.condition(%true)
      } do {
        aie.use_lock(%barrier, Acquire, %wait)
        %n = memref.load %rtp[%c0] : memref<1xi32>
        aie.use_lock(%barrier, Release, %give)
        %rows = arith.index_cast %n : i32 to index
        %h = aie.objectfifo.acquire @in(Consume, 1) : memref<16xi32>
        aie.objectfifo.release @in(Consume, 1)
        scf.for %j = %c0 to %rows step %c1 {
          %o = aie.objectfifo.acquire @out(Produce, 1) : memref<16xi32>
          scf.for %k = %c0 to %c4 step %c1 {
            %i = aie.objectfifo.acquire @in(Consume, 1) : memref<16xi32>
            aie.objectfifo.release @in(Consume, 1)
          }
          aie.objectfifo.release @out(Produce, 1)
        }
        scf.yield
      }
      aie.end
    }
    aie.runtime_sequence @wide(%a: memref<528xi32>, %b: memref<128xi32>) {
      %rows = arith.constant 8 : i32
      %go = arith.constant 1 : i32
      aiex.npu.rtp_write(@rtp, 0, %rows) : i32
      aiex.set_lock(%barrier, %go)
      %ti0 = aiex.dma_configure_task_for @in {
        aie.dma_bd(%a : memref<528xi32> offset = 0 len = 528)
        aie.end
      } {issue_token = true}
      %to0 = aiex.dma_configure_task_for @out {
        aie.dma_bd(%b : memref<128xi32> offset = 0 len = 128)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%to0)
      aiex.dma_start_task(%ti0)
      aiex.dma_await_task(%to0)
      aiex.dma_await_task(%ti0)
    }
    aie.runtime_sequence @narrow(%a: memref<144xi32>, %b: memref<32xi32>) {
      %rows = arith.constant 2 : i32
      %go = arith.constant 1 : i32
      aiex.npu.rtp_write(@rtp, 0, %rows) : i32
      aiex.set_lock(%barrier, %go)
      %ti0 = aiex.dma_configure_task_for @in {
        aie.dma_bd(%a : memref<144xi32> offset = 0 len = 144)
        aie.end
      } {issue_token = true}
      %to0 = aiex.dma_configure_task_for @out {
        aie.dma_bd(%b : memref<32xi32> offset = 0 len = 32)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%to0)
      aiex.dma_start_task(%ti0)
      aiex.dma_await_task(%to0)
      aiex.dma_await_task(%ti0)
    }
  }
}

// -----

module @drain_not_awaited {
  aie.device(npu2_1col) {
    %shim = aie.tile(0, 0)
    %core = aie.tile(0, 2)
    aie.objectfifo @in(%shim, {%core}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out(%core, {%shim}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    %rtp = aie.buffer(%core) {sym_name = "rtp"} : memref<1xi32>
    %barrier = aie.lock(%core)
    aie.core(%core) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      %wait = arith.constant 1 : i32
      %give = arith.constant 1 : i32
      scf.while : () -> () {
        %true = arith.constant true
        scf.condition(%true)
      } do {
        aie.use_lock(%barrier, Acquire, %wait)
        %n = memref.load %rtp[%c0] : memref<1xi32>
        aie.use_lock(%barrier, Release, %give)
        %rows = arith.index_cast %n : i32 to index
        %h = aie.objectfifo.acquire @in(Consume, 1) : memref<16xi32>
        aie.objectfifo.release @in(Consume, 1)
        scf.for %j = %c0 to %rows step %c1 {
          %o = aie.objectfifo.acquire @out(Produce, 1) : memref<16xi32>
          scf.for %k = %c0 to %c4 step %c1 {
            %i = aie.objectfifo.acquire @in(Consume, 1) : memref<16xi32>
            aie.objectfifo.release @in(Consume, 1)
          }
          aie.objectfifo.release @out(Produce, 1)
        }
        scf.yield
      }
      aie.end
    }
    aie.runtime_sequence @wide(%a: memref<528xi32>, %b: memref<128xi32>) {
      %rows = arith.constant 8 : i32
      %go = arith.constant 1 : i32
      aiex.npu.rtp_write(@rtp, 0, %rows) : i32
      aiex.set_lock(%barrier, %go)
      %ti0 = aiex.dma_configure_task_for @in {
        aie.dma_bd(%a : memref<528xi32> offset = 0 len = 528)
        aie.end
      } {issue_token = true}
      %to0 = aiex.dma_configure_task_for @out {
        aie.dma_bd(%b : memref<128xi32> offset = 0 len = 128)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%to0)
      aiex.dma_start_task(%ti0)
      aiex.dma_await_task(%to0)
      aiex.dma_await_task(%ti0)
    }
    aie.runtime_sequence @narrow(%a: memref<144xi32>, %b: memref<32xi32>) {
      %rows = arith.constant 2 : i32
      %go = arith.constant 1 : i32
      aiex.npu.rtp_write(@rtp, 0, %rows) : i32
      aiex.set_lock(%barrier, %go)
      %ti0 = aiex.dma_configure_task_for @in {
        aie.dma_bd(%a : memref<144xi32> offset = 0 len = 144)
        aie.end
      } {issue_token = true}
      %to0 = aiex.dma_configure_task_for @out {
        aie.dma_bd(%b : memref<32xi32> offset = 0 len = 32)
        aie.end
      } {issue_token = false}
      aiex.dma_start_task(%to0)
      aiex.dma_start_task(%ti0)
      aiex.dma_await_task(%ti0)
    }
  }
}

// -----

module @straddle {
  aie.device(npu2_1col) {
    %shim = aie.tile(0, 0)
    %core = aie.tile(0, 2)
    aie.objectfifo @in(%shim, {%core}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out(%core, {%shim}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    %rtp = aie.buffer(%core) {sym_name = "rtp"} : memref<2xi32>
    %barrier = aie.lock(%core)
    aie.core(%core) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      %c4 = arith.constant 4 : index
      %c9 = arith.constant 9 : index
      %wait = arith.constant 1 : i32
      %give = arith.constant 1 : i32
      scf.while : () -> () {
        %true = arith.constant true
        scf.condition(%true)
      } do {
        aie.use_lock(%barrier, Acquire, %wait)
        %n = memref.load %rtp[%c0] : memref<2xi32>
        %m = memref.load %rtp[%c1] : memref<2xi32>
        aie.use_lock(%barrier, Release, %give)
        %rows = arith.index_cast %n : i32 to index
        %rounds = arith.index_cast %m : i32 to index
        %h = aie.objectfifo.acquire @in(Consume, 1) : memref<16xi32>
        aie.objectfifo.release @in(Consume, 1)
        scf.for %j = %c0 to %rows step %c1 {
          %o = aie.objectfifo.acquire @out(Produce, 1) : memref<16xi32>
          scf.for %k = %c0 to %c4 step %c1 {
            %i = aie.objectfifo.acquire @in(Consume, 1) : memref<16xi32>
            aie.objectfifo.release @in(Consume, 1)
          }
          aie.objectfifo.release @out(Produce, 1)
        }
        scf.for %r = %c0 to %rounds step %c1 {
          scf.for %k = %c0 to %c9 step %c1 {
            %i = aie.objectfifo.acquire @in(Consume, 1) : memref<16xi32>
            aie.objectfifo.release @in(Consume, 1)
          }
          scf.for %q = %c0 to %c2 step %c1 {
            %o = aie.objectfifo.acquire @out(Produce, 1) : memref<16xi32>
            aie.objectfifo.release @out(Produce, 1)
          }
        }
        scf.yield
      }
      aie.end
    }
    aie.runtime_sequence @s(%a: memref<528xi32>, %b: memref<128xi32>) {
      %rows = arith.constant 8 : i32
      %rounds = arith.constant 5 : i32
      %go = arith.constant 1 : i32
      aiex.npu.rtp_write(@rtp, 0, %rows) : i32
      aiex.npu.rtp_write(@rtp, 1, %rounds) : i32
      aiex.set_lock(%barrier, %go)
      %ti0 = aiex.dma_configure_task_for @in {
        aie.dma_bd(%a : memref<528xi32> offset = 0 len = 528)
        aie.end
      } {issue_token = true}
      %to0 = aiex.dma_configure_task_for @out {
        aie.dma_bd(%b : memref<128xi32> offset = 0 len = 128)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%to0)
      aiex.dma_start_task(%ti0)
      aiex.dma_await_task(%to0)
      aiex.dma_await_task(%ti0)
    }
    aie.runtime_sequence @t(%a: memref<880xi32>, %b: memref<176xi32>) {
      %rows = arith.constant 1 : i32
      %rounds = arith.constant 0 : i32
      %go = arith.constant 1 : i32
      aiex.npu.rtp_write(@rtp, 0, %rows) : i32
      aiex.npu.rtp_write(@rtp, 1, %rounds) : i32
      aiex.set_lock(%barrier, %go)
      %ti0 = aiex.dma_configure_task_for @in {
        aie.dma_bd(%a : memref<880xi32> offset = 0 len = 880)
        aie.end
      } {issue_token = true}
      %to0 = aiex.dma_configure_task_for @out {
        aie.dma_bd(%b : memref<176xi32> offset = 0 len = 176)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%to0)
      aiex.dma_start_task(%ti0)
      aiex.dma_await_task(%to0)
      aiex.dma_await_task(%ti0)
    }
  }
}

// -----

module @load_after_head {
  aie.device(npu2_1col) {
    %shim = aie.tile(0, 0)
    %core = aie.tile(0, 2)
    aie.objectfifo @in(%shim, {%core}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out(%core, {%shim}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    %rtp = aie.buffer(%core) {sym_name = "rtp"} : memref<1xi32>
    %barrier = aie.lock(%core)
    aie.core(%core) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      %wait = arith.constant 1 : i32
      %give = arith.constant 1 : i32
      scf.while : () -> () {
        %true = arith.constant true
        scf.condition(%true)
      } do {
        aie.use_lock(%barrier, Acquire, %wait)
        aie.use_lock(%barrier, Release, %give)
        %h = aie.objectfifo.acquire @in(Consume, 1) : memref<16xi32>
        aie.objectfifo.release @in(Consume, 1)
        %n = memref.load %rtp[%c0] : memref<1xi32>
        %rows = arith.index_cast %n : i32 to index
        scf.for %j = %c0 to %rows step %c1 {
          %o = aie.objectfifo.acquire @out(Produce, 1) : memref<16xi32>
          scf.for %k = %c0 to %c4 step %c1 {
            %i = aie.objectfifo.acquire @in(Consume, 1) : memref<16xi32>
            aie.objectfifo.release @in(Consume, 1)
          }
          aie.objectfifo.release @out(Produce, 1)
        }
        scf.yield
      }
      aie.end
    }
    aie.runtime_sequence @wide(%a: memref<528xi32>, %b: memref<128xi32>) {
      %rows = arith.constant 8 : i32
      %go = arith.constant 1 : i32
      aiex.npu.rtp_write(@rtp, 0, %rows) : i32
      aiex.set_lock(%barrier, %go)
      %ti0 = aiex.dma_configure_task_for @in {
        aie.dma_bd(%a : memref<528xi32> offset = 0 len = 528)
        aie.end
      } {issue_token = true}
      %to0 = aiex.dma_configure_task_for @out {
        aie.dma_bd(%b : memref<128xi32> offset = 0 len = 128)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%to0)
      aiex.dma_start_task(%ti0)
      aiex.dma_await_task(%to0)
      aiex.dma_await_task(%ti0)
    }
    aie.runtime_sequence @narrow(%a: memref<144xi32>, %b: memref<32xi32>) {
      %rows = arith.constant 2 : i32
      %go = arith.constant 1 : i32
      aiex.npu.rtp_write(@rtp, 0, %rows) : i32
      aiex.set_lock(%barrier, %go)
      %ti0 = aiex.dma_configure_task_for @in {
        aie.dma_bd(%a : memref<144xi32> offset = 0 len = 144)
        aie.end
      } {issue_token = true}
      %to0 = aiex.dma_configure_task_for @out {
        aie.dma_bd(%b : memref<32xi32> offset = 0 len = 32)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%to0)
      aiex.dma_start_task(%ti0)
      aiex.dma_await_task(%to0)
      aiex.dma_await_task(%ti0)
    }
  }
}

// -----

module @raw_neighbour_lock {
  aie.device(npu2_1col) {
    %shim = aie.tile(0, 0)
    %core = aie.tile(0, 2)
    aie.objectfifo @in(%shim, {%core}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out(%core, {%shim}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    %rtp = aie.buffer(%core) {sym_name = "rtp"} : memref<1xi32>
    %above = aie.tile(0, 3)
    %barrier = aie.lock(%above, 0)
    aie.core(%core) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      %wait = arith.constant 1 : i32
      %give = arith.constant 1 : i32
      scf.while : () -> () {
        %true = arith.constant true
        scf.condition(%true)
      } do {
        aie.use_lock(%barrier, Acquire, %wait)
        %n = memref.load %rtp[%c0] : memref<1xi32>
        aie.use_lock(%barrier, Release, %give)
        %rows = arith.index_cast %n : i32 to index
        %h = aie.objectfifo.acquire @in(Consume, 1) : memref<16xi32>
        aie.objectfifo.release @in(Consume, 1)
        scf.for %j = %c0 to %rows step %c1 {
          %o = aie.objectfifo.acquire @out(Produce, 1) : memref<16xi32>
          scf.for %k = %c0 to %c4 step %c1 {
            %i = aie.objectfifo.acquire @in(Consume, 1) : memref<16xi32>
            aie.objectfifo.release @in(Consume, 1)
          }
          aie.objectfifo.release @out(Produce, 1)
        }
        scf.yield
      }
      aie.end
    }
    aie.runtime_sequence @wide(%a: memref<528xi32>, %b: memref<128xi32>) {
      %rows = arith.constant 8 : i32
      %go = arith.constant 1 : i32
      aiex.npu.rtp_write(@rtp, 0, %rows) : i32
      aiex.set_lock(%barrier, %go)
      %ti0 = aiex.dma_configure_task_for @in {
        aie.dma_bd(%a : memref<528xi32> offset = 0 len = 528)
        aie.end
      } {issue_token = true}
      %to0 = aiex.dma_configure_task_for @out {
        aie.dma_bd(%b : memref<128xi32> offset = 0 len = 128)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%to0)
      aiex.dma_start_task(%ti0)
      aiex.dma_await_task(%to0)
      aiex.dma_await_task(%ti0)
    }
    aie.runtime_sequence @narrow(%a: memref<144xi32>, %b: memref<32xi32>) {
      %rows = arith.constant 2 : i32
      %go = arith.constant 1 : i32
      aiex.npu.rtp_write(@rtp, 0, %rows) : i32
      aiex.set_lock(%barrier, %go)
      %ti0 = aiex.dma_configure_task_for @in {
        aie.dma_bd(%a : memref<144xi32> offset = 0 len = 144)
        aie.end
      } {issue_token = true}
      %to0 = aiex.dma_configure_task_for @out {
        aie.dma_bd(%b : memref<32xi32> offset = 0 len = 32)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%to0)
      aiex.dma_start_task(%ti0)
      aiex.dma_await_task(%to0)
      aiex.dma_await_task(%ti0)
    }
    aie.runtime_sequence @sneak(%a: memref<144xi32>, %b: memref<32xi32>) {
      %rows = arith.constant 2 : i32
      %go = arith.constant 1 : i32
      aiex.npu.rtp_write(@rtp, 0, %rows) : i32
      %addr = arith.constant 126976 : i32
      %one = arith.constant 1 : i32
      aiex.npu.write32(%addr, %one) {column = 0 : i32, row = 3 : i32} : i32, i32
      %ti0 = aiex.dma_configure_task_for @in {
        aie.dma_bd(%a : memref<144xi32> offset = 0 len = 144)
        aie.end
      } {issue_token = true}
      %to0 = aiex.dma_configure_task_for @out {
        aie.dma_bd(%b : memref<32xi32> offset = 0 len = 32)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%to0)
      aiex.dma_start_task(%ti0)
      aiex.dma_await_task(%ti0)
    }
  }
}

// -----

module @writebd_on_barrier_tile {
  aie.device(npu2_1col) {
    %shim = aie.tile(0, 0)
    %core = aie.tile(0, 2)
    aie.objectfifo @in(%shim, {%core}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out(%core, {%shim}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    %rtp = aie.buffer(%core) {sym_name = "rtp"} : memref<1xi32>
    %barrier = aie.lock(%core)
    aie.core(%core) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      %wait = arith.constant 1 : i32
      %give = arith.constant 1 : i32
      scf.while : () -> () {
        %true = arith.constant true
        scf.condition(%true)
      } do {
        aie.use_lock(%barrier, Acquire, %wait)
        %n = memref.load %rtp[%c0] : memref<1xi32>
        aie.use_lock(%barrier, Release, %give)
        %rows = arith.index_cast %n : i32 to index
        %h = aie.objectfifo.acquire @in(Consume, 1) : memref<16xi32>
        aie.objectfifo.release @in(Consume, 1)
        scf.for %j = %c0 to %rows step %c1 {
          %o = aie.objectfifo.acquire @out(Produce, 1) : memref<16xi32>
          scf.for %k = %c0 to %c4 step %c1 {
            %i = aie.objectfifo.acquire @in(Consume, 1) : memref<16xi32>
            aie.objectfifo.release @in(Consume, 1)
          }
          aie.objectfifo.release @out(Produce, 1)
        }
        scf.yield
      }
      aie.end
    }
    aie.runtime_sequence @wide(%a: memref<528xi32>, %b: memref<128xi32>) {
      %rows = arith.constant 8 : i32
      %go = arith.constant 1 : i32
      aiex.npu.rtp_write(@rtp, 0, %rows) : i32
      aiex.set_lock(%barrier, %go)
      %ti0 = aiex.dma_configure_task_for @in {
        aie.dma_bd(%a : memref<528xi32> offset = 0 len = 528)
        aie.end
      } {issue_token = true}
      %to0 = aiex.dma_configure_task_for @out {
        aie.dma_bd(%b : memref<128xi32> offset = 0 len = 128)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%to0)
      aiex.dma_start_task(%ti0)
      aiex.dma_await_task(%to0)
      aiex.dma_await_task(%ti0)
      aiex.npu.writebd {bd_id = 0 : i32, buffer_length = 16 : i32, buffer_offset = 0 : i32, column = 0 : i32, row = 2 : i32, d0_size = 0 : i32, d0_stride = 0 : i32, d0_zero_after = 0 : i32, d0_zero_before = 0 : i32, d1_size = 0 : i32, d1_stride = 0 : i32, d1_zero_after = 0 : i32, d1_zero_before = 0 : i32, d2_size = 0 : i32, d2_stride = 0 : i32, d2_zero_after = 0 : i32, d2_zero_before = 0 : i32, enable_packet = 0 : i32, iteration_current = 0 : i32, iteration_size = 0 : i32, iteration_stride = 0 : i32, lock_acq_enable = 0 : i32, lock_acq_id = 0 : i32, lock_acq_val = 0 : i32, lock_rel_id = 0 : i32, lock_rel_val = 1 : i32, next_bd = 0 : i32, out_of_order_id = 0 : i32, packet_id = 0 : i32, packet_type = 0 : i32, use_next_bd = 0 : i32, valid_bd = 1 : i32}
    }
    aie.runtime_sequence @narrow(%a: memref<144xi32>, %b: memref<32xi32>) {
      %rows = arith.constant 2 : i32
      %go = arith.constant 1 : i32
      aiex.npu.rtp_write(@rtp, 0, %rows) : i32
      aiex.set_lock(%barrier, %go)
      %ti0 = aiex.dma_configure_task_for @in {
        aie.dma_bd(%a : memref<144xi32> offset = 0 len = 144)
        aie.end
      } {issue_token = true}
      %to0 = aiex.dma_configure_task_for @out {
        aie.dma_bd(%b : memref<32xi32> offset = 0 len = 32)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%to0)
      aiex.dma_start_task(%ti0)
      aiex.dma_await_task(%to0)
      aiex.dma_await_task(%ti0)
    }
  }
}
