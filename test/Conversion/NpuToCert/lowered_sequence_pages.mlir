//===- lowered_sequence_pages.mlir ------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// When lowering owns the uC stream, each load_pdi in its runtime sequences is
// a scheduling barrier on a page of its own. Everything between loads shares
// a page: a sequence may wait for a transfer that a later one starts.

// RUN: aie-opt --split-input-file --pass-pipeline='builtin.module(aie-npu-to-cert{device-name=main},aie.device(cert-legalize-pages,aie-cert-verify))' %s | FileCheck %s

// Each sequence loads a configuration and waits on the same channel.
// CHECK-LABEL: aie.device(npu3)
// CHECK: aiex.cert.page {
// CHECK-NEXT: aiex.cert.job
// CHECK-NEXT: aiex.cert.load_pdi({{[0-9]+}}, @cfg1)
// CHECK-NEXT: }
// CHECK-NEXT: }
// CHECK-NEXT: aiex.cert.page {
// CHECK-NEXT: aiex.cert.job
// CHECK-NEXT: aiex.cert.write32(1, 1)
// CHECK-NEXT: aiex.cert.wait_tcts(0, 0, 1)
// CHECK-NEXT: }
// CHECK-NEXT: }
// CHECK-NEXT: aiex.cert.page {
// CHECK-NEXT: aiex.cert.job
// CHECK-NEXT: aiex.cert.load_pdi({{[0-9]+}}, @cfg2)
// CHECK-NEXT: }
// CHECK-NEXT: }
// CHECK-NEXT: aiex.cert.page {
// CHECK-NEXT: aiex.cert.job
// CHECK-NEXT: aiex.cert.write32(2, 1)
// CHECK-NEXT: aiex.cert.wait_tcts(0, 0, 1)
// CHECK-NEXT: }
// CHECK-NEXT: }
// CHECK: aiex.cert.section @cfg1
// CHECK: aiex.cert.write32(256, 1)
// CHECK: aiex.cert.section @cfg2
// CHECK: aiex.cert.write32(256, 2)
aie.device(npu3) @cfg1 {
  aie.runtime_sequence @configure() {
    %a = arith.constant 256 : i32
    %v = arith.constant 1 : i32
    aiex.npu.write32(%a, %v) : i32, i32
  }
}
aie.device(npu3) @cfg2 {
  aie.runtime_sequence @configure() {
    %a = arith.constant 256 : i32
    %v = arith.constant 2 : i32
    aiex.npu.write32(%a, %v) : i32, i32
  }
}
aie.device(npu3) @main {
  aie.runtime_sequence @layer1() {
    aiex.npu.load_pdi {device_ref = @cfg1}
    %z = arith.constant 0 : i32
    %o = arith.constant 1 : i32
    aiex.npu.write32(%o, %o) : i32, i32
    aiex.npu.sync(%z, %z, %z, %z, %o, %o) : i32, i32, i32, i32, i32, i32
  }
  aie.runtime_sequence @layer2() {
    aiex.npu.load_pdi {device_ref = @cfg2}
    %z = arith.constant 0 : i32
    %o = arith.constant 1 : i32
    %t = arith.constant 2 : i32
    aiex.npu.write32(%t, %o) : i32, i32
    aiex.npu.sync(%z, %z, %z, %z, %o, %o) : i32, i32, i32, i32, i32, i32
  }
}

// -----

// Each sequence loads a configuration and waits on a different channel.
// CHECK-LABEL: aie.device(npu3)
// CHECK: aiex.cert.page {
// CHECK-NEXT: aiex.cert.job
// CHECK-NEXT: aiex.cert.load_pdi({{[0-9]+}}, @cfg1)
// CHECK-NEXT: }
// CHECK-NEXT: }
// CHECK-NEXT: aiex.cert.page {
// CHECK-NEXT: aiex.cert.job
// CHECK-NEXT: aiex.cert.write32(1, 1)
// CHECK-NEXT: aiex.cert.wait_tcts(0, 0, 1)
// CHECK-NEXT: }
// CHECK-NEXT: }
// CHECK-NEXT: aiex.cert.page {
// CHECK-NEXT: aiex.cert.job
// CHECK-NEXT: aiex.cert.load_pdi({{[0-9]+}}, @cfg2)
// CHECK-NEXT: }
// CHECK-NEXT: }
// CHECK-NEXT: aiex.cert.page {
// CHECK-NEXT: aiex.cert.job
// CHECK-NEXT: aiex.cert.write32(2, 1)
// CHECK-NEXT: aiex.cert.wait_tcts(0, 2, 1)
// CHECK-NEXT: }
// CHECK-NEXT: }
// CHECK: aiex.cert.section @cfg1
// CHECK: aiex.cert.write32(256, 1)
// CHECK: aiex.cert.section @cfg2
// CHECK: aiex.cert.write32(256, 2)
aie.device(npu3) @cfg1 {
  aie.runtime_sequence @configure() {
    %a = arith.constant 256 : i32
    %v = arith.constant 1 : i32
    aiex.npu.write32(%a, %v) : i32, i32
  }
}
aie.device(npu3) @cfg2 {
  aie.runtime_sequence @configure() {
    %a = arith.constant 256 : i32
    %v = arith.constant 2 : i32
    aiex.npu.write32(%a, %v) : i32, i32
  }
}
aie.device(npu3) @main {
  aie.runtime_sequence @layer1() {
    aiex.npu.load_pdi {device_ref = @cfg1}
    %z = arith.constant 0 : i32
    %o = arith.constant 1 : i32
    aiex.npu.write32(%o, %o) : i32, i32
    aiex.npu.sync(%z, %z, %z, %z, %o, %o) : i32, i32, i32, i32, i32, i32
  }
  aie.runtime_sequence @layer2() {
    aiex.npu.load_pdi {device_ref = @cfg2}
    %z = arith.constant 0 : i32
    %o = arith.constant 1 : i32
    %t = arith.constant 2 : i32
    aiex.npu.write32(%t, %o) : i32, i32
    aiex.npu.sync(%z, %z, %z, %o, %o, %o) : i32, i32, i32, i32, i32, i32
  }
}

// -----

// A sequence may wait for a transfer that a later sequence starts: they stay
// on one page.
// CHECK-LABEL: aie.device(npu3)
// CHECK: aiex.cert.page {
// CHECK-NEXT: aiex.cert.job
// CHECK-NEXT: aiex.cert.wait_tcts(0, 0, 1)
// CHECK-NEXT: }
// CHECK-NEXT: aiex.cert.job
// CHECK-NEXT: aiex.cert.write32(99652, 2147483648)
// CHECK-NEXT: }
// CHECK-NEXT: } {cert.implicit}
// CHECK-NOT: aiex.cert.page
aie.device(npu3) @main {
  aie.runtime_sequence @drain() {
    %z = arith.constant 0 : i32
    %o = arith.constant 1 : i32
    aiex.npu.sync(%z, %z, %z, %z, %o, %o) : i32, i32, i32, i32, i32, i32
  }
  aie.runtime_sequence @kick() {
    %a = arith.constant 0x18544 : i32
    %v = arith.constant 0x80000000 : i32
    aiex.npu.write32(%a, %v) : i32, i32
  }
}

// -----

// The wait after a load shares a page with the sequence that starts the
// transfer.
// CHECK-LABEL: aie.device(npu3)
// CHECK: aiex.cert.page {
// CHECK-NEXT: aiex.cert.job
// CHECK-NEXT: aiex.cert.load_pdi({{[0-9]+}}, @cfg)
// CHECK-NEXT: }
// CHECK-NEXT: }
// CHECK-NEXT: aiex.cert.page {
// CHECK-NEXT: aiex.cert.job
// CHECK-NEXT: aiex.cert.wait_tcts(0, 0, 1)
// CHECK-NEXT: }
// CHECK-NEXT: aiex.cert.job
// CHECK-NEXT: aiex.cert.write32(99652, 2147483648)
// CHECK-NEXT: }
// CHECK-NEXT: } {cert.implicit}
aie.device(npu3) @cfg {
  aie.runtime_sequence @configure() {
    %a = arith.constant 256 : i32
    %v = arith.constant 1 : i32
    aiex.npu.write32(%a, %v) : i32, i32
  }
}
aie.device(npu3) @main {
  aie.runtime_sequence @layer() {
    aiex.npu.load_pdi {device_ref = @cfg}
    %z = arith.constant 0 : i32
    %o = arith.constant 1 : i32
    aiex.npu.sync(%z, %z, %z, %z, %o, %o) : i32, i32, i32, i32, i32, i32
  }
  aie.runtime_sequence @kick() {
    %a = arith.constant 0x18544 : i32
    %v = arith.constant 0x80000000 : i32
    aiex.npu.write32(%a, %v) : i32, i32
  }
}

// -----

// The transfer started before a load completes on the page before it.
// CHECK-LABEL: aie.device(npu3)
// CHECK: aiex.cert.page {
// CHECK-NEXT: aiex.cert.job
// CHECK-NEXT: aiex.cert.wait_tcts(0, 0, 1)
// CHECK-NEXT: }
// CHECK-NEXT: aiex.cert.job
// CHECK-NEXT: aiex.cert.write32(99652, 2147483648)
// CHECK-NEXT: }
// CHECK-NEXT: } {cert.implicit}
// CHECK-NEXT: aiex.cert.page {
// CHECK-NEXT: aiex.cert.job
// CHECK-NEXT: aiex.cert.load_pdi({{[0-9]+}}, @cfg)
// CHECK-NEXT: }
// CHECK-NEXT: }
aie.device(npu3) @cfg {
  aie.runtime_sequence @configure() {
    %a = arith.constant 256 : i32
    %v = arith.constant 1 : i32
    aiex.npu.write32(%a, %v) : i32, i32
  }
}
aie.device(npu3) @main {
  aie.runtime_sequence @drain() {
    %z = arith.constant 0 : i32
    %o = arith.constant 1 : i32
    aiex.npu.sync(%z, %z, %z, %z, %o, %o) : i32, i32, i32, i32, i32, i32
  }
  aie.runtime_sequence @next() {
    %a = arith.constant 0x18544 : i32
    %v = arith.constant 0x80000000 : i32
    aiex.npu.write32(%a, %v) : i32, i32
    aiex.npu.load_pdi {device_ref = @cfg}
  }
}

// -----

// A trailing self-load runs after the sequences that cooperate before it.
// CHECK-LABEL: aie.device(npu3)
// CHECK: aiex.cert.page {
// CHECK-NEXT: aiex.cert.job
// CHECK-NEXT: aiex.cert.load_pdi({{[0-9]+}}, @main)
// CHECK-NEXT: } {cert.configure}
// CHECK-NEXT: }
// CHECK-NEXT: aiex.cert.page {
// CHECK-NEXT: aiex.cert.job
// CHECK-NEXT: aiex.cert.wait_tcts(0, 0, 1)
// CHECK-NEXT: }
// CHECK-NEXT: aiex.cert.job
// CHECK-NEXT: aiex.cert.write32(99652, 2147483648)
// CHECK-NEXT: }
// CHECK-NEXT: } {cert.implicit}
// CHECK-NEXT: aiex.cert.page {
// CHECK-NEXT: aiex.cert.job
// CHECK-NEXT: aiex.cert.load_pdi({{[0-9]+}}, @main)
// CHECK-NEXT: }
// CHECK-NEXT: }
aie.device(npu3) @main {
  aie.runtime_sequence @configure() {
    %a = arith.constant 256 : i32
    %v = arith.constant 7 : i32
    aiex.npu.write32(%a, %v) : i32, i32
  }
  aie.runtime_sequence @drain() {
    %z = arith.constant 0 : i32
    %o = arith.constant 1 : i32
    aiex.npu.sync(%z, %z, %z, %z, %o, %o) : i32, i32, i32, i32, i32, i32
  }
  aie.runtime_sequence @send() {
    %a = arith.constant 0x18544 : i32
    %v = arith.constant 0x80000000 : i32
    aiex.npu.write32(%a, %v) : i32, i32
    aiex.npu.load_pdi {device_ref = @main}
  }
}

// -----

// The generated configuration runs first wherever it is declared, without
// separating the sequences around it.
// CHECK-LABEL: aie.device(npu3)
// CHECK: aiex.cert.page {
// CHECK-NEXT: aiex.cert.job
// CHECK-NEXT: aiex.cert.load_pdi({{[0-9]+}}, @main)
// CHECK-NEXT: } {cert.configure}
// CHECK-NEXT: }
// CHECK-NEXT: aiex.cert.page {
// CHECK-NEXT: aiex.cert.job
// CHECK-NEXT: aiex.cert.wait_tcts(0, 0, 1)
// CHECK-NEXT: }
// CHECK-NEXT: aiex.cert.job
// CHECK-NEXT: aiex.cert.write32(99652, 2147483648)
// CHECK-NEXT: }
// CHECK-NEXT: } {cert.implicit}
// CHECK-NEXT: aiex.cert.section @main
aie.device(npu3) @main {
  aie.runtime_sequence @drain() {
    %z = arith.constant 0 : i32
    %o = arith.constant 1 : i32
    aiex.npu.sync(%z, %z, %z, %z, %o, %o) : i32, i32, i32, i32, i32, i32
  }
  aie.runtime_sequence @configure() {
    %a = arith.constant 256 : i32
    %v = arith.constant 7 : i32
    aiex.npu.write32(%a, %v) : i32, i32
  }
  aie.runtime_sequence @kick() {
    %a = arith.constant 0x18544 : i32
    %v = arith.constant 0x80000000 : i32
    aiex.npu.write32(%a, %v) : i32, i32
  }
}

// -----

// A sequence too large for one page is split on its own pages, between the
// pages of its neighbours, pushing its payloads in order.
// CHECK-LABEL: aie.device(npu3)
// CHECK: aiex.cert.uc_dma_chain @[[C0:[a-z_0-9]+]] {
// CHECK-NEXT: aiex.cert.uc_dma_bd @big0,
// CHECK-NEXT: }
// CHECK-NEXT: aiex.cert.uc_dma_chain @[[C1:[a-z_0-9]+]] {
// CHECK-NEXT: aiex.cert.uc_dma_bd @big1,
// CHECK: aiex.cert.page {
// CHECK-NEXT: aiex.cert.job
// CHECK-NEXT: aiex.cert.load_pdi({{[0-9]+}}, @cfg1)
// CHECK-NEXT: }
// CHECK-NEXT: }
// CHECK-NEXT: aiex.cert.page {
// CHECK-NEXT: aiex.cert.job
// CHECK-NEXT: aiex.cert.uc_dma_write_des_sync(@[[C0]])
// CHECK-NEXT: }
// CHECK-NEXT: }
// CHECK-NEXT: aiex.cert.page {
// CHECK-NEXT: aiex.cert.job
// CHECK-NEXT: aiex.cert.uc_dma_write_des_sync(@[[C1]])
// CHECK-NEXT: }
// CHECK-NEXT: }
// CHECK-NEXT: aiex.cert.page {
// CHECK-NEXT: aiex.cert.job
// CHECK-NEXT: aiex.cert.load_pdi({{[0-9]+}}, @cfg2)
// CHECK-NEXT: }
// CHECK-NEXT: }
// CHECK-NEXT: aiex.cert.page {
// CHECK-NEXT: aiex.cert.job
// CHECK-NEXT: aiex.cert.write32(2, 1)
// CHECK-NEXT: aiex.cert.wait_tcts(0, 0, 1)
// CHECK-NEXT: }
// CHECK-NEXT: }
aie.device(npu3) @cfg1 {
  aie.runtime_sequence @configure() {}
}
aie.device(npu3) @cfg2 {
  aie.runtime_sequence @configure() {}
}
aie.device(npu3) @main {
  memref.global "private" constant @big0 : memref<1200xi32> = dense<1>
  memref.global "private" constant @big1 : memref<1200xi32> = dense<2>
  aie.runtime_sequence @load() {
    aiex.npu.load_pdi {device_ref = @cfg1}
  }
  aie.runtime_sequence @big() {
    %g0 = memref.get_global @big0 : memref<1200xi32>
    aiex.npu.blockwrite(%g0) {address = 4096 : ui32} : memref<1200xi32>
    %g1 = memref.get_global @big1 : memref<1200xi32>
    aiex.npu.blockwrite(%g1) {address = 8896 : ui32} : memref<1200xi32>
  }
  aie.runtime_sequence @run() {
    aiex.npu.load_pdi {device_ref = @cfg2}
    %z = arith.constant 0 : i32
    %o = arith.constant 1 : i32
    %t = arith.constant 2 : i32
    aiex.npu.write32(%t, %o) : i32, i32
    aiex.npu.sync(%z, %z, %z, %z, %o, %o) : i32, i32, i32, i32, i32, i32
  }
}

// -----

// A sequence with nothing to do leaves no job behind.
// CHECK-LABEL: aie.device(xcve3858)
// CHECK-NEXT: aiex.cert.page {
// CHECK-NEXT: aiex.cert.job
// CHECK-NEXT: aiex.cert.load_pdi({{[0-9]+}}, @cfg)
// CHECK-NEXT: }
// CHECK-NEXT: }
// CHECK-NEXT: aiex.cert.page {
// CHECK-NEXT: aiex.cert.job
// CHECK-NEXT: aiex.cert.load_pdi({{[0-9]+}}, @cfg)
// CHECK-NEXT: }
// CHECK-NEXT: }
// CHECK-NEXT: aiex.cert.section @cfg
aie.device(xcve3858) @cfg {
  aie.runtime_sequence @configure() {}
}
aie.device(xcve3858) @main {
  aie.runtime_sequence @nothing() {}
  aie.runtime_sequence @first() {
    aiex.npu.load_pdi {device_ref = @cfg}
  }
  aie.runtime_sequence @second() {
    aiex.npu.load_pdi {device_ref = @cfg}
  }
}

// -----

// A program of empty sequences keeps its jobs.
// CHECK-LABEL: aie.device(npu3)
// CHECK-NEXT: aiex.cert.page {
// CHECK-NEXT: aiex.cert.job
// CHECK-NEXT: }
// CHECK-NEXT: aiex.cert.job
// CHECK-NEXT: }
// CHECK-NEXT: } {cert.implicit}
aie.device(npu3) @main {
  aie.runtime_sequence @a() {}
  aie.runtime_sequence @b() {}
}

// -----

// Each of two loads in one sequence is a barrier; the operations after the
// second share a page with the next sequence.
// CHECK-LABEL: aie.device(npu3)
// CHECK-NEXT: aiex.cert.page {
// CHECK-NEXT: aiex.cert.job
// CHECK-NEXT: aiex.cert.load_pdi({{[0-9]+}}, @a)
// CHECK-NEXT: }
// CHECK-NEXT: }
// CHECK-NEXT: aiex.cert.page {
// CHECK-NEXT: aiex.cert.job
// CHECK-NEXT: aiex.cert.write32(1, 1)
// CHECK-NEXT: }
// CHECK-NEXT: } {cert.implicit}
// CHECK-NEXT: aiex.cert.page {
// CHECK-NEXT: aiex.cert.job
// CHECK-NEXT: aiex.cert.load_pdi({{[0-9]+}}, @b)
// CHECK-NEXT: }
// CHECK-NEXT: }
// CHECK-NEXT: aiex.cert.page {
// CHECK-NEXT: aiex.cert.job
// CHECK-NEXT: aiex.cert.write32(2, 1)
// CHECK-NEXT: }
// CHECK-NEXT: aiex.cert.job
// CHECK-NEXT: aiex.cert.write32(3, 3)
// CHECK-NEXT: }
// CHECK-NEXT: } {cert.implicit}
aie.device(npu3) @a {
  aie.runtime_sequence @configure() {}
}
aie.device(npu3) @b {
  aie.runtime_sequence @configure() {}
}
aie.device(npu3) @main {
  aie.runtime_sequence @s1() {
    aiex.npu.load_pdi {device_ref = @a}
    %o = arith.constant 1 : i32
    aiex.npu.write32(%o, %o) : i32, i32
    aiex.npu.load_pdi {device_ref = @b}
    %t = arith.constant 2 : i32
    aiex.npu.write32(%t, %o) : i32, i32
  }
  aie.runtime_sequence @s2() {
    %o = arith.constant 3 : i32
    aiex.npu.write32(%o, %o) : i32, i32
  }
}
