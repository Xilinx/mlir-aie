// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// RUN: aie-opt -aie-npu-to-cert --split-input-file %s | FileCheck %s

// A user job may cooperate with either sequence. Lowering cannot impose the
// dispatch-page order it uses when it owns all the jobs on the controller.
// CHECK-LABEL: aie.device(xcve3858)
// CHECK: aiex.cert.job(9)
// CHECK-NOT: aiex.cert.page
// CHECK: aiex.cert.job
// CHECK-NEXT: aiex.cert.load_pdi
// CHECK-NOT: aiex.cert.page
// CHECK: aiex.cert.job
// CHECK-NEXT: aiex.cert.load_pdi
aie.device(xcve3858) @cfg {
  aie.runtime_sequence @configure() {}
}
aie.device(xcve3858) @main {
  aiex.cert.job(9) { aiex.cert.write32(4096, 1) }
  aie.runtime_sequence @first() {
    aiex.npu.load_pdi {device_ref = @cfg}
  }
  aie.runtime_sequence @second() {
    aiex.npu.load_pdi {device_ref = @cfg}
  }
}

// -----

// With no user jobs, each load gets a page of its own before legalization
// groups the bare jobs between loads for cooperative execution.
// CHECK-LABEL: aie.device(xcve3858)
// CHECK: aiex.cert.page {
// CHECK-NEXT: aiex.cert.job
// CHECK-NEXT: aiex.cert.load_pdi({{[0-9]+}}, @cfg)
// CHECK-NEXT: }
// CHECK-NEXT: }
// CHECK-NEXT: aiex.cert.job
// CHECK-NEXT: aiex.cert.write32(4096, 1)
// CHECK-NEXT: }
// CHECK-NEXT: aiex.cert.page {
// CHECK-NEXT: aiex.cert.job
// CHECK-NEXT: aiex.cert.load_pdi({{[0-9]+}}, @cfg)
aie.device(xcve3858) @cfg {
  aie.runtime_sequence @configure() {}
}
aie.device(xcve3858) @main {
  aie.runtime_sequence @first() {
    aiex.npu.load_pdi {device_ref = @cfg}
    %a = arith.constant 4096 : i32
    %v = arith.constant 1 : i32
    aiex.npu.write32(%a, %v) : i32, i32
  }
  aie.runtime_sequence @second() {
    aiex.npu.load_pdi {device_ref = @cfg}
  }
}
