//===- lowered_sequence_shared_actor.mlir -----------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// Lowering only places page boundaries at loads. Sequences between loads that
// wait on the same TCT actor are left for legalization to reject.

// RUN: aie-opt --split-input-file --verify-diagnostics --pass-pipeline='builtin.module(aie-npu-to-cert{device-name=main},aie.device(cert-legalize-pages))' %s

aie.device(npu3) @main {
  aie.runtime_sequence @first() {
    %z = arith.constant 0 : i32
    %o = arith.constant 1 : i32
    aiex.npu.write32(%o, %o) : i32, i32
    aiex.npu.sync(%z, %z, %z, %z, %o, %o) : i32, i32, i32, i32, i32, i32
  }
  // expected-error@+1 {{jobs waiting on the same TCT actor need explicit page boundaries}}
  aie.runtime_sequence @second() {
    %z = arith.constant 0 : i32
    %o = arith.constant 1 : i32
    %t = arith.constant 2 : i32
    aiex.npu.write32(%t, %o) : i32, i32
    aiex.npu.sync(%z, %z, %z, %z, %o, %o) : i32, i32, i32, i32, i32, i32
  }
}

// -----

aie.device(npu3) @cfg {
  aie.runtime_sequence @configure() {}
}
aie.device(npu3) @main {
  aie.runtime_sequence @layer() {
    aiex.npu.load_pdi {device_ref = @cfg}
    %z = arith.constant 0 : i32
    %o = arith.constant 1 : i32
    aiex.npu.sync(%z, %z, %z, %z, %o, %o) : i32, i32, i32, i32, i32, i32
  }
  // expected-error@+1 {{jobs waiting on the same TCT actor need explicit page boundaries}}
  aie.runtime_sequence @again() {
    %z = arith.constant 0 : i32
    %o = arith.constant 1 : i32
    aiex.npu.sync(%z, %z, %z, %z, %o, %o) : i32, i32, i32, i32, i32, i32
  }
}
