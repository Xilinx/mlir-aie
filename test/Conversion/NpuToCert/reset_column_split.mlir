//===- reset_column_split.mlir ---------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// With --expand-load-pdis each configuration is written in line after an
// aiex.npu.write_reset. On a multi-column AIE4 partition, aie-npu-to-cert
// writes each reset one column per microcontroller: column 0 on uC 0 in place
// between two remote barriers, column c on uC 2c, in a page of its own per
// reset, between the same two.

// RUN: rm -rf reset_column_split_prj && split-file %s reset_column_split_prj
// RUN: aie-opt -aie-npu-to-cert reset_column_split_prj/three.mlir | FileCheck %s --check-prefix=THREE
// RUN: aie-opt -aie-npu-to-cert="split-reset-by-column=false" reset_column_split_prj/three.mlir | FileCheck %s --check-prefix=OFF --implicit-check-not=remote_barrier --implicit-check-not=attach_to_group
// RUN: aie-opt -aie-npu-to-cert reset_column_split_prj/two.mlir | FileCheck %s --check-prefix=TWO
// RUN: aie-opt -aie-npu-to-cert -verify-diagnostics -o /dev/null reset_column_split_prj/one.mlir
// RUN: aie-opt -aie-npu-to-cert reset_column_split_prj/one.mlir | FileCheck %s --check-prefix=ONE --implicit-check-not=remote_barrier --implicit-check-not=attach_to_group

//--- three.mlir
// The program: A, B, A and a reset after the last run, which nothing follows.
module {
  aie.device(npu3) @a {
    %t = aie.tile(0, 2)
    %l = aie.lock(%t, 0) {init = 1 : i32}
  }
  aie.device(npu3) @b {
    %t = aie.tile(0, 2)
    %l = aie.lock(%t, 1) {init = 2 : i32}
  }
  aie.device(npu3) @main {
    aie.runtime_sequence @configure() attributes {aie.generated_configure} {
    }
    aie.runtime_sequence @seq() {
      %a0 = arith.constant 4096 : i32
      %v0 = arith.constant 161 : i32
      aiex.npu.write32(%a0, %v0) : i32, i32
      aiex.npu.write_reset
      aiex.npu.write_config @a
      aiex.npu.write_reset
      aiex.npu.write_config @b
      aiex.npu.write_reset
      aiex.npu.write_config @a
      aiex.npu.write_reset
    }
  }
}

// The polls are Core_Control reads at (column << 25) + tile offset, printed in
// decimal: column 0's addresses start with 1, 6, 8 or 9, column 1's with 4 and
// column 2's with 7, which the NOT patterns on the first digits rely on.
// Four resets need seven barriers, rb6 down to rb0, the last reset without a
// join. The three-column mask is uCs 0, 2 and 4. uC 0 (the entry job) keeps
// column 0 between its barriers: Core_Control polls at column 0's addresses,
// none at column 1's or 2's.
// THREE: aiex.cert.job(
// THREE: aiex.cert.remote_barrier(rb6, 21)
// THREE-NOT: aiex.cert.maskpoll32({{[47][0-9]}}
// THREE: aiex.cert.maskpoll32(6959104, 3, 2)
// THREE: aiex.cert.maskpoll32(10104832, 3, 2)
// THREE-NOT: aiex.cert.maskpoll32({{[47][0-9]}}
// THREE: aiex.cert.remote_barrier(rb5, 21)
// THREE: aiex.cert.remote_barrier(rb4, 21)
// THREE-NOT: aiex.cert.maskpoll32({{[47][0-9]}}
// THREE: aiex.cert.maskpoll32(6959104, 3, 2)
// THREE: aiex.cert.maskpoll32(10104832, 3, 2)
// THREE-NOT: aiex.cert.maskpoll32({{[47][0-9]}}
// THREE: aiex.cert.remote_barrier(rb3, 21)
// THREE: aiex.cert.remote_barrier(rb2, 21)
// THREE-NOT: aiex.cert.maskpoll32({{[47][0-9]}}
// THREE: aiex.cert.maskpoll32(6959104, 3, 2)
// THREE: aiex.cert.maskpoll32(10104832, 3, 2)
// THREE-NOT: aiex.cert.maskpoll32({{[47][0-9]}}
// THREE: aiex.cert.remote_barrier(rb1, 21)
// THREE: aiex.cert.remote_barrier(rb0, 21)
// THREE-NOT: aiex.cert.maskpoll32({{[47][0-9]}}
// THREE: aiex.cert.maskpoll32(6959104, 3, 2)
// THREE: aiex.cert.maskpoll32(10104832, 3, 2)
// THREE-NOT: aiex.cert.remote_barrier
// uC 2: one page per reset, the same ids in the same order, and only
// column 1's polls.
// THREE: aiex.cert.attach_to_group(2) {
// THREE: aiex.cert.page {
// THREE: aiex.cert.remote_barrier(rb6, 21)
// THREE-NOT: aiex.cert.maskpoll32({{[1-36-9]}}
// THREE: aiex.cert.maskpoll32(40513536, 3, 2)
// THREE: aiex.cert.maskpoll32(43659264, 3, 2)
// THREE: aiex.cert.remote_barrier(rb5, 21)
// THREE: aiex.cert.page {
// THREE: aiex.cert.remote_barrier(rb4, 21)
// THREE-NOT: aiex.cert.maskpoll32({{[1-36-9]}}
// THREE: aiex.cert.maskpoll32(40513536, 3, 2)
// THREE: aiex.cert.maskpoll32(43659264, 3, 2)
// THREE: aiex.cert.remote_barrier(rb3, 21)
// THREE: aiex.cert.page {
// THREE: aiex.cert.remote_barrier(rb2, 21)
// THREE-NOT: aiex.cert.maskpoll32({{[1-36-9]}}
// THREE: aiex.cert.maskpoll32(40513536, 3, 2)
// THREE: aiex.cert.maskpoll32(43659264, 3, 2)
// THREE: aiex.cert.remote_barrier(rb1, 21)
// THREE: aiex.cert.page {
// THREE: aiex.cert.remote_barrier(rb0, 21)
// THREE-NOT: aiex.cert.maskpoll32({{[1-36-9]}}
// THREE: aiex.cert.maskpoll32(40513536, 3, 2)
// THREE: aiex.cert.maskpoll32(43659264, 3, 2)
// THREE-NOT: aiex.cert.remote_barrier
// uC 4: one page per reset, the same ids in the same order, and only
// column 2's polls.
// THREE: aiex.cert.attach_to_group(4) {
// THREE: aiex.cert.page {
// THREE: aiex.cert.remote_barrier(rb6, 21)
// THREE-NOT: aiex.cert.maskpoll32({{[1-68-9]}}
// THREE: aiex.cert.maskpoll32(74067968, 3, 2)
// THREE: aiex.cert.maskpoll32(77213696, 3, 2)
// THREE: aiex.cert.remote_barrier(rb5, 21)
// THREE: aiex.cert.page {
// THREE: aiex.cert.remote_barrier(rb4, 21)
// THREE-NOT: aiex.cert.maskpoll32({{[1-68-9]}}
// THREE: aiex.cert.maskpoll32(74067968, 3, 2)
// THREE: aiex.cert.maskpoll32(77213696, 3, 2)
// THREE: aiex.cert.remote_barrier(rb3, 21)
// THREE: aiex.cert.page {
// THREE: aiex.cert.remote_barrier(rb2, 21)
// THREE-NOT: aiex.cert.maskpoll32({{[1-68-9]}}
// THREE: aiex.cert.maskpoll32(74067968, 3, 2)
// THREE: aiex.cert.maskpoll32(77213696, 3, 2)
// THREE: aiex.cert.remote_barrier(rb1, 21)
// THREE: aiex.cert.page {
// THREE: aiex.cert.remote_barrier(rb0, 21)
// THREE-NOT: aiex.cert.maskpoll32({{[1-68-9]}}
// THREE: aiex.cert.maskpoll32(74067968, 3, 2)
// THREE: aiex.cert.maskpoll32(77213696, 3, 2)
// THREE-NOT: aiex.cert.remote_barrier

// Without the split every reset stays on uC 0, whole.
// OFF: aiex.cert.job(
// OFF: aiex.cert.maskpoll32(40513536, 3, 2)

//--- two.mlir
// Two columns: the mask is uCs 0 and 2, and only uC 2 takes a column.
module {
  aie.device(npu3_2col) @a {
    %t = aie.tile(0, 2)
    %l = aie.lock(%t, 0) {init = 1 : i32}
  }
  aie.device(npu3_2col) @main {
    aie.runtime_sequence @seq() {
      aiex.npu.write_reset
      aiex.npu.write_config @a
    }
  }
}

// TWO: aiex.cert.remote_barrier(rb6, 5)
// TWO: aiex.cert.remote_barrier(rb5, 5)
// TWO: aiex.cert.attach_to_group(2) {
// TWO: aiex.cert.remote_barrier(rb6, 5)
// TWO: aiex.cert.remote_barrier(rb5, 5)
// TWO-NOT: aiex.cert.attach_to_group

//--- one.mlir
// One column: nothing to split, and no remark.
module {
  aie.device(npu3_1col) @a {
    %t = aie.tile(0, 2)
    %l = aie.lock(%t, 0) {init = 1 : i32}
  }
  aie.device(npu3_1col) @main {
    aie.runtime_sequence @seq() {
      aiex.npu.write_reset
      aiex.npu.write_config @a
    }
  }
}

// ONE: aiex.cert.job(
