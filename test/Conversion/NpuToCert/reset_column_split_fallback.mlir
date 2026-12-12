//===- reset_column_split_fallback.mlir ------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// The column split of the in-line partition reset is all or nothing: if it
// cannot be made safe, the resets stay on uC 0 whole, and a remark names why.

// RUN: rm -rf reset_column_split_fallback_prj && split-file %s reset_column_split_fallback_prj
// RUN: aie-opt -aie-npu-to-cert -verify-diagnostics -o /dev/null reset_column_split_fallback_prj/ids.mlir
// RUN: aie-opt -aie-npu-to-cert -verify-diagnostics -o /dev/null reset_column_split_fallback_prj/load.mlir
// RUN: aie-opt -aie-npu-to-cert -verify-diagnostics -o /dev/null reset_column_split_fallback_prj/cert.mlir
// RUN: aie-opt -aie-npu-to-cert -verify-diagnostics -o /dev/null reset_column_split_fallback_prj/section.mlir
// RUN: aie-opt -aie-npu-to-cert -verify-diagnostics -o /dev/null reset_column_split_fallback_prj/two_sequences.mlir
// RUN: aie-opt -aie-npu-to-cert -verify-diagnostics -o /dev/null reset_column_split_fallback_prj/other_uc.mlir
// RUN: aie-opt -aie-npu-to-cert -verify-diagnostics -o /dev/null reset_column_split_fallback_prj/self.mlir
// RUN: aie-opt -aie-npu-to-cert -verify-diagnostics -o /dev/null reset_column_split_fallback_prj/configure.mlir
// RUN: aie-opt -aie-npu-to-cert reset_column_split_fallback_prj/ids.mlir | FileCheck %s --implicit-check-not=remote_barrier --implicit-check-not=attach_to_group
// RUN: aie-opt -aie-npu-to-cert reset_column_split_fallback_prj/other_uc.mlir | FileCheck %s --check-prefix=UC --implicit-check-not=remote_barrier

// CHECK: aiex.cert.job(

//--- ids.mlir
// Five configurations, each with a reset, and a reset after the last: nine
// barriers where seven ids exist.
module {
  aie.device(npu3) @a {
    %t = aie.tile(0, 2)
    %l = aie.lock(%t, 0) {init = 1 : i32}
  }
  aie.device(npu3) @b {
    %t = aie.tile(0, 2)
    %l = aie.lock(%t, 1) {init = 2 : i32}
  }
  // expected-remark @+1 {{partition reset not split by column: not enough free remote_barrier ids (needs 9, 7 free)}}
  aie.device(npu3) @main {
    aie.runtime_sequence @seq() {
      aiex.npu.write_reset
      aiex.npu.write_config @a
      aiex.npu.write_reset
      aiex.npu.write_config @b
      aiex.npu.write_reset
      aiex.npu.write_config @a
      aiex.npu.write_reset
      aiex.npu.write_config @b
      aiex.npu.write_reset
    }
  }
}

//--- load.mlir
// The program loads a device as well.
module {
  aie.device(npu3) @a {
    %t = aie.tile(0, 2)
    %l = aie.lock(%t, 0) {init = 1 : i32}
  }
  // expected-remark @+1 {{partition reset not split by column: the program loads devices}}
  aie.device(npu3) @main {
    aie.runtime_sequence @seq() {
      aiex.npu.load_pdi {device_ref = @a}
      aiex.npu.write_reset
      aiex.npu.write_config @a
    }
  }
}

//--- cert.mlir
// The entry holds hand-written cert code, which may share a page with the
// reset and race it.
module {
  aie.device(npu3) @a {
    %t = aie.tile(0, 2)
    %l = aie.lock(%t, 0) {init = 1 : i32}
  }
  // expected-remark @+1 {{partition reset not split by column: the entry device holds hand-written cert code}}
  aie.device(npu3) @main {
    aiex.cert.job(7) {
      aiex.cert.write32(4096, 1)
    }
    aie.runtime_sequence @seq() {
      aiex.npu.write_reset
      aiex.npu.write_config @a
    }
  }
}

//--- section.mlir
// The entry keeps resources of its own, so its configuration becomes a section
// that a LOAD_PDI loads on uC 0.
module {
  aie.device(npu3) @a {
    %t = aie.tile(0, 2)
    %l = aie.lock(%t, 0) {init = 1 : i32}
  }
  // expected-remark @+1 {{partition reset not split by column: the entry device keeps its own configuration as a section}}
  aie.device(npu3) @main {
    aie.runtime_sequence @configure() attributes {aie.generated_configure} {
      %a = arith.constant 4096 : i32
      %v = arith.constant 1 : i32
      aiex.npu.write32(%a, %v) : i32, i32
    }
    aie.runtime_sequence @seq() {
      aiex.npu.write_reset
    }
  }
}

//--- two_sequences.mlir
module {
  aie.device(npu3) @a {
    %t = aie.tile(0, 2)
    %l = aie.lock(%t, 0) {init = 1 : i32}
  }
  // expected-remark @+1 {{partition reset not split by column: the entry device has more than one runtime sequence}}
  aie.device(npu3) @main {
    aie.runtime_sequence @seq() {
      aiex.npu.write_reset
      aiex.npu.write_config @a
    }
    aie.runtime_sequence @seq2() {
      aiex.npu.write_reset
      aiex.npu.write_config @a
    }
  }
}

//--- other_uc.mlir
// The program has code on another uC, with no configuration written in line.
module {
  // expected-remark @+1 {{partition reset not split by column: the program runs on more than one microcontroller}}
  aie.device(npu3) @main {
    aiex.cert.attach_to_group(2) {
      aiex.cert.job(7) {
        aiex.cert.write32(4096, 1)
      }
    }
    aie.runtime_sequence @seq() {
      aiex.npu.write_reset
    }
  }
}
// UC: aiex.cert.attach_to_group(2)

//--- self.mlir
// IRON's shape: the entry device is the one device, its own load at the head
// of the program, which --expand-load-pdis turns into a reset and the entry's
// own configuration. The entry then keeps that configuration as a section.
module {
  // expected-remark @+1 {{partition reset not split by column: the entry device keeps its own configuration as a section}}
  aie.device(npu3) @main {
    %t = aie.tile(0, 2)
    %l = aie.lock(%t, 0) {init = 1 : i32}
    aie.runtime_sequence @configure() attributes {aie.generated_configure} {
      %a = arith.constant 4096 : i32
      %v = arith.constant 1 : i32
      aiex.npu.write32(%a, %v) : i32, i32
    }
    aie.runtime_sequence @seq() {
      aiex.npu.write_reset
      aiex.npu.write_config @main
    }
  }
}

//--- configure.mlir
// An aiex.configure loads a device.
module {
  aie.device(npu3) @a {
    %t = aie.tile(0, 2)
    %l = aie.lock(%t, 0) {init = 1 : i32}
    aie.runtime_sequence @run(%x: memref<16xi32>) {
    }
  }
  // expected-remark @+1 {{partition reset not split by column: the program loads devices}}
  aie.device(npu3) @main {
    aie.runtime_sequence @seq(%x: memref<16xi32>) {
      aiex.configure @a {
        aiex.run @run(%x) : (memref<16xi32>)
      }
      aiex.npu.write_reset
    }
  }
}
