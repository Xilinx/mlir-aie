//===- aie4_reset_column_split.mlir ----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// With --expand-load-pdis on a multi-column AIE4 partition the reset written
// in line is split one column per microcontroller. aiecc runs the whole
// pipeline, verifier and assembler included, on a three-column and a
// two-column design. --no-split-reset-by-column keeps the reset whole on uC 0.

// REQUIRES: aiebu_aie4
// RUN: rm -rf aie4_reset_column_split_prj && split-file %s aie4_reset_column_split_prj
// RUN: %aiecc --get-full-elf --expand-load-pdis --dump-intermediates --tmpdir=aie4_reset_column_split_prj/three --output-dir=aie4_reset_column_split_prj/three aie4_reset_column_split_prj/three.mlir
// RUN: FileCheck %s --check-prefix=THREE --input-file=aie4_reset_column_split_prj/three/full_elf_cert.asm
// RUN: %aiecc --get-full-elf --expand-load-pdis --no-split-reset-by-column --dump-intermediates --tmpdir=aie4_reset_column_split_prj/whole --output-dir=aie4_reset_column_split_prj/whole aie4_reset_column_split_prj/three.mlir
// RUN: FileCheck %s --check-prefix=WHOLE --input-file=aie4_reset_column_split_prj/whole/full_elf_cert.asm --implicit-check-not=REMOTE_BARRIER
// RUN: %aiecc --get-full-elf --expand-load-pdis --dump-intermediates --tmpdir=aie4_reset_column_split_prj/two --output-dir=aie4_reset_column_split_prj/two aie4_reset_column_split_prj/two.mlir
// RUN: FileCheck %s --check-prefix=TWO --input-file=aie4_reset_column_split_prj/two/full_elf_cert.asm

// A then B: two reset sites, each with a start and a join barrier on each of
// uCs 0, 2 and 4, the same four ids on every uC. Between a site's barriers
// each uC polls only the core tiles of its own column.
// THREE: .attach_to_group 0
// THREE: REMOTE_BARRIER {{ *}}$[[S0:rb[0-6]]], 21
// THREE-NOT: MASK_POLL_32 {{ *}}0x0{{[2-9a-f]}}
// THREE: MASK_POLL_32 {{ *}}0x006a3000, 0x00000003, 0x00000002
// THREE-NOT: MASK_POLL_32 {{ *}}0x0{{[2-9a-f]}}
// THREE: REMOTE_BARRIER {{ *}}$[[J0:rb[0-6]]], 21
// THREE: REMOTE_BARRIER {{ *}}$[[S1:rb[0-6]]], 21
// THREE-NOT: MASK_POLL_32 {{ *}}0x0{{[2-9a-f]}}
// THREE: MASK_POLL_32 {{ *}}0x006a3000, 0x00000003, 0x00000002
// THREE-NOT: MASK_POLL_32 {{ *}}0x0{{[2-9a-f]}}
// THREE: REMOTE_BARRIER {{ *}}$[[J1:rb[0-6]]], 21
// THREE: .attach_to_group 2
// THREE: REMOTE_BARRIER {{ *}}$[[S0]], 21
// THREE-NOT: MASK_POLL_32 {{ *}}0x0{{[0145-9a-f]}}
// THREE: MASK_POLL_32 {{ *}}0x026a3000, 0x00000003, 0x00000002
// THREE-NOT: MASK_POLL_32 {{ *}}0x0{{[0145-9a-f]}}
// THREE: REMOTE_BARRIER {{ *}}$[[J0]], 21
// THREE: REMOTE_BARRIER {{ *}}$[[S1]], 21
// THREE-NOT: MASK_POLL_32 {{ *}}0x0{{[0145-9a-f]}}
// THREE: MASK_POLL_32 {{ *}}0x026a3000, 0x00000003, 0x00000002
// THREE-NOT: MASK_POLL_32 {{ *}}0x0{{[0145-9a-f]}}
// THREE: REMOTE_BARRIER {{ *}}$[[J1]], 21
// THREE: .attach_to_group 4
// THREE: REMOTE_BARRIER {{ *}}$[[S0]], 21
// THREE-NOT: MASK_POLL_32 {{ *}}0x0{{[0-3]}}
// THREE: MASK_POLL_32 {{ *}}0x046a3000, 0x00000003, 0x00000002
// THREE-NOT: MASK_POLL_32 {{ *}}0x0{{[0-3]}}
// THREE: REMOTE_BARRIER {{ *}}$[[J0]], 21
// THREE: REMOTE_BARRIER {{ *}}$[[S1]], 21
// THREE-NOT: MASK_POLL_32 {{ *}}0x0{{[0-3]}}
// THREE: MASK_POLL_32 {{ *}}0x046a3000, 0x00000003, 0x00000002
// THREE-NOT: MASK_POLL_32 {{ *}}0x0{{[0-3]}}
// THREE: REMOTE_BARRIER {{ *}}$[[J1]], 21

// Without the split uC 0 alone resets every column, and no other uC has code.
// WHOLE: .attach_to_group 0
// WHOLE: MASK_POLL_32 {{ *}}0x006a3000, 0x00000003, 0x00000002
// WHOLE: MASK_POLL_32 {{ *}}0x026a3000, 0x00000003, 0x00000002
// WHOLE: MASK_POLL_32 {{ *}}0x046a3000, 0x00000003, 0x00000002
// WHOLE-NOT: .attach_to_group {{[1-9]}}

// Two columns: the mask names uCs 0 and 2, and no uC 4 exists.
// TWO: .attach_to_group 0
// TWO: REMOTE_BARRIER {{ *}}${{.*}}, 5
// TWO: .attach_to_group 2
// TWO: REMOTE_BARRIER {{ *}}${{.*}}, 5
// TWO-NOT: .attach_to_group 4

//--- three.mlir
module {
  aie.device(npu3) @main {
    aie.runtime_sequence @seq(%x: memref<16xi32>) {
      aiex.configure @a {
        aiex.run @run(%x) : (memref<16xi32>)
      }
      aiex.configure @b {
        aiex.run @run(%x) : (memref<16xi32>)
      }
    }
  }
  aie.device(npu3) @a {
    %t = aie.tile(0, 2)
    %l = aie.lock(%t, 0) {init = 1 : i32}
    aie.runtime_sequence @run(%x: memref<16xi32>) {
      %a = arith.constant 8192 : i32
      %v = arith.constant 170 : i32
      aiex.npu.write32(%a, %v) : i32, i32
    }
  }
  aie.device(npu3) @b {
    %t = aie.tile(0, 2)
    %l = aie.lock(%t, 1) {init = 2 : i32}
    aie.runtime_sequence @run(%x: memref<16xi32>) {
      %a = arith.constant 8192 : i32
      %v = arith.constant 187 : i32
      aiex.npu.write32(%a, %v) : i32, i32
    }
  }
}

//--- two.mlir
module {
  aie.device(npu3_2col) @main {
    aie.runtime_sequence @seq(%x: memref<16xi32>) {
      aiex.configure @a {
        aiex.run @run(%x) : (memref<16xi32>)
      }
      aiex.configure @b {
        aiex.run @run(%x) : (memref<16xi32>)
      }
    }
  }
  aie.device(npu3_2col) @a {
    %t = aie.tile(0, 2)
    %l = aie.lock(%t, 0) {init = 1 : i32}
    aie.runtime_sequence @run(%x: memref<16xi32>) {
      %a = arith.constant 8192 : i32
      %v = arith.constant 170 : i32
      aiex.npu.write32(%a, %v) : i32, i32
    }
  }
  aie.device(npu3_2col) @b {
    %t = aie.tile(0, 2)
    %l = aie.lock(%t, 1) {init = 2 : i32}
    aie.runtime_sequence @run(%x: memref<16xi32>) {
      %a = arith.constant 8192 : i32
      %v = arith.constant 187 : i32
      aiex.npu.write32(%a, %v) : i32, i32
    }
  }
}
