//===- cert_target_aie4_assemble.mlir ---------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// The npu3 assembly carries `.target aie4`. The assembler accepts it for
// `-t aie4` and rejects it for another family. For the `aie4_config` full ELF
// the directive selects the AIE4 layout: OS/ABI 0x4b and ABI version 0x21 in
// the ELF header (bytes 7 and 8), instead of 0x46 and 3 without it.

// REQUIRES: aiebu_aie4
// RUN: rm -rf cert_target_aie4_assemble_prj && mkdir -p cert_target_aie4_assemble_prj
// RUN: aie-translate %s -aie-cert-to-asm -o cert_target_aie4_assemble_prj/ctrl.asm
// RUN: FileCheck %s --input-file=cert_target_aie4_assemble_prj/ctrl.asm
// RUN: %aiebu_asm -t aie4 -c cert_target_aie4_assemble_prj/ctrl.asm -o cert_target_aie4_assemble_prj/ctrl.elf
// RUN: not %aiebu_asm -t aie2ps -c cert_target_aie4_assemble_prj/ctrl.asm -o cert_target_aie4_assemble_prj/bad.elf 2>&1 | FileCheck %s --check-prefix=MISMATCH
// RUN: echo '{"xrt-kernels":[{"name":"main","arguments":[{"name":0,"type":"char *","offset":"0x0"}],"instance":[{"id":"seq","ctrl_code_file":"ctrl.asm"}]}]}' > cert_target_aie4_assemble_prj/config.json
// RUN: cd cert_target_aie4_assemble_prj && %aiebu_asm -t aie4_config -j config.json -o config.elf
// RUN: od -An -tx1 -j7 -N2 config.elf | FileCheck %s --check-prefix=ABI

// CHECK: .target aie4
// CHECK-NEXT: .partition 3column
// CHECK: WAIT_TCTS

// MISMATCH: .target directive specifies 'aie4' but -t option specifies 'aie2ps'

// ABI: 4b 21

module {
  aie.device(npu3) {
    memref.global "private" constant @data0 : memref<8xi32> = dense<0>
    aiex.cert.uc_dma_chain @chain0 {
      aiex.cert.uc_dma_bd @data0, 0x001a05c0, 8, false
    }
    aiex.cert.job(1) {
      aiex.cert.uc_dma_write_des_sync(@chain0)
      aiex.cert.write32(0x00100000, 1)
      aiex.cert.wait_tcts(1, 0, 1)
    }
  }
}
