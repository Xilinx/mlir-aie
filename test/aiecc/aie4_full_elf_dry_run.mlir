//===- aie4_full_elf_dry_run.mlir ------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// The graph of an AIE4 full ELF (a dry run): the runtime sequences are lowered
// from the module with the compiled cores, and the CERT program, its config
// and the ELF replace the PDIs and the per-sequence transaction binaries. The
// same design on npu2 keeps the graph it had.

// RUN: rm -rf aie4_full_elf_dry_run && mkdir -p aie4_full_elf_dry_run
// RUN: sed 's/DEVICE/npu3/' %s > aie4_full_elf_dry_run/npu3.mlir
// RUN: sed 's/DEVICE/npu2/' %s > aie4_full_elf_dry_run/npu2.mlir
// RUN: aiecc -n --verbose --no-progress --get-full-elf --tmpdir=aie4_full_elf_dry_run/p3 aie4_full_elf_dry_run/npu3.mlir 2>&1 | FileCheck %s --check-prefix=NPU3 --implicit-check-not=.pdi --implicit-check-not=cdo_ --implicit-check-not=npu_insts_full_elf
// RUN: aiecc -n --verbose --no-progress --get-full-elf --tmpdir=aie4_full_elf_dry_run/p2 aie4_full_elf_dry_run/npu2.mlir 2>&1 | FileCheck %s --check-prefix=NPU2 --implicit-check-not=full_elf_cert

// NPU3: physical_with_elfs.mlir
// NPU3: npu_materialized.mlir
// NPU3: full_elf_cert.asm
// NPU3: full_elf_config.json
// NPU3: aie.elf.unstamped
// NPU3: wrote edge 'aie.elf'

// NPU2: npu_insts_full_elf_{0}.bin
// NPU2: {0}.pdi
// NPU2: full_elf_config.json
// NPU2: wrote edge 'aie.elf'

module {
  aie.device(DEVICE) @main {
    %tile = aie.tile(0, 2)
    %l = aie.lock(%tile, 0) {init = 1 : i32}
    aie.runtime_sequence @seq(%x: memref<16xi32>) {
      %addr = arith.constant 393216 : i32
      %value = arith.constant 1 : i32
      aiex.npu.write32(%addr, %value) : i32, i32
    }
  }
}
