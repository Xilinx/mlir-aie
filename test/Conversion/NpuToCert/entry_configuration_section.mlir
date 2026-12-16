//===- entry_configuration_section.mlir ------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt -aie-npu-to-cert -split-input-file %s | FileCheck %s

// On AIE4 the entry's configuration (starting with the partition reset) becomes
// a cert.section; job 1 ({cert.configure}) only loads it. Its writes are uC-DMA
// chains: the lock of the section is a block write of 0x11111111 = 286331153 to
// 4096. 0x22222222 = 572662306.

// CHECK-LABEL: aie.device(npu3)
// CHECK: aiex.cert.uc_dma_bd @[[DATA:config_[0-9]+]], 4096, 1, false
// CHECK: memref.global "private" constant @[[DATA]] : memref<1xi32> = dense<286331153>
// CHECK: aiex.cert.job(1) {
// CHECK-NEXT: aiex.cert.load_pdi({{[0-9]+}}, @main)
// CHECK-NEXT: } {cert.configure}
// CHECK-NEXT: aiex.cert.job({{[0-9]+}}) {
// CHECK-NEXT: aiex.cert.write32(8192, 572662306)
// CHECK-NEXT: }{{$}}
// CHECK: aiex.cert.section @main
// CHECK: aiex.cert.uc_dma_write_des_sync(@chain_{{[0-9]+}})
module {
  aie.device(npu3) @main {
    aie.runtime_sequence @configure() attributes {aie.generated_configure} {
      %a = arith.constant 4096 : i32
      %v = arith.constant 0x11111111 : i32
      aiex.npu.write32(%a, %v) : i32, i32
    }
    aie.runtime_sequence @seq() {
      %a = arith.constant 8192 : i32
      %v = arith.constant 0x22222222 : i32
      aiex.npu.write32(%a, %v) : i32, i32
    }
  }
}

// -----

// A leading explicit load of the entry (IRON's full-ELF load) is not repeated.

// CHECK-LABEL: aie.device(npu3)
// CHECK: aiex.cert.job(1) {
// CHECK-NEXT: aiex.cert.load_pdi({{[0-9]+}}, @main)
// CHECK-NEXT: } {cert.configure}
// CHECK-NOT: aiex.cert.load_pdi
// CHECK: aiex.cert.section @main
module {
  aie.device(npu3) @main {
    aie.runtime_sequence @configure() attributes {aie.generated_configure} {
      %a = arith.constant 4096 : i32
      %v = arith.constant 0x11111111 : i32
      aiex.npu.write32(%a, %v) : i32, i32
    }
    aie.runtime_sequence @seq() {
      aiex.npu.load_pdi {device_ref = @main}
      %a = arith.constant 8192 : i32
      %v = arith.constant 0x22222222 : i32
      aiex.npu.write32(%a, %v) : i32, i32
    }
  }
}

// -----

// A program on more than one microcontroller keeps its configuration as job 1.

// CHECK-LABEL: aie.device(npu3)
// CHECK: aiex.cert.uc_dma_bd @config_{{[0-9]+}}, 4096, 1, false
// CHECK: aiex.cert.job(1) {
// CHECK: aiex.cert.uc_dma_write_des_sync(@chain_{{[0-9]+}})
// CHECK-NOT: aiex.cert.write32
// CHECK: } {cert.configure}
// CHECK-NOT: aiex.cert.section @main
module {
  aie.device(npu3) @main {
    aie.runtime_sequence @configure() attributes {aie.generated_configure} {
      %a = arith.constant 4096 : i32
      %v = arith.constant 0x11111111 : i32
      aiex.npu.write32(%a, %v) : i32, i32
    }
    aie.runtime_sequence @seq() {
      aiex.cert.attach_to_group(2) {
        aiex.cert.job(5) {
          aiex.cert.write32(4096, 1)
        }
      }
    }
  }
}

// -----

// On other targets the configuration stays job 1, and there is no section.

// CHECK-LABEL: aie.device(xcve3858)
// CHECK: aiex.cert.job(1) {
// CHECK-NEXT: aiex.cert.write32(4096, 286331153)
// CHECK-NEXT: } {cert.configure}
// CHECK-NOT: aiex.cert.load_pdi
// CHECK-NOT: aiex.cert.section
module {
  aie.device(xcve3858) @main {
    aie.runtime_sequence @configure() attributes {aie.generated_configure} {
      %a = arith.constant 4096 : i32
      %v = arith.constant 0x11111111 : i32
      aiex.npu.write32(%a, %v) : i32, i32
    }
    aie.runtime_sequence @seq() {
      %a = arith.constant 8192 : i32
      %v = arith.constant 0x22222222 : i32
      aiex.npu.write32(%a, %v) : i32, i32
    }
  }
}

// -----

// The first self-load is folded into the generated configuration. Its write
// must still precede the next sequence's load.
// CHECK-LABEL: aie.device(npu3)
// CHECK: aiex.cert.load_pdi({{[0-9]+}}, @main)
// CHECK-NEXT: } {cert.configure}
// CHECK-NEXT: aiex.cert.job
// CHECK-NEXT: aiex.cert.write32(8192, 2)
// CHECK-NEXT: }
// CHECK-NEXT: aiex.cert.page {
// CHECK-NEXT: aiex.cert.job
// CHECK-NEXT: aiex.cert.load_pdi({{[0-9]+}}, @main)
module {
  aie.device(npu3) @main {
    aie.runtime_sequence @configure() attributes {aie.generated_configure} {
      %a = arith.constant 4096 : i32
      %v = arith.constant 1 : i32
      aiex.npu.write32(%a, %v) : i32, i32
    }
    aie.runtime_sequence @first() {
      aiex.npu.load_pdi {device_ref = @main}
      %a = arith.constant 8192 : i32
      %v = arith.constant 2 : i32
      aiex.npu.write32(%a, %v) : i32, i32
    }
    aie.runtime_sequence @second() {
      aiex.npu.load_pdi {device_ref = @main}
    }
  }
}
