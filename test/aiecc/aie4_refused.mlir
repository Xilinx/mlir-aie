//===- aie4_refused.mlir ---------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// What aiecc does not compile for AIE4: a module mixing AIE4 and other
// devices, --reconfig-init-entry (the AIE4 array does not keep its state for
// a hardware context), an entry without a runtime sequence, control packets,
// which aiecc does not generate for AIE4 yet, and the other targets' runtime
// artifacts.

// RUN: rm -rf aie4_refused && mkdir -p aie4_refused
// RUN: not aiecc -n --get-full-elf --expand-load-pdis --reconfig-teardown --reconfig-init-entry --tmpdir=aie4_refused/init %s 2>&1 | FileCheck %s --check-prefix=INIT
// RUN: not aiecc -n --get-full-elf --load-pdi-to-ctrl-pkt --tmpdir=aie4_refused/ldpdi %s 2>&1 | FileCheck %s --check-prefix=CTRL
// RUN: not aiecc -n --get-npu-insts --generate-ctrl-pkt-overlay --tmpdir=aie4_refused/overlay %s 2>&1 | FileCheck %s --check-prefix=CTRL
// RUN: not aiecc -n --get-ctrlpkt --tmpdir=aie4_refused/ctrlpkt %s 2>&1 | FileCheck %s --check-prefix=CTRL
// RUN: not aiecc -n --get-xclbin --tmpdir=aie4_refused/xclbin %s 2>&1 | FileCheck %s --check-prefix=RUNTIME
// RUN: not aiecc -n --get-npu-insts --tmpdir=aie4_refused/insts %s 2>&1 | FileCheck %s --check-prefix=RUNTIME
// RUN: sed -n 's|^// NOSEQIN: ||p' %s > aie4_refused/noseq.mlir
// RUN: not aiecc -n --get-full-elf --tmpdir=aie4_refused/noseq aie4_refused/noseq.mlir 2>&1 | FileCheck %s --check-prefix=NOSEQ
// RUN: sed -n 's|^// MIXEDIN: ||p' %s > aie4_refused/mixed.mlir
// RUN: not aiecc -n --get-full-elf --tmpdir=aie4_refused/mixed aie4_refused/mixed.mlir 2>&1 | FileCheck %s --check-prefix=MIXED

// INIT: error: 'aie.device' op cannot take --reconfig-init-entry: the AIE4 array does not keep its state for a hardware context
// CTRL: error: 'aie.device' op aiecc does not generate control packets for AIE4 yet (--load-pdi-to-ctrl-pkt, --generate-ctrl-pkt-overlay, --get-ctrlpkt)
// RUNTIME: error: 'aie.device' op has no xclbin, PDI, CDO or instruction stream on AIE4
// MIXED: error: 'aie.device' op cannot be compiled with the AIE4 device 'main'

// NOSEQ: aiecc: device 'main' has no runtime sequence to be the AIE4 full ELF's program

// NOSEQIN: module {
// NOSEQIN:   aie.device(npu3) @main {
// NOSEQIN:   }
// NOSEQIN: }

// MIXEDIN: module {
// MIXEDIN:   aie.device(npu3) @main {
// MIXEDIN:   }
// MIXEDIN:   aie.device(npu2) @other {
// MIXEDIN:   }
// MIXEDIN: }

module {
  aie.device(npu3) @main {
    aie.runtime_sequence @seq(%x: memref<16xi32>) {
      aiex.configure @other {
        aiex.run @run(%x) : (memref<16xi32>)
      }
    }
  }
  aie.device(npu3) @other {
    %tile = aie.tile(0, 2)
    %l = aie.lock(%tile, 0) {init = 1 : i32}
    aie.runtime_sequence @run(%x: memref<16xi32>) {
    }
  }
}
