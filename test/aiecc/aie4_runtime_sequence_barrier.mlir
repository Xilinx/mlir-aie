// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// REQUIRES: aiebu_aie4

// The runtime sequence is uC 0's participant, including before CERT lowering.
// RUN: rm -rf aie4_runtime_sequence_barrier_prj
// RUN: aie-opt --aie-cert-verify %s -o /dev/null
// RUN: %aiecc --get-full-elf --tmpdir=aie4_runtime_sequence_barrier_prj/prj --output-dir=aie4_runtime_sequence_barrier_prj/out --dump-intermediates %s
// RUN: FileCheck %s --input-file=aie4_runtime_sequence_barrier_prj/prj/full_elf_cert.asm
// RUN: test -s aie4_runtime_sequence_barrier_prj/out/aie.elf
// An explicit request for static TXN instructions must still run the encoder.
// RUN: not %aiecc --get=npu_insts_full_elf_{0}.bin --tmpdir=aie4_runtime_sequence_barrier_prj/txn --output-dir=aie4_runtime_sequence_barrier_prj/out %s 2>&1 | FileCheck %s --check-prefix=TXN
// A checkpoint at the TXN input must retain the same sequence on resume.
// RUN: %aiecc --cut=fullElfTxnSequences --checkpoint=aie4_runtime_sequence_barrier_prj/ckpt --tmpdir=aie4_runtime_sequence_barrier_prj/cut %s
// RUN: not %aiecc --resume=aie4_runtime_sequence_barrier_prj/ckpt/manifest.json --get=npu_insts_full_elf_{0}.bin 2>&1 | FileCheck %s --check-prefix=TXN
// TXN: 'aiex.cert.remote_barrier' op has no static TXN encoding

// CHECK: .attach_to_group 0
// CHECK: REMOTE_BARRIER {{ *}}$rb2, 5
// CHECK: .attach_to_group 2
// CHECK: REMOTE_BARRIER {{ *}}$rb2, 5

module {
  aie.device(npu3) @main {
    aie.runtime_sequence @seq() {
      aiex.cert.remote_barrier(rb2, 5)
    }
    aiex.cert.attach_to_group(2) {
      aiex.cert.job(7) {
        aiex.cert.remote_barrier(rb2, 5)
      }
    }
  }
}
