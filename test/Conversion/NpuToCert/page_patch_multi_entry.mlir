//===- page_patch_multi_entry.mlir ------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// AIEBU takes the later entries of a cert.apply_offset_57 with more than one
// entry to be the labels that follow its own, and puts them on the patching
// job's page. Page legalization cannot track them, so it rejects such patches
// rather than cut a page between the patch and a later entry's push, or
// accept a page that is too big once the later entries are added.

// RUN: aie-opt -cert-legalize-pages --split-input-file --verify-diagnostics %s

// Splitting this page would put the push of @q, the patch's second entry, on
// a later page than the patch.
aie.device(xcve3858) @cut {
  memref.global "private" constant @p : memref<9xi32> = dense<0>
  memref.global "private" constant @q : memref<9xi32> = dense<0>
  memref.global "private" constant @f : memref<2010xi32> = dense<0>
  aiex.cert.uc_dma_chain @cp { aiex.cert.uc_dma_bd @p, 0, 9, false }
  aiex.cert.uc_dma_chain @cq { aiex.cert.uc_dma_bd @q, 0, 9, false }
  aiex.cert.uc_dma_chain @cf { aiex.cert.uc_dma_bd @f, 0, 2010, false }
  aiex.cert.page {
    aiex.cert.job(1) {
      // expected-error@+1 {{'aiex.cert.apply_offset_57' op with num_entries > 1 is not supported by cert-legalize-pages: AIEBU takes the later entries to be the labels that follow @p}}
      aiex.cert.apply_offset_57(@p, 2, 0)
      aiex.cert.uc_dma_write_des_sync(@cp)
      aiex.cert.uc_dma_write_des_sync(@cf)
      aiex.cert.uc_dma_write_des_sync(@cq)
    }
  }
}

// -----

// A bare job, up to the largest entry count.
aie.device(xcve3858) @bare {
  memref.global "private" constant @p : memref<9xi32> = dense<0>
  aiex.cert.job(1) {
    // expected-error@+1 {{num_entries > 1 is not supported by cert-legalize-pages}}
    aiex.cert.apply_offset_57(@p, 65535, 0)
  }
}

// -----

// A page attached to another microcontroller.
aie.device(xcve3858) @group {
  memref.global "private" constant @p : memref<9xi32> = dense<0>
  aiex.cert.attach_to_group(2) {
    aiex.cert.page {
      aiex.cert.job(1) {
        // expected-error@+1 {{num_entries > 1 is not supported by cert-legalize-pages}}
        aiex.cert.apply_offset_57(@p, 2, 0)
      }
    }
  }
}

// -----

// A page in a section.
aie.device(xcve3858) @section {
  memref.global "private" constant @p : memref<9xi32> = dense<0>
  memref.global "private" constant @q : memref<9xi32> = dense<0>
  aiex.cert.section @cfg {
    aiex.cert.page {
      aiex.cert.job(1) {
        // expected-error@+1 {{num_entries > 1 is not supported by cert-legalize-pages}}
        aiex.cert.apply_offset_57(@p, 2, 0)
      }
    }
  }
}
