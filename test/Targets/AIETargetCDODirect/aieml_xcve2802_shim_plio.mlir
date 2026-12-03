//===- aieml_xcve2802_shim_plio.mlir ---------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// Copyright (C) 2026 Denis Ryndine
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// CDO generation for an AIE-ML Versal device (xcve2802) configures only shim
// DMA connections in a shim_mux. A PLIO connection is rejected with an error
// instead of being configured as a shim DMA port.

// RUN: rm -rf %t && mkdir -p %t
// RUN: not aie-translate --aie-generate-cdo --work-dir-path=%t %s 2>&1 | FileCheck %s

// CHECK: error: 'aie.connect' op shim_mux connection North:0 -> PLIO:0 is not supported by CDO generation for this device; only DMA connections are

module {
  aie.device(xcve2802) {
    %shim = aie.tile(2, 0)
    %mux20 = aie.shim_mux(%shim) {
      aie.connect<North : 0, PLIO : 0>
    }
  }
}
