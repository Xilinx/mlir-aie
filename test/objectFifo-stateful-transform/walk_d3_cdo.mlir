//===- walk_d3_cdo.mlir ----------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-objectFifo-stateful-transform --aie-assign-lock-ids --aie-assign-bd-ids --aie-assign-buffer-addresses %s -o %t.mlir
// RUN: rm -rf %t.cdo && mkdir %t.cdo
// RUN: aie-translate --aie-generate-cdo --cdo-enable-cores=0 %t.mlir --work-dir-path=%t.cdo
// RUN: %python -c "import struct, sys; d = open(sys.argv[1], 'rb').read(); w = struct.unpack_from('<%%dI' %% (len(d) // 4), d); a = w.index(0x1A0020); b = w[a + 1:a + 9]; print('len', b[0] & 0x1FFFF, 'd0', (b[2] >> 17) & 0x3FF, (b[2] & 0x1FFFF) + 1, 'd1', (b[3] >> 17) & 0x3FF, (b[3] & 0x1FFFF) + 1, 'd2', (b[4] >> 17) & 0x3FF, (b[4] & 0x1FFFF) + 1, 'd3', (b[5] & 0x1FFFF) + 1)" %t.cdo/main_aie_cdo_init.bin | FileCheck %s
// RUN: aie-translate --aie-generate-xaie %t.mlir | FileCheck %s --check-prefix=XAIE

// A mem tile walk filling all four fields with a D3 of 1100, past the
// 1023 the other wraps hold: D3 has no wrap field, the length bounding it,
// so the BD (1, on (0, 1)) runs 17600 words, D0 4 words at step 1, D1 2 at
// 4400, D2 2 at 8800, and D3 steps 4 words. aie-rt checked D3's wrap
// against the others' width all the same; the CDO and the XAIE C emitter
// hand it one in range.

// CHECK: len 17600 d0 4 1 d1 2 4400 d2 2 8800 d3 4
// XAIE: Dim[3].AieMlDimDesc = { /* Stride */ 4, /* Size */ 1023};

module {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    %mem = aie.tile(0, 1)
    aie.objectfifo @in(%shim, {%mem}, 1 : i32) : !aie.objectfifo<memref<35200xbf16>>
    aie.objectfifo @out(%mem dimensionsToStream [<size = 1100, stride = 8>, <size = 2, stride = 17600>, <size = 2, stride = 8800>, <size = 8, stride = 1>], {%shim}, 1 : i32) : !aie.objectfifo<memref<35200xbf16>>
    aie.objectfifo.link [@in] -> [@out] ([] [])
  }
}
