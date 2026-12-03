//===- walk_all_ones_cdo.mlir ----------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-assign-lock-ids --aie-objectFifo-stateful-transform --aie-assign-lock-ids --aie-assign-bd-ids --aie-assign-buffer-addresses %s -o %t.mlir
// RUN: rm -rf %t.cdo && mkdir %t.cdo
// RUN: aie-translate --aie-generate-cdo --cdo-enable-cores=0 %t.mlir --work-dir-path=%t.cdo
// RUN: %python -c "import struct, sys; d = open(sys.argv[1], 'rb').read(); w = struct.unpack_from('<%%dI' %% (len(d) // 4), d); [print('BD%%d:' %% k, ' '.join('%%08x' %% x for x in w[w.index(0x21D000 + 0x20 * k) + 1:w.index(0x21D000 + 0x20 * k) + 5])) for k in (0, 2)]" %t.cdo/main_aie_cdo_init.bin | FileCheck %s

// The words core (0, 2)'s BD 0 and BD 2 hold: a length (16 words for 16
// i32, 8 for 16 bf16), and every wrap and step 0, so each reads its object
// in order. @w's four dimensions of one size at stride 0 read 0..15, where
// a kept dimension of one size stepped along an unconfigured one before.

// CHECK: BD0: {{[0-9a-f]+}}010 00000000 00000000 00000000
// CHECK: BD2: {{[0-9a-f]+}}008 00000000 00000000 00000000

module {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    %core = aie.tile(0, 2)
    aie.objectfifo @w(%core dimensionsToStream [<size = 1, stride = 0>, <size = 1, stride = 0>, <size = 1, stride = 0>, <size = 1, stride = 0>], {%shim}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @h(%core dimensionsToStream [<size = 1, stride = 1>, <size = 1, stride = 0>, <size = 1, stride = 0>, <size = 1, stride = 0>], {%shim}, 2 : i32) : !aie.objectfifo<memref<16xbf16>>
    aie.core(%core) {
      %0 = aie.objectfifo.acquire @w(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @w(Produce, 1)
      %1 = aie.objectfifo.acquire @h(Produce, 1) : memref<16xbf16>
      aie.objectfifo.release @h(Produce, 1)
      aie.end
    }
  }
}
