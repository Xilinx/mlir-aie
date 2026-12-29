//===- bss_zero_init.mlir ---------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// Regression test for the aie-codegen ELF loader out-of-bounds read when a
// segment has 0 < p_filesz < p_memsz (fixed upstream in aie-codegen).
//
// A kernel with both .data and .bss links to one PT_LOAD with
// 0 < p_filesz < p_memsz -- the ELF-spec representation of .bss.
// _XAie_LoadDataMemSection used to write p_memsz bytes from a p_filesz-sized
// buffer, so the ELF's own .comment/.symtab bytes were DMA'd into the tile in
// place of zero-initialised statics. The corruption is visible in the generated
// CDO, so this needs no hardware.

// REQUIRES: peano
// RUN: rm -rf %t.d && mkdir -p %t.d
// RUN: clang++ --target=aie2p-none-unknown-elf -std=c++20 -O2 -DNDEBUG -c %S/bss_zero_init_kernel.cc -o %t.d/bss_zero_init_kernel.o
// RUN: cd %t.d && aiecc --get-xclbin --xclbin-name=%t.d/test.xclbin --tmpdir=%t.d/prj %s

// Precondition: the segment really is mixed, otherwise the test is vacuous and
// would pass even with the bug present (a p_filesz == 0 segment takes aie-codegen's
// separate, correct calloc path).
// RUN: llvm-readelf -lW %t.d/prj/elfs_main_core_0_2/elfs_main_core_0_2.elf | awk 'function hex2dec(s,   i,c,v,n){gsub(/^0[xX]/,"",s);n=0;for(i=1;i<=length(s);i++){c=tolower(substr(s,i,1));v=index("0123456789abcdef",c)-1;n=n*16+v}return n} /^  LOAD/ && $7=="RW" {if (hex2dec($6) > hex2dec($5)) f=1} END {exit !f}'

// The configuration image must not carry ELF metadata: those bytes would be
// written over .bss on the device.
// RUN: not grep -a -q "Linker: LLD" %t.d/prj/cdo_main/main_aie_cdo_elfs.bin
// RUN: not grep -a -q "clang version" %t.d/prj/cdo_main/main_aie_cdo_elfs.bin

module {
  aie.device(npu2) {
    %tile_0_0 = aie.tile(0, 0)
    %tile_0_2 = aie.tile(0, 2)

    aie.objectfifo @of_out(%tile_0_2, {%tile_0_0}, 2 : i32) : !aie.objectfifo<memref<512xi8>>

    func.func private @bss_probe(memref<512xi8>) attributes {link_with = "bss_zero_init_kernel.o"}

    %core_0_2 = aie.core(%tile_0_2) {
      %e = aie.objectfifo.acquire @of_out(Produce, 1) : memref<512xi8>
      func.call @bss_probe(%e) : (memref<512xi8>) -> ()
      aie.objectfifo.release @of_out(Produce, 1)
      aie.end
    }

    aie.runtime_sequence(%out : memref<512xi8>) {
      %c0 = arith.constant 0 : i64
      %c1 = arith.constant 1 : i64
      %c512 = arith.constant 512 : i64
      %mcpy_task_0 = aiex.dma_configure_task_for @of_out {
        aie.dma_bd(%out : memref<512xi8> offset = 0 len = 512) {bd_id = 1 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_0)
      aiex.dma_await_task(%mcpy_task_0)
    }
  }
}
