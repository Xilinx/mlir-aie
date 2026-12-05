// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Compile the masked form that linalg vectorization emits for a 1000-element
// add with Peano. Full chunks use vector accesses; the 8-element tail uses
// scalar accesses. No llvm.masked.* intrinsic, which Peano cannot select,
// remains. The buffers are 128-byte aligned globals, as core buffers are.
//
// REQUIRES: peano_aie4
// RUN: rm -rf mask_aie4_peano && mkdir -p mask_aie4_peano
// RUN: aie-opt %s --convert-vector-to-aievec="aie-target=aie4" --lower-affine \
// RUN:   --convert-scf-to-cf --convert-aievec-to-llvm="aie-target=aie4" \
// RUN:   --convert-to-llvm --reconcile-unrealized-casts \
// RUN:   | aie-translate --mlir-to-llvmir -o mask_aie4_peano/in.ll
// RUN: %PEANO_INSTALL_DIR/bin/opt -S -O2 -mtriple=aie4 mask_aie4_peano/in.ll -o mask_aie4_peano/opt.ll
// RUN: FileCheck %s --check-prefix=IR < mask_aie4_peano/opt.ll
// RUN: %PEANO_INSTALL_DIR/bin/llc -O2 -mtriple=aie4 -mcpu=aie4b -filetype=obj mask_aie4_peano/opt.ll -o mask_aie4_peano/out.o
// RUN: %PEANO_INSTALL_DIR/bin/llvm-objdump -dr --no-show-raw-insn mask_aie4_peano/out.o | FileCheck %s --check-prefix=ASM

// IR-LABEL: define void @tail_add()
// IR-DAG: load <32 x float>, ptr %{{.*}}, align 128
// IR-DAG: load float, ptr %{{.*}}, align 4
// IR-DAG: fadd <32 x float>
// IR-DAG: store <32 x float> %{{.*}}, ptr %{{.*}}, align 128
// IR-DAG: store float %{{.*}}, ptr %{{.*}}, align 4
// IR-NOT: llvm.masked
// IR-LABEL: define {{.*}} @reduce_maximumf

// ASM-LABEL: <tail_add>:
// ASM-DAG: vadd.f{{[[:space:]]+}}y{{[0-9]+}}
// ASM-DAG: vst{{[[:space:]]+}}y{{[0-9]+}}, [p{{[0-9]+}}, dj{{[0-9]+}}]
// ASM-DAG: {{[[:space:]]}}st{{[[:space:]]+}}r{{[0-9]+}}, [p{{[0-9]+}}, dj{{[0-9]+}}]
// ASM-DAG: {{[[:space:]]}}lda{{[[:space:]]+}}r{{[0-9]+}}, [p{{[0-9]+}}, dj{{[0-9]+}}]
// ASM-NOT: R_AIE{{.*}}{{llvm|masked}}

memref.global @a : memref<1000xf32> = uninitialized alignment = 128
memref.global @b : memref<1000xf32> = uninitialized alignment = 128
memref.global @c : memref<1000xf32> = uninitialized alignment = 128
memref.global @g : memref<64xi32> = uninitialized alignment = 128
memref.global @h : memref<128xi16> = uninitialized alignment = 128

func.func @tail_add() {
  %a = memref.get_global @a : memref<1000xf32>
  %b = memref.get_global @b : memref<1000xf32>
  %c = memref.get_global @c : memref<1000xf32>
  %0 = ub.poison : f32
  %c0 = arith.constant 0 : index
  %c1000 = arith.constant 1000 : index
  %c32 = arith.constant 32 : index
  scf.for %i = %c0 to %c1000 step %c32 {
    %n = affine.min affine_map<(d0) -> (-d0 + 1000, 32)>(%i)
    %m = vector.create_mask %n : vector<32xi1>
    %x = vector.mask %m { vector.transfer_read %a[%i], %0 {in_bounds = [true]} : memref<1000xf32>, vector<32xf32> } : vector<32xi1> -> vector<32xf32>
    %y = vector.mask %m { vector.transfer_read %b[%i], %0 {in_bounds = [true]} : memref<1000xf32>, vector<32xf32> } : vector<32xi1> -> vector<32xf32>
    %s = arith.addf %x, %y : vector<32xf32>
    vector.mask %m { vector.transfer_write %s, %c[%i] {in_bounds = [true]} : vector<32xf32>, memref<1000xf32> } : vector<32xi1>
  }
  return
}

// A masked reduction selects -inf into the inactive lanes with VSEL.
// ASM-LABEL: <reduce_maximumf>:
// ASM-DAG: vsel.32
// ASM-DAG: vmaxr.f
func.func @reduce_maximumf(%v: vector<32xf32>, %n: index) -> f32 {
  %mask = vector.create_mask %n : vector<32xi1>
  %r = vector.mask %mask { vector.reduction <maximumf>, %v : vector<32xf32> into f32 } : vector<32xi1> -> f32
  return %r : f32
}

// A compare mask is tested lane by lane; a full mask at an aligned index
// loads the whole vector.
// ASM-LABEL: <maskedload_cmp>:
// ASM-DAG: vlt.32
// ASM-DAG: vldb{{[[:space:]]+}}y{{[0-9]+}}, [p{{[0-9]+}}, #0x80]
func.func @maskedload_cmp(%a: vector<32xi32>, %b: vector<32xi32>, %pt: vector<32xi32>) -> vector<32xi32> {
  %m = memref.get_global @g : memref<64xi32>
  %c32 = arith.constant 32 : index
  %mask = arith.cmpi slt, %a, %b : vector<32xi32>
  %v = vector.maskedload %m[%c32], %mask, %pt : memref<64xi32>, vector<32xi1>, vector<32xi32> into vector<32xi32>
  return %v : vector<32xi32>
}

// A create_mask feeding a select becomes a scalar lane mask.
// ASM-LABEL: <select_create_mask>:
// ASM: vsel.32
func.func @select_create_mask(%a: vector<32xi32>, %b: vector<32xi32>, %n: index) -> vector<32xi32> {
  %mask = vector.create_mask %n : vector<32xi1>
  %r = arith.select %mask, %a, %b : vector<32xi1>, vector<32xi32>
  return %r : vector<32xi32>
}

// 64-lane masks use a register pair.
// ASM-LABEL: <select_create_mask_64>:
// ASM: vsel.8{{.*}}, r{{[0-9]+}}:r{{[0-9]+}}
func.func @select_create_mask_64(%a: vector<64xi8>, %b: vector<64xi8>, %n: index) -> vector<64xi8> {
  %mask = vector.create_mask %n : vector<64xi1>
  %r = arith.select %mask, %a, %b : vector<64xi1>, vector<64xi8>
  return %r : vector<64xi8>
}

// ASM-LABEL: <write_i16_64>:
// ASM-DAG: vst{{[[:space:]]+}}y{{[0-9]+}}, [p{{[0-9]+}}, #0x80]
// ASM-DAG: st.s16
func.func @write_i16_64(%n: index, %v: vector<64xi16>) {
  %m = memref.get_global @h : memref<128xi16>
  %c64 = arith.constant 64 : index
  %mask = vector.create_mask %n : vector<64xi1>
  vector.mask %mask { vector.transfer_write %v, %m[%c64] {in_bounds = [true]} : vector<64xi16>, memref<128xi16> } : vector<64xi1>
  return
}
