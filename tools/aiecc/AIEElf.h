//===- AIEElf.h -------------------------------------------------*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// ELF ABI constants of AIE objects. They live in Peano's ELF.h, not in the
// host LLVM headers.
//
//===----------------------------------------------------------------------===//

#ifndef AIECC_AIEELF_H
#define AIECC_AIEELF_H

namespace xilinx::aiecc::aie_elf {

constexpr unsigned machine = 264;

// The architecture is e_flags & archMask.
constexpr unsigned archMask = 0x7;
constexpr unsigned aie1 = 0x1;
constexpr unsigned aie2 = 0x2;
constexpr unsigned aie2p = 0x3;
constexpr unsigned aie2ps = 0x4;

} // namespace xilinx::aiecc::aie_elf

#endif // AIECC_AIEELF_H
