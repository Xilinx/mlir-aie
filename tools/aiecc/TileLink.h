//===- TileLink.h -----------------------------------------------*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Cores that link the same object with linker scripts of the same shape
// (xilinx::AIE::LdScriptLayout) get the same image apart from the instruction
// fields those addresses are encoded in. One of them is linked; the others are
// derived from its ELF by reapplying the relocations that read a moved symbol,
// as lld applies them, and renaming the symbols.
//
//===----------------------------------------------------------------------===//

#ifndef AIECC_TILELINK_H
#define AIECC_TILELINK_H

#include "aie/Targets/AIELdScriptLayout.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace xilinx::aiecc {

// relinkCoreElf's arguments for going from one core's link to another's.
struct ScriptMatch {
  llvm::StringMap<uint64_t> addresses;
  llvm::StringMap<std::string> renames;
};
// Nothing if the two sides do not pair up one for one.
std::optional<ScriptMatch>
matchLdScripts(const xilinx::AIE::LdScriptLayout &from,
               llvm::ArrayRef<std::string> fromNames,
               const xilinx::AIE::LdScriptLayout &to,
               llvm::ArrayRef<std::string> toNames);

// Fails if an object the script brings in with INPUT() has a global symbol
// named either side of a rename: lld would bind it by its name, which the
// rework does not follow.
llvm::Error checkScriptInputs(llvm::StringRef script,
                              const llvm::StringMap<std::string> &renames);

// Writes to `outPath` the ELF lld would have linked had the script that
// produced `linkedElf` given each symbol in `addresses` that address, with the
// symbols in `renames` renamed. Fails, writing nothing, if a relocation that
// reads a moved symbol is not one this can apply exactly as lld does.
llvm::Error relinkCoreElf(llvm::StringRef linkedElf,
                          const llvm::StringMap<uint64_t> &addresses,
                          const llvm::StringMap<std::string> &renames,
                          llvm::StringRef outPath);

} // namespace xilinx::aiecc

#endif // AIECC_TILELINK_H
