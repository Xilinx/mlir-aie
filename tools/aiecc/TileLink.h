//===- TileLink.h -----------------------------------------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
//
//===----------------------------------------------------------------------===//
//
// Cores that link the same object with linker scripts that differ only in the
// names and addresses of the symbols the script defines (each core's buffers,
// stack and `main`) get the same image apart from the instruction fields those
// addresses are encoded in. One of them is linked; the others are derived from
// its ELF by reapplying the relocations that read a moved symbol, as lld
// applies them, and renaming the symbols.
//
//===----------------------------------------------------------------------===//

#ifndef AIECC_TILELINK_H
#define AIECC_TILELINK_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace xilinx::aiecc {

// A core's linker script with the names and addresses of the symbols it
// defines for the core replaced by placeholders, and those symbols in order.
// Two scripts with equal shapes lay the same object out the same way.
struct LdScriptShape {
  struct Symbol {
    std::string name;
    std::optional<uint64_t> address;
  };
  std::string shape;
  std::vector<Symbol> symbols;
};

LdScriptShape shapeLdScript(llvm::StringRef script);

// What relinkCoreElf needs to turn the ELF linked with script `from`, for an
// object whose names for the canonical symbols are `fromNames`, into the one
// `to` and `toNames` give: the symbols that move and the names that change.
struct ScriptMatch {
  llvm::StringMap<uint64_t> addresses;
  llvm::StringMap<std::string> renames;
};
// Nothing if the two do not pair up symbol for symbol and name for name.
std::optional<ScriptMatch> matchLdScripts(const LdScriptShape &from,
                                          llvm::ArrayRef<std::string> fromNames,
                                          const LdScriptShape &to,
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
