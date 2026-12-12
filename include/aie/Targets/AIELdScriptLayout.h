//===- AIELdScriptLayout.h --------------------------------------*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef AIE_TARGETS_AIELDSCRIPTLAYOUT_H
#define AIE_TARGETS_AIELDSCRIPTLAYOUT_H

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace xilinx::AIE {

// The symbols a core's linker script places for that core (its buffers, its
// stack and `main`), in order, and the script with their names and addresses
// left out. Scripts with the same shape lay an object out the same way but for
// where those symbols are.
struct LdScriptLayout {
  struct Symbol {
    std::string name;
    std::optional<uint64_t> address;
  };
  std::string shape;
  std::vector<Symbol> symbols;
};

} // namespace xilinx::AIE

#endif // AIE_TARGETS_AIELDSCRIPTLAYOUT_H
