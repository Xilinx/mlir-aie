//===- tile_link.cpp --------------------------------------------*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// tile_link <linked.elf> <its script> <target script> <out.elf> [from=to]...
// Reworks an ELF lld linked into the one lld would link with the target
// script, as aiecc does; each from=to renames a symbol the object defines.
//
//===----------------------------------------------------------------------===//

#include "TileLink.h"

#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"

using namespace xilinx::aiecc;

int main(int argc, char **argv) {
  if (argc < 5) {
    llvm::errs() << "usage: tile_link <linked.elf> <its script> "
                    "<target script> <out.elf> [from=to]...\n";
    return 1;
  }
  auto from = llvm::MemoryBuffer::getFile(argv[2]);
  auto to = llvm::MemoryBuffer::getFile(argv[3]);
  if (!from || !to) {
    llvm::errs() << "cannot read the scripts\n";
    return 1;
  }
  std::vector<std::string> fromNames, toNames;
  for (int i = 5; i < argc; ++i) {
    auto [a, b] = llvm::StringRef(argv[i]).split('=');
    fromNames.push_back(a.str());
    toNames.push_back(b.str());
  }
  auto match = matchLdScripts(shapeLdScript((*from)->getBuffer()), fromNames,
                              shapeLdScript((*to)->getBuffer()), toNames);
  if (!match) {
    llvm::errs() << "the scripts do not match\n";
    return 1;
  }
  llvm::Error err = checkScriptInputs((*to)->getBuffer(), match->renames);
  if (!err)
    err = relinkCoreElf(argv[1], match->addresses, match->renames, argv[4]);
  if (err) {
    llvm::errs() << llvm::toString(std::move(err)) << "\n";
    return 1;
  }
  return 0;
}
