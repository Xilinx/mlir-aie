//===- tile_link.cpp --------------------------------------------*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// tile_link <linked.elf> <its layout> <target layout> <target script>
//           <out.elf> [from=to]...
// Reworks an ELF lld linked into the one lld would link with the target
// script, as aiecc does. A layout file lists the symbols a script places, one
// `name [0xaddress]` per line (`#` starts a comment), as AIETranslateToLdScript
// reports them; each from=to renames a symbol the object defines.
//
//===----------------------------------------------------------------------===//

#include "TileLink.h"

#include "aie/Targets/AIELdScriptLayout.h"

#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"

using namespace xilinx::aiecc;

static std::optional<xilinx::AIE::LdScriptLayout> readLayout(const char *path) {
  auto buffer = llvm::MemoryBuffer::getFile(path);
  if (!buffer)
    return std::nullopt;
  xilinx::AIE::LdScriptLayout layout;
  llvm::SmallVector<llvm::StringRef> lines;
  (*buffer)->getBuffer().split(lines, '\n', -1, /*KeepEmpty=*/false);
  for (llvm::StringRef line : lines) {
    if (line.trim().empty() || line.trim().starts_with("#"))
      continue;
    auto [name, address] = line.trim().split(' ');
    uint64_t value;
    if (address.empty())
      layout.symbols.push_back({name.str(), std::nullopt});
    else if (!address.getAsInteger(0, value))
      layout.symbols.push_back({name.str(), value});
    else
      return std::nullopt;
  }
  return layout;
}

int main(int argc, char **argv) {
  if (argc < 6) {
    llvm::errs() << "usage: tile_link <linked.elf> <its layout> "
                    "<target layout> <target script> <out.elf> [from=to]...\n";
    return 1;
  }
  auto from = readLayout(argv[2]);
  auto to = readLayout(argv[3]);
  auto script = llvm::MemoryBuffer::getFile(argv[4]);
  if (!from || !to || !script) {
    llvm::errs() << "cannot read the layouts or the script\n";
    return 1;
  }
  std::vector<std::string> fromNames, toNames;
  for (int i = 6; i < argc; ++i) {
    auto [a, b] = llvm::StringRef(argv[i]).split('=');
    fromNames.push_back(a.str());
    toNames.push_back(b.str());
  }
  auto match = matchLdScripts(*from, fromNames, *to, toNames);
  if (!match) {
    llvm::errs() << "the scripts do not match\n";
    return 1;
  }
  llvm::Error err = checkScriptInputs((*script)->getBuffer(), match->renames);
  if (!err)
    err = relinkCoreElf(argv[1], match->addresses, match->renames, argv[5]);
  if (err) {
    llvm::errs() << llvm::toString(std::move(err)) << "\n";
    return 1;
  }
  return 0;
}
