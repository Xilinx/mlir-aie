//===- AiebuConfigElf.cpp ---------------------------------------*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "AiebuConfigElf.h"

#include <aiebu/aiebu_assembler.h>

#include <exception>

static std::string assembleConfigElf(
    aiebu::aiebu_assembler::buffer_type type, const std::string &configJson,
    std::vector<std::pair<std::string, std::vector<char>>> &&files,
    std::vector<char> &elf) {
  try {
    aiebu::file_artifact artifact;
    for (auto &[name, contents] : files)
      artifact.add_vfile(name, std::move(contents));
    aiebu::aiebu_assembler assembler(
        type, std::vector<char>(configJson.begin(), configJson.end()), artifact,
        /*flags=*/{});
    elf = assembler.get_elf();
    return {};
  } catch (const std::exception &e) {
    // An empty return means success, so never pass an empty message through.
    std::string msg = e.what();
    return msg.empty() ? "aiebu error" : msg;
  } catch (...) {
    return "unknown aiebu error";
  }
}

std::string xilinx::aiecc::assembleAie2ConfigElf(
    const std::string &configJson,
    std::vector<std::pair<std::string, std::vector<char>>> &&files,
    std::vector<char> &elf) {
  return assembleConfigElf(aiebu::aiebu_assembler::buffer_type::aie2_config,
                           configJson, std::move(files), elf);
}

std::string xilinx::aiecc::assembleAie4ConfigElf(
    const std::string &configJson,
    std::vector<std::pair<std::string, std::vector<char>>> &&files,
    std::vector<char> &elf) {
  return assembleConfigElf(aiebu::aiebu_assembler::buffer_type::aie4_config,
                           configJson, std::move(files), elf);
}
