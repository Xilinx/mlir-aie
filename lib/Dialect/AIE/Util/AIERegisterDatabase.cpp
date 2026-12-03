//===- AIERegisterDatabase.cpp ----------------------------------*- C++ -*-===//
//
// Copyright (C) 2025 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// Register and event database implementation
//===----------------------------------------------------------------------===//

#include "aie/Dialect/AIE/Util/AIERegisterDatabase.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/ErrorOr.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Program.h"
#include "llvm/Support/raw_ostream.h"
#include <algorithm>
#include <cstdlib>
#include <limits>

using namespace xilinx::AIE;
using namespace llvm;

const BitFieldInfo *RegisterInfo::getField(StringRef fieldName) const {
  for (const auto &field : bit_fields) {
    if (StringRef(field.name).equals_insensitive(fieldName)) {
      return &field;
    }
  }
  return nullptr;
}

namespace {
/// Candidate register database directories, in lookup priority order.
llvm::SmallVector<std::string> getRegDBDirs() {
  llvm::SmallVector<std::string> dirs;
  if (const char *installDir = std::getenv("MLIR_AIE_INSTALL_DIR")) {
    llvm::SmallString<256> dir(installDir);
    llvm::sys::path::append(dir, "lib", "regdb");
    dirs.push_back(std::string(dir));
  }

  std::string mainExecutable = llvm::sys::fs::getMainExecutable(
      nullptr, reinterpret_cast<void *>(&getRegDBDirs));
  if (!mainExecutable.empty()) {
    llvm::SmallString<256> dir(mainExecutable);
    llvm::sys::path::remove_filename(dir);
    llvm::sys::path::append(dir, "..", "lib", "regdb");
    llvm::sys::path::remove_dots(dir, true);
    dirs.push_back(std::string(dir));
  }
  return dirs;
}
} // namespace

std::unique_ptr<RegisterDatabase> RegisterDatabase::load(StringRef registerFile,
                                                         StringRef archKey) {
  // Take both files from the same directory so that two installs are never
  // mixed, and fall through to the next directory if loading fails there.
  // Diagnostics of a failed directory are only reported if all fail.
  bool found = false;
  std::string failures;
  for (const std::string &dir : getRegDBDirs()) {
    llvm::SmallString<256> registerPath(dir);
    llvm::sys::path::append(registerPath, registerFile);
    llvm::SmallString<256> eventPath(dir);
    llvm::sys::path::append(eventPath, "events_database.json");
    if (!llvm::sys::fs::exists(registerPath) ||
        !llvm::sys::fs::exists(eventPath))
      continue;
    found = true;

    std::string diagnostics;
    llvm::raw_string_ostream diag(diagnostics);
    auto db = std::unique_ptr<RegisterDatabase>(new RegisterDatabase());
    if (db->loadFromJSON(registerPath, eventPath, archKey, diag)) {
      llvm::errs() << diag.str();
      db->buildOffsetIndex();
      return db;
    }
    failures += diag.str();
  }

  if (!found)
    llvm::errs() << "Failed to locate AIE register database resources. "
                 << "Set MLIR_AIE_INSTALL_DIR to the "
                 << "MLIR-AIE installation path.\n";
  else
    llvm::errs() << failures;
  return nullptr;
}

std::unique_ptr<RegisterDatabase> RegisterDatabase::loadAIE2() {
  return load("aie_registers_aie2.json", "aie2");
}

std::unique_ptr<RegisterDatabase> RegisterDatabase::loadAIE4() {
  return load("aie_registers_aie4.json", "aie4");
}

bool RegisterDatabase::loadFromJSON(StringRef registerPath, StringRef eventPath,
                                    StringRef archKey, raw_ostream &diag) {
  // Load register database
  auto registerBuf = MemoryBuffer::getFile(registerPath);
  if (!registerBuf) {
    diag << "Failed to load register database: " << registerPath << "\n";
    return false;
  }

  auto registerJSON = json::parse(registerBuf.get()->getBuffer());
  if (!registerJSON) {
    diag << "Failed to parse register JSON\n";
    return false;
  }

  // Parse register database
  auto *root = registerJSON->getAsObject();
  if (!root)
    return false;

  auto *modules = root->getObject("modules");
  if (!modules)
    return false;

  // Iterate through modules (CORE_MODULE, MEMORY_MODULE, etc.)
  for (const auto &modulePair : *modules) {
    StringRef moduleName = modulePair.first;
    auto *moduleObj = modulePair.second.getAsObject();
    if (!moduleObj)
      continue;

    auto *registers = moduleObj->getArray("registers");
    if (!registers)
      continue;

    // Parse each register
    for (const auto &regVal : *registers) {
      auto *regObj = regVal.getAsObject();
      if (!regObj)
        continue;

      RegisterInfo regInfo;
      regInfo.module = moduleName.str();
      regInfo.offset = 0; // Initialize to 0

      if (auto name = regObj->getString("name"))
        regInfo.name = name->str();
      if (auto offset = regObj->getString("offset")) {
        // Parse hex offset (string like "0x00000340D0")
        StringRef offsetStr = *offset;
        // Remove "0x" prefix if present
        if (offsetStr.starts_with("0x") || offsetStr.starts_with("0X"))
          offsetStr = offsetStr.drop_front(2);

        uint64_t offsetVal;
        if (offsetStr.getAsInteger(16, offsetVal)) {
          diag << "Warning: Failed to parse offset '" << *offset
               << "' for register " << regInfo.name << "\n";
        } else {
          regInfo.offset = static_cast<uint32_t>(offsetVal);
        }
      }
      if (auto width = regObj->getInteger("width"))
        regInfo.width = static_cast<uint32_t>(*width);
      if (auto type = regObj->getString("type"))
        regInfo.type = type->str();
      if (auto reset = regObj->getString("reset"))
        regInfo.reset = reset->str();
      if (auto desc = regObj->getString("description"))
        regInfo.description = desc->str();

      // Parse bit fields
      if (auto *fields = regObj->getArray("bit_fields")) {
        for (const auto &fieldVal : *fields) {
          auto *fieldObj = fieldVal.getAsObject();
          if (!fieldObj)
            continue;

          BitFieldInfo fieldInfo;
          if (auto name = fieldObj->getString("name"))
            fieldInfo.name = name->str();
          if (auto *bitRange = fieldObj->getArray("bit_range")) {
            if (bitRange->size() == 2) {
              if (auto start = (*bitRange)[0].getAsInteger())
                fieldInfo.bit_start = static_cast<uint32_t>(*start);
              if (auto end = (*bitRange)[1].getAsInteger())
                fieldInfo.bit_end = static_cast<uint32_t>(*end);
            }
          }
          if (auto type = fieldObj->getString("type"))
            fieldInfo.type = type->str();
          if (auto reset = fieldObj->getString("reset"))
            fieldInfo.reset = reset->str();
          if (auto desc = fieldObj->getString("description"))
            fieldInfo.description = desc->str();

          regInfo.bit_fields.push_back(fieldInfo);
        }
      }

      // Store with module::name as key for uniqueness (lowercase for
      // case-insensitive lookup)
      std::string key = moduleName.lower() + "::" + regInfo.name;
      llvm::transform(key, key.begin(), ::tolower);
      registers_[key] = regInfo;
    }
  }

  // Load event database
  auto eventBuf = MemoryBuffer::getFile(eventPath);
  if (!eventBuf) {
    diag << "Failed to load event database: " << eventPath << "\n";
    return false;
  }

  auto eventJSON = json::parse(eventBuf.get()->getBuffer());
  if (!eventJSON) {
    diag << "Failed to parse event JSON\n";
    return false;
  }

  // Parse the event database section for this architecture
  auto *eventRoot = eventJSON->getAsObject();
  if (!eventRoot)
    return false;

  auto *arch = eventRoot->getObject(archKey);
  if (!arch) {
    diag << "Failed to find '" << archKey
         << "' architecture in event database\n";
    return false;
  }

  auto *eventModules = arch->getObject("modules");
  if (!eventModules)
    return false;

  // Iterate through modules (core, memory, pl, mem_tile)
  for (const auto &modulePair : *eventModules) {
    StringRef moduleName = modulePair.first;
    auto *events = modulePair.second.getAsArray();
    if (!events)
      continue;

    // Parse each event
    for (const auto &eventVal : *events) {
      auto *eventObj = eventVal.getAsObject();
      if (!eventObj)
        continue;

      EventInfo eventInfo;
      eventInfo.module = moduleName.str();

      if (auto name = eventObj->getString("name"))
        eventInfo.name = name->str();
      if (auto number = eventObj->getInteger("number"))
        eventInfo.number = static_cast<uint32_t>(*number);

      // Store with module::name as key (lowercase for case-insensitive lookup)
      std::string key = moduleName.str() + "::" + eventInfo.name;
      llvm::transform(key, key.begin(), ::tolower);
      events_[key] = eventInfo;
    }
  }

  return true;
}

const RegisterInfo *RegisterDatabase::lookupRegister(StringRef name,
                                                     StringRef module) const {
  std::string key = module.str() + "::" + name.str();
  llvm::transform(key, key.begin(), ::tolower);
  auto it = registers_.find(key);
  return it != registers_.end() ? &it->second : nullptr;
}

void RegisterDatabase::buildOffsetIndex() {
  registersByOffset_.clear();
  for (const auto &entry : registers_) {
    const RegisterInfo &info = entry.second;
    std::string moduleKey = info.module;
    llvm::transform(moduleKey, moduleKey.begin(), ::tolower);
    registersByOffset_[moduleKey][info.offset] = &info;
  }
}

const RegisterInfo *
RegisterDatabase::lookupRegisterByOffset(uint32_t offset,
                                         StringRef module) const {
  std::string moduleKey = module.lower();
  auto modIt = registersByOffset_.find(moduleKey);
  if (modIt == registersByOffset_.end())
    return nullptr;
  auto offIt = modIt->second.find(offset);
  if (offIt == modIt->second.end())
    return nullptr;
  return offIt->second;
}

std::vector<const RegisterInfo *>
RegisterDatabase::getRegistersInModule(StringRef module) const {
  std::vector<const RegisterInfo *> regs;
  auto modIt = registersByOffset_.find(module.lower());
  if (modIt == registersByOffset_.end())
    return regs;
  regs.reserve(modIt->second.size());
  for (const auto &entry : modIt->second)
    regs.push_back(entry.second);
  llvm::sort(regs, [](const RegisterInfo *a, const RegisterInfo *b) {
    return a->offset < b->offset;
  });
  return regs;
}

std::optional<uint32_t> RegisterDatabase::lookupEvent(StringRef name,
                                                      StringRef module) const {
  std::string key = module.str() + "::" + name.str();
  llvm::transform(key, key.begin(), ::tolower);
  auto it = events_.find(key);
  if (it != events_.end()) {
    return it->second.number;
  }
  return std::nullopt;
}

std::optional<uint32_t>
RegisterDatabase::encodeFieldValue(const BitFieldInfo &field,
                                   uint32_t value) const {
  // Validate value fits in field width
  uint32_t width = field.getWidth();
  if (width == 0)
    return std::nullopt;

  uint64_t maxValue = width >= 32 ? std::numeric_limits<uint32_t>::max()
                                  : ((1ULL << width) - 1ULL);

  if (value > maxValue)
    return std::nullopt;
  if (width < 32)
    value &= static_cast<uint32_t>(maxValue);

  // Shift to correct bit position
  uint64_t encoded = (static_cast<uint64_t>(value) << field.bit_start);
  return static_cast<uint32_t>(encoded);
}
