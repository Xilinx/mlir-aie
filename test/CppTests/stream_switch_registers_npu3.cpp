//===- stream_switch_registers_npu3.cpp -------------------------*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// The AIE4 partition reset writes 0 to every register getStreamSwitchRegisters
// returns. The AIE4 register database has no access types, so the selection is
// by name alone; this pins it, so a register database change that alters it
// fails here rather than changing what the reset writes.

#include "aie/Dialect/AIE/IR/AIEDialect.h"
#include "aie/Dialect/AIE/IR/AIETargetModel.h"
#include "aie/Dialect/AIE/Util/AIERegisterDatabase.h"

#include "llvm/ADT/StringRef.h"

#include <cstdint>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace xilinx;
using namespace xilinx::AIE;

static void check(bool cond, const std::string &what) {
  if (!cond)
    throw std::runtime_error("Failed: " + what);
}

int main() {
  try {
    const AIETargetModel &tm = getTargetModel(AIEDevice::npu3);
    struct Tile {
      const char *what;
      TileID id;
      size_t count;
    } tiles[] = {
        {"shim", {0, 0}, 171}, {"memtile", {0, 1}, 198}, {"core", {0, 2}, 192}};
    for (const Tile &t : tiles) {
      std::vector<const RegisterInfo *> regs =
          tm.getStreamSwitchRegisters(t.id);
      std::string what = std::string(t.what) + " stream switch registers";
      check(regs.size() == t.count,
            what + ": got " + std::to_string(regs.size()) + ", expected " +
                std::to_string(t.count));
      uint32_t last = 0;
      for (const RegisterInfo *reg : regs) {
        llvm::StringRef name = reg->name;
        check(name.starts_with_insensitive("Stream_Switch_"),
              what + ": " + reg->name + " is not a stream switch register");
        check(!name.contains_insensitive("Parity") &&
                  !name.contains_insensitive("Event_Port_Selection"),
              what + ": " + reg->name + " should be excluded");
        uint64_t reset = 1;
        check(reg->width == 32 &&
                  !llvm::StringRef(reg->reset).getAsInteger(0, reset) &&
                  reset == 0,
              what + ": " + reg->name +
                  " is not a 32-bit register that resets to 0");
        check(reg == regs.front() || reg->offset > last,
              what + ": not sorted by offset at " + reg->name);
        last = reg->offset;
      }
    }
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "Test failed: " << e.what() << "\n";
    return 1;
  }
}
