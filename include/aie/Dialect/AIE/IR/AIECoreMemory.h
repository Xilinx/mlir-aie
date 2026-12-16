//===- AIECoreMemory.h ------------------------------------------*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Data memory layout of a core tile. The buffer allocator (AIEAssignBuffers)
// and the linker script emitter (AIETargetLdScript) both describe the layout
// with these types, so they compute the same region.
//
// AIECoreSymbols.h declares the symbol names that the dialect and the aiecc
// driver share.
//
//===----------------------------------------------------------------------===//

#ifndef AIE_DIALECT_AIE_IR_AIECOREMEMORY_H
#define AIE_DIALECT_AIE_IR_AIECOREMEMORY_H

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/MathExtras.h"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <utility>

namespace xilinx::AIE {

// A half-open [start, start + size) run of bytes. Banks, free runs and a core's
// data region all use this type.
struct MemoryRun {
  int64_t start = 0;
  int64_t size = 0;

  int64_t end() const { return start + size; }
  bool contains(int64_t addr) const { return addr >= start && addr < end(); }
};

// Largest run of free bytes in [0, memSize) whose start is a multiple of
// `alignBytes`. The occupied half-open intervals may be unsorted and may
// overlap.
//
// AIETargetLdScript grants the core compiler one region for its .data, .rodata
// and .bss. A core that declares no data_size gets this run as that region.
//
// The linker starts .data at a multiple of its strongest section alignment, so
// an unaligned start loses the difference to padding. A reservation of the
// exact size then overflows the region.
inline MemoryRun
largestFreeRunIn(MemoryRun window,
                 llvm::SmallVector<std::pair<int64_t, int64_t>> occupied,
                 int64_t alignBytes = 1) {
  if (alignBytes <= 0)
    llvm::reportFatalInternalError("alignBytes must be positive");
  llvm::sort(occupied);
  MemoryRun best;
  int64_t cursor = window.start;
  auto consider = [&](int64_t start, int64_t end) {
    start = llvm::alignTo(start, alignBytes);
    if (start < end && end - start > best.size)
      best = {start, end - start};
  };
  for (auto &interval : occupied) {
    // A zero-length interval occupies no bytes, so it must not split a run.
    if (interval.first == interval.second)
      continue;
    int64_t lo = std::max(interval.first, window.start);
    int64_t hi = std::min(interval.second, window.end());
    if (lo >= hi)
      continue; // falls outside the window
    consider(cursor, lo);
    cursor = std::max(cursor, hi);
    if (cursor >= window.end())
      return best;
  }
  consider(cursor, window.end());
  return best;
}

// An extent assign-buffer-addresses holds as an aie.buffer for a core's own
// sections: its data region, the static data it pins to one bank, or a run a
// prebaked ELF already occupies.
struct CoreSectionReservation {
  enum class Kind { DataRegion, Bank, Prebaked };
  Kind kind;
  int64_t bytes;
  // The bank for Bank, the address for Prebaked.
  int32_t at = 0;
  // The linked sections' own alignment (CoreOp::getSectionAlignment).
  int64_t alignBytes = 1;
  // A prebaked run sits at the ELF's own address, unpadded.
  bool aligned() const { return kind != Kind::Prebaked; }
};

inline MemoryRun
largestFreeRun(int64_t memSize,
               llvm::SmallVector<std::pair<int64_t, int64_t>> occupied,
               int64_t alignBytes = 1) {
  return largestFreeRunIn({0, memSize}, std::move(occupied), alignBytes);
}

} // namespace xilinx::AIE

#endif // AIE_DIALECT_AIE_IR_AIECOREMEMORY_H
