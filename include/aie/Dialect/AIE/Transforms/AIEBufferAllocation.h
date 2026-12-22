//===- AIEBufferAllocation.h ------------------------------------*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef AIE_DIALECT_AIE_TRANSFORMS_AIEBUFFERALLOCATION_H
#define AIE_DIALECT_AIE_TRANSFORMS_AIEBUFFERALLOCATION_H

#include "aie/Dialect/AIE/IR/AIEDialect.h"
#include "aie/Dialect/AIE/IR/AIETargetModel.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/IntEqClasses.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/MathExtras.h"

#include <optional>
#include <string>
#include <utility>

namespace xilinx::AIE {

/// A memtile is reached by DMA rather than by core vector load and store, so
/// its bus width also covers the vector-alignment requirement.
struct TileMemoryLimits {
  int64_t maxDataMemorySize;
  uint32_t tileAlignBitWidth;
  uint32_t maxVecAlignBits;
};
inline TileMemoryLimits tileMemoryLimits(const AIETargetModel &targetModel,
                                         AIETileType tileType) {
  if (tileType == AIETileType::MemTile) {
    return {targetModel.getMemTileSize(),
            targetModel.getMemTileLoadStoreBusWidth(),
            targetModel.getMemTileLoadStoreBusWidth()};
  }
  return {targetModel.getLocalMemorySize(),
          targetModel.getComputeTileLoadStoreBusWidth(),
          targetModel.getComputeTileMaxVectorAlignBits()};
}

/// Return the alignment (in bits) a buffer of `sizeBytes` must satisfy.
///
/// Bus width alone is insufficient: from AIE2P on, a full-width vector access
/// needs 512-bit alignment while the bus is 256 bits wide. An externally
/// compiled kernel may perform such an access, so a buffer large enough to hold
/// a full-width vector gets the stricter alignment. A smaller buffer keeps the
/// bus width and costs no padding.
inline uint32_t requiredBufferAlignBits(uint32_t busAlignBits,
                                        uint32_t maxVecAlignBits,
                                        int64_t sizeBytes) {
  if (maxVecAlignBits <= busAlignBits)
    return busAlignBits;
  return sizeBytes * 8 >= static_cast<int64_t>(maxVecAlignBits)
             ? maxVecAlignBits
             : busAlignBits;
}

struct BufferAllocation {
  int64_t size;
  int64_t alignment;
  std::optional<int64_t> address;
};

/// Buffers are laid out, and given a tile, largest buffer first: by the address
/// layout below, the objectFIFO allocator, and the SA placer's estimate of it.
/// Equal sizes keep their order.
template <typename Range, typename BytesFn>
void sortLargestBufferFirst(Range &&buffers, BytesFn bytes) {
  llvm::stable_sort(buffers, [&](const auto &a, const auto &b) {
    return bytes(a) > bytes(b);
  });
}

/// The basic address allocator and resource planner share this layout: retain
/// address pins, then place unpinned buffers largest-first, aligning each start
/// and skipping occupied ranges. Return the high-water mark, without padding
/// after the final buffer. Entries retain their input order.
inline int64_t
assignSequentialBufferAddresses(llvm::MutableArrayRef<BufferAllocation> buffers,
                                int64_t start = 0) {
  llvm::SmallVector<std::pair<int64_t, int64_t>> pinned;
  llvm::SmallVector<BufferAllocation *> pending;
  int64_t highWater = start;
  for (auto &buffer : buffers) {
    if (buffer.address) {
      pinned.emplace_back(*buffer.address, buffer.size);
      highWater = std::max(highWater, *buffer.address + buffer.size);
    } else {
      pending.push_back(&buffer);
    }
  }
  llvm::stable_sort(pinned, [](auto a, auto b) { return a.first < b.first; });
  sortLargestBufferFirst(pending, [](auto *buffer) { return buffer->size; });
  auto *current = pinned.begin();
  int64_t address = start;
  for (auto *buffer : pending) {
    address = llvm::alignTo(address, buffer->alignment);
    while (current != pinned.end() && address + buffer->size > current->first) {
      address =
          llvm::alignTo(current->first + current->second, buffer->alignment);
      ++current;
    }
    buffer->address = address;
    address += buffer->size;
  }
  return std::max(highWater, address);
}

/// A mem tile pool as aie-objectfifo-allocate packs it: `count` buffers of
/// `bytes` homed on `home`, and the DMA ends it has there in its busier
/// direction.
struct SpillPool {
  SpillPool(int64_t bytes, int64_t count, unsigned home, int demand)
      : bytes(bytes), count(count), home(home), demand(demand) {}
  int64_t bytes;
  int64_t count;
  unsigned home;
  int demand;
};

/// aie-objectfifo-allocate's demand-first packing order of `pools`, given in
/// its size-first order, as indices into them: each home's pools by demand,
/// then buffer size, merged by buffer size, then demand, then home in order of
/// first appearance, so that small pools are not put first over large buffers
/// on unrelated tiles.
inline llvm::SmallVector<unsigned>
demandFirstOrder(llvm::ArrayRef<SpillPool> pools) {
  llvm::SmallVector<unsigned> homes;
  llvm::SmallVector<llvm::SmallVector<unsigned>> perHome;
  for (auto [index, pool] : llvm::enumerate(pools)) {
    auto *at = llvm::find(homes, pool.home);
    if (at == homes.end()) {
      homes.push_back(pool.home);
      perHome.emplace_back();
      at = std::prev(homes.end());
    }
    perHome[at - homes.begin()].push_back(index);
  }
  for (auto &list : perHome)
    llvm::stable_sort(list, [&](unsigned a, unsigned b) {
      if (pools[a].demand != pools[b].demand)
        return pools[a].demand > pools[b].demand;
      return pools[a].bytes > pools[b].bytes;
    });
  llvm::SmallVector<unsigned> order;
  llvm::SmallVector<size_t> next(perHome.size(), 0);
  for (size_t slot = 0; slot < pools.size(); ++slot) {
    std::optional<size_t> best;
    for (size_t home = 0; home < perHome.size(); ++home) {
      if (next[home] >= perHome[home].size())
        continue;
      const SpillPool &pool = pools[perHome[home][next[home]]];
      const SpillPool *top =
          best ? &pools[perHome[*best][next[*best]]] : nullptr;
      if (!top || pool.bytes > top->bytes ||
          (pool.bytes == top->bytes && pool.demand > top->demand))
        best = home;
    }
    order.push_back(perHome[*best][next[*best]++]);
  }
  return order;
}

/// The tiles a mem tile buffer homed at `home` may spill to: those in its row
/// home shares memory with, in column order.
inline llvm::SmallVector<TileID, 2>
memTileSpillNeighbours(const AIETargetModel &target, TileID home) {
  llvm::SmallVector<TileID, 2> neighbours;
  for (int col = 0; col < target.columns(); ++col) {
    if (col == home.col)
      continue;
    TileID neighbour{col, home.row};
    if (!target.isValidTile(neighbour))
      continue;
    auto shared = target.getSharedMemory(home, neighbour);
    if (shared == AIETargetModel::SharedMemory::Second ||
        shared == AIETargetModel::SharedMemory::Either)
      neighbours.push_back(neighbour);
  }
  return neighbours;
}

/// For each of `homes`, the index of its component: homes whose buffers may
/// spill to a tile in common, directly or through other homes, share one.
/// What one component's buffers do never touches another's tiles.
inline llvm::SmallVector<unsigned> memTileSpillComponents(
    llvm::ArrayRef<TileID> homes,
    llvm::function_ref<llvm::SmallVector<TileID, 2>(TileID)> neighboursOf) {
  llvm::DenseMap<TileID, unsigned> index;
  llvm::IntEqClasses eq;
  auto indexOf = [&](TileID tile) {
    auto [it, fresh] = index.try_emplace(tile, index.size());
    if (fresh)
      eq.grow(index.size());
    return it->second;
  };
  for (TileID home : homes) {
    unsigned at = indexOf(home);
    for (TileID neighbour : neighboursOf(home))
      eq.join(indexOf(neighbour), at);
  }
  eq.compress();
  llvm::SmallVector<unsigned> component;
  for (TileID home : homes)
    component.push_back(eq[indexOf(home)]);
  return component;
}
inline llvm::SmallVector<unsigned>
memTileSpillComponents(const AIETargetModel &target,
                       llvm::ArrayRef<TileID> homes) {
  return memTileSpillComponents(
      homes, [&](TileID home) { return memTileSpillNeighbours(target, home); });
}

/// The mem tiles a mem tile pool's buffers go to: aie-objectfifo-allocate
/// places them by this search, and the SA placer runs it on each placement it
/// weighs. A tile's use is its layout by assignSequentialBufferAddresses. Each
/// buffer in turn goes home when it fits there, else to a neighbour home shares
/// memory with, least used first; when one fits nowhere, earlier choices are
/// revisited, latest first, until kRetries alternatives have been tried.
class MemTileSpillSearch {
public:
  struct Tile {
    Tile(int64_t capacity, llvm::SmallVector<BufferAllocation> fixed)
        : capacity(capacity), fixed(std::move(fixed)) {}
    int64_t capacity;
    llvm::SmallVector<BufferAllocation> fixed;
  };
  /// A buffer of `bytes` homed on `home`, which it may take unless `atHome`
  /// is false, and the `neighbours` it may spill to, in the order tried when
  /// they are equally used.
  struct Buffer {
    Buffer(int64_t bytes, unsigned home, bool atHome,
           llvm::SmallVector<unsigned, 2> neighbours)
        : bytes(bytes), home(home), atHome(atHome),
          neighbours(std::move(neighbours)) {}
    int64_t bytes;
    unsigned home;
    bool atHome;
    llvm::SmallVector<unsigned, 2> neighbours;
  };

  MemTileSpillSearch(llvm::SmallVector<Tile> tiles, int64_t alignment)
      : tiles(std::move(tiles)), planned(this->tiles.size()),
        alignment(alignment) {
    weighed.assign(this->tiles.size(), false);
    plannedBytes.assign(this->tiles.size(), 0);
    misaligned.assign(this->tiles.size(), 0);
    for (const Tile &tile : this->tiles) {
      bool packed = llvm::all_of(tile.fixed, [&](const BufferAllocation &b) {
        return !b.address && b.size % alignment == 0;
      });
      int64_t bytes = 0;
      for (const BufferAllocation &buffer : tile.fixed)
        bytes += buffer.size;
      fixedBytes.push_back(packed ? std::optional<int64_t>(bytes)
                                  : std::nullopt);
    }
  }

  /// The bytes `tile` spans with what it holds and `count` more of `bytes`.
  int64_t used(unsigned tile, int64_t bytes = 0, int count = 0) const {
    // Unpinned buffers whose sizes all keep the alignment leave no gaps, so
    // the layout spans their sum.
    if (fixedBytes[tile] && !misaligned[tile] && bytes % alignment == 0)
      return *fixedBytes[tile] + plannedBytes[tile] + count * bytes;
    llvm::SmallVector<BufferAllocation> layout;
    for (int64_t size : planned[tile])
      layout.push_back({size, alignment, std::nullopt});
    for (int i = 0; i < count; ++i)
      layout.push_back({bytes, alignment, std::nullopt});
    llvm::append_range(layout, tiles[tile].fixed);
    return assignSequentialBufferAddresses(layout);
  }
  bool fits(unsigned tile, int64_t bytes, int count = 1) const {
    return used(tile, bytes, count) <= tiles[tile].capacity;
  }
  void reserve(unsigned tile, int64_t bytes, int count = 1) {
    for (int i = 0; i < count; ++i)
      add(tile, bytes);
  }

  /// Alternatives the search tries before it gives up.
  static constexpr int kRetries = 256;

  /// Places `buffers` in order on top of what the tiles hold. On success each
  /// buffer's tile is in `chosen`; otherwise `failed` is the buffer that fit
  /// nowhere with the most buffers left after it, and `unplacedBytes` the
  /// bytes of it and those.
  /// Buffers whose tiles reach no tile in common place independently, so
  /// each such component is searched on its own, with its own kRetries.
  bool place(llvm::ArrayRef<Buffer> buffers) {
    llvm::IntEqClasses eq(tiles.size());
    for (const Buffer &buffer : buffers)
      for (unsigned neighbour : buffer.neighbours)
        eq.join(neighbour, buffer.home);
    eq.compress();
    llvm::MapVector<unsigned, llvm::SmallVector<unsigned>> components;
    for (auto [index, buffer] : llvm::enumerate(buffers))
      components[eq[buffer.home]].push_back(index);

    llvm::SmallVector<unsigned> placedOn(buffers.size(), 0);
    size_t firstFailed = buffers.size();
    int64_t unplaced = 0;
    for (auto &[_, members] : components) {
      llvm::SmallVector<Buffer> component;
      for (unsigned index : members)
        component.push_back(buffers[index]);
      chosen.clear();
      failed = component.size();
      unplacedBytes = 0;
      int retries = kRetries;
      if (placeFrom(component, 0, retries)) {
        for (auto [index, tile] : llvm::zip_equal(members, chosen))
          placedOn[index] = tile;
        continue;
      }
      // Its buffers stay off the tiles for the components after it.
      while (!chosen.empty())
        removeLast(chosen.pop_back_val());
      firstFailed = std::min<size_t>(
          firstFailed, members[std::min<size_t>(failed, members.size() - 1)]);
      unplaced += unplacedBytes;
    }
    chosen = std::move(placedOn);
    failed = firstFailed;
    unplacedBytes = unplaced;
    return firstFailed == buffers.size();
  }
  llvm::SmallVector<unsigned> chosen;
  size_t failed = 0;
  int64_t unplacedBytes = 0;
  /// Homes a spill from was weighed: aie-objectfifo-allocate gives their
  /// neighbours tile ops, as later passes may use them.
  llvm::SmallVector<bool> weighed;

private:
  llvm::SmallVector<unsigned> spillTargets(const Buffer &buffer) {
    weighed[buffer.home] = true;
    llvm::SmallVector<unsigned, 2> neighbours(buffer.neighbours);
    // A stable sort allocates a buffer even for the usual two neighbours.
    if (neighbours.size() == 2) {
      if (used(neighbours[1]) < used(neighbours[0]))
        std::swap(neighbours[0], neighbours[1]);
    } else {
      llvm::stable_sort(neighbours, [&](unsigned a, unsigned b) {
        return used(a) < used(b);
      });
    }
    llvm::SmallVector<unsigned> fitting;
    for (unsigned neighbour : neighbours)
      if (fits(neighbour, buffer.bytes))
        fitting.push_back(neighbour);
    return fitting;
  }

  bool placeFrom(llvm::ArrayRef<Buffer> buffers, size_t index, int &retries) {
    if (index == buffers.size())
      return true;
    const Buffer &buffer = buffers[index];
    bool fitsHome = buffer.atHome && fits(buffer.home, buffer.bytes);
    llvm::SmallVector<unsigned> candidates;
    if (fitsHome)
      candidates.push_back(buffer.home);
    else
      candidates = spillTargets(buffer);
    if (candidates.empty() && index < failed) {
      failed = index;
      unplacedBytes = 0;
      for (const Buffer &left : buffers.drop_front(index))
        unplacedBytes += left.bytes;
    }
    auto tryTile = [&](unsigned tile) {
      add(tile, buffer.bytes);
      chosen.push_back(tile);
      if (placeFrom(buffers, index + 1, retries))
        return true;
      removeLast(tile);
      chosen.pop_back();
      return false;
    };
    for (auto [i, tile] : llvm::enumerate(candidates)) {
      if (i > 0 && retries-- <= 0)
        return false;
      if (tryTile(tile))
        return true;
    }
    if (!fitsHome)
      return false;
    for (unsigned tile : spillTargets(buffer)) {
      if (retries-- <= 0)
        return false;
      if (tryTile(tile))
        return true;
    }
    return false;
  }

  void add(unsigned tile, int64_t bytes) {
    planned[tile].push_back(bytes);
    plannedBytes[tile] += bytes;
    misaligned[tile] += bytes % alignment != 0;
  }
  void removeLast(unsigned tile) {
    int64_t bytes = planned[tile].pop_back_val();
    plannedBytes[tile] -= bytes;
    misaligned[tile] -= bytes % alignment != 0;
  }

  llvm::SmallVector<Tile> tiles;
  llvm::SmallVector<llvm::SmallVector<int64_t>> planned;
  int64_t alignment;
  /// What the fixed buffers span when unpinned and aligned in size, and the
  /// planned buffers' bytes and how many of them are not.
  llvm::SmallVector<std::optional<int64_t>> fixedBytes;
  llvm::SmallVector<int64_t> plannedBytes;
  llvm::SmallVector<int> misaligned;
};

/// The alignment assign-buffer-addresses places `buffer` at, in bytes: the
/// vector rule when `aligned`, and the measured section alignment either way.
inline int64_t bufferAlignBytes(BufferOp buffer, uint32_t tileAlignBitWidth,
                                uint32_t maxVecAlignBits) {
  int64_t sectionAlign = buffer.getSectionAlignment();
  if (!buffer.getAligned())
    return sectionAlign;
  return std::max<int64_t>(requiredBufferAlignBits(tileAlignBitWidth,
                                                   maxVecAlignBits,
                                                   buffer.getAllocationSize()) /
                               8,
                           sectionAlign);
}

/// The alignment of `buffer` the cores' code can rely on, in bytes.
/// vector.load and vector.store are lowered with the element's alignment
/// only; LLVM raises it for the accesses it can prove aligned, but only from a
/// known base alignment.
///
/// A buffer without an address gets one from assign-buffer-addresses aligned
/// to bufferAlignBytes. A pinned address need only meet the bus width, or not
/// even that when the buffer is not `aligned`, so it promises what it is
/// divisible by, capped at the vector rule so that the code does not depend on
/// where a buffer happens to land.
inline uint64_t bufferBaseAlignBytes(BufferOp buffer) {
  TileOp tile = buffer.getTileOp();
  TileMemoryLimits limits =
      tileMemoryLimits(getTargetModel(tile), tile.getTileType());
  if (std::optional<uint32_t> address = buffer.getAddress()) {
    uint64_t align =
        std::max<uint64_t>(requiredBufferAlignBits(limits.tileAlignBitWidth,
                                                   limits.maxVecAlignBits,
                                                   buffer.getAllocationSize()) /
                               8,
                           buffer.getSectionAlignment());
    if (*address != 0)
      align =
          std::min<uint64_t>(align, uint64_t(1) << llvm::countr_zero(*address));
    return align;
  }
  return bufferAlignBytes(buffer, limits.tileAlignBitWidth,
                          limits.maxVecAlignBits);
}

/// One buffer of a tile, as assign-buffer-addresses lays it out.
struct TileLayoutBuffer {
  int64_t size = 0;
  /// bufferAlignBytes.
  int64_t alignBytes = 1;
  /// The measured section alignment a pinned address must meet.
  int64_t sectionAlignBytes = 1;
  /// Whether a pinned address must meet the bus width.
  bool aligned = true;
  std::optional<int64_t> address;
  std::optional<int32_t> memBank;
  /// The banks the buffer's memory space allows, when it names some.
  llvm::SmallVector<int, 2> spaceBanks;
  /// Whether the buffer has an initial value, which keeps it off
  /// TileLayoutProblem::initGuardBytes.
  bool initialized = false;
};

/// A tile's data memory and what it must hold.
struct TileLayoutProblem {
  int numBanks = 1;
  uint32_t tileAlignBitWidth = 0;
  uint32_t maxVecAlignBits = 0;
  int64_t maxDataMemorySize = 0;
  /// Whether the tile runs a core, whose sections need a contiguous region.
  bool hasCore = false;
  /// The core's stack; empty without one.
  MemoryRun stackRun;
  /// For a stack pinned to a bank but not an address: the bank, and the
  /// alignment of the address chosen in it.
  std::optional<int> stackBank;
  int64_t stackAlignBytes = 1;
  /// Bytes at the start of the tile an initialized buffer must not cover.
  int64_t initGuardBytes = 0;
  /// In the order the device holds them.
  llvm::SmallVector<TileLayoutBuffer> buffers;
  /// Placements each search may try before it gives up.
  int64_t budget = 0;
};

/// What the searches cost, for --mlir-pass-statistics.
struct TileLayoutStats {
  int64_t backtracks = 0; // placements undone because a later buffer had none
  int64_t tilesSearched = 0; // tiles needing more than the ranked first try
  int64_t budgetExhausted = 0;
  int64_t tilesCompacted = 0; // placed only by the exhaustive search
};

/// assign-buffer-addresses' layout of one tile, or why there is none.
struct TileLayout {
  enum class Status {
    Placed,
    /// The bank-pinned stack has no room; `message` says why.
    StackNoRoom,
    /// Buffer `failed` has a pin or bank request the tile cannot honour;
    /// `message` says why.
    BadPin,
    /// Buffer `failed` fits nowhere once the others are placed.
    NoRoom,
  };
  Status status = Status::Placed;
  size_t failed = 0;
  std::string message;
  /// Whether the search ran out of budget with arrangements untried.
  bool exhausted = false;
  /// Address and bank of each buffer placed: every buffer when Placed, and
  /// the pinned ones plus the deepest attempt's on NoRoom.
  llvm::SmallVector<std::optional<std::pair<int64_t, int>>> at;
  /// The address chosen for a bank-pinned stack.
  std::optional<int64_t> stackStart;
  /// The buffers with an address or bank pin, in the order they were placed,
  /// and the others in the order the search placed them.
  llvm::SmallVector<size_t> preAllocated, allocated;
  /// The banks buffer `failed` must lie in, and on NoRoom with one bank,
  /// the bytes free there.
  llvm::SmallVector<int, 2> failedBanks;
  int64_t freeInFailedBank = 0;
  /// Bytes of the buffers left without an address on NoRoom.
  int64_t unplacedBytes = 0;
};

/// Lays out `problem` as assign-buffer-addresses does, without touching IR.
TileLayout layoutTile(const TileLayoutProblem &problem, TileLayoutStats &stats);

/// assign-buffer-addresses' placement-budget unless set.
constexpr int64_t kDefaultPlacementBudget = 100000;

/// What assign-buffer-addresses lays `buffer` out as, on a tile with
/// `limits`.
TileLayoutBuffer tileLayoutBuffer(BufferOp buffer,
                                  const TileMemoryLimits &limits);

/// What assign-buffer-addresses lays out the buffer it makes for `held` as,
/// on a core tile with `limits`.
TileLayoutBuffer tileLayoutBuffer(const CoreSectionReservation &held,
                                  const TileMemoryLimits &limits);

} // namespace xilinx::AIE

#endif // AIE_DIALECT_AIE_TRANSFORMS_AIEBUFFERALLOCATION_H
