//===- AIETargetModel.h -----------------------------------------*- C++ -*-===//
//
// Copyright (C) 2023 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_AIE_DEVICEMODEL_H
#define MLIR_AIE_DEVICEMODEL_H

#include "aie/Dialect/AIE/IR/AIEEnums.h"
#include "aie/Dialect/AIE/Util/AIERegisterDatabase.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/MathExtras.h"

#include <iostream>
#include <memory>
#include <mutex>
#include <vector>

namespace xilinx::AIE {

using TileID = struct TileID {
  // friend definition (will define the function as a non-member function in the
  // namespace surrounding the class).
  friend std::ostream &operator<<(std::ostream &os, const TileID &s) {
    os << "TileID(" << s.col << ", " << s.row << ")";
    return os;
  }

  friend std::string to_string(const TileID &s) {
    std::ostringstream ss;
    ss << s;
    return ss.str();
  }

  friend llvm::raw_ostream &operator<<(llvm::raw_ostream &os, const TileID &s) {
    os << to_string(s);
    return os;
  }

  // Imposes a lexical order on TileIDs.
  inline bool operator<(const TileID &rhs) const {
    return std::tie(col, row) < std::tie(rhs.col, rhs.row);
  }

  bool operator==(const TileID &rhs) const {
    return std::tie(col, row) == std::tie(rhs.col, rhs.row);
  }

  bool operator!=(const TileID &rhs) const { return !(*this == rhs); }

  int col, row;
};

/// Bits [shift, shift + width) of register `word` in a buffer descriptor's
/// register block. A field a tile type does not have has width 0.
struct DmaBdField {
  uint8_t word = 0, shift = 0, width = 0;

  bool exists() const { return width != 0; }
  uint32_t mask() const {
    return width >= 32 ? 0xFFFFFFFFu : (1u << width) - 1;
  }
  uint32_t place(uint64_t value) const {
    return exists() ? (static_cast<uint32_t>(value) & mask()) << shift : 0;
  }
};

/// The register layout of one tile type's DMA buffer descriptor. The static
/// and runtime BD lowerings both pack through it, so the two cannot disagree.
struct DmaBdLayout {
  uint8_t numWords = 0;
  /// Step fields hold (step in granules - stepBias).
  uint8_t stepBias = 1;
  DmaBdField bufferLength, bufferOffset;
  DmaBdField enablePacket, packetType, packetId, outOfOrderId;
  /// Without a d0Stride field the innermost dimension is contiguous.
  DmaBdField d0Size, d0Stride, d1Size, d1Stride, d2Stride;
  /// Fourth-dimension fields, programmed only when a transfer uses d3; d3 has
  /// no wrap, buffer_length ends it.
  DmaBdField d2Size, d3Stride;
  DmaBdField iterationCurrent, iterationSize, iterationStride;
  DmaBdField d0ZeroBefore, d1ZeroBefore, d2ZeroBefore;
  DmaBdField d0ZeroAfter, d1ZeroAfter, d2ZeroAfter;
  DmaBdField burstLength, axcache;
  DmaBdField nextBd, useNextBd, validBd;
  DmaBdField lockRelValue, lockRelId, lockAcqEnable, lockAcqValue, lockAcqId;

  /// The (before, after) zero-padding fields, innermost dimension first.
  llvm::SmallVector<std::pair<DmaBdField, DmaBdField>, 3> padFields() const {
    llvm::SmallVector<std::pair<DmaBdField, DmaBdField>, 3> fields;
    for (std::pair<DmaBdField, DmaBdField> field :
         {std::pair(d0ZeroBefore, d0ZeroAfter),
          std::pair(d1ZeroBefore, d1ZeroAfter),
          std::pair(d2ZeroBefore, d2ZeroAfter)}) {
      if (!field.first.exists())
        break;
      fields.push_back(field);
    }
    return fields;
  }
};

/// The fields of a control packet's control word (the word after the stream
/// header); every field's `word` is 0.
struct ControlPacketLayout {
  /// In units of addressGranuleBytes; tile-relative if tileRelativeAddress,
  /// else the low bits of the absolute address.
  DmaBdField address;
  uint32_t addressGranuleBytes = 1;
  bool tileRelativeAddress = false;
  /// The payload length in 32-bit words, less one.
  DmaBdField beats;
  DmaBdField opcode;
  /// The response packet's stream ID. On AIE2 a wider value is not masked but
  /// spills into the bits above.
  DmaBdField streamId;
  /// Bit 31 of the stream header and control word is odd parity over the rest.
  bool oddParity = false;

  uint32_t getMaxPayloadWords() const { return beats.mask() + 1; }
};

class AIETargetModel {

public:
  enum TargetModelKind {
    TK_AIE1_VC1902,
    TK_AIE1_Last,
    TK_AIE2_VE2302,
    TK_AIE2_VE2802,
    TK_AIE2_NPU1_1Col,
    TK_AIE2_NPU1_2Col,
    TK_AIE2_NPU1_3Col,
    TK_AIE2_NPU1_4Col,
    TK_AIE2_NPU1_Last,
    TK_AIE2_NPU2 = TK_AIE2_NPU1_Last,
    TK_AIE2_NPU2_1Col,
    TK_AIE2_NPU2_2Col,
    TK_AIE2_NPU2_3Col,
    TK_AIE2_NPU2_4Col,
    TK_AIE2_NPU2_5Col,
    TK_AIE2_NPU2_6Col,
    TK_AIE2_NPU2_7Col,
    TK_AIE2_NPU2_Last,
    TK_AIE2PS_VE3858 = TK_AIE2_NPU2_Last,
    TK_AIE2PS_Last,
    TK_AIE2_Last = TK_AIE2PS_Last,
    TK_AIE4_NPU3,
    TK_AIE4_NPU3_1Col,
    TK_AIE4_NPU3_2Col,
    TK_AIE4_NPU3_Last,
    TK_AIE4_Last = TK_AIE4_NPU3_Last,
  };

  // One-hot encoded list of target model properties.
  enum ModelProperty {
    // Device uses semaphore locks.
    UsesSemaphoreLocks = 1U << 0,
    // Device is an NPU-based device.
    IsNPU = 1U << 1,
    // Device model is virtualized.
    // This is used during CDO code generation to configure aie-codegen
    // properly.
    IsVirtualized = 1U << 2,
    // Device uses multi-dimensional buffer descriptors.
    UsesMultiDimensionalBDs = 1U << 3,
    // Device supports BD per-execution base address advance.
    UsesBDIteration = 1U << 4,
    // Device supports out-of-order S2MM DMA.
    SupportsOutOfOrderDMA = 1U << 5,
    // Device tiles can be configured by control packets.
    SupportsControlPackets = 1U << 6,
    // A BD may acquire a lock without releasing one, or vice versa: acquire
    // has its own enable bit and a release value of 0 releases nothing.
    SupportsOneSidedBdLocks = 1U << 7,
  };

private:
  const TargetModelKind kind;

  uint32_t ModelProperties = 0;

  // Register database (loaded lazily on first access)
  // Thread-safe lazy initialization using std::call_once
  mutable std::unique_ptr<RegisterDatabase> regDB;
  mutable std::once_flag regDBInitFlag;

protected:
  /// Subclasses override to provide architecture-specific database loading.
  /// Returns nullptr if register database is not available for this
  /// architecture.
  virtual std::unique_ptr<RegisterDatabase> loadRegisterDatabase() const;

  /// Get the register database, loading it lazily on first access.
  /// Throws fatal error if database is required but unavailable.
  const RegisterDatabase *getRegisterDatabase() const;

public:
  TargetModelKind getKind() const { return kind; }

  AIETargetModel(TargetModelKind k) : kind(k) {}

  virtual ~AIETargetModel();

  /// Return the target architecture.
  virtual AIEArch getTargetArch() const = 0;

  /// Return the data bus width of the device.
  virtual uint32_t getAddressGenGranularity() const = 0;

  /// Return the number of columns in the device.
  virtual int columns() const = 0;

  /// Width of the physical array this (possibly virtualized) device is carved
  /// from. This defaults to columns(), which is correct for devices that are
  /// the whole array.
  virtual int physicalColumns() const { return columns(); }

  /// First physical column at which a partition may be anchored.
  virtual int firstPlaceableColumn() const { return 0; }

  /// Every physical column offset at which a numCols-wide partition still fits.
  std::vector<int> partitionStartColumns(int numCols) const {
    std::vector<int> starts;
    for (int c = firstPlaceableColumn(); c + numCols <= physicalColumns(); ++c)
      starts.push_back(c);
    return starts;
  }

  /// Return the number of rows in the device.
  virtual int rows() const = 0;

  /// Number of microcontrollers (uC) per column
  virtual uint32_t getNumControllersPerColumn() const { return 0; }

  /// Total number of microcontrollers (uC) in the device.
  /// Defaults to columns() * getNumControllersPerColumn();
  /// architectures with a single device-level uC (e.g. AIE2/AIE2P NPUs)
  /// override this directly instead, since their controller count doesn't
  /// scale with column count.
  virtual uint32_t getNumControllers() const {
    return static_cast<uint32_t>(columns()) * getNumControllersPerColumn();
  }

  /// Return the tile type for the given tile coordinates.
  /// - CoreTile: tiles with a Core, TileDMA, tile memory, and stream
  /// connections.
  /// - MemTile: tiles with TileDMA, tile memory, and stream connections,
  /// but no core.
  /// - ShimNOCTile: tiles with ShimDMA and connection to the memory-mapped NOC.
  /// - ShimPLTile: tiles with connections to the PL, no ShimDMA.
  virtual AIETileType getTileType(int col, int row) const = 0;

  /// Return true if the given tile is a Core tile.
  bool isCoreTile(int col, int row) const {
    return getTileType(col, row) == AIETileType::CoreTile;
  }

  /// Return true if the given tile is a Mem tile.
  bool isMemTile(int col, int row) const {
    return getTileType(col, row) == AIETileType::MemTile;
  }

  /// Return true if the given tile is a ShimNOC tile.
  bool isShimNOCTile(int col, int row) const {
    return getTileType(col, row) == AIETileType::ShimNOCTile;
  }

  /// Return true if the given tile is a ShimPL tile.
  bool isShimPLTile(int col, int row) const {
    return getTileType(col, row) == AIETileType::ShimPLTile;
  }

  /// Return true if the given tile is either a ShimNOC or ShimPL tile.
  bool isShimNOCorPLTile(int col, int row) const {
    AIETileType t = getTileType(col, row);
    return t == AIETileType::ShimNOCTile || t == AIETileType::ShimPLTile;
  }

  /// Return true if the given tile ID is valid.
  virtual bool isValidTile(TileID src) const {
    return src.col >= 0 && src.col < columns() && src.row >= 0 &&
           src.row < rows();
  }

  /// Return the tile ID of the memory to the west of the given tile, if it
  /// exists.
  virtual std::optional<TileID> getMemWest(TileID src) const = 0;
  /// Return the tile ID of the memory to the east of the given tile, if it
  /// exists.
  virtual std::optional<TileID> getMemEast(TileID src) const = 0;
  /// Return the tile ID of the memory to the north of the given tile, if it
  /// exists.
  virtual std::optional<TileID> getMemNorth(TileID src) const = 0;
  /// Return the tile ID of the memory to the south of the given tile, if it
  /// exists.
  virtual std::optional<TileID> getMemSouth(TileID src) const = 0;

  /// Return true if src is the internal memory of dst
  bool isInternal(int srcCol, int srcRow, int dstCol, int dstRow) const {
    return srcCol == dstCol && srcRow == dstRow;
  }

  /// Return true if src is West of dst
  bool isWest(int srcCol, int srcRow, int dstCol, int dstRow) const {
    return srcCol == dstCol + 1 && srcRow == dstRow;
  }

  /// Return true if src is East of dst
  bool isEast(int srcCol, int srcRow, int dstCol, int dstRow) const {
    return srcCol == dstCol - 1 && srcRow == dstRow;
  }

  /// Return true if src is North of dst
  bool isNorth(int srcCol, int srcRow, int dstCol, int dstRow) const {
    return srcCol == dstCol && srcRow == dstRow - 1;
  }

  /// Return true if src is South of dst
  bool isSouth(int srcCol, int srcRow, int dstCol, int dstRow) const {
    return srcCol == dstCol && srcRow == dstRow + 1;
  }

  /// The steps (destination column - source column, destination row - source
  /// row) from one core's cascade output to the next core's input.
  virtual llvm::ArrayRef<std::pair<int, int>> getCascadeSteps() const {
    return {};
  }

  /// Return true if a cascade can run from src to dst.
  bool isLegalCascade(int srcCol, int srcRow, int dstCol, int dstRow) const {
    return llvm::is_contained(getCascadeSteps(),
                              std::pair{dstCol - srcCol, dstRow - srcRow});
  }

  /// Return true if src has a memory tile which is West of dst
  virtual bool isMemWest(int srcCol, int srcRow, int dstCol,
                         int dstRow) const = 0;
  /// Return true if src has a memory tile which is East of dst
  virtual bool isMemEast(int srcCol, int srcRow, int dstCol,
                         int dstRow) const = 0;
  /// Return true if src has a memory tile which is North of dst
  virtual bool isMemNorth(int srcCol, int srcRow, int dstCol,
                          int dstRow) const = 0;
  /// Return true if src has a memory tile which is South of dst
  virtual bool isMemSouth(int srcCol, int srcRow, int dstCol,
                          int dstRow) const = 0;

  /// Return true if core can access the memory in mem
  virtual bool isLegalMemAffinity(int coreCol, int coreRow, int memCol,
                                  int memRow) const = 0;

  /// Which of two tiles' memory modules both of them can address.
  enum class SharedMemory {
    /// Neither tile can address the other's memory module.
    None,
    /// Only the first tile's module.
    First,
    /// Only the second tile's module.
    Second,
    /// Either will do.
    Either
  };

  /// Return the memory module `a` and `b` can both reach, if any.
  SharedMemory getSharedMemory(TileID a, TileID b) const {
    // A shim or mem tile's memory module is only ever reachable from its own
    // kind, so tiles of different kinds share nothing.
    if (isShimNOCorPLTile(a.col, a.row) != isShimNOCorPLTile(b.col, b.row) ||
        isMemTile(a.col, a.row) != isMemTile(b.col, b.row)) {
      return SharedMemory::None;
    }
    bool aReachesB = isLegalMemAffinity(a.col, a.row, b.col, b.row);
    bool bReachesA = isLegalMemAffinity(b.col, b.row, a.col, a.row);
    if (aReachesB && bReachesA) {
      return SharedMemory::Either;
    }
    if (bReachesA) {
      return SharedMemory::First;
    }
    if (aReachesB) {
      return SharedMemory::Second;
    }
    return SharedMemory::None;
  }

  /// Return the base address in the local address map for a core.
  virtual uint32_t getMemInternalBaseAddress(TileID src) const = 0;
  /// Return the base address in the local address map for a core.
  virtual uint32_t getMemSouthBaseAddress() const = 0;
  /// Return the base address in the local address map for a core.
  virtual uint32_t getMemWestBaseAddress() const = 0;
  /// Return the base address in the local address map for a core.
  virtual uint32_t getMemNorthBaseAddress() const = 0;
  /// Return the base address in the local address map for a core.
  virtual uint32_t getMemEastBaseAddress() const = 0;

  /// Return the lock base index (or offset) in the local tile when accessing a
  /// neighbor's lock or an empty optional if an invalid neighbor is given
  /// Takes into account differences between Memory and Core tiles
  virtual std::optional<uint32_t> getLockLocalBaseIndex(int localCol,
                                                        int localRow,
                                                        int lockCol,
                                                        int lockRow) const;

  /// Return the memory base address (or offset) in the local tile when
  /// accessing a neighbor's memory or an empty optional if an invalid neighbor
  /// is given
  /// Takes into account differences between Memory and Core tiles
  virtual std::optional<uint32_t> getMemLocalBaseAddress(int localCol,
                                                         int localRow,
                                                         int memCol,
                                                         int memRow) const;

  /// Return the size (in bytes) of the local data memory of a core.
  virtual uint32_t getLocalMemorySize() const = 0;

  /// Return the size (in bytes) of a core's program memory.
  virtual uint32_t getProgramMemorySize() const = 0;

  /// Return the number of bytes at the top of a core's program memory that
  /// code must leave unused.
  virtual uint32_t getProgramMemoryTopReserve() const { return 0; }

  /// Return the size (in bytes) of the part of a core's program memory that
  /// code may occupy.
  uint32_t getUsableProgramMemorySize() const {
    return getProgramMemorySize() - getProgramMemoryTopReserve();
  }

  /// Return the size (in bytes) of the address space a core can issue data
  /// accesses into. The neighbour memory windows sit at the bottom of it; the
  /// span above them reaches no memory and is reserved so nothing is placed
  /// there.
  virtual uint32_t getCoreDataAddressSpaceSize() const = 0;

  /// Return the default stack reservation (in bytes) for a core that does not
  /// state one. It is also the floor when aiecc sizes the stack from its
  /// measurement. The linker script places the stack directly below the
  /// objectFIFO buffers with no clearance, so a design whose frames exceed its
  /// reservation corrupts them instead of faulting.
  virtual uint32_t getDefaultCoreStackSize() const { return 0x400; }

  /// Stack-pointer alignment in bytes, matching Peano's AIE frame lowering:
  /// AIE1/AIE2 require 32B; AIE2P/AIE2PS require 64B, not their 32B data bus.
  uint32_t getCoreStackAlignment() const {
    AIEArch arch = getTargetArch();
    return arch == AIEArch::AIE2p || arch == AIEArch::AIE2ps ? 64 : 32;
  }

  /// Return the data bus width (in bits) for load/store operations of a compute
  /// core.
  virtual uint32_t getComputeTileLoadStoreBusWidth() const = 0;

  /// Return the alignment (in bits) required by the widest vector load/store a
  /// compute core can issue.
  ///
  /// This is NOT the load/store bus width. From AIE2P on, a full-width
  /// (512-bit) vector access requires 512-bit alignment even though the bus is
  /// 256 bits wide. Mirrors `vector_ldst_align` in aie_api
  /// (aie_api/detail/ld_st.hpp), which is the contract kernels compile against:
  ///   AIE1  (__AIE_ARCH__ 10):        16B
  ///   AIE2  (__AIE_ARCH__ 20):        32B
  ///   AIE2P/AIE2PS (__AIE_ARCH__ 21/22): 64B
  /// A buffer a core may access with a full-width vector must be aligned to
  /// this, or the access silently touches the wrong memory.
  virtual uint32_t getComputeTileMaxVectorAlignBits() const {
    return getComputeTileLoadStoreBusWidth();
  }

  // NOTE: Maybe this should be set to 4-byte alignment, since DMA on Memtile
  // seems to handle unaligned access.
  /// Return the data bus width (in bits) for load/store operations of a memory
  /// tile.
  virtual uint32_t getMemTileLoadStoreBusWidth() const {
    return 4 * 8; // Simply have buffer to be 4 byte aligned.
    // Since 4 byte is the minimum access size for DMA.
    // See discussion in
    // https://github.com/Xilinx/mlir-aie/pull/3037#discussion_r3176686935
  }

  /// Return the size (in bits) of the accumulator/cascade.
  virtual uint32_t getAccumulatorCascadeSize() const = 0;

  /// Return the number of lock objects for a given tile type.
  virtual uint32_t getNumLocks(AIETileType tileType) const = 0;

  /// Return the number of lock objects for a tile at the given coordinates.
  uint32_t getNumLocks(int col, int row) const {
    return getNumLocks(getTileType(col, row));
  }

  /// Return the maximum value that can be stored in a lock register
  virtual uint32_t getMaxLockValue() const = 0;

  // Return the lock address for the lock ID in the local memory for a given
  // tile or a nullopt if invalid arguments are given.
  virtual std::optional<uint32_t> getLocalLockAddress(uint32_t lockId,
                                                      TileID tile) const = 0;

  /// Return the size of the BD id space of a tile type (see getTotalNumBDs()).
  virtual uint32_t getNumBDs(AIETileType tileType) const = 0;

  /// Return the maximum number of addressing dimensions (wraps/strides) a
  /// single buffer descriptor supports for a given tile type. This is the
  /// hardware ND access-pattern limit; it does not count the separate shim
  /// iteration/repeat dimension that runtime-sequence BD tasks hoist the
  /// leading tap dimension into.
  virtual uint32_t getBDMaxDims(AIETileType tileType) const = 0;

  /// Return the maximum transfer length, measured in address-generation
  /// granules (see getAddressGenGranularity(), 32-bit words on AIE2), that fits
  /// in the buffer_length field of a DMA buffer descriptor for the given tile
  /// type. The field width is tile-type specific (e.g. on AIE2 the shim field
  /// is 32 bits, the mem-tile field 17 bits and the core-tile field 14 bits).
  virtual uint64_t getDmaBdMaxLen(AIETileType tileType) const = 0;

  /// Return the bit width of the wrap (size) field in a DMA buffer descriptor
  /// for the given tile type. Used to compute the maximum legal wrap value
  /// per dimension.
  virtual uint32_t getDmaBdWrapBits(AIETileType tileType) const = 0;

  /// Return the bit width of the step (stride) field in a DMA buffer
  /// descriptor for the given tile type.
  virtual uint32_t getDmaBdStepBits(AIETileType tileType) const = 0;

  /// Return the bit width of the iteration (repeat) wrap/stride fields in a
  /// DMA buffer descriptor for the given tile type.
  virtual uint32_t getDmaBdIterBits(AIETileType tileType) const = 0;

  /// Get stream switch port index for a given port specification
  /// Return port index for Stream_Switch_Event_Port_Selection register, or
  /// nullopt if invalid
  virtual std::optional<uint32_t>
  getStreamSwitchPortIndex(int col, int row, WireBundle bundle,
                           uint32_t channel, bool master) const = 0;

  /// Return the number of buffer descriptors supported by the DMA in the given
  /// tile.
  uint32_t getNumBDs(int col, int row) const {
    return getNumBDs(getTileType(col, row));
  }

  /// Return the maximum number of BD addressing dimensions for the tile at
  /// (`col`, `row`).
  uint32_t getBDMaxDims(int col, int row) const {
    return getBDMaxDims(getTileType(col, row));
  }

  uint64_t getDmaBdMaxLen(int col, int row) const {
    return getDmaBdMaxLen(getTileType(col, row));
  }

  uint32_t getDmaBdWrapBits(int col, int row) const {
    return getDmaBdWrapBits(getTileType(col, row));
  }

  uint32_t getDmaBdStepBits(int col, int row) const {
    return getDmaBdStepBits(getTileType(col, row));
  }

  uint32_t getDmaBdIterBits(int col, int row) const {
    return getDmaBdIterBits(getTileType(col, row));
  }

  // BD pools: each channel and direction draws from one pool of ids
  // [start, start + size) within [0, getNumBDs()). BDs in different pools are
  // distinct even if their ids coincide. Default: one pool holding every BD.

  /// Return the pool `channel` in direction `dir` draws its BDs from.
  virtual uint32_t getBdPoolId(int col, int row, int channel,
                               DMAChannelDir dir) const {
    return 0;
  }

  virtual uint32_t getBdPoolStartId(int col, int row, uint32_t poolId) const {
    return 0;
  }

  virtual uint32_t getNumBDsInPool(int col, int row, uint32_t poolId) const {
    return getNumBDs(col, row);
  }

  /// Physical BDs over all pools; exceeds getNumBDs() where pools reuse ids.
  virtual uint32_t getTotalNumBDs(AIETileType tileType) const {
    return getNumBDs(tileType);
  }

  uint32_t getTotalNumBDs(int col, int row) const {
    return getTotalNumBDs(getTileType(col, row));
  }

  /// Return the half-open range of BD ids `channel` in `dir` can submit.
  std::pair<uint32_t, uint32_t>
  getBdIdRangeForChannel(int col, int row, int channel,
                         DMAChannelDir dir) const {
    uint32_t pool = getBdPoolId(col, row, channel, dir);
    uint32_t first = getBdPoolStartId(col, row, pool);
    return {first, first + getNumBDsInPool(col, row, pool)};
  }

  uint32_t getNumBDsForChannel(int col, int row, int channel,
                               DMAChannelDir dir) const {
    return getNumBDsInPool(col, row, getBdPoolId(col, row, channel, dir));
  }

  /// True iff `bd_id` is in the channel's pool, whether or not it exists.
  bool isBdInChannelPool(int col, int row, uint32_t bd_id, int channel,
                         DMAChannelDir dir) const {
    auto [first, last] = getBdIdRangeForChannel(col, row, channel, dir);
    return bd_id >= first && bd_id < last;
  }

  bool isBdChannelAccessible(int col, int row, uint32_t bd_id, int channel,
                             DMAChannelDir dir) const {
    return isDmaChannelSupported({col, row}, dir, channel) &&
           isBdInChannelPool(col, row, bd_id, channel, dir);
  }

  /// True iff the channel exists and can submit `bd_id` in every direction it
  /// has. Conservative on AIE4, where pools depend on direction.
  bool isBdChannelAccessible(int col, int row, uint32_t bd_id,
                             int channel) const {
    bool exists = false;
    for (DMAChannelDir dir : {DMAChannelDir::MM2S, DMAChannelDir::S2MM}) {
      if (!isDmaChannelSupported({col, row}, dir, channel))
        continue;
      if (!isBdChannelAccessible(col, row, bd_id, channel, dir))
        return false;
      exists = true;
    }
    return exists;
  }

  uint32_t getNumBDsForChannel(int col, int row, int channel) const {
    uint32_t count = 0;
    for (uint32_t bd = 0; bd < getNumBDs(col, row); ++bd)
      if (isBdChannelAccessible(col, row, bd, channel))
        ++count;
    return count;
  }

  /// Return the register layout of a buffer descriptor on the given tile
  /// type, or null if the target has none modeled for it.
  virtual const DmaBdLayout *getDmaBdLayout(AIETileType tileType) const {
    return nullptr;
  }

  const DmaBdLayout *getDmaBdLayout(int col, int row) const {
    return getDmaBdLayout(getTileType(col, row));
  }

  /// Return the BD layout for `direction`; control and trace BDs may differ.
  virtual const DmaBdLayout *getDmaBdLayout(AIETileType tileType,
                                            DMAChannelDir direction) const {
    return getDMAChannelBundle(direction) == WireBundle::DMA
               ? getDmaBdLayout(tileType)
               : nullptr;
  }

  const DmaBdLayout *getDmaBdLayout(int col, int row,
                                    DMAChannelDir direction) const {
    return getDmaBdLayout(getTileType(col, row), direction);
  }

  /// DmaBdLayout::stepBias, or 1 without a layout.
  uint32_t getDmaBdStepBias(AIETileType tileType) const {
    const DmaBdLayout *layout = getDmaBdLayout(tileType);
    return layout ? layout->stepBias : 1;
  }
  uint32_t getDmaBdStepBias(int col, int row) const {
    return getDmaBdStepBias(getTileType(col, row));
  }

  /// True if the tile's data BDs have a d3 step (with d2 wrapping).
  bool hasBdD3AddressDim(int col, int row) const {
    const DmaBdLayout *layout = getDmaBdLayout(col, row);
    return layout && layout->d3Stride.exists();
  }

  /// True if data BD ids are channel-local, so a BD's address depends on its
  /// channel and direction.
  virtual bool hasChannelLocalBdIds(int col, int row) const { return false; }

  /// Control and trace channels always have private, channel-local pools.
  bool usesChannelLocalBdIds(int col, int row, DMAChannelDir direction) const {
    return hasChannelLocalBdIds(col, row) ||
           getDMAChannelBundle(direction) != WireBundle::DMA;
  }

  /// Return the array address of the dma buffer descriptor for the given
  /// col, row, buffer descriptor id, channel and direction. Not all
  /// architecture variants will use channel and direction so these have default
  /// values.
  virtual uint64_t getDmaBdAddress(
      int col, int row, uint32_t bd_id, int channel = -1,
      AIE::DMAChannelDir direction = AIE::DMAChannelDir::MM2S) const = 0;

  /// Return the offset of the base address field within the shim dma buffer
  /// descriptor.
  virtual uint32_t getDmaBdAddressOffset(int col, int row) const = 0;

  /// Return the array address of the dma task queue register for the given
  /// col, row, channel and direction
  virtual uint32_t getDmaControlAddress(int col, int row, int channel,
                                        AIE::DMAChannelDir direction) const = 0;

  /// Return the address of the DMA status register for a channel, or nullopt
  /// when this target's layout has not been verified. The register carries the
  /// live task-queue occupancy in getDmaTaskQueueSizeMask(), which is the only
  /// way to observe queue space: the queue does not backpressure, so a push
  /// onto a full queue is dropped rather than stalled.
  virtual std::optional<uint32_t>
  getDmaStatusAddress(int /*col*/, int /*row*/, int /*channel*/,
                      AIE::DMAChannelDir /*direction*/) const {
    return std::nullopt;
  }

  /// Return the mask selecting the live task-queue occupancy field within the
  /// getDmaStatusAddress() register (0 when unsupported). The field does not
  /// count the task the channel is running.
  virtual uint32_t getDmaTaskQueueSizeMask() const { return 0; }

  /// Return the bits of the getDmaStatusAddress() register that are all clear
  /// exactly when the channel has finished every task pushed to it: nothing
  /// queued, nothing running, nothing stalled (0 when unsupported).
  virtual uint32_t getDmaChannelIdleMask() const { return 0; }

  /// Return the array address of the task queue register a push writes, the
  /// word after the channel's control register.
  uint32_t getDmaQueueAddress(int col, int row, int channel,
                              AIE::DMAChannelDir direction) const {
    return getDmaControlAddress(col, row, channel, direction) + 0x4;
  }

  /// The actor id the channel carries in its task-completion tokens, as named
  /// by cert.wait_tcts; nullopt if it sends none a controller can wait on.
  virtual std::optional<uint32_t> getDmaTctActorId(int col, int row,
                                                   AIE::DMAChannelDir dir,
                                                   uint32_t channel) const;

  /// Return the DMA task-queue register address relative to its tile.
  uint32_t getLocalDmaControlAddress(int col, int row, int channel,
                                     AIE::DMAChannelDir direction) const {
    return getDmaControlAddress(col, row, channel, direction) -
           getTileAddress(col, row);
  }

  virtual uint32_t getNumMemTileRows() const = 0;
  /// Return the size (in bytes) of a MemTile.
  virtual uint32_t getMemTileSize() const = 0;
  /// Return the number of memory banks of a given tile.
  virtual uint32_t getNumBanks(int col, int row) const = 0;

  virtual uint32_t getMaxChannelNumForAdjacentMemTile(int col,
                                                      int row) const = 0;

  /// Return the number of destinations of connections inside a switchbox. These
  /// are the targets of connect operations in the switchbox.
  virtual uint32_t getNumDestSwitchboxConnections(int col, int row,
                                                  WireBundle bundle) const = 0;
  /// Return the number of sources of connections inside a switchbox.  These are
  /// the origins of connect operations in the switchbox.
  virtual uint32_t
  getNumSourceSwitchboxConnections(int col, int row,
                                   WireBundle bundle) const = 0;
  /// Return the number of destinations of connections inside a shimmux.  These
  /// are the targets of connect operations in the switchbox.
  virtual uint32_t getNumDestShimMuxConnections(int col, int row,
                                                WireBundle bundle) const = 0;
  /// Return the number of sources of connections inside a shimmux.  These are
  /// the origins of connect operations in the switchbox.
  virtual uint32_t getNumSourceShimMuxConnections(int col, int row,
                                                  WireBundle bundle) const = 0;
  /// True if the tile's DMA/NOC/PLIO ports sit behind an `aie.shim_mux`;
  /// otherwise its DMA is routed in the switchbox like any other tile's.
  virtual bool hasShimMux(int col, int row) const {
    return isShimNOCorPLTile(col, row);
  }
  /// Return the number of DMA channels a tile has in one direction. An MM2S
  /// channel feeds the stream switch, or the shim mux if the tile has one, so
  /// it is counted by that switch's DMA sources; an S2MM channel by its DMA
  /// destinations. Prefer this to the TileOp connection accessors, which are
  /// named from the switch's side and so read the other way round. Control
  /// and trace DMAs are counted on their own bundles.
  uint32_t getNumDMAChannels(int col, int row, AIE::DMAChannelDir dir) const;

  bool isDmaChannelSupported(TileID tile, AIE::DMAChannelDir dir,
                             int channel) const {
    return channel >= 0 && static_cast<uint32_t>(channel) <
                               getNumDMAChannels(tile.col, tile.row, dir);
  }

  /// Return the number of packet-rule slots per stream-switch slave port.
  virtual uint32_t getNumSlaveSlots() const = 0;
  /// Return the number of arbiters per stream switch.
  virtual uint32_t getNumArbiters() const = 0;
  /// Return the number of master select values per stream-switch arbiter.
  virtual uint32_t getNumMselsPerArbiter() const = 0;
  /// Return the largest packet id the stream switch can route.
  virtual uint32_t getMaxPacketId() const = 0;

  /// Bits a packet id spans, and the mask a switch's id match uses.
  int getPacketIdBits() const {
    return llvm::Log2_32_Ceil(getMaxPacketId() + 1);
  }
  int getPacketIdMask() const { return (1 << getPacketIdBits()) - 1; }
  /// Return the largest out-of-order BD id (unsupported = 0).
  virtual uint32_t getMaxOutOfOrderId() const = 0;
  /// Return the largest DMA task repeat count (unsupported = 0).
  virtual uint32_t getMaxRepeatCount() const = 0;

  /// Return how many DMA tasks a single channel's task queue holds
  /// (unsupported = 0). Pushing to a full queue drops the push and sets the
  /// channel's sticky Task_Queue_Overflow bit, stranding whoever waits on that
  /// transfer. Flat rather than per-tile-type because aie-codegen's
  /// XAie_DmaGetMaxQueueSize (XAIE_DMA_MAX_QUEUE_SIZE) returns the same depth
  /// for every tile type and architecture.
  virtual uint32_t getDmaTaskQueueDepth() const = 0;

  /// Return the task-queue depth for one channel. The queue is a per-channel
  /// resource; by default every channel has the flat depth.
  virtual uint32_t
  getDmaTaskQueueDepth(int /*col*/, int /*row*/, int /*channel*/,
                       AIE::DMAChannelDir /*direction*/) const {
    return getDmaTaskQueueDepth();
  }

  /// Return true if a core can push tasks onto its own tile's DMA queues.
  virtual bool hasCoreIssuedDmaTasks() const {
    return getDmaTaskQueueDepth() != 0;
  }

  // Return true if the stream switch connection is legal, false otherwise.
  virtual bool isLegalTileConnection(int col, int row, WireBundle srcBundle,
                                     int srcChan, WireBundle dstBundle,
                                     int dstChan) const = 0;

  // Run consistency checks on the target model.
  void validate() const;

  uint32_t getModelProperties() const { return ModelProperties; }
  void addModelProperty(uint32_t prop) { ModelProperties |= prop; }
  // Return true if this device has a given property.
  bool hasProperty(ModelProperty Prop) const {
    return (getModelProperties() & Prop) == Prop;
  }

  // Return the bit offset of the column within a tile address.
  // This is used to compute the control address of a tile from it's column
  // location.
  virtual uint32_t getColumnShift() const = 0;

  // Return the bit offset of the row within a tile address.
  // This is used to compute the control address of a tile from it's row
  // location.
  virtual uint32_t getRowShift() const = 0;

  /// Return the base address of the tile's window. Override together with
  /// getRowFromAddress() if tiles span more than one address row.
  virtual uint32_t getTileAddress(int col, int row) const {
    return (static_cast<uint32_t>(col & 0xff) << getColumnShift()) |
           (static_cast<uint32_t>(row & 0xff) << getRowShift());
  }

  uint32_t getRowFieldMask() const {
    return (1u << (getColumnShift() - getRowShift())) - 1;
  }

  uint32_t getColumnFromAddress(uint32_t address) const {
    return (address >> getColumnShift()) & 0xff;
  }

  /// Inverse of getTileAddress() for any address in the tile's window.
  virtual uint32_t getRowFromAddress(uint32_t address) const {
    return (address >> getRowShift()) & getRowFieldMask();
  }

  /// Return the tile of an absolute array address.
  TileID getTileFromAddress(uint32_t address) const {
    return {static_cast<int>(getColumnFromAddress(address)),
            static_cast<int>(getRowFromAddress(address))};
  }

  /// Return the byte offset of an absolute array address within its tile.
  /// Address bits above the 8-bit column field are dropped.
  uint32_t getLocalAddress(uint32_t address) const {
    TileID tile = getTileFromAddress(address);
    return (address - getTileAddress(tile.col, tile.row)) &
           ((1u << getColumnShift()) - 1);
  }

  /// Offset of data memory in the tile's window; buffer addresses are
  /// relative to it.
  virtual uint32_t getDataMemoryOffset(int /*col*/, int /*row*/) const {
    return 0;
  }

  // Returns the list of possible burst encodings (first) and
  // their corresponding lengths in bytes (second).
  virtual std::vector<std::pair<uint32_t, uint32_t>>
  getShimBurstEncodingsAndLengths() const = 0;

  // Returns the default 4-bit AxCACHE value used for shim NOC DMA AXI-MM
  // transfers when a `dma_bd`/`npu.writebd`'s `axcache` attribute is unset.
  // Tuned to 2 to enable upsizing in the NoC; a target may override it.
  virtual uint32_t getDefaultAxCache() const { return 2; }

  /// The control packet control-word layout; the default is AIE2's.
  virtual ControlPacketLayout getControlPacketLayout() const;

  /// Max 32-bit words per control packet, as payload or read length.
  uint32_t getCtrlPktMaxPayloadWords() const {
    return getControlPacketLayout().getMaxPayloadWords();
  }

  // Returns true if the target model supports the given block format.
  virtual bool isSupportedBlockFormat(std::string const &format) const;

  // Returns true if the target supports a constant pad value on MemTile MM2S
  // DMA channels (register=CONSTANT_PAD_VALUE).
  virtual bool isMemTilePadValueSupported() const { return false; }

  /// Register Database API - provides access to register and event information
  /// for trace configuration and low-level register access.

  /// Lookup register information by name and tile.
  /// Return pointer to register info, or nullptr if not found
  const RegisterInfo *lookupRegister(llvm::StringRef name, TileID tile,
                                     bool isMem = false) const;

  /// Resolve an absolute device address using this target's register database
  /// and physical-to-logical tile mapping. Return nullptr if not found.
  const RegisterInfo *lookupRegisterByAddress(uint64_t address) const;

  bool isOrdinaryWriteAddress(TileID tile, uint32_t offset) const;

  /// The `Stream_Switch_*` registers of `tile`, sorted by offset, excluding
  /// parity and event port selection. Empty without a register database.
  std::vector<const RegisterInfo *> getStreamSwitchRegisters(TileID tile) const;

  /// Lookup event number by name and tile.
  /// Return Event number if found, nullopt otherwise
  std::optional<uint32_t> lookupEvent(llvm::StringRef name, TileID tile,
                                      bool isMem = false) const;

  /// Encode a field value with proper bit shifting.
  /// Return nullopt if value does not fit in the field's bit width.
  std::optional<uint32_t> encodeFieldValue(const BitFieldInfo &field,
                                           uint32_t value) const;

  /// Compute a 32-bit mask for a register field.
  /// Return nullopt if the field does not fit in a 32-bit register.
  std::optional<uint32_t> getFieldMask(const BitFieldInfo &field) const;

  /// Return a mapping from tile coordinates to controller IDs.
  /// When columnWiseUniqueIDs is true (default), IDs are unique within each
  /// column. Otherwise they are globally unique across the device.
  llvm::DenseMap<TileID, int>
  getTileToControllerIdMap(bool columnWiseUniqueIDs = true) const;

  /// Resolve stream switch port specification to port index.
  /// Return Port index for stream switch register, or nullopt if invalid
  std::optional<uint32_t> resolvePortValue(llvm::StringRef value, TileID tile,
                                           bool master) const;
};

class AIE1TargetModel : public AIETargetModel {
public:
  AIE1TargetModel(TargetModelKind k) : AIETargetModel(k) {}

  AIEArch getTargetArch() const override;

  uint32_t getNumSlaveSlots() const override { return 4; }
  uint32_t getNumArbiters() const override { return 6; }
  uint32_t getNumMselsPerArbiter() const override { return 4; }
  uint32_t getMaxPacketId() const override { return 31; }
  uint32_t getMaxOutOfOrderId() const override { return 0; }
  uint32_t getMaxRepeatCount() const override { return 0; }
  // AIE1 has no queued DMA-task model (BDs are started directly), so there is
  // no queue to overflow.
  using AIETargetModel::getDmaTaskQueueDepth;
  uint32_t getDmaTaskQueueDepth() const override { return 0; }

  std::optional<TileID> getMemWest(TileID src) const override;
  std::optional<TileID> getMemEast(TileID src) const override;
  std::optional<TileID> getMemNorth(TileID src) const override;
  std::optional<TileID> getMemSouth(TileID src) const override;

  bool isMemWest(int srcCol, int srcRow, int dstCol, int dstRow) const override;
  bool isMemEast(int srcCol, int srcRow, int dstCol, int dstRow) const override;
  bool isMemNorth(int srcCol, int srcRow, int dstCol,
                  int dstRow) const override;
  bool isMemSouth(int srcCol, int srcRow, int dstCol,
                  int dstRow) const override;

  bool isLegalMemAffinity(int coreCol, int coreRow, int memCol,
                          int memRow) const override;

  uint32_t getMemInternalBaseAddress(TileID src) const override {
    if (src.row % 2 == 0)
      // Internal is West
      return getMemWestBaseAddress();
    // Internal is East
    return getMemEastBaseAddress();
  }

  uint32_t getMemSouthBaseAddress() const override { return 0x00020000; }
  uint32_t getMemWestBaseAddress() const override { return 0x00028000; }
  uint32_t getMemNorthBaseAddress() const override { return 0x00030000; }
  uint32_t getMemEastBaseAddress() const override { return 0x00038000; }
  uint32_t getLocalMemorySize() const override { return 0x00008000; }
  uint32_t getProgramMemorySize() const override { return 0x00004000; }
  uint32_t getCoreDataAddressSpaceSize() const override { return 0x00100000; }
  uint32_t getAccumulatorCascadeSize() const override { return 384; }
  uint32_t getComputeTileLoadStoreBusWidth() const override { return 128; }
  uint32_t getComputeTileMaxVectorAlignBits() const override { return 128; }

  using AIETargetModel::getNumLocks;
  uint32_t getNumLocks(AIETileType tileType) const override {
    return 16; // AIE1 has no MemTiles, always 16
  }
  uint32_t getMaxLockValue() const override { return 1; }
  std::optional<uint32_t> getLocalLockAddress(uint32_t lockId,
                                              TileID tile) const override;
  uint32_t getNumBDs(AIETileType tileType) const override {
    return 16; // AIE1 has no MemTiles, always 16
  }
  uint32_t getBDMaxDims(AIETileType tileType) const override {
    // AIE1 has no MemTiles; preserve the historical BD dimension limit.
    return 3;
  }
  uint64_t getDmaBdMaxLen(AIETileType tileType) const override {
    // AIE1 has no mem tiles. Core tiles use a 13-bit length field with a +1
    // hardware encoding (max 2^13 = 8192 32-bit words); shim tiles use a full
    // 32-bit length register.
    if (tileType == AIETileType::CoreTile)
      return 1ull << 13;
    return 0xFFFFFFFFull;
  }
  uint32_t getDmaBdWrapBits(AIETileType tileType) const override {
    // AIE1 core tiles have 8-bit wrap fields; shim tiles have 10-bit.
    return tileType == AIETileType::CoreTile ? 8 : 10;
  }
  uint32_t getDmaBdStepBits(AIETileType tileType) const override {
    // AIE1 core tiles have 13-bit step fields; shim tiles have 20-bit.
    return tileType == AIETileType::CoreTile ? 13 : 20;
  }
  uint32_t getDmaBdIterBits(AIETileType tileType) const override {
    // AIE1 core and shim tiles both have a 6-bit Iteration_Wrap field.
    return 6;
  }
  uint64_t getDmaBdAddress(int col, int row, uint32_t bd_id, int channel,
                           AIE::DMAChannelDir direction) const override;

  uint32_t getDmaBdAddressOffset(int col, int row) const override;

  uint32_t getDmaControlAddress(int col, int row, int channel,
                                AIE::DMAChannelDir direction) const override;

  uint32_t getNumMemTileRows() const override { return 0; }
  uint32_t getMemTileSize() const override { return 0; }
  uint32_t getNumBanks(int col, int row) const override { return 4; }

  uint32_t getMaxChannelNumForAdjacentMemTile(int col, int row) const override {
    return 0;
  }

  uint32_t getNumDestSwitchboxConnections(int col, int row,
                                          WireBundle bundle) const override;
  uint32_t getNumSourceSwitchboxConnections(int col, int row,
                                            WireBundle bundle) const override;
  uint32_t getNumDestShimMuxConnections(int col, int row,
                                        WireBundle bundle) const override;
  uint32_t getNumSourceShimMuxConnections(int col, int row,
                                          WireBundle bundle) const override;
  bool isLegalTileConnection(int col, int row, WireBundle srcBundle,
                             int srcChan, WireBundle dstBundle,
                             int dstChan) const override;

  std::optional<uint32_t> getStreamSwitchPortIndex(int col, int row,
                                                   WireBundle bundle,
                                                   uint32_t port_num,
                                                   bool master) const override;

  uint32_t getColumnShift() const override { return 23; }
  uint32_t getRowShift() const override { return 18; }

  static bool classof(const AIETargetModel *model) {
    return model->getKind() >= TK_AIE1_VC1902 &&
           model->getKind() < TK_AIE1_Last;
  }

  std::vector<std::pair<uint32_t, uint32_t>>
  getShimBurstEncodingsAndLengths() const override;
};

class AIE2TargetModel : public AIETargetModel {
protected:
  std::unique_ptr<RegisterDatabase> loadRegisterDatabase() const override;

public:
  AIE2TargetModel(TargetModelKind k) : AIETargetModel(k) {
    // Device properties initialization
    addModelProperty(AIETargetModel::UsesSemaphoreLocks);
    addModelProperty(AIETargetModel::UsesMultiDimensionalBDs);
    addModelProperty(AIETargetModel::UsesBDIteration);
    addModelProperty(AIETargetModel::SupportsOutOfOrderDMA);
    addModelProperty(AIETargetModel::SupportsControlPackets);
  }

  AIEArch getTargetArch() const override;

  // Cascade input comes from the North or West, output goes South or East.
  llvm::ArrayRef<std::pair<int, int>> getCascadeSteps() const override {
    static constexpr std::pair<int, int> steps[] = {{0, -1}, {1, 0}};
    return steps;
  }

  uint32_t getAddressGenGranularity() const override { return 32; }

  uint32_t getNumSlaveSlots() const override { return 4; }
  uint32_t getNumArbiters() const override { return 6; }
  uint32_t getNumMselsPerArbiter() const override { return 4; }
  uint32_t getMaxPacketId() const override { return 31; }
  uint32_t getMaxOutOfOrderId() const override { return 63; }
  uint32_t getMaxRepeatCount() const override { return 255; }
  using AIETargetModel::getDmaTaskQueueDepth;
  uint32_t getDmaTaskQueueDepth() const override { return 4; }

  std::optional<TileID> getMemWest(TileID src) const override;
  std::optional<TileID> getMemEast(TileID src) const override;
  std::optional<TileID> getMemNorth(TileID src) const override;
  std::optional<TileID> getMemSouth(TileID src) const override;

  bool isMemWest(int srcCol, int srcRow, int dstCol, int dstRow) const override;
  bool isMemEast(int srcCol, int srcRow, int dstCol, int dstRow) const override;
  bool isMemNorth(int srcCol, int srcRow, int dstCol,
                  int dstRow) const override;
  bool isMemSouth(int srcCol, int srcRow, int dstCol,
                  int dstRow) const override;

  bool isLegalMemAffinity(int coreCol, int coreRow, int memCol,
                          int memRow) const override;

  uint32_t getMemInternalBaseAddress(TileID src) const override {
    return getMemEastBaseAddress();
  }

  uint32_t getMemSouthBaseAddress() const override { return 0x00040000; }
  uint32_t getMemWestBaseAddress() const override { return 0x00050000; }
  uint32_t getMemNorthBaseAddress() const override { return 0x00060000; }
  uint32_t getMemEastBaseAddress() const override { return 0x00070000; }
  uint32_t getLocalMemorySize() const override { return 0x00010000; }
  uint32_t getProgramMemorySize() const override { return 0x00004000; }
  uint32_t getCoreDataAddressSpaceSize() const override { return 0x00100000; }
  uint32_t getAccumulatorCascadeSize() const override { return 512; }
  uint32_t getComputeTileLoadStoreBusWidth() const override { return 256; }
  uint32_t getComputeTileMaxVectorAlignBits() const override { return 256; }

  using AIETargetModel::getNumLocks;
  uint32_t getNumLocks(AIETileType tileType) const override {
    return tileType == AIETileType::MemTile ? 64 : 16;
  }

  uint32_t getMaxLockValue() const override { return 0x3F; }

  std::optional<uint32_t> getLocalLockAddress(uint32_t lockId,
                                              TileID tile) const override;

  uint32_t getNumBDs(AIETileType tileType) const override {
    return tileType == AIETileType::MemTile ? 48 : 16;
  }
  uint32_t getBDMaxDims(AIETileType tileType) const override {
    // MemTile BDs support 4 ND dimensions; core and shim BDs support 3.
    return tileType == AIETileType::MemTile ? 4 : 3;
  }
  // The field limits read off the BD layout the lowerings pack through, the
  // shim's for tiles without one.
  const DmaBdLayout &getDmaBdLimits(AIETileType tileType) const {
    const DmaBdLayout *layout = getDmaBdLayout(tileType);
    return layout ? *layout : *getDmaBdLayout(AIETileType::ShimNOCTile);
  }
  uint64_t getDmaBdMaxLen(AIETileType tileType) const override {
    return getDmaBdLimits(tileType).bufferLength.mask();
  }
  uint32_t getDmaBdWrapBits(AIETileType tileType) const override {
    return getDmaBdLimits(tileType).d0Size.width;
  }
  uint32_t getDmaBdStepBits(AIETileType tileType) const override {
    return getDmaBdLimits(tileType).d0Stride.width;
  }
  uint32_t getDmaBdIterBits(AIETileType tileType) const override {
    return getDmaBdLimits(tileType).iterationSize.width;
  }

  /// Memtile: even channels use BDs 0-23, odd channels 24-47.
  uint32_t getBdPoolId(int col, int row, int channel,
                       DMAChannelDir dir) const override {
    return isMemTile(col, row) ? channel & 1 : 0;
  }
  uint32_t getBdPoolStartId(int col, int row, uint32_t poolId) const override {
    return isMemTile(col, row) && poolId == 1 ? 24 : 0;
  }
  uint32_t getNumBDsInPool(int col, int row, uint32_t poolId) const override {
    return isMemTile(col, row) ? 24 : getNumBDs(getTileType(col, row));
  }

  using AIETargetModel::getDmaBdLayout;
  const DmaBdLayout *getDmaBdLayout(AIETileType tileType) const override;

  uint64_t getDmaBdAddress(int col, int row, uint32_t bd_id, int channel,
                           AIE::DMAChannelDir direction) const override;

  uint32_t getDmaBdAddressOffset(int col, int row) const override;

  uint32_t getDmaControlAddress(int col, int row, int channel,
                                AIE::DMAChannelDir direction) const override;
  std::optional<uint32_t>
  getDmaStatusAddress(int col, int row, int channel,
                      AIE::DMAChannelDir direction) const override;
  // Task_Queue_Size, bits 22:20 of the DMA_{MM2S,S2MM}_Status_N register.
  uint32_t getDmaTaskQueueSizeMask() const override { return 0x7u << 20; }
  // Task_Queue_Size, Channel_Running (bit 19) and the four Stalled_* bits
  // (5:2): what aie-codegen's _XAieMl_DmaWaitForDone polls clear. aie-codegen's
  // pending count adds one to Task_Queue_Size for Channel_Running or a stall,
  // which is why the field alone does not cover the running task.
  uint32_t getDmaChannelIdleMask() const override {
    return getDmaTaskQueueSizeMask() | (1u << 19) | 0x3Cu;
  }

  uint32_t getMemTileSize() const override { return 0x00080000; }

  uint32_t getNumBanks(int col, int row) const override {
    return getTileType(col, row) == AIETileType::MemTile ? 8 : 4;
  }

  uint32_t getMaxChannelNumForAdjacentMemTile(int col, int row) const override {
    return 4;
  }

  uint32_t getNumDestSwitchboxConnections(int col, int row,
                                          WireBundle bundle) const override;
  uint32_t getNumSourceSwitchboxConnections(int col, int row,
                                            WireBundle bundle) const override;
  uint32_t getNumDestShimMuxConnections(int col, int row,
                                        WireBundle bundle) const override;
  uint32_t getNumSourceShimMuxConnections(int col, int row,
                                          WireBundle bundle) const override;
  bool isLegalTileConnection(int col, int row, WireBundle srcBundle,
                             int srcChan, WireBundle dstBundle,
                             int dstChan) const override;

  std::optional<uint32_t> getStreamSwitchPortIndex(int col, int row,
                                                   WireBundle bundle,
                                                   uint32_t port_num,
                                                   bool master) const override;

  uint32_t getColumnShift() const override { return 25; }
  uint32_t getRowShift() const override { return 20; }

  static bool classof(const AIETargetModel *model) {
    return model->getKind() >= TK_AIE2_VE2302 &&
           model->getKind() < TK_AIE2_Last;
  }

  std::vector<std::pair<uint32_t, uint32_t>>
  getShimBurstEncodingsAndLengths() const override;
};

// AIE2PS base model
class AIE2PSTargetModel : public AIE2TargetModel {
public:
  AIE2PSTargetModel(TargetModelKind k) : AIE2TargetModel(k) {
    // AIE2PS is an NPU but uses CERT ELF, not CDO/xclbin.
    addModelProperty(AIETargetModel::IsNPU);
  }

  AIEArch getTargetArch() const override { return AIEArch::AIE2ps; }
  // AIE2P/AIE2PS: a full-width (512-bit) vector access requires 512-bit
  // alignment, stricter than the 256-bit load/store bus. See aie_api's
  // vector_ldst_align for __AIE_ARCH__ 21/22.
  uint32_t getComputeTileMaxVectorAlignBits() const override { return 512; }

  uint32_t getNumControllersPerColumn() const override { return 1; }

  // AIE2PS supports 512B burst (same as AIE2P)
  std::vector<std::pair<uint32_t, uint32_t>>
  getShimBurstEncodingsAndLengths() const override {
    return {std::pair(0, 64), std::pair(1, 128), std::pair(2, 256),
            std::pair(3, 512)};
  }

  // TODO(aie2ps): AIE2PS changed block floating point from bfp16 to
  // MX9/MX6/MX4. isSupportedBlockFormat() currently returns false (inherited).
  // Override with correct MX format strings when ML kernels need it.

  uint64_t getDmaBdAddress(int col, int row, uint32_t bd_id, int channel,
                           AIE::DMAChannelDir direction) const override;
  uint32_t getDmaControlAddress(int col, int row, int channel,
                                AIE::DMAChannelDir direction) const override;
  std::optional<uint32_t>
  getDmaStatusAddress(int col, int row, int channel,
                      AIE::DMAChannelDir direction) const override;

  uint32_t getNumDestSwitchboxConnections(int col, int row,
                                          WireBundle bundle) const override;
  uint32_t getNumSourceSwitchboxConnections(int col, int row,
                                            WireBundle bundle) const override;
  std::optional<uint32_t> getStreamSwitchPortIndex(int col, int row,
                                                   WireBundle bundle,
                                                   uint32_t channel,
                                                   bool master) const override;

  static bool classof(const AIETargetModel *model) {
    return model->getKind() >= TK_AIE2PS_VE3858 &&
           model->getKind() < TK_AIE2PS_Last;
  }
};

// VE3858 target model (AIE2PS, xc2ve3858 on VEK385)
// 36 columns, 7 rows: 1 shim + 2 memtile + 4 core
class VE3858TargetModel : public AIE2PSTargetModel {
public:
  VE3858TargetModel() : AIE2PSTargetModel(TK_AIE2PS_VE3858) {}

  int columns() const override { return 36; }
  int rows() const override { return 7; }

  // AIE2PS Shim-South tiles (cols 1-23) have both NoC and PL.
  // Shim-Global (col 0) has NoC only. Modeling all as ShimNOC is a working
  // approximation for the CERT compilation path.
  AIETileType getTileType(int col, int row) const override {
    if (row == 0)
      return AIETileType::ShimNOCTile;
    if (row <= 2)
      return AIETileType::MemTile;
    return AIETileType::CoreTile;
  }

  uint32_t getNumMemTileRows() const override { return 2; }

  static bool classof(const AIETargetModel *model) {
    return model->getKind() == TK_AIE2PS_VE3858;
  }
};

class VC1902TargetModel : public AIE1TargetModel {
  llvm::SmallDenseSet<unsigned, 16> nocColumns = {
      2, 3, 6, 7, 10, 11, 18, 19, 26, 27, 34, 35, 42, 43, 46, 47};

public:
  VC1902TargetModel() : AIE1TargetModel(TK_AIE1_VC1902) {}

  uint32_t getAddressGenGranularity() const override { return 32; }

  int columns() const override { return 50; }

  int rows() const override { return 9; /* One Shim row and 8 Core rows. */ }

  AIETileType getTileType(int col, int row) const override {
    if (row == 0) {
      return nocColumns.contains(col) ? AIETileType::ShimNOCTile
                                      : AIETileType::ShimPLTile;
    }
    return AIETileType::CoreTile; // AIE1 has no MemTiles
  }

  static bool classof(const AIETargetModel *model) {
    return model->getKind() == TK_AIE1_VC1902;
  }
};

class VE2302TargetModel : public AIE2TargetModel {
  llvm::SmallDenseSet<unsigned, 8> nocColumns = {2, 3, 6, 7, 10, 11};

public:
  VE2302TargetModel() : AIE2TargetModel(TK_AIE2_VE2302) {}

  int columns() const override { return 17; }

  int rows() const override {
    return 4; /* One Shim row, 1 memtile rows, and 2 Core rows. */
  }

  AIETileType getTileType(int col, int row) const override {
    if (row == 0) {
      return nocColumns.contains(col) ? AIETileType::ShimNOCTile
                                      : AIETileType::ShimPLTile;
    }
    if (row == 1)
      return AIETileType::MemTile;
    return AIETileType::CoreTile;
  }

  uint32_t getNumMemTileRows() const override { return 1; }

  static bool classof(const AIETargetModel *model) {
    return model->getKind() == TK_AIE2_VE2302;
  }
};

class VE2802TargetModel : public AIE2TargetModel {
  llvm::SmallDenseSet<unsigned, 16> nocColumns = {2,  3,  6,  7,  14, 15,
                                                  22, 23, 30, 31, 34, 35};

public:
  VE2802TargetModel() : AIE2TargetModel(TK_AIE2_VE2802) {}

  int columns() const override { return 38; }

  int rows() const override {
    return 11; /* One Shim row, 2 memtile rows, and 8 Core rows. */
  }

  AIETileType getTileType(int col, int row) const override {
    if (row == 0) {
      return nocColumns.contains(col) ? AIETileType::ShimNOCTile
                                      : AIETileType::ShimPLTile;
    }
    if (row == 1 || row == 2)
      return AIETileType::MemTile;
    return AIETileType::CoreTile;
  }

  uint32_t getNumMemTileRows() const override { return 2; }

  static bool classof(const AIETargetModel *model) {
    return model->getKind() == TK_AIE2_VE2802;
  }
};

class BaseNPU1TargetModel : public AIE2TargetModel {
public:
  BaseNPU1TargetModel(TargetModelKind k) : AIE2TargetModel(k) {
    addModelProperty(AIETargetModel::IsNPU);
  }

  int rows() const override {
    return 6; /* 1 Shim row, 1 memtile row, and 4 Core rows. */
  }

  int physicalColumns() const override { return 4; }

  uint32_t getNumMemTileRows() const override { return 1; }

  uint32_t getNumControllers() const override { return 1; }

  static bool classof(const AIETargetModel *model) {
    return model->getKind() >= TK_AIE2_NPU1_1Col &&
           model->getKind() < TK_AIE2_NPU1_Last;
  }
};

// A sub-portion of the Phoenix NPU
class VirtualizedNPU1TargetModel : public BaseNPU1TargetModel {
  int cols;

public:
  VirtualizedNPU1TargetModel(int _cols)
      : BaseNPU1TargetModel(static_cast<TargetModelKind>(
            static_cast<std::underlying_type_t<TargetModelKind>>(
                TK_AIE2_NPU1_1Col) +
            _cols - 1)),
        cols(_cols) {
    // Device properties initialization
    addModelProperty(AIETargetModel::IsVirtualized);
  }

  int columns() const override { return cols; }

  AIETileType getTileType(int col, int row) const override {
    if (row == 0)
      return AIETileType::ShimNOCTile; // NPU1 has no ShimPL tiles
    if (row == 1)
      return AIETileType::MemTile;
    return AIETileType::CoreTile;
  }

  static bool classof(const AIETargetModel *model) {
    return model->getKind() >= TK_AIE2_NPU1_1Col &&
           model->getKind() < TK_AIE2_NPU1_Last;
  }
};

class BaseNPU2TargetModel : public AIE2TargetModel {
public:
  BaseNPU2TargetModel(TargetModelKind k) : AIE2TargetModel(k) {
    addModelProperty(AIETargetModel::IsNPU);
  }

  AIEArch getTargetArch() const override;
  // AIE2P/AIE2PS: a full-width (512-bit) vector access requires 512-bit
  // alignment, stricter than the 256-bit load/store bus. See aie_api's
  // vector_ldst_align for __AIE_ARCH__ 21/22.
  uint32_t getComputeTileMaxVectorAlignBits() const override { return 512; }

  int rows() const override {
    return 6; /* 1 Shim row, 1 memtile row, and 4 Core rows. */
  }

  int physicalColumns() const override { return 8; }

  AIETileType getTileType(int col, int row) const override {
    if (row == 0)
      return AIETileType::ShimNOCTile;
    if (row == 1)
      return AIETileType::MemTile;
    return AIETileType::CoreTile;
  }

  uint32_t getNumMemTileRows() const override { return 1; }

  std::vector<std::pair<uint32_t, uint32_t>>
  getShimBurstEncodingsAndLengths() const override;

  bool isSupportedBlockFormat(std::string const &format) const override;

  bool isMemTilePadValueSupported() const override { return true; }

  uint32_t getNumControllers() const override { return 1; }

  static bool classof(const AIETargetModel *model) {
    return model->getKind() >= TK_AIE2_NPU2 &&
           model->getKind() < TK_AIE2_NPU2_Last;
  }
};

// The full Strix NPU
class NPU2TargetModel : public BaseNPU2TargetModel {
public:
  NPU2TargetModel() : BaseNPU2TargetModel(TK_AIE2_NPU2) {}

  int columns() const override { return 8; }

  static bool classof(const AIETargetModel *model) {
    return model->getKind() == TK_AIE2_NPU2;
  }
};

// A sub-portion of the Strix NPU
class VirtualizedNPU2TargetModel : public BaseNPU2TargetModel {
  int cols;

public:
  VirtualizedNPU2TargetModel(int _cols)
      : BaseNPU2TargetModel(static_cast<TargetModelKind>(
            static_cast<std::underlying_type_t<TargetModelKind>>(TK_AIE2_NPU2) +
            _cols)),
        cols(_cols) {
    // Device properties initialization
    addModelProperty(AIETargetModel::IsVirtualized);
  }

  int columns() const override { return cols; }

  static bool classof(const AIETargetModel *model) {
    return model->getKind() >= TK_AIE2_NPU2_1Col &&
           model->getKind() < TK_AIE2_NPU2_Last;
  }
};

/// AIE4 (npu3) base model. Reports "unsupported" where the API cannot yet
/// describe AIE4 rather than an AIE2-shaped answer.
class AIE4TargetModel : public AIETargetModel {
protected:
  std::unique_ptr<RegisterDatabase> loadRegisterDatabase() const override;

public:
  AIE4TargetModel(TargetModelKind k) : AIETargetModel(k) {
    addModelProperty(AIETargetModel::UsesSemaphoreLocks);
    addModelProperty(AIETargetModel::UsesMultiDimensionalBDs);
    addModelProperty(AIETargetModel::UsesBDIteration);
    addModelProperty(AIETargetModel::SupportsOutOfOrderDMA);
    addModelProperty(AIETargetModel::SupportsControlPackets);
    addModelProperty(AIETargetModel::SupportsOneSidedBdLocks);
  }

  AIEArch getTargetArch() const override;

  llvm::ArrayRef<std::pair<int, int>> getCascadeSteps() const override {
    static constexpr std::pair<int, int> steps[] = {{0, -1}, {1, 0}};
    return steps;
  }

  uint32_t getAddressGenGranularity() const override { return 32; }

  uint32_t getNumSlaveSlots() const override { return 4; }
  uint32_t getNumArbiters() const override { return 6; }
  uint32_t getNumMselsPerArbiter() const override { return 4; }
  uint32_t getMaxPacketId() const override { return 31; }
  /// 4-bit index into the receiving channel's 16-BD bank.
  uint32_t getMaxOutOfOrderId() const override { return 15; }
  uint32_t getMaxRepeatCount() const override { return 4095; }
  uint32_t getDmaTaskQueueDepth() const override { return 16; }
  /// The shim ControlMM2S channel's queue holds 8 tasks.
  uint32_t getDmaTaskQueueDepth(int col, int row, int channel,
                                DMAChannelDir direction) const override {
    if (direction == DMAChannelDir::ControlMM2S)
      return 8;
    return AIETargetModel::getDmaTaskQueueDepth(col, row, channel, direction);
  }
  /// Core-issued task pushes are not lowered for AIE4 cores.
  bool hasCoreIssuedDmaTasks() const override { return false; }

  uint32_t getNumControllersPerColumn() const override { return 2; }

  /// A core reaches only its own data memory, through the east window.
  std::optional<TileID> getMemWest(TileID) const override {
    return std::nullopt;
  }
  std::optional<TileID> getMemEast(TileID src) const override;
  std::optional<TileID> getMemNorth(TileID) const override {
    return std::nullopt;
  }
  std::optional<TileID> getMemSouth(TileID) const override {
    return std::nullopt;
  }

  bool isMemWest(int srcCol, int srcRow, int dstCol, int dstRow) const override;
  bool isMemEast(int srcCol, int srcRow, int dstCol, int dstRow) const override;
  bool isMemNorth(int srcCol, int srcRow, int dstCol,
                  int dstRow) const override;
  bool isMemSouth(int srcCol, int srcRow, int dstCol,
                  int dstRow) const override;

  bool isLegalMemAffinity(int coreCol, int coreRow, int memCol,
                          int memRow) const override;

  uint32_t getMemInternalBaseAddress(TileID src) const override {
    return getMemEastBaseAddress();
  }
  uint32_t getMemSouthBaseAddress() const override { return 0x00080000; }
  uint32_t getMemWestBaseAddress() const override { return 0x000A0000; }
  uint32_t getMemNorthBaseAddress() const override { return 0x000C0000; }
  uint32_t getMemEastBaseAddress() const override { return 0x000E0000; }
  uint32_t getLocalMemorySize() const override { return 0x00020000; }
  uint32_t getProgramMemorySize() const override { return 0x00008000; }
  uint32_t getProgramMemoryTopReserve() const override { return 0x100; }
  uint32_t getCoreDataAddressSpaceSize() const override { return 0x00100000; }
  uint32_t getComputeTileLoadStoreBusWidth() const override { return 1024; }
  uint32_t getAccumulatorCascadeSize() const override { return 512; }

  using AIETargetModel::getNumLocks;
  uint32_t getNumLocks(AIETileType tileType) const override {
    if (tileType == AIETileType::MemTile)
      return 64;
    if (tileType == AIETileType::ShimNOCTile)
      return 32;
    return 16;
  }
  uint32_t getMaxLockValue() const override { return 0x3F; }
  std::optional<uint32_t> getLocalLockAddress(uint32_t lockId,
                                              TileID tile) const override;

  /// A memtile DMA reaches the locks and memory of the 15 memtiles within
  /// seven columns, westmost first; data windows start at 0xB00000.
  std::optional<uint32_t> getLockLocalBaseIndex(int localCol, int localRow,
                                                int lockCol,
                                                int lockRow) const override;
  std::optional<uint32_t> getMemLocalBaseAddress(int localCol, int localRow,
                                                 int memCol,
                                                 int memRow) const override;

  /// 16 ids per core tile or memtile channel pool; 32 across two shim banks.
  uint32_t getNumBDs(AIETileType tileType) const override {
    return tileType == AIETileType::ShimNOCTile ? 32 : 16;
  }
  /// Memtile: 16 BDs per each of 10 MM2S + 8 S2MM channels. Shim: 32 data,
  /// 8 per ControlMM2S channel and 4 for TraceS2MM.
  uint32_t getTotalNumBDs(AIETileType tileType) const override {
    if (tileType == AIETileType::MemTile)
      return 16 * (10 + 8);
    if (tileType == AIETileType::ShimNOCTile)
      return 32 + 2 * 8 + 4;
    return getNumBDs(tileType);
  }

  /// Shim: MM2S 0-1 and S2MM 0 use BDs 0-15, MM2S 2-3 and S2MM 1 BDs 16-31;
  /// ControlMM2S (8) and TraceS2MM (4) have private pools. Memtile: a private
  /// 16-BD pool per channel and direction.
  uint32_t getBdPoolId(int col, int row, int channel,
                       DMAChannelDir dir) const override;
  uint32_t getBdPoolStartId(int col, int row, uint32_t poolId) const override;
  uint32_t getNumBDsInPool(int col, int row, uint32_t poolId) const override;
  bool hasChannelLocalBdIds(int col, int row) const override {
    return isMemTile(col, row);
  }
  uint32_t getBDMaxDims(AIETileType tileType) const override {
    return tileType == AIETileType::CoreTile ? 3 : 4;
  }
  /// Core BDs are 6 words, memtile 11, shim 9. Steps are unbiased and there is
  /// no d0 step. Control/trace BDs are shim BDs without dimensions or locks.
  using AIETargetModel::getDmaBdLayout;
  const DmaBdLayout *getDmaBdLayout(AIETileType tileType) const override;
  const DmaBdLayout *getDmaBdLayout(AIETileType tileType,
                                    DMAChannelDir direction) const override;
  /// Field limits from the BD layout; the shim's for tiles without one.
  const DmaBdLayout &getDmaBdLimits(AIETileType tileType) const {
    const DmaBdLayout *layout = getDmaBdLayout(tileType);
    return layout ? *layout : *getDmaBdLayout(AIETileType::ShimNOCTile);
  }
  uint64_t getDmaBdMaxLen(AIETileType tileType) const override {
    return getDmaBdLimits(tileType).bufferLength.mask();
  }
  uint32_t getDmaBdWrapBits(AIETileType tileType) const override {
    return getDmaBdLimits(tileType).d0Size.width;
  }
  uint32_t getDmaBdStepBits(AIETileType tileType) const override {
    return getDmaBdLimits(tileType).d1Stride.width;
  }
  uint32_t getDmaBdIterBits(AIETileType tileType) const override {
    return getDmaBdLimits(tileType).iterationSize.width;
  }

  /// Shim data BDs need no channel; control, trace and memtile BDs do (fatal
  /// error without one).
  uint64_t getDmaBdAddress(int col, int row, uint32_t bd_id, int channel,
                           AIE::DMAChannelDir direction) const override;
  uint32_t getDmaBdAddressOffset(int col, int row) const override;
  uint32_t getDmaControlAddress(int col, int row, int channel,
                                AIE::DMAChannelDir direction) const override;
  /// Memtile S2MM 0-7 are actors 0-7; shim ControlMM2S 0/1 are 16/17 and
  /// TraceS2MM is 1. Others number as on earlier targets.
  std::optional<uint32_t> getDmaTctActorId(int col, int row,
                                           AIE::DMAChannelDir dir,
                                           uint32_t channel) const override;

  uint32_t getMemTileSize() const override { return 0x00300000; }
  uint32_t getNumBanks(int col, int row) const override {
    return isMemTile(col, row) ? 24 : 4;
  }
  uint32_t getMaxChannelNumForAdjacentMemTile(int col, int row) const override {
    return 10;
  }

  uint32_t getNumDestSwitchboxConnections(int col, int row,
                                          WireBundle bundle) const override;
  uint32_t getNumSourceSwitchboxConnections(int col, int row,
                                            WireBundle bundle) const override;
  uint32_t getNumDestShimMuxConnections(int col, int row,
                                        WireBundle bundle) const override;
  uint32_t getNumSourceShimMuxConnections(int col, int row,
                                          WireBundle bundle) const override;
  bool hasShimMux(int col, int row) const override { return false; }
  bool isLegalTileConnection(int col, int row, WireBundle srcBundle,
                             int srcChan, WireBundle dstBundle,
                             int dstChan) const override;

  /// Not modelled yet.
  std::optional<uint32_t> getStreamSwitchPortIndex(int col, int row,
                                                   WireBundle bundle,
                                                   uint32_t channel,
                                                   bool master) const override {
    return std::nullopt;
  }

  uint32_t getColumnShift() const override { return 25; }
  uint32_t getRowShift() const override { return 20; }

  std::vector<std::pair<uint32_t, uint32_t>>
  getShimBurstEncodingsAndLengths() const override;
  /// AxCACHE 0 is the hardware-proven value on AIE4.
  uint32_t getDefaultAxCache() const override { return 0; }

  /// 21-bit tile-relative word address, up to 16 words, no parity.
  ControlPacketLayout getControlPacketLayout() const override;

  /// A memtile spans five address rows (registers, then 4 MiB of data), so
  /// memtile row m starts at address row 5m-4 and core row r at r + 4 * the
  /// number of memtile rows.
  uint32_t getTileAddress(int col, int row) const override;
  uint32_t getRowFromAddress(uint32_t address) const override;
  /// A memtile's data memory starts 1 MiB into its window.
  uint32_t getDataMemoryOffset(int col, int row) const override;

  static bool classof(const AIETargetModel *model) {
    return model->getKind() >= TK_AIE4_NPU3 && model->getKind() < TK_AIE4_Last;
  }
};

class BaseNPU3TargetModel : public AIE4TargetModel {
public:
  BaseNPU3TargetModel(TargetModelKind k) : AIE4TargetModel(k) {
    addModelProperty(AIETargetModel::IsNPU);
  }

  int rows() const override {
    return 6; /* 1 Shim row, 1 memtile row, and 4 Core rows. */
  }

  AIETileType getTileType(int col, int row) const override {
    if (row == 0)
      return AIETileType::ShimNOCTile;
    if (row <= static_cast<int>(getNumMemTileRows()))
      return AIETileType::MemTile;
    return AIETileType::CoreTile;
  }

  uint32_t getNumMemTileRows() const override { return 1; }

  static bool classof(const AIETargetModel *model) {
    return model->getKind() >= TK_AIE4_NPU3 &&
           model->getKind() < TK_AIE4_NPU3_Last;
  }
};

// The full npu3 array.
class NPU3TargetModel : public BaseNPU3TargetModel {
public:
  NPU3TargetModel() : BaseNPU3TargetModel(TK_AIE4_NPU3) {}

  int columns() const override { return 3; }

  static bool classof(const AIETargetModel *model) {
    return model->getKind() == TK_AIE4_NPU3;
  }
};

// A sub-portion of the npu3 array.
class VirtualizedNPU3TargetModel : public BaseNPU3TargetModel {
  int cols;

public:
  VirtualizedNPU3TargetModel(int _cols)
      : BaseNPU3TargetModel(static_cast<TargetModelKind>(
            static_cast<std::underlying_type_t<TargetModelKind>>(TK_AIE4_NPU3) +
            _cols)),
        cols(_cols) {
    addModelProperty(AIETargetModel::IsVirtualized);
  }

  int columns() const override { return cols; }

  static bool classof(const AIETargetModel *model) {
    return model->getKind() >= TK_AIE4_NPU3_1Col &&
           model->getKind() < TK_AIE4_NPU3_Last;
  }
};

/// \brief Device generation ID written into the TXN header
/// (aie_runtime::TxnDeviceInfo::devGen). Both the static binary emitter and the
/// generated-C++ builder read it from here, so a new device family is one edit.
inline uint8_t txnDeviceGen(const AIETargetModel &tm) {
  if (llvm::isa<AIE4TargetModel>(tm))
    return 42; // XAIE_DEV_GEN_AIE4
  return llvm::isa<BaseNPU2TargetModel>(tm) ? 4 : 3;
}

} // namespace xilinx::AIE

namespace llvm {
template <>
struct DenseMapInfo<xilinx::AIE::TileID> {
  using FirstInfo = DenseMapInfo<int>;
  using SecondInfo = DenseMapInfo<int>;

  static unsigned getHashValue(const xilinx::AIE::TileID &t) {
    return detail::combineHashValue(FirstInfo::getHashValue(t.col),
                                    SecondInfo::getHashValue(t.row));
  }

  static bool isEqual(const xilinx::AIE::TileID &lhs,
                      const xilinx::AIE::TileID &rhs) {
    return lhs == rhs;
  }
};
} // namespace llvm

template <>
struct std::hash<xilinx::AIE::TileID> {
  std::size_t operator()(const xilinx::AIE::TileID &s) const noexcept {
    std::size_t h1 = std::hash<int>{}(s.col);
    std::size_t h2 = std::hash<int>{}(s.row);
    return h1 ^ (h2 << 1);
  }
};

#endif
