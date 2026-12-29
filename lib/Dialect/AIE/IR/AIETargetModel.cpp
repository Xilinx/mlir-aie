//===- AIETargetModel.cpp ---------------------------------------*- C++ -*-===//
//
// Copyright (C) 2019-2022 Xilinx, Inc.
// Copyright (C) 2023 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "aie/Dialect/AIE/IR/AIETargetModel.h"
#include "aie/Dialect/AIE/Util/AIERegisterDatabase.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/ErrorHandling.h"
#include <cstdint>
#include <utility>

using namespace llvm;

namespace xilinx {
namespace AIE {

namespace {

std::string getModuleForTile(const AIETargetModel &model, TileID tile,
                             bool isMem) {
  if (model.isShimNOCorPLTile(tile.col, tile.row))
    return "shim";
  if (model.isMemTile(tile.col, tile.row))
    return "memory_tile";
  return isMem ? std::string("memory") : std::string("core");
}

// Get module name for event lookups (events database uses different names)
std::string getModuleForTileEvents(const AIETargetModel &model, TileID tile,
                                   bool isMem) {
  if (model.isShimNOCorPLTile(tile.col, tile.row))
    return "pl"; // Events database uses "pl" for shim tiles
  if (model.isMemTile(tile.col, tile.row))
    return "mem_tile"; // Events database uses "mem_tile" instead of
                       // "memory_tile"
  // AIE4 compute tiles number memory and DMA events in the core module.
  if (isMem && model.getTargetArch() == AIEArch::AIE4)
    return "core";
  return isMem ? std::string("memory") : std::string("core");
}

} // namespace

AIETargetModel::~AIETargetModel() = default;

// Base class implementations for register database

std::unique_ptr<RegisterDatabase> AIETargetModel::loadRegisterDatabase() const {
  // Default: no register database available
  return nullptr;
}

const RegisterDatabase *AIETargetModel::getRegisterDatabase() const {
  std::call_once(regDBInitFlag, [this]() { regDB = loadRegisterDatabase(); });
  return regDB.get();
}

const RegisterInfo *AIETargetModel::lookupRegister(llvm::StringRef name,
                                                   TileID tile,
                                                   bool isMem) const {
  const auto *db = getRegisterDatabase();
  if (!db)
    return nullptr;
  std::string module = getModuleForTile(*this, tile, isMem);
  const RegisterInfo *reg = db->lookupRegister(name, module);
  // AIE4 compute tiles keep both trace units and the timer in the core module.
  if (!reg && module == "memory" && getTargetArch() == AIEArch::AIE4)
    reg = db->lookupRegister(name, "core");
  return reg;
}

const RegisterInfo *
AIETargetModel::lookupRegisterByAddress(uint64_t address) const {
  const auto *db = getRegisterDatabase();
  if (!db || address > UINT32_MAX)
    return nullptr;
  TileID tile = getTileFromAddress(address);
  if (!isValidTile(tile))
    return nullptr;
  uint32_t offset = getLocalAddress(address);
  // An absolute address has no module selector: on a compute tile search the
  // memory module, then the core module. The offset tells same-named
  // registers of the two apart.
  std::string memModule = getModuleForTile(*this, tile, /*isMem=*/true);
  if (const RegisterInfo *reg = db->lookupRegisterByOffset(offset, memModule))
    return reg;
  std::string coreModule = getModuleForTile(*this, tile, /*isMem=*/false);
  if (coreModule == memModule)
    return nullptr;
  return db->lookupRegisterByOffset(offset, coreModule);
}

bool AIETargetModel::isOrdinaryWriteAddress(TileID tile,
                                            uint32_t offset) const {
  if ((offset & 3) || !isValidTile(tile) ||
      (getTargetArch() != AIEArch::AIE2 && getTargetArch() != AIEArch::AIE2p))
    return false;
  auto inRange = [offset](uint32_t base, uint32_t bytes) {
    return offset >= base && offset - base < bytes;
  };
  if (isCoreTile(tile.col, tile.row) &&
      inRange(0x20000, getProgramMemorySize()))
    return true;
  if ((isCoreTile(tile.col, tile.row) && inRange(0, getLocalMemorySize())) ||
      (isMemTile(tile.col, tile.row) && inRange(0, getMemTileSize())))
    return true;
  if (isCoreTile(tile.col, tile.row) || isMemTile(tile.col, tile.row) ||
      isShimNOCTile(tile.col, tile.row))
    if (const DmaBdLayout *layout = getDmaBdLayout(tile.col, tile.row))
      for (uint32_t descriptor = 0; descriptor < getNumBDs(tile.col, tile.row);
           ++descriptor)
        if (inRange(getDmaBdAddress(tile.col, tile.row, descriptor) &
                        ((1u << getRowShift()) - 1),
                    4 * layout->numWords))
          return true;
  const RegisterDatabase *database = getRegisterDatabase();
  const RegisterInfo *reg =
      database ? database->lookupRegisterByOffset(
                     offset, getModuleForTile(*this, tile, false))
               : nullptr;
  if (!reg && database)
    reg = database->lookupRegisterByOffset(offset,
                                           getModuleForTile(*this, tile, true));
  if (!reg)
    return false;
  llvm::StringRef name = reg->name;
  return name.starts_with("Stream_Switch_Master_Config_") ||
         name.starts_with("Stream_Switch_Slave_Config_") ||
         (name.starts_with("Stream_Switch_Slave_") && name.contains("_Slot")) ||
         (isShimNOCorPLTile(tile.col, tile.row) &&
          (name == "Mux_Config" || name == "Demux_Config"));
}

std::vector<const RegisterInfo *>
AIETargetModel::getStreamSwitchRegisters(TileID tile) const {
  const auto *db = getRegisterDatabase();
  if (!db)
    return {};
  std::vector<const RegisterInfo *> regs =
      db->getRegistersInModule(getModuleForTile(*this, tile, /*isMem=*/false));
  // Selected by name: the AIE4 database has no access types. Names are matched
  // case-insensitively, as register lookups are.
  llvm::erase_if(regs, [](const RegisterInfo *reg) {
    StringRef name = reg->name;
    return !name.starts_with_insensitive("Stream_Switch_") ||
           name.contains_insensitive("Parity") ||
           name.contains_insensitive("Event_Port_Selection");
  });
  return regs;
}

std::optional<uint32_t> AIETargetModel::lookupEvent(llvm::StringRef name,
                                                    TileID tile,
                                                    bool isMem) const {
  const auto *db = getRegisterDatabase();
  if (!db)
    return std::nullopt;
  return db->lookupEvent(name, getModuleForTileEvents(*this, tile, isMem));
}

std::optional<uint32_t>
AIETargetModel::encodeFieldValue(const BitFieldInfo &field,
                                 uint32_t value) const {
  const auto *db = getRegisterDatabase();
  if (!db)
    return std::nullopt;
  return db->encodeFieldValue(field, value);
}

std::optional<uint32_t>
AIETargetModel::getFieldMask(const BitFieldInfo &field) const {
  uint32_t width = field.getWidth();
  if (width == 0 || width > 32 || field.bit_end >= 32)
    return std::nullopt;

  uint64_t mask = (width == 32) ? 0xFFFFFFFFULL : ((1ULL << width) - 1ULL);
  mask <<= field.bit_start;
  if (mask > UINT32_MAX)
    return std::nullopt;

  return static_cast<uint32_t>(mask);
}

ControlPacketLayout AIETargetModel::getControlPacketLayout() const {
  ControlPacketLayout l;
  l.address = {0, 0, 20};
  l.beats = {0, 20, 2};
  l.opcode = {0, 22, 2};
  l.streamId = {0, 24, 5};
  l.oddParity = true;
  return l;
}

DenseMap<TileID, int>
AIETargetModel::getTileToControllerIdMap(bool columnWiseUniqueIDs) const {
  if (rows() <= 6) {
    // Controller id combinations chosen to avoid packet flow deadlock due to
    // single-level LUT bit-masking on packet header. Shim tile ids are < 16
    // because the TCT actor id field is only 4 bits.
    SmallVector<SmallVector<int>> validTileIds = {{15, 26, 27, 29, 30, 31},
                                                  {14, 21, 22, 23, 24, 25},
                                                  {13, 11, 17, 18, 19, 20},
                                                  {12, 28, 7, 8, 9, 10}};
    if (!columnWiseUniqueIDs && columns() > (int)validTileIds.size())
      llvm::report_fatal_error(
          "Device has " + llvm::Twine(columns()) + " columns but only " +
          llvm::Twine(validTileIds.size()) +
          " globally-unique controller ID sets are defined; "
          "use column-wise unique IDs mode.");
    DenseMap<TileID, int> tileIDMap;
    for (int col = 0; col < columns(); col++) {
      for (int row = 0; row < rows(); row++) {
        if (columnWiseUniqueIDs)
          tileIDMap[{col, row}] = validTileIds[0][row];
        else
          tileIDMap[{col, row}] = validTileIds[col][row];
      }
    }
    return tileIDMap;
  }

  // Devices with more than 6 rows use sequential assignment.
  if (!columnWiseUniqueIDs)
    llvm::reportFatalInternalError(
        "column-wise unique IDs are required on devices with more than 6 rows");
  DenseMap<TileID, int> tileIDMap;
  int unusedPacketIdFrom = 0;
  for (int col = 0; col < columns(); col++) {
    if (columnWiseUniqueIDs)
      unusedPacketIdFrom = 0;
    for (int row = 0; row < rows(); row++)
      tileIDMap[{col, row}] = unusedPacketIdFrom++;
  }
  return tileIDMap;
}

std::optional<uint32_t> AIETargetModel::resolvePortValue(llvm::StringRef value,
                                                         TileID tile,
                                                         bool master) const {
  auto colonPos = value.find(':');
  if (colonPos == StringRef::npos)
    return std::nullopt;

  StringRef portName = value.substr(0, colonPos);
  StringRef channelStr = value.substr(colonPos + 1);

  int channel;
  if (channelStr.getAsInteger(10, channel) || channel < 0)
    return std::nullopt;

  WireBundle bundle;
  if (portName.equals_insensitive("north")) {
    bundle = WireBundle::North;
  } else if (portName.equals_insensitive("south")) {
    bundle = WireBundle::South;
  } else if (portName.equals_insensitive("east")) {
    bundle = WireBundle::East;
  } else if (portName.equals_insensitive("west")) {
    bundle = WireBundle::West;
  } else if (portName.equals_insensitive("dma")) {
    bundle = WireBundle::DMA;
  } else if (portName.equals_insensitive("fifo")) {
    bundle = WireBundle::FIFO;
  } else if (portName.equals_insensitive("core")) {
    bundle = WireBundle::Core;
  } else if (portName.equals_insensitive("ctrl")) {
    bundle = WireBundle::TileControl;
  } else {
    return std::nullopt;
  }

  return getStreamSwitchPortIndex(tile.col, tile.row, bundle,
                                  static_cast<uint32_t>(channel), master);
}

///
/// AIE1 TargetModel
///

AIEArch AIE1TargetModel::getTargetArch() const { return AIEArch::AIE1; }

// Return the tile ID of the memory to the west of the given tile, if it exists.
std::optional<TileID> AIE1TargetModel::getMemWest(TileID src) const {
  bool isEvenRow = ((src.row % 2) == 0);
  std::optional<TileID> ret;
  if (isEvenRow)
    ret = src;
  else
    ret = {src.col - 1, src.row};
  if (!isValidTile(*ret))
    ret.reset();
  return ret;
}

// Return the tile ID of the memory to the west of the given tile, if it exists.
std::optional<TileID> AIE1TargetModel::getMemEast(TileID src) const {
  bool isEvenRow = (src.row % 2) == 0;
  std::optional<TileID> ret;
  if (isEvenRow)
    ret = {src.col + 1, src.row};
  else
    ret = src;
  if (!isValidTile(*ret))
    ret.reset();
  return ret;
}

// Return the tile ID of the memory to the west of the given tile, if it exists.
std::optional<TileID> AIE1TargetModel::getMemNorth(TileID src) const {
  std::optional<TileID> ret({src.col, src.row + 1});
  if (!isValidTile(*ret))
    ret.reset();
  return ret;
}

std::optional<TileID> AIE1TargetModel::getMemSouth(TileID src) const {
  std::optional<TileID> ret({src.col, src.row - 1});
  // The first row doesn't have a tile memory south
  if (!isValidTile(*ret) || ret->row == 0)
    ret.reset();
  return ret;
}

bool AIE1TargetModel::isMemWest(int srcCol, int srcRow, int dstCol,
                                int dstRow) const {
  bool IsEvenRow = (srcRow % 2) == 0;
  return (IsEvenRow && isInternal(srcCol, srcRow, dstCol, dstRow)) ||
         (!IsEvenRow && isWest(srcCol, srcRow, dstCol, dstRow));
}

bool AIE1TargetModel::isMemEast(int srcCol, int srcRow, int dstCol,
                                int dstRow) const {
  bool IsEvenRow = (srcRow % 2) == 0;
  return (!IsEvenRow && isInternal(srcCol, srcRow, dstCol, dstRow)) ||
         (IsEvenRow && isEast(srcCol, srcRow, dstCol, dstRow));
}

bool AIE1TargetModel::isMemNorth(int srcCol, int srcRow, int dstCol,
                                 int dstRow) const {
  return isNorth(srcCol, srcRow, dstCol, dstRow);
}

bool AIE1TargetModel::isMemSouth(int srcCol, int srcRow, int dstCol,
                                 int dstRow) const {
  return isSouth(srcCol, srcRow, dstCol, dstRow);
}

bool AIE1TargetModel::isLegalMemAffinity(int coreCol, int coreRow, int memCol,
                                         int memRow) const {
  bool IsEvenRow = ((coreRow % 2) == 0);

  bool IsMemWest = (isWest(coreCol, coreRow, memCol, memRow) && !IsEvenRow) ||
                   (isInternal(coreCol, coreRow, memCol, memRow) && IsEvenRow);

  bool IsMemEast = (isEast(coreCol, coreRow, memCol, memRow) && IsEvenRow) ||
                   (isInternal(coreCol, coreRow, memCol, memRow) && !IsEvenRow);

  bool IsMemNorth = isNorth(coreCol, coreRow, memCol, memRow);
  bool IsMemSouth = isSouth(coreCol, coreRow, memCol, memRow);

  return IsMemSouth || IsMemNorth || IsMemWest || IsMemEast;
}

uint64_t AIE1TargetModel::getDmaBdAddress(int col, int row, uint32_t bd_id,
                                          int channel,
                                          AIE::DMAChannelDir direction) const {
  uint32_t offset = 0;
  if (isShimNOCTile(col, row)) {
    offset = 0x0001D000 + (bd_id * 0x14);
  } else if (isCoreTile(col, row)) {
    offset = 0x0001D000 + (bd_id * 0x20);
  } else {
    llvm_unreachable(
        "AIE1TargetModel::getDmaBdAddress called for non-DMA tile");
  }
  return getTileAddress(col, row) | offset;
}

uint32_t AIE1TargetModel::getDmaBdAddressOffset(int col, int row) const {
  if (isShimNOCTile(col, row) || isCoreTile(col, row)) {
    return 0;
  }
  llvm_unreachable(
      "AIE1TargetModel::getDmaBdAddressOffset called for non-DMA tile");
}

uint32_t
AIE1TargetModel::getDmaControlAddress(int col, int row, int channel,
                                      AIE::DMAChannelDir direction) const {
  uint32_t offset = 0;
  if (isShimNOCTile(col, row))
    offset = 0x0001D140 + (channel * 0x8);
  else if (isCoreTile(col, row))
    offset = 0x0001DE00 + (channel * 0x8);
  else
    llvm_unreachable(
        "AIE1TargetModel::getDmaControlAddress called for non-DMA tile");

  if (direction == AIE::DMAChannelDir::MM2S)
    offset += 010;

  return getTileAddress(col, row) | offset;
}

uint32_t
AIE1TargetModel::getNumDestSwitchboxConnections(int col, int row,
                                                WireBundle bundle) const {
  if (isShimNOCTile(col, row) || isShimPLTile(col, row))
    switch (bundle) {
    case WireBundle::FIFO:
      return 2;
    case WireBundle::North:
      return 6;
    case WireBundle::West: {
      if (col == 0)
        return 0;
      return 4;
    }
    case WireBundle::South:
      return 6;
    case WireBundle::East: {
      if (col == columns() - 1)
        return 0;
      return 4;
    }
    case WireBundle::TileControl:
      return isShimNOCTile(col, row) ? 1 : 0;
    default:
      return 0;
    }

  switch (bundle) {
  case WireBundle::Core:
  case WireBundle::DMA:
  case WireBundle::FIFO:
    return 2;
  case WireBundle::North: {
    if (row == rows() - 1)
      return 0;
    return 6;
  }
  case WireBundle::West: {
    if (col == 0)
      return 0;
    return 4;
  }
  case WireBundle::South:
    return 4;
  case WireBundle::East: {
    if (col == columns() - 1)
      return 0;
    return 4;
  }
  case WireBundle::TileControl:
    return 1;
  default:
    return 0;
  }
}

uint32_t
AIE1TargetModel::getNumSourceSwitchboxConnections(int col, int row,
                                                  WireBundle bundle) const {
  if (isShimNOCTile(col, row) || isShimPLTile(col, row))
    switch (bundle) {
    case WireBundle::FIFO:
      return 2;
    case WireBundle::North:
      return 4;
    case WireBundle::West: {
      if (col == 0)
        return 0;
      return 4;
    }
    case WireBundle::South:
      return 8;
    case WireBundle::East: {
      if (col == columns() - 1)
        return 0;
      return 4;
    }
    case WireBundle::Trace:
      return 1;
    case WireBundle::TileControl:
      return isShimNOCTile(col, row) ? 1 : 0;
    default:
      return 0;
    }

  switch (bundle) {
  case WireBundle::Core:
  case WireBundle::DMA:
  case WireBundle::FIFO:
    return 2;
  case WireBundle::North: {
    if (row == rows() - 1)
      return 0;
    return 4;
  }
  case WireBundle::West: {
    if (col == 0)
      return 0;
    return 4;
  }
  case WireBundle::South:
    return 6;
  case WireBundle::East: {
    if (col == columns() - 1)
      return 0;
    return 4;
  }
  case WireBundle::Trace:
    return 2;
  case WireBundle::TileControl:
    return 1;
  default:
    return 0;
  }
}
uint32_t
AIE1TargetModel::getNumDestShimMuxConnections(int col, int row,
                                              WireBundle bundle) const {
  if (isShimNOCorPLTile(col, row))
    switch (bundle) {
    case WireBundle::DMA:
      return 2;
    case WireBundle::NOC:
      return 4;
    case WireBundle::PLIO:
      return 6;
    case WireBundle::South:
      return 8; // Connection to the south port of the stream switch
    default:
      return 0;
    }
  return 0;
}
uint32_t
AIE1TargetModel::getNumSourceShimMuxConnections(int col, int row,
                                                WireBundle bundle) const {
  if (isShimNOCorPLTile(col, row))
    switch (bundle) {
    case WireBundle::DMA:
      return 2;
    case WireBundle::NOC:
      return 4;
    case WireBundle::PLIO:
      return 8;
    case WireBundle::South:
      return 6; // Connection to the south port of the stream switch
    default:
      return 0;
    }
  return 0;
}

bool AIE1TargetModel::isLegalTileConnection(int col, int row,
                                            WireBundle srcBundle, int srcChan,
                                            WireBundle dstBundle,
                                            int dstChan) const {
  // Check Channel Id within the range
  if (srcChan >= int(getNumSourceSwitchboxConnections(col, row, srcBundle)))
    return false;
  if (dstChan >= int(getNumDestSwitchboxConnections(col, row, dstBundle)))
    return false;

  // Memtile
  if (isMemTile(col, row)) {
    return false;
  }
  // Shimtile and Coretile currently share this trace-routing constraint;
  // flagged by bugprone-branch-clone -- unconfirmed whether that's
  // deliberate or a copy-paste that should differ per tile kind, needs
  // hardware-team confirmation before changing.
  // NOLINTBEGIN(bugprone-branch-clone)
  if (isShimNOCorPLTile(col, row)) {
    if (srcBundle == WireBundle::Trace)
      return dstBundle == WireBundle::South;
    return true;
  }
  // Coretile
  if (isCoreTile(col, row)) {
    if (srcBundle == WireBundle::Trace)
      return dstBundle == WireBundle::South;
    return true;
  }
  // NOLINTEND(bugprone-branch-clone)
  return false;
}

std::vector<std::pair<uint32_t, uint32_t>>
AIE1TargetModel::getShimBurstEncodingsAndLengths() const {
  return {std::pair(0, 64), std::pair(1, 128), std::pair(2, 256)};
}

std::optional<uint32_t>
AIE1TargetModel::getLocalLockAddress(uint32_t lockId, TileID tile) const {
  // This function is currently not supported for AIE1.
  // In order to be implemented for this target model, the interface
  // would need to change given the different way locks are written to in AIE1.
  return std::nullopt;
}

namespace {
namespace aie1_port_id {
namespace core {

// Slave port offset/size constants
static constexpr uint32_t S_CORE_OFFSET = 0;
static constexpr uint32_t S_CORE_SIZE = 2;
static constexpr uint32_t S_CTRL_OFFSET = 4;
static constexpr uint32_t S_CTRL_SIZE = 1;
static constexpr uint32_t S_DMA_OFFSET = 2;
static constexpr uint32_t S_DMA_SIZE = 2;
static constexpr uint32_t S_EAST_OFFSET = 21;
static constexpr uint32_t S_EAST_SIZE = 4;
static constexpr uint32_t S_FIFO_OFFSET = 5;
static constexpr uint32_t S_FIFO_SIZE = 2;
static constexpr uint32_t S_NORTH_OFFSET = 17;
static constexpr uint32_t S_NORTH_SIZE = 4;
static constexpr uint32_t S_SOUTH_OFFSET = 7;
static constexpr uint32_t S_SOUTH_SIZE = 6;
static constexpr uint32_t S_TRACE_OFFSET = 25;
static constexpr uint32_t S_TRACE_SIZE = 2;
static constexpr uint32_t S_WEST_OFFSET = 13;
static constexpr uint32_t S_WEST_SIZE = 4;

// Master port offset/size constants
static constexpr uint32_t M_CORE_OFFSET = 0;
static constexpr uint32_t M_CORE_SIZE = 2;
static constexpr uint32_t M_CTRL_OFFSET = 4;
static constexpr uint32_t M_CTRL_SIZE = 1;
static constexpr uint32_t M_DMA_OFFSET = 2;
static constexpr uint32_t M_DMA_SIZE = 2;
static constexpr uint32_t M_EAST_OFFSET = 21;
static constexpr uint32_t M_EAST_SIZE = 4;
static constexpr uint32_t M_FIFO_OFFSET = 5;
static constexpr uint32_t M_FIFO_SIZE = 2;
static constexpr uint32_t M_NORTH_OFFSET = 15;
static constexpr uint32_t M_NORTH_SIZE = 6;
static constexpr uint32_t M_SOUTH_OFFSET = 7;
static constexpr uint32_t M_SOUTH_SIZE = 4;
static constexpr uint32_t M_WEST_OFFSET = 11;
static constexpr uint32_t M_WEST_SIZE = 4;

} // namespace core

namespace shim {

// Slave port offset/size constants
static constexpr uint32_t S_CTRL_OFFSET = 0;
static constexpr uint32_t S_CTRL_SIZE = 1;
static constexpr uint32_t S_EAST_OFFSET = 19;
static constexpr uint32_t S_EAST_SIZE = 4;
static constexpr uint32_t S_FIFO_OFFSET = 1;
static constexpr uint32_t S_FIFO_SIZE = 2;
static constexpr uint32_t S_NORTH_OFFSET = 15;
static constexpr uint32_t S_NORTH_SIZE = 4;
static constexpr uint32_t S_SOUTH_OFFSET = 3;
static constexpr uint32_t S_SOUTH_SIZE = 8;
static constexpr uint32_t S_TRACE_OFFSET = 23;
static constexpr uint32_t S_TRACE_SIZE = 1;
static constexpr uint32_t S_WEST_OFFSET = 11;
static constexpr uint32_t S_WEST_SIZE = 4;

// Master port offset/size constants
static constexpr uint32_t M_CTRL_OFFSET = 0;
static constexpr uint32_t M_CTRL_SIZE = 1;
static constexpr uint32_t M_EAST_OFFSET = 19;
static constexpr uint32_t M_EAST_SIZE = 4;
static constexpr uint32_t M_FIFO_OFFSET = 1;
static constexpr uint32_t M_FIFO_SIZE = 2;
static constexpr uint32_t M_NORTH_OFFSET = 13;
static constexpr uint32_t M_NORTH_SIZE = 6;
static constexpr uint32_t M_SOUTH_OFFSET = 3;
static constexpr uint32_t M_SOUTH_SIZE = 6;
static constexpr uint32_t M_WEST_OFFSET = 9;
static constexpr uint32_t M_WEST_SIZE = 4;

} // namespace shim
} // namespace aie1_port_id
} // anonymous namespace

std::optional<uint32_t> AIE1TargetModel::getStreamSwitchPortIndex(
    int col, int row, WireBundle bundle, uint32_t port_num, bool master) const {
  if (master) {
    if (isCoreTile(col, row)) {
      switch (bundle) {
      case WireBundle::Core:
        if (port_num >= aie1_port_id::core::M_CORE_SIZE)
          return std::nullopt;
        return aie1_port_id::core::M_CORE_OFFSET + port_num;
      case WireBundle::TileControl:
        if (port_num >= aie1_port_id::core::M_CTRL_SIZE)
          return std::nullopt;
        return aie1_port_id::core::M_CTRL_OFFSET + port_num;
      case WireBundle::DMA:
        if (port_num >= aie1_port_id::core::M_DMA_SIZE)
          return std::nullopt;
        return aie1_port_id::core::M_DMA_OFFSET + port_num;
      case WireBundle::East:
        if (port_num >= aie1_port_id::core::M_EAST_SIZE)
          return std::nullopt;
        return aie1_port_id::core::M_EAST_OFFSET + port_num;
      case WireBundle::FIFO:
        if (port_num >= aie1_port_id::core::M_FIFO_SIZE)
          return std::nullopt;
        return aie1_port_id::core::M_FIFO_OFFSET + port_num;
      case WireBundle::North:
        if (port_num >= aie1_port_id::core::M_NORTH_SIZE)
          return std::nullopt;
        return aie1_port_id::core::M_NORTH_OFFSET + port_num;
      case WireBundle::South:
        if (port_num >= aie1_port_id::core::M_SOUTH_SIZE)
          return std::nullopt;
        return aie1_port_id::core::M_SOUTH_OFFSET + port_num;
      case WireBundle::West:
        if (port_num >= aie1_port_id::core::M_WEST_SIZE)
          return std::nullopt;
        return aie1_port_id::core::M_WEST_OFFSET + port_num;
      default:
        return std::nullopt;
      }
    } else if (isShimNOCorPLTile(col, row)) {
      switch (bundle) {
      case WireBundle::TileControl:
        if (port_num >= aie1_port_id::shim::M_CTRL_SIZE)
          return std::nullopt;
        return aie1_port_id::shim::M_CTRL_OFFSET + port_num;
      case WireBundle::East:
        if (port_num >= aie1_port_id::shim::M_EAST_SIZE)
          return std::nullopt;
        return aie1_port_id::shim::M_EAST_OFFSET + port_num;
      case WireBundle::FIFO:
        if (port_num >= aie1_port_id::shim::M_FIFO_SIZE)
          return std::nullopt;
        return aie1_port_id::shim::M_FIFO_OFFSET + port_num;
      case WireBundle::North:
        if (port_num >= aie1_port_id::shim::M_NORTH_SIZE)
          return std::nullopt;
        return aie1_port_id::shim::M_NORTH_OFFSET + port_num;
      case WireBundle::South:
        if (port_num >= aie1_port_id::shim::M_SOUTH_SIZE)
          return std::nullopt;
        return aie1_port_id::shim::M_SOUTH_OFFSET + port_num;
      case WireBundle::West:
        if (port_num >= aie1_port_id::shim::M_WEST_SIZE)
          return std::nullopt;
        return aie1_port_id::shim::M_WEST_OFFSET + port_num;
      default:
        return std::nullopt;
      }
    } else {
      return std::nullopt;
    }
  } else {
    if (isCoreTile(col, row)) {
      switch (bundle) {
      case WireBundle::Core:
        if (port_num >= aie1_port_id::core::S_CORE_SIZE)
          return std::nullopt;
        return aie1_port_id::core::S_CORE_OFFSET + port_num;
      case WireBundle::TileControl:
        if (port_num >= aie1_port_id::core::S_CTRL_SIZE)
          return std::nullopt;
        return aie1_port_id::core::S_CTRL_OFFSET + port_num;
      case WireBundle::DMA:
        if (port_num >= aie1_port_id::core::S_DMA_SIZE)
          return std::nullopt;
        return aie1_port_id::core::S_DMA_OFFSET + port_num;
      case WireBundle::East:
        if (port_num >= aie1_port_id::core::S_EAST_SIZE)
          return std::nullopt;
        return aie1_port_id::core::S_EAST_OFFSET + port_num;
      case WireBundle::FIFO:
        if (port_num >= aie1_port_id::core::S_FIFO_SIZE)
          return std::nullopt;
        return aie1_port_id::core::S_FIFO_OFFSET + port_num;
      case WireBundle::North:
        if (port_num >= aie1_port_id::core::S_NORTH_SIZE)
          return std::nullopt;
        return aie1_port_id::core::S_NORTH_OFFSET + port_num;
      case WireBundle::South:
        if (port_num >= aie1_port_id::core::S_SOUTH_SIZE)
          return std::nullopt;
        return aie1_port_id::core::S_SOUTH_OFFSET + port_num;
      case WireBundle::Trace:
        if (port_num >= aie1_port_id::core::S_TRACE_SIZE)
          return std::nullopt;
        return aie1_port_id::core::S_TRACE_OFFSET + port_num;
      case WireBundle::West:
        if (port_num >= aie1_port_id::core::S_WEST_SIZE)
          return std::nullopt;
        return aie1_port_id::core::S_WEST_OFFSET + port_num;
      default:
        return std::nullopt;
      }
    } else if (isShimNOCorPLTile(col, row)) {
      switch (bundle) {
      case WireBundle::TileControl:
        if (port_num >= aie1_port_id::shim::S_CTRL_SIZE)
          return std::nullopt;
        return aie1_port_id::shim::S_CTRL_OFFSET + port_num;
      case WireBundle::East:
        if (port_num >= aie1_port_id::shim::S_EAST_SIZE)
          return std::nullopt;
        return aie1_port_id::shim::S_EAST_OFFSET + port_num;
      case WireBundle::FIFO:
        if (port_num >= aie1_port_id::shim::S_FIFO_SIZE)
          return std::nullopt;
        return aie1_port_id::shim::S_FIFO_OFFSET + port_num;
      case WireBundle::North:
        if (port_num >= aie1_port_id::shim::S_NORTH_SIZE)
          return std::nullopt;
        return aie1_port_id::shim::S_NORTH_OFFSET + port_num;
      case WireBundle::South:
        if (port_num >= aie1_port_id::shim::S_SOUTH_SIZE)
          return std::nullopt;
        return aie1_port_id::shim::S_SOUTH_OFFSET + port_num;
      case WireBundle::Trace:
        if (port_num >= aie1_port_id::shim::S_TRACE_SIZE)
          return std::nullopt;
        return aie1_port_id::shim::S_TRACE_OFFSET + port_num;
      case WireBundle::West:
        if (port_num >= aie1_port_id::shim::S_WEST_SIZE)
          return std::nullopt;
        return aie1_port_id::shim::S_WEST_OFFSET + port_num;
      default:
        return std::nullopt;
      }
    } else {
      return std::nullopt;
    }
  }
}

///
/// AIE2 TargetModel
///

std::unique_ptr<RegisterDatabase>
AIE2TargetModel::loadRegisterDatabase() const {
  return RegisterDatabase::loadAIE2();
}

AIEArch AIE2TargetModel::getTargetArch() const { return AIEArch::AIE2; }

// Return the tile ID of the memory to the west of the given tile, if it exists.
std::optional<TileID> AIE2TargetModel::getMemWest(TileID src) const {
  std::optional<TileID> ret({src.col - 1, src.row});
  if (!isValidTile(*ret))
    ret.reset();
  return ret;
}

// Return the tile ID of the memory to the east of the given tile (ie self), if
// it exists.
std::optional<TileID> AIE2TargetModel::getMemEast(TileID src) const {
  std::optional ret = src;
  if (!isValidTile(*ret))
    ret.reset();
  return ret;
}

// Return the tile ID of the memory to the north of the given tile, if it
// exists.
std::optional<TileID> AIE2TargetModel::getMemNorth(TileID src) const {
  std::optional<TileID> ret({src.col, src.row + 1});
  if (!isValidTile(*ret))
    ret.reset();
  return ret;
}

std::optional<TileID> AIE2TargetModel::getMemSouth(TileID src) const {
  std::optional<TileID> ret({src.col, src.row - 1});
  // The first row doesn't have a tile memory south
  // Memtiles don't have memory adjacency to neighboring core tiles.
  if (!isValidTile(*ret) || ret->row == 0 || isMemTile(ret->col, ret->row))
    ret.reset();
  return ret;
}

bool AIE2TargetModel::isMemWest(int srcCol, int srcRow, int dstCol,
                                int dstRow) const {
  return isWest(srcCol, srcRow, dstCol, dstRow);
}

bool AIE2TargetModel::isMemEast(int srcCol, int srcRow, int dstCol,
                                int dstRow) const {
  return isInternal(srcCol, srcRow, dstCol, dstRow);
}

bool AIE2TargetModel::isMemNorth(int srcCol, int srcRow, int dstCol,
                                 int dstRow) const {
  return isNorth(srcCol, srcRow, dstCol, dstRow);
}

bool AIE2TargetModel::isMemSouth(int srcCol, int srcRow, int dstCol,
                                 int dstRow) const {
  return isSouth(srcCol, srcRow, dstCol, dstRow);
}

bool AIE2TargetModel::isLegalMemAffinity(int coreCol, int coreRow, int memCol,
                                         int memRow) const {

  bool IsMemWest = isMemWest(coreCol, coreRow, memCol, memRow);
  bool IsMemEast = isMemEast(coreCol, coreRow, memCol, memRow);
  bool IsMemNorth = isMemNorth(coreCol, coreRow, memCol, memRow);
  bool IsMemSouth = isMemSouth(coreCol, coreRow, memCol, memRow);

  if (isMemTile(coreCol, coreRow))
    return isEast(coreCol, coreRow, memCol, memRow) ||
           isInternal(coreCol, coreRow, memCol, memRow) ||
           isWest(coreCol, coreRow, memCol, memRow);
  return (IsMemSouth && !isMemTile(memCol, memRow)) || IsMemNorth ||
         IsMemWest || IsMemEast;
}

uint64_t AIE2TargetModel::getDmaBdAddress(int col, int row, uint32_t bd_id,
                                          int channel,
                                          AIE::DMAChannelDir direction) const {
  uint64_t offset = 0;
  // Shimtile and Coretile currently compute the same offset; flagged by
  // bugprone-branch-clone -- unconfirmed whether the DMA BD register bank
  // genuinely shares this base across both tile kinds, needs hardware-team
  // confirmation before changing.
  // NOLINTBEGIN(bugprone-branch-clone)
  if (isShimNOCTile(col, row)) {
    offset = 0x0001D000 + bd_id * 0x20;
  } else if (isMemTile(col, row)) {
    offset = 0x000A0000 + bd_id * 0x20;
  } else if (isCoreTile(col, row)) {
    offset = 0x0001D000 + bd_id * 0x20;
  } else {
    llvm_unreachable(
        "AIE2TargetModel::getDmaBdAddress called for non-DMA tile");
  }
  // NOLINTEND(bugprone-branch-clone)
  return getTileAddress(col, row) | offset;
}

static DmaBdLayout makeAIE2ShimBdLayout() {
  DmaBdLayout l;
  l.numWords = 8;
  l.bufferLength = {0, 0, 32};
  l.bufferOffset = {1, 0, 32};
  l.enablePacket = {2, 30, 1};
  l.outOfOrderId = {2, 24, 6};
  l.packetId = {2, 19, 5};
  l.packetType = {2, 16, 3};
  l.d0Size = {3, 20, 10};
  l.d0Stride = {3, 0, 20};
  l.burstLength = {4, 30, 2};
  l.d1Size = {4, 20, 10};
  l.d1Stride = {4, 0, 20};
  l.axcache = {5, 24, 4};
  l.d2Stride = {5, 0, 20};
  l.iterationCurrent = {6, 26, 6};
  l.iterationSize = {6, 20, 6};
  l.iterationStride = {6, 0, 20};
  l.nextBd = {7, 27, 4};
  l.useNextBd = {7, 26, 1};
  l.validBd = {7, 25, 1};
  l.lockRelValue = {7, 18, 7};
  l.lockRelId = {7, 13, 4};
  l.lockAcqEnable = {7, 12, 1};
  l.lockAcqValue = {7, 5, 7};
  l.lockAcqId = {7, 0, 4};
  return l;
}

// D2_Wrap and D3_Stepsize are left out: the lowering never programs them, and
// the d2 extent is carried by buffer_length as on the other tiles.
static DmaBdLayout makeAIE2MemTileBdLayout() {
  DmaBdLayout l;
  l.numWords = 8;
  l.enablePacket = {0, 31, 1};
  l.packetType = {0, 28, 3};
  l.packetId = {0, 23, 5};
  l.outOfOrderId = {0, 17, 6};
  l.bufferLength = {0, 0, 17};
  l.d0ZeroBefore = {1, 26, 6};
  l.nextBd = {1, 20, 6};
  l.useNextBd = {1, 19, 1};
  l.bufferOffset = {1, 0, 19};
  l.d0Size = {2, 17, 10};
  l.d0Stride = {2, 0, 17};
  l.d1ZeroBefore = {3, 27, 5};
  l.d1Size = {3, 17, 10};
  l.d1Stride = {3, 0, 17};
  l.d2ZeroBefore = {4, 27, 4};
  l.d2Stride = {4, 0, 17};
  l.d2ZeroAfter = {5, 28, 4};
  l.d1ZeroAfter = {5, 23, 5};
  l.d0ZeroAfter = {5, 17, 6};
  l.iterationCurrent = {6, 23, 6};
  l.iterationSize = {6, 17, 6};
  l.iterationStride = {6, 0, 17};
  l.validBd = {7, 31, 1};
  l.lockRelValue = {7, 24, 7};
  l.lockRelId = {7, 16, 8};
  l.lockAcqEnable = {7, 15, 1};
  l.lockAcqValue = {7, 8, 7};
  l.lockAcqId = {7, 0, 8};
  return l;
}

// The core tile's buffer offset is its Base_Address field, in 32-bit words.
static DmaBdLayout makeAIE2CoreTileBdLayout() {
  DmaBdLayout l;
  l.numWords = 6;
  l.bufferOffset = {0, 14, 14};
  l.bufferLength = {0, 0, 14};
  l.enablePacket = {1, 30, 1};
  l.outOfOrderId = {1, 24, 6};
  l.packetId = {1, 19, 5};
  l.packetType = {1, 16, 3};
  l.d1Stride = {2, 13, 13};
  l.d0Stride = {2, 0, 13};
  l.d1Size = {3, 21, 8};
  l.d0Size = {3, 13, 8};
  l.d2Stride = {3, 0, 13};
  l.iterationCurrent = {4, 19, 6};
  l.iterationSize = {4, 13, 6};
  l.iterationStride = {4, 0, 13};
  l.nextBd = {5, 27, 4};
  l.useNextBd = {5, 26, 1};
  l.validBd = {5, 25, 1};
  l.lockRelValue = {5, 18, 7};
  l.lockRelId = {5, 13, 4};
  l.lockAcqEnable = {5, 12, 1};
  l.lockAcqValue = {5, 5, 7};
  l.lockAcqId = {5, 0, 4};
  return l;
}

const DmaBdLayout *AIE2TargetModel::getDmaBdLayout(AIETileType tileType) const {
  static const DmaBdLayout shim = makeAIE2ShimBdLayout();
  static const DmaBdLayout mem = makeAIE2MemTileBdLayout();
  static const DmaBdLayout core = makeAIE2CoreTileBdLayout();
  switch (tileType) {
  case AIETileType::ShimNOCTile:
    return &shim;
  case AIETileType::MemTile:
    return &mem;
  case AIETileType::CoreTile:
    return &core;
  default:
    return nullptr;
  }
}

uint32_t AIE2TargetModel::getDmaBdAddressOffset(int col, int row) const {
  if (isCoreTile(col, row))
    return 0x0;
  return 0x4;
}

uint32_t
AIE2TargetModel::getDmaControlAddress(int col, int row, int channel,
                                      AIE::DMAChannelDir direction) const {
  uint32_t offset = 0;
  if (isShimNOCTile(col, row)) {
    offset = 0x0001D200 + (channel * 0x8);
    if (direction == AIE::DMAChannelDir::MM2S)
      offset += 0x10;
  } else if (isMemTile(col, row)) {
    offset = 0x000A0600 + (channel * 0x8);
    if (direction == AIE::DMAChannelDir::MM2S)
      offset += 0x30;
  } else if (isCoreTile(col, row)) {
    offset = 0x0001DE00 + (channel * 0x8);
    if (direction == AIE::DMAChannelDir::MM2S)
      offset += 0x10;
  } else {
    llvm_unreachable(
        "AIE2TargetModel::getDmaControlAddress called for non-DMA tile");
  }

  return getTileAddress(col, row) | offset;
}

std::optional<uint32_t>
AIE2TargetModel::getDmaStatusAddress(int col, int row, int channel,
                                     AIE::DMAChannelDir direction) const {
  // Status registers sit one word apart per channel, unlike the task-queue
  // control registers above, which are two words apart.
  uint32_t offset = 0;
  if (isShimNOCTile(col, row)) {
    offset = 0x0001D220 + (channel * 0x4);
    if (direction == AIE::DMAChannelDir::MM2S)
      offset += 0x8;
  } else if (isMemTile(col, row)) {
    offset = 0x000A0660 + (channel * 0x4);
    if (direction == AIE::DMAChannelDir::MM2S)
      offset += 0x20;
  } else if (isCoreTile(col, row)) {
    offset = 0x0001DF00 + (channel * 0x4);
    if (direction == AIE::DMAChannelDir::MM2S)
      offset += 0x10;
  } else {
    return std::nullopt;
  }

  return getTileAddress(col, row) | offset;
}

uint32_t
AIE2TargetModel::getNumDestSwitchboxConnections(int col, int row,
                                                WireBundle bundle) const {
  if (isMemTile(col, row))
    switch (bundle) {
    case WireBundle::DMA:
    case WireBundle::North:
      return 6;
    case WireBundle::South:
      return 4;
    case WireBundle::TileControl:
      return 1;
    default:
      return 0;
    }

  if (isShimNOCTile(col, row) || isShimPLTile(col, row))
    switch (bundle) {
    case WireBundle::FIFO:
      return 1;
    case WireBundle::North:
      return 6;
    case WireBundle::West: {
      if (col == 0)
        return 0;
      return 4;
    }
    case WireBundle::South:
      return 6;
    case WireBundle::East: {
      if (col == columns() - 1)
        return 0;
      return 4;
    }
    case WireBundle::TileControl:
      return isShimNOCTile(col, row) ? 1 : 0;
    default:
      return 0;
    }

  switch (bundle) {
  case WireBundle::Core:
    return 1;
  case WireBundle::DMA:
    return 2;
  case WireBundle::FIFO:
    return 1;
  case WireBundle::North: {
    if (row == rows() - 1)
      return 0;
    return 6;
  }
  case WireBundle::West: {
    if (col == 0)
      return 0;
    return 4;
  }
  case WireBundle::South:
    return 4;
  case WireBundle::East: {
    if (col == columns() - 1)
      return 0;
    return 4;
  }
  case WireBundle::TileControl:
    return 1;
  default:
    return 0;
  }
}

uint32_t
AIE2TargetModel::getNumSourceSwitchboxConnections(int col, int row,
                                                  WireBundle bundle) const {
  if (isMemTile(col, row))
    switch (bundle) {
    case WireBundle::DMA:
      return 6;
    case WireBundle::North:
      return 4;
    case WireBundle::South:
      return 6;
    case WireBundle::Trace:
    case WireBundle::TileControl:
      return 1;
    default:
      return 0;
    }

  if (isShimNOCTile(col, row) || isShimPLTile(col, row))
    switch (bundle) {
    case WireBundle::FIFO:
      return 1;
    case WireBundle::North:
      return 4;
    case WireBundle::West: {
      if (col == 0)
        return 0;
      return 4;
    }
    case WireBundle::South:
      return 8;
    case WireBundle::East: {
      if (col == columns() - 1)
        return 0;
      return 4;
    }
    case WireBundle::Trace:
      return 1;
    case WireBundle::TileControl:
      return isShimNOCTile(col, row) ? 1 : 0;
    default:
      return 0;
    }

  // compute/core tile
  switch (bundle) {
  case WireBundle::Core:
    return 1;
  case WireBundle::DMA:
    return 2;
  case WireBundle::FIFO:
    return 1;
  case WireBundle::North: {
    if (row == rows() - 1)
      return 0;
    return 4;
  }
  case WireBundle::West: {
    if (col == 0)
      return 0;
    return 4;
  }
  case WireBundle::South:
    return 6;
  case WireBundle::East: {
    if (col == columns() - 1)
      return 0;
    return 4;
  }
  case WireBundle::Trace:
    // Port 0: core trace. Port 1: memory trace.
    return 2;
  case WireBundle::TileControl:
    return 1;
  default:
    return 0;
  }
}

uint32_t
AIE2TargetModel::getNumDestShimMuxConnections(int col, int row,
                                              WireBundle bundle) const {
  if (isShimNOCorPLTile(col, row))
    switch (bundle) {
    case WireBundle::DMA:
      return 2;
    case WireBundle::NOC:
      return 4;
    case WireBundle::PLIO:
      return 6;
    case WireBundle::South:
      return 8; // Connection to the south port of the stream switch
    default:
      return 0;
    }

  return 0;
}

uint32_t
AIE2TargetModel::getNumSourceShimMuxConnections(int col, int row,
                                                WireBundle bundle) const {
  if (isShimNOCorPLTile(col, row))
    switch (bundle) {
    case WireBundle::DMA:
      return 2;
    case WireBundle::NOC:
      return 4;
    case WireBundle::PLIO:
      return 8;
    case WireBundle::South:
      return 6; // Connection to the south port of the stream switch
    default:
      return 0;
    }

  return 0;
}

bool AIE2TargetModel::isLegalTileConnection(int col, int row,
                                            WireBundle srcBundle, int srcChan,
                                            WireBundle dstBundle,
                                            int dstChan) const {
  // Check Channel Id within the range
  if (srcChan >= int(getNumSourceSwitchboxConnections(col, row, srcBundle)))
    return false;
  if (dstChan >= int(getNumDestSwitchboxConnections(col, row, dstBundle)))
    return false;

  // Lambda function to check if a bundle is in a list
  auto isBundleInList = [](WireBundle bundle,
                           std::initializer_list<WireBundle> bundles) {
    return llvm::find(bundles, bundle) != bundles.end();
  };

  // Memtile
  if (isMemTile(col, row)) {
    if (srcBundle == WireBundle::DMA) {
      if (dstBundle == WireBundle::DMA)
        return srcChan == dstChan;
      if (isBundleInList(dstBundle, {WireBundle::TileControl, WireBundle::South,
                                     WireBundle::North}))
        return true;
    }
    if (srcBundle == WireBundle::TileControl) {
      if (dstBundle == WireBundle::DMA)
        return dstChan == 5;
      if (isBundleInList(dstBundle, {WireBundle::South, WireBundle::North}))
        return true;
    }
    if (isBundleInList(srcBundle, {WireBundle::South, WireBundle::North})) {
      if (isBundleInList(dstBundle, {WireBundle::DMA, WireBundle::TileControl}))
        return true;
      if (isBundleInList(dstBundle, {WireBundle::South, WireBundle::North}))
        return srcChan == dstChan;
    }
    if (srcBundle == WireBundle::Trace) {
      if (dstBundle == WireBundle::DMA)
        return dstChan == 5;
      if (dstBundle == WireBundle::South)
        return true;
    }
  }
  // Shimtile
  else if (isShimNOCorPLTile(col, row)) {
    if (srcBundle == WireBundle::TileControl)
      return dstBundle != WireBundle::TileControl;
    if (isBundleInList(srcBundle, {WireBundle::FIFO, WireBundle::South}))
      return isBundleInList(dstBundle,
                            {WireBundle::TileControl, WireBundle::FIFO,
                             WireBundle::South, WireBundle::West,
                             WireBundle::North, WireBundle::East});
    if (isBundleInList(srcBundle,
                       {WireBundle::West, WireBundle::North, WireBundle::East}))
      return (srcBundle == dstBundle)
                 ? (srcChan == dstChan)
                 : isBundleInList(dstBundle,
                                  {WireBundle::TileControl, WireBundle::FIFO,
                                   WireBundle::South, WireBundle::West,
                                   WireBundle::North, WireBundle::East});
    if (srcBundle == WireBundle::Trace) {
      if (isBundleInList(dstBundle, {WireBundle::FIFO, WireBundle::South}))
        return true;
      if (isBundleInList(dstBundle, {WireBundle::West, WireBundle::East}))
        return dstChan == 0;
    }
  }
  // Coretile
  if (isCoreTile(col, row)) {
    if (isBundleInList(srcBundle,
                       {WireBundle::DMA, WireBundle::FIFO, WireBundle::South,
                        WireBundle::West, WireBundle::North, WireBundle::East}))
      if (isBundleInList(dstBundle, {WireBundle::Core, WireBundle::DMA,
                                     WireBundle::TileControl, WireBundle::FIFO,
                                     WireBundle::South, WireBundle::West,
                                     WireBundle::North, WireBundle::East}))
        return (srcBundle == dstBundle) ? (srcChan == dstChan) : true;
    if (srcBundle == WireBundle::Core)
      return dstBundle != WireBundle::Core;
    if (srcBundle == WireBundle::TileControl)
      return dstBundle != WireBundle::TileControl &&
             dstBundle != WireBundle::DMA;
    if (srcBundle == WireBundle::Trace) {
      if (dstBundle == WireBundle::DMA)
        return dstChan == 0;
      if (isBundleInList(dstBundle, {WireBundle::FIFO, WireBundle::South}))
        return true;
    }
  }
  return false;
}

std::vector<std::pair<uint32_t, uint32_t>>
AIE2TargetModel::getShimBurstEncodingsAndLengths() const {
  return {std::pair(0, 64), std::pair(1, 128), std::pair(2, 256)};
}

std::optional<uint32_t>
AIE2TargetModel::getLocalLockAddress(uint32_t lockId, TileID tile) const {
  auto computeTileBaseAddress = 0x0001F000;
  auto memTileBaseAddress = 0x000C0000;
  auto shimTileBaseAddress = 0x00014000;
  auto lockAddrOffset = 0x10;

  if (isCoreTile(tile.col, tile.row) &&
      lockId < getNumLocks(tile.col, tile.row))
    return computeTileBaseAddress + lockAddrOffset * lockId;

  if (isMemTile(tile.col, tile.row) && lockId < getNumLocks(tile.col, tile.row))
    return memTileBaseAddress + lockAddrOffset * lockId;

  if (isShimNOCorPLTile(tile.col, tile.row) &&
      lockId < getNumLocks(tile.col, tile.row))
    return shimTileBaseAddress + lockAddrOffset * lockId;

  return std::nullopt;
}

namespace {
namespace aie2_port_id {
namespace core {

// Slave port offset/size constants
static constexpr uint32_t S_CORE_OFFSET = 0;
static constexpr uint32_t S_CORE_SIZE = 1;
static constexpr uint32_t S_CTRL_OFFSET = 3;
static constexpr uint32_t S_CTRL_SIZE = 1;
static constexpr uint32_t S_DMA_OFFSET = 1;
static constexpr uint32_t S_DMA_SIZE = 2;
static constexpr uint32_t S_EAST_OFFSET = 19;
static constexpr uint32_t S_EAST_SIZE = 4;
static constexpr uint32_t S_FIFO_OFFSET = 4;
static constexpr uint32_t S_FIFO_SIZE = 1;
static constexpr uint32_t S_NORTH_OFFSET = 15;
static constexpr uint32_t S_NORTH_SIZE = 4;
static constexpr uint32_t S_SOUTH_OFFSET = 5;
static constexpr uint32_t S_SOUTH_SIZE = 6;
static constexpr uint32_t S_TRACE_OFFSET = 23;
static constexpr uint32_t S_TRACE_SIZE = 2;
static constexpr uint32_t S_WEST_OFFSET = 11;
static constexpr uint32_t S_WEST_SIZE = 4;

// Master port offset/size constants
static constexpr uint32_t M_CORE_OFFSET = 0;
static constexpr uint32_t M_CORE_SIZE = 1;
static constexpr uint32_t M_CTRL_OFFSET = 3;
static constexpr uint32_t M_CTRL_SIZE = 1;
static constexpr uint32_t M_DMA_OFFSET = 1;
static constexpr uint32_t M_DMA_SIZE = 2;
static constexpr uint32_t M_EAST_OFFSET = 19;
static constexpr uint32_t M_EAST_SIZE = 4;
static constexpr uint32_t M_FIFO_OFFSET = 4;
static constexpr uint32_t M_FIFO_SIZE = 1;
static constexpr uint32_t M_NORTH_OFFSET = 13;
static constexpr uint32_t M_NORTH_SIZE = 6;
static constexpr uint32_t M_SOUTH_OFFSET = 5;
static constexpr uint32_t M_SOUTH_SIZE = 4;
static constexpr uint32_t M_WEST_OFFSET = 9;
static constexpr uint32_t M_WEST_SIZE = 4;

} // namespace core

namespace mem {

// Slave port offset/size constants
static constexpr uint32_t S_CTRL_OFFSET = 6;
static constexpr uint32_t S_CTRL_SIZE = 1;
static constexpr uint32_t S_DMA_OFFSET = 0;
static constexpr uint32_t S_DMA_SIZE = 6;
static constexpr uint32_t S_NORTH_OFFSET = 13;
static constexpr uint32_t S_NORTH_SIZE = 4;
static constexpr uint32_t S_SOUTH_OFFSET = 7;
static constexpr uint32_t S_SOUTH_SIZE = 6;
static constexpr uint32_t S_TRACE_OFFSET = 17;
static constexpr uint32_t S_TRACE_SIZE = 1;

// Master port offset/size constants
static constexpr uint32_t M_CTRL_OFFSET = 6;
static constexpr uint32_t M_CTRL_SIZE = 1;
static constexpr uint32_t M_DMA_OFFSET = 0;
static constexpr uint32_t M_DMA_SIZE = 6;
static constexpr uint32_t M_NORTH_OFFSET = 11;
static constexpr uint32_t M_NORTH_SIZE = 6;
static constexpr uint32_t M_SOUTH_OFFSET = 7;
static constexpr uint32_t M_SOUTH_SIZE = 4;

} // namespace mem

namespace shim {

// Slave port offset/size constants
static constexpr uint32_t S_CTRL_OFFSET = 0;
static constexpr uint32_t S_CTRL_SIZE = 1;
static constexpr uint32_t S_EAST_OFFSET = 18;
static constexpr uint32_t S_EAST_SIZE = 4;
static constexpr uint32_t S_FIFO_OFFSET = 1;
static constexpr uint32_t S_FIFO_SIZE = 1;
static constexpr uint32_t S_NORTH_OFFSET = 14;
static constexpr uint32_t S_NORTH_SIZE = 4;
static constexpr uint32_t S_SOUTH_OFFSET = 2;
static constexpr uint32_t S_SOUTH_SIZE = 8;
static constexpr uint32_t S_TRACE_OFFSET = 22;
static constexpr uint32_t S_TRACE_SIZE = 2;
static constexpr uint32_t S_WEST_OFFSET = 10;
static constexpr uint32_t S_WEST_SIZE = 4;

// Master port offset/size constants
static constexpr uint32_t M_CTRL_OFFSET = 0;
static constexpr uint32_t M_CTRL_SIZE = 1;
static constexpr uint32_t M_EAST_OFFSET = 18;
static constexpr uint32_t M_EAST_SIZE = 4;
static constexpr uint32_t M_FIFO_OFFSET = 1;
static constexpr uint32_t M_FIFO_SIZE = 1;
static constexpr uint32_t M_NORTH_OFFSET = 12;
static constexpr uint32_t M_NORTH_SIZE = 6;
static constexpr uint32_t M_SOUTH_OFFSET = 2;
static constexpr uint32_t M_SOUTH_SIZE = 6;
static constexpr uint32_t M_WEST_OFFSET = 8;
static constexpr uint32_t M_WEST_SIZE = 4;

} // namespace shim
} // namespace aie2_port_id
} // namespace

std::optional<uint32_t> AIE2TargetModel::getStreamSwitchPortIndex(
    int col, int row, WireBundle bundle, uint32_t port_num, bool master) const {

  if (master) {
    if (isCoreTile(col, row)) {
      switch (bundle) {
      case WireBundle::Core:
        if (port_num >= aie2_port_id::core::M_CORE_SIZE)
          return std::nullopt;
        return aie2_port_id::core::M_CORE_OFFSET + port_num;
      case WireBundle::TileControl:
        if (port_num >= aie2_port_id::core::M_CTRL_SIZE)
          return std::nullopt;
        return aie2_port_id::core::M_CTRL_OFFSET + port_num;
      case WireBundle::DMA:
        if (port_num >= aie2_port_id::core::M_DMA_SIZE)
          return std::nullopt;
        return aie2_port_id::core::M_DMA_OFFSET + port_num;
      case WireBundle::East:
        if (port_num >= aie2_port_id::core::M_EAST_SIZE)
          return std::nullopt;
        return aie2_port_id::core::M_EAST_OFFSET + port_num;
      case WireBundle::FIFO:
        if (port_num >= aie2_port_id::core::M_FIFO_SIZE)
          return std::nullopt;
        return aie2_port_id::core::M_FIFO_OFFSET + port_num;
      case WireBundle::North:
        if (port_num >= aie2_port_id::core::M_NORTH_SIZE)
          return std::nullopt;
        return aie2_port_id::core::M_NORTH_OFFSET + port_num;
      case WireBundle::South:
        if (port_num >= aie2_port_id::core::M_SOUTH_SIZE)
          return std::nullopt;
        return aie2_port_id::core::M_SOUTH_OFFSET + port_num;
      case WireBundle::West:
        if (port_num >= aie2_port_id::core::M_WEST_SIZE)
          return std::nullopt;
        return aie2_port_id::core::M_WEST_OFFSET + port_num;
      default:
        return std::nullopt;
      }
    } else if (isMemTile(col, row)) {
      switch (bundle) {
      case WireBundle::TileControl:
        if (port_num >= aie2_port_id::mem::M_CTRL_SIZE)
          return std::nullopt;
        return aie2_port_id::mem::M_CTRL_OFFSET + port_num;
      case WireBundle::DMA:
        if (port_num >= aie2_port_id::mem::M_DMA_SIZE)
          return std::nullopt;
        return aie2_port_id::mem::M_DMA_OFFSET + port_num;
      case WireBundle::North:
        if (port_num >= aie2_port_id::mem::M_NORTH_SIZE)
          return std::nullopt;
        return aie2_port_id::mem::M_NORTH_OFFSET + port_num;
      case WireBundle::South:
        if (port_num >= aie2_port_id::mem::M_SOUTH_SIZE)
          return std::nullopt;
        return aie2_port_id::mem::M_SOUTH_OFFSET + port_num;
      default:
        return std::nullopt;
      }
    } else if (isShimNOCTile(col, row)) {
      switch (bundle) {
      case WireBundle::TileControl:
        if (port_num >= aie2_port_id::shim::M_CTRL_SIZE)
          return std::nullopt;
        return aie2_port_id::shim::M_CTRL_OFFSET + port_num;
      case WireBundle::East:
        if (port_num >= aie2_port_id::shim::M_EAST_SIZE)
          return std::nullopt;
        return aie2_port_id::shim::M_EAST_OFFSET + port_num;
      case WireBundle::FIFO:
        if (port_num >= aie2_port_id::shim::M_FIFO_SIZE)
          return std::nullopt;
        return aie2_port_id::shim::M_FIFO_OFFSET + port_num;
      case WireBundle::North:
        if (port_num >= aie2_port_id::shim::M_NORTH_SIZE)
          return std::nullopt;
        return aie2_port_id::shim::M_NORTH_OFFSET + port_num;
      case WireBundle::South:
        if (port_num >= aie2_port_id::shim::M_SOUTH_SIZE)
          return std::nullopt;
        return aie2_port_id::shim::M_SOUTH_OFFSET + port_num;
      case WireBundle::West:
        if (port_num >= aie2_port_id::shim::M_WEST_SIZE)
          return std::nullopt;
        return aie2_port_id::shim::M_WEST_OFFSET + port_num;
      default:
        return std::nullopt;
      }
    }
    // Slave ports
  } else {

    if (isCoreTile(col, row)) {
      switch (bundle) {
      case WireBundle::Core:
        if (port_num >= aie2_port_id::core::S_CORE_SIZE)
          return std::nullopt;
        return aie2_port_id::core::S_CORE_OFFSET + port_num;
      case WireBundle::TileControl:
        if (port_num >= aie2_port_id::core::S_CTRL_SIZE)
          return std::nullopt;
        return aie2_port_id::core::S_CTRL_OFFSET + port_num;
      case WireBundle::DMA:
        if (port_num >= aie2_port_id::core::S_DMA_SIZE)
          return std::nullopt;
        return aie2_port_id::core::S_DMA_OFFSET + port_num;
      case WireBundle::East:
        if (port_num >= aie2_port_id::core::S_EAST_SIZE)
          return std::nullopt;
        return aie2_port_id::core::S_EAST_OFFSET + port_num;
      case WireBundle::FIFO:
        if (port_num >= aie2_port_id::core::S_FIFO_SIZE)
          return std::nullopt;
        return aie2_port_id::core::S_FIFO_OFFSET + port_num;
      case WireBundle::North:
        if (port_num >= aie2_port_id::core::S_NORTH_SIZE)
          return std::nullopt;
        return aie2_port_id::core::S_NORTH_OFFSET + port_num;
      case WireBundle::South:
        if (port_num >= aie2_port_id::core::S_SOUTH_SIZE)
          return std::nullopt;
        return aie2_port_id::core::S_SOUTH_OFFSET + port_num;
      case WireBundle::Trace:
        if (port_num >= aie2_port_id::core::S_TRACE_SIZE)
          return std::nullopt;
        return aie2_port_id::core::S_TRACE_OFFSET + port_num;
      case WireBundle::West:
        if (port_num >= aie2_port_id::core::S_WEST_SIZE)
          return std::nullopt;
        return aie2_port_id::core::S_WEST_OFFSET + port_num;
      default:
        return std::nullopt;
      }
    } else if (isMemTile(col, row)) {
      switch (bundle) {
      case WireBundle::TileControl:
        if (port_num >= aie2_port_id::mem::S_CTRL_SIZE)
          return std::nullopt;
        return aie2_port_id::mem::S_CTRL_OFFSET + port_num;
      case WireBundle::DMA:
        if (port_num >= aie2_port_id::mem::S_DMA_SIZE)
          return std::nullopt;
        return aie2_port_id::mem::S_DMA_OFFSET + port_num;
      case WireBundle::North:
        if (port_num >= aie2_port_id::mem::S_NORTH_SIZE)
          return std::nullopt;
        return aie2_port_id::mem::S_NORTH_OFFSET + port_num;
      case WireBundle::South:
        if (port_num >= aie2_port_id::mem::S_SOUTH_SIZE)
          return std::nullopt;
        return aie2_port_id::mem::S_SOUTH_OFFSET + port_num;
      case WireBundle::Trace:
        if (port_num >= aie2_port_id::mem::S_TRACE_SIZE)
          return std::nullopt;
        return aie2_port_id::mem::S_TRACE_OFFSET + port_num;
      default:
        return std::nullopt;
      }
    } else if (isShimNOCTile(col, row)) {
      switch (bundle) {
      case WireBundle::TileControl:
        if (port_num >= aie2_port_id::shim::S_CTRL_SIZE)
          return std::nullopt;
        return aie2_port_id::shim::S_CTRL_OFFSET + port_num;
      case WireBundle::East:
        if (port_num >= aie2_port_id::shim::S_EAST_SIZE)
          return std::nullopt;
        return aie2_port_id::shim::S_EAST_OFFSET + port_num;
      case WireBundle::FIFO:
        if (port_num >= aie2_port_id::shim::S_FIFO_SIZE)
          return std::nullopt;
        return aie2_port_id::shim::S_FIFO_OFFSET + port_num;
      case WireBundle::North:
        if (port_num >= aie2_port_id::shim::S_NORTH_SIZE)
          return std::nullopt;
        return aie2_port_id::shim::S_NORTH_OFFSET + port_num;
      case WireBundle::South:
        if (port_num >= aie2_port_id::shim::S_SOUTH_SIZE)
          return std::nullopt;
        return aie2_port_id::shim::S_SOUTH_OFFSET + port_num;
      case WireBundle::Trace:
        if (port_num >= aie2_port_id::shim::S_TRACE_SIZE)
          return std::nullopt;
        return aie2_port_id::shim::S_TRACE_OFFSET + port_num;
      case WireBundle::West:
        if (port_num >= aie2_port_id::shim::S_WEST_SIZE)
          return std::nullopt;
        return aie2_port_id::shim::S_WEST_OFFSET + port_num;
      default:
        return std::nullopt;
      }
    }
  }
  return std::nullopt;
}

void AIETargetModel::validate() const {
  // Every tile in a shimtile row must be a shimtile, and can only be one type
  // of shim tile.
  for (int j = 0; j < columns(); j++) {
    if (isMemTile(j, 0) || (!isShimPLTile(j, 0) && !isShimNOCTile(j, 0)) ||
        isCoreTile(j, 0))
      llvm::reportFatalInternalError("the shim row holds a non-shim tile");
    if (isShimPLTile(j, 0) == isShimNOCTile(j, 0))
      llvm::reportFatalInternalError(
          "a shim tile must be exactly one of PL and NOC");
  }

  // Every tile in a memtile row must be a memtile.
  for (int i = 1; i < 1 + static_cast<int>(getNumMemTileRows()); i++)
    for (int j = 0; j < columns(); j++)
      if (!isMemTile(j, i) || isShimPLTile(j, i) || isShimNOCTile(j, i) ||
          isCoreTile(j, i))
        llvm::reportFatalInternalError(
            "a memtile row holds a non-memtile tile");

  // Every other tile is a coretile.
  for (int i = 1 + getNumMemTileRows(); i < rows(); i++)
    for (int j = 0; j < columns(); j++)
      if (isMemTile(j, i) || isShimPLTile(j, i) || isShimNOCTile(j, i) ||
          !isCoreTile(j, i))
        llvm::reportFatalInternalError("a core row holds a non-core tile");

  // Looking North, buses must match
  for (int i = 0; i < rows() - 1; i++)
    for (int j = 0; j < columns(); j++)
      if (getNumSourceSwitchboxConnections(j, i, WireBundle::North) !=
          getNumDestSwitchboxConnections(j, i + 1, WireBundle::South))
        llvm::reportFatalInternalError(
            "switchbox connection counts disagree between neighbouring tiles");
  // Looking South, buses must match
  for (int i = 1; i < rows(); i++)
    for (int j = 0; j < columns(); j++)
      if (getNumSourceSwitchboxConnections(j, i, WireBundle::South) !=
          getNumDestSwitchboxConnections(j, i - 1, WireBundle::North))
        llvm::reportFatalInternalError(
            "switchbox connection counts disagree between neighbouring tiles");
  // Looking East, buses must match
  for (int i = 0; i < rows(); i++)
    for (int j = 0; j < columns() - 1; j++)
      if (getNumSourceSwitchboxConnections(j, i, WireBundle::East) !=
          getNumDestSwitchboxConnections(j + 1, i, WireBundle::West))
        llvm::reportFatalInternalError(
            "switchbox connection counts disagree between neighbouring tiles");
  // Looking West, buses must match
  for (int i = 0; i < rows(); i++)
    for (int j = 1; j < columns(); j++)
      if (getNumSourceSwitchboxConnections(j, i, WireBundle::West) !=
          getNumDestSwitchboxConnections(j - 1, i, WireBundle::East))
        llvm::reportFatalInternalError(
            "switchbox connection counts disagree between neighbouring tiles");
  // Edges have no connections
  for (int j = 0; j < columns(); j++)
    if (getNumSourceSwitchboxConnections(j, rows() - 1, WireBundle::North) != 0)
      llvm::reportFatalInternalError(
          "an edge switchbox has connections off the array");
  for (int i = 0; i < rows(); i++)
    if (getNumSourceSwitchboxConnections(columns() - 1, i, WireBundle::East) !=
        0)
      llvm::reportFatalInternalError(
          "an edge switchbox has connections off the array");
  for (int i = 0; i < rows(); i++)
    if (getNumSourceSwitchboxConnections(0, i, WireBundle::West) != 0)
      llvm::reportFatalInternalError(
          "an edge switchbox has connections off the array");

  // FIFOS are consistent
  for (int i = 0; i < rows(); i++)
    for (int j = 0; j < columns(); j++)
      if (getNumSourceSwitchboxConnections(j, i, WireBundle::FIFO) !=
          getNumDestSwitchboxConnections(j, i, WireBundle::FIFO))
        llvm::reportFatalInternalError(
            "switchbox FIFO source and destination counts differ");
}

std::optional<uint32_t>
AIETargetModel::getLockLocalBaseIndex(int localCol, int localRow, int lockCol,
                                      int lockRow) const {
  if (isCoreTile(localCol, localRow)) {
    if (isMemSouth(localCol, localRow, lockCol, lockRow))
      return 0;
    if (isMemWest(localCol, localRow, lockCol, lockRow))
      return getNumLocks(localCol, localRow);
    if (isMemNorth(localCol, localRow, lockCol, lockRow))
      return getNumLocks(localCol, localRow) * 2;
    if (isMemEast(localCol, localRow, lockCol, lockRow))
      return getNumLocks(localCol, localRow) * 3;
  }

  if (isMemTile(localCol, localRow)) {
    if (isWest(localCol, localRow, lockCol, lockRow))
      return 0;
    if (isInternal(localCol, localRow, lockCol, lockRow))
      return getNumLocks(localCol, localRow);
    if (isEast(localCol, localRow, lockCol, lockRow))
      return getNumLocks(localCol, localRow) * 2;
  }

  return std::nullopt;
}

std::optional<uint32_t>
AIETargetModel::getMemLocalBaseAddress(int localCol, int localRow, int memCol,
                                       int memRow) const {
  if (isCoreTile(localCol, localRow)) {
    if (isMemSouth(localCol, localRow, memCol, memRow))
      return getMemSouthBaseAddress();
    if (isMemWest(localCol, localRow, memCol, memRow))
      return getMemWestBaseAddress();
    if (isMemNorth(localCol, localRow, memCol, memRow))
      return getMemNorthBaseAddress();
    if (isMemEast(localCol, localRow, memCol, memRow))
      return getMemEastBaseAddress();
  }

  if (isMemTile(localCol, localRow)) {
    if (isWest(localCol, localRow, memCol, memRow))
      return 0;
    if (isInternal(localCol, localRow, memCol, memRow))
      return getMemTileSize();
    if (isEast(localCol, localRow, memCol, memRow))
      return getMemTileSize() * 2;
  }

  return std::nullopt;
}

uint32_t AIETargetModel::getNumDMAChannels(int col, int row,
                                           AIE::DMAChannelDir dir) const {
  // The C API may pass an invalid tile or direction.
  if (!isValidTile({col, row}) ||
      !symbolizeDMAChannelDir(static_cast<uint32_t>(dir)))
    return 0;
  bool mm2s = isMM2S(dir);
  WireBundle bundle = getDMAChannelBundle(dir);
  if (hasShimMux(col, row))
    return mm2s ? getNumSourceShimMuxConnections(col, row, bundle)
                : getNumDestShimMuxConnections(col, row, bundle);
  return mm2s ? getNumSourceSwitchboxConnections(col, row, bundle)
              : getNumDestSwitchboxConnections(col, row, bundle);
}

std::optional<uint32_t>
AIETargetModel::getDmaTctActorId(int col, int row, AIE::DMAChannelDir dir,
                                 uint32_t channel) const {
  static constexpr uint32_t shimS2MM[] = {0, 2, 3, 4};
  static constexpr uint32_t shimMM2S[] = {6, 7, 8, 9, 10, 11, 12, 13};
  static constexpr uint32_t memS2MM[] = {1, 2, 3, 4, 5, 6, 7};
  static constexpr uint32_t memMM2S[] = {16, 17, 18, 19, 20,
                                         22, 23, 24, 25, 26};
  static constexpr uint32_t coreS2MM[] = {0, 1};
  static constexpr uint32_t coreMM2S[] = {6};

  if (dir != AIE::DMAChannelDir::MM2S && dir != AIE::DMAChannelDir::S2MM)
    return std::nullopt;
  bool s2mm = dir == AIE::DMAChannelDir::S2MM;
  ArrayRef<uint32_t> actors;
  if (isCoreTile(col, row))
    actors = s2mm ? ArrayRef<uint32_t>(coreS2MM) : ArrayRef<uint32_t>(coreMM2S);
  else if (isMemTile(col, row))
    actors = s2mm ? ArrayRef<uint32_t>(memS2MM) : ArrayRef<uint32_t>(memMM2S);
  else
    actors = s2mm ? ArrayRef<uint32_t>(shimS2MM) : ArrayRef<uint32_t>(shimMM2S);
  if (channel >= actors.size())
    return std::nullopt;
  return actors[channel];
}

bool AIETargetModel::isSupportedBlockFormat(std::string const &format) const {
  return false;
}

AIEArch BaseNPU2TargetModel::getTargetArch() const { return AIEArch::AIE2p; }

std::vector<std::pair<uint32_t, uint32_t>>
BaseNPU2TargetModel::getShimBurstEncodingsAndLengths() const {
  return {std::pair(0, 64), std::pair(1, 128), std::pair(2, 256),
          std::pair(3, 512)};
}

bool BaseNPU2TargetModel::isSupportedBlockFormat(
    std::string const &format) const {
  std::set<std::string> supportedTypes = {"v8bfp16ebs8", "v16bfp16ebs16"};
  return static_cast<bool>(supportedTypes.find(format) != supportedTypes.end());
}

// AIE2PS overrides: shim DMA registers are at different offsets than AIE2.
// Memtile and core tile DMA addresses are identical to AIE2.
uint64_t
AIE2PSTargetModel::getDmaBdAddress(int col, int row, uint32_t bd_id,
                                   int channel,
                                   AIE::DMAChannelDir direction) const {
  if (isShimNOCTile(col, row)) {
    uint64_t offset = 0x00009000 + bd_id * 0x30;
    return getTileAddress(col, row) | offset;
  }
  // Memtile and core tile use same addresses as AIE2.
  return AIE2TargetModel::getDmaBdAddress(col, row, bd_id, channel, direction);
}

uint32_t
AIE2PSTargetModel::getDmaControlAddress(int col, int row, int channel,
                                        AIE::DMAChannelDir direction) const {
  if (isShimNOCTile(col, row)) {
    uint32_t offset = 0x00009300 + (channel * 0x8);
    if (direction == AIE::DMAChannelDir::MM2S)
      offset += 0x10;
    return getTileAddress(col, row) | offset;
  }
  // Memtile and core tile use same addresses as AIE2.
  return AIE2TargetModel::getDmaControlAddress(col, row, channel, direction);
}

std::optional<uint32_t>
AIE2PSTargetModel::getDmaStatusAddress(int col, int row, int channel,
                                       AIE::DMAChannelDir direction) const {
  // The AIE2PS shim relocates its DMA registers (control is at 0x9300, not
  // 0x1D200), and the status block has not been confirmed against a register
  // spec. Report "unknown" rather than guess an address a maskpoll would then
  // read garbage from; memtile and core tiles match AIE2.
  if (isShimNOCTile(col, row))
    return std::nullopt;
  return AIE2TargetModel::getDmaStatusAddress(col, row, channel, direction);
}

// AIE2PS shim tiles have uC stream switch port for routing TCT to CERT uC.
uint32_t
AIE2PSTargetModel::getNumDestSwitchboxConnections(int col, int row,
                                                  WireBundle bundle) const {
  if (isShimNOCTile(col, row) && bundle == WireBundle::Controller32)
    return 1;
  return AIE2TargetModel::getNumDestSwitchboxConnections(col, row, bundle);
}

uint32_t
AIE2PSTargetModel::getNumSourceSwitchboxConnections(int col, int row,
                                                    WireBundle bundle) const {
  if (isShimNOCTile(col, row) && bundle == WireBundle::Controller32)
    return 1;
  return AIE2TargetModel::getNumSourceSwitchboxConnections(col, row, bundle);
}

std::optional<uint32_t> AIE2PSTargetModel::getStreamSwitchPortIndex(
    int col, int row, WireBundle bundle, uint32_t channel, bool master) const {
  // AIE2PS shim: Controller32 maps to hw master port 22 / slave port 23.
  if (isShimNOCTile(col, row) && bundle == WireBundle::Controller32) {
    if (channel > 0)
      return std::nullopt;
    return master ? 22 : 23;
  }
  return AIE2TargetModel::getStreamSwitchPortIndex(col, row, bundle, channel,
                                                   master);
}

///
/// AIE4 TargetModel
///

std::unique_ptr<RegisterDatabase>
AIE4TargetModel::loadRegisterDatabase() const {
  return RegisterDatabase::loadAIE4();
}

AIEArch AIE4TargetModel::getTargetArch() const { return AIEArch::AIE4; }

uint32_t AIE4TargetModel::getTileAddress(int col, int row) const {
  uint32_t addressRow = static_cast<uint32_t>(row);
  if (isCoreTile(col, row))
    addressRow += 4 * getNumMemTileRows();
  else if (isMemTile(col, row))
    addressRow = 5 * addressRow - 4; // memtile row m: address rows 5m-4 .. 5m
  return (static_cast<uint32_t>(col & 0xff) << getColumnShift()) |
         ((addressRow & 0xff) << getRowShift());
}

uint32_t AIE4TargetModel::getRowFromAddress(uint32_t address) const {
  uint32_t addressRow = (address >> getRowShift()) & getRowFieldMask();
  uint32_t memTileRows = getNumMemTileRows();
  if (addressRow == 0)
    return 0;
  if (addressRow <= 5 * memTileRows)
    return 1 + (addressRow - 1) / 5;
  return addressRow - 4 * memTileRows;
}

ControlPacketLayout AIE4TargetModel::getControlPacketLayout() const {
  ControlPacketLayout l;
  l.address = {0, 0, 21};
  l.addressGranuleBytes = 4;
  l.tileRelativeAddress = true;
  l.beats = {0, 21, 4};
  l.opcode = {0, 25, 2};
  l.streamId = {0, 27, 5};
  l.oddParity = false;
  return l;
}

uint32_t AIE4TargetModel::getDataMemoryOffset(int col, int row) const {
  return isMemTile(col, row) ? 0x00100000 : 0;
}

std::optional<uint32_t>
AIE4TargetModel::getDmaTctActorId(int col, int row, AIE::DMAChannelDir dir,
                                  uint32_t channel) const {
  static constexpr uint32_t shimControlMM2S[] = {16, 17};
  static constexpr uint32_t shimTraceS2MM[] = {1};
  static constexpr uint32_t numMemS2MMActors = 8;

  if (dir == AIE::DMAChannelDir::ControlMM2S ||
      dir == AIE::DMAChannelDir::TraceS2MM) {
    if (!isShimNOCTile(col, row))
      return std::nullopt;
    ArrayRef<uint32_t> actors = dir == AIE::DMAChannelDir::ControlMM2S
                                    ? ArrayRef<uint32_t>(shimControlMM2S)
                                    : ArrayRef<uint32_t>(shimTraceS2MM);
    if (channel >= actors.size())
      return std::nullopt;
    return actors[channel];
  }
  if (dir == AIE::DMAChannelDir::S2MM && isMemTile(col, row))
    return channel < numMemS2MMActors ? std::optional<uint32_t>(channel)
                                      : std::nullopt;
  return AIETargetModel::getDmaTctActorId(col, row, dir, channel);
}

std::optional<TileID> AIE4TargetModel::getMemEast(TileID src) const {
  std::optional ret = src;
  if (!isValidTile(*ret))
    ret.reset();
  return ret;
}

bool AIE4TargetModel::isMemWest(int srcCol, int srcRow, int dstCol,
                                int dstRow) const {
  return isWest(srcCol, srcRow, dstCol, dstRow);
}

bool AIE4TargetModel::isMemEast(int srcCol, int srcRow, int dstCol,
                                int dstRow) const {
  return isInternal(srcCol, srcRow, dstCol, dstRow);
}

bool AIE4TargetModel::isMemNorth(int srcCol, int srcRow, int dstCol,
                                 int dstRow) const {
  return isNorth(srcCol, srcRow, dstCol, dstRow);
}

bool AIE4TargetModel::isMemSouth(int srcCol, int srcRow, int dstCol,
                                 int dstRow) const {
  return isSouth(srcCol, srcRow, dstCol, dstRow);
}

bool AIE4TargetModel::isLegalMemAffinity(int coreCol, int coreRow, int memCol,
                                         int memRow) const {
  if (isMemTile(coreCol, coreRow))
    return isEast(coreCol, coreRow, memCol, memRow) ||
           isInternal(coreCol, coreRow, memCol, memRow) ||
           isWest(coreCol, coreRow, memCol, memRow);
  return isMemEast(coreCol, coreRow, memCol, memRow);
}

// Shim pools: 0 and 1 are the data BD banks, then one private pool per
// ControlMM2S channel and one for the TraceS2MM channel.
static constexpr uint32_t aie4ShimControlPool = 2;
static constexpr uint32_t aie4ShimNumControlChannels = 2;
static constexpr uint32_t aie4ShimTracePool =
    aie4ShimControlPool + aie4ShimNumControlChannels;

uint32_t AIE4TargetModel::getBdPoolId(int col, int row, int channel,
                                      DMAChannelDir dir) const {
  bool mm2s = isMM2S(dir);
  if (isMemTile(col, row))
    return 2 * channel + (mm2s ? 0 : 1);
  if (isShimNOCTile(col, row)) {
    if (dir == DMAChannelDir::ControlMM2S)
      return aie4ShimControlPool + channel;
    if (dir == DMAChannelDir::TraceS2MM)
      return aie4ShimTracePool + channel;
    return channel >= (mm2s ? 2 : 1) ? 1 : 0;
  }
  return 0;
}

uint32_t AIE4TargetModel::getBdPoolStartId(int col, int row,
                                           uint32_t poolId) const {
  return isShimNOCTile(col, row) && poolId == 1 ? 16 : 0;
}

uint32_t AIE4TargetModel::getNumBDsInPool(int col, int row,
                                          uint32_t poolId) const {
  if (isShimNOCTile(col, row) && poolId >= aie4ShimTracePool)
    return 4;
  if (isShimNOCTile(col, row) && poolId >= aie4ShimControlPool)
    return 8;
  return 16;
}

static void aie4ChannelOutOfRange(StringRef what, int col, int row,
                                  int channel) {
  report_fatal_error(Twine("AIE4TargetModel::") + what + ": DMA channel " +
                     Twine(channel) + " is not available on tile (" +
                     Twine(col) + ", " + Twine(row) + ")");
}

// AIE4 BD layouts, from aie-codegen's xaie4gbl_params.h. Fields no lowering
// programs (TLAST suppression; on the shim high address bits, AXI
// user/key/QoS, compression, data reuse, IO coherence) are left out.
static DmaBdLayout makeAIE4CoreTileBdLayout() {
  DmaBdLayout l;
  l.numWords = 6;
  l.stepBias = 0;
  l.bufferOffset = {0, 16, 15};
  l.bufferLength = {0, 0, 15};
  l.enablePacket = {1, 30, 1};
  l.outOfOrderId = {1, 24, 4};
  l.packetId = {1, 19, 5};
  l.packetType = {1, 16, 3};
  l.d1Stride = {2, 16, 15};
  l.iterationCurrent = {3, 26, 6};
  l.d0Size = {3, 17, 9};
  l.d2Stride = {3, 0, 15};
  l.d1Size = {4, 23, 9};
  l.iterationSize = {4, 17, 6};
  l.iterationStride = {4, 0, 15};
  l.nextBd = {5, 27, 4};
  l.useNextBd = {5, 26, 1};
  l.lockRelValue = {5, 18, 7};
  l.lockRelId = {5, 13, 4};
  l.lockAcqEnable = {5, 12, 1};
  l.lockAcqValue = {5, 5, 7};
  l.lockAcqId = {5, 0, 4};
  return l;
}

// The packet type is a channel setting on a memtile. The pads are MM2S-only.
static DmaBdLayout makeAIE4MemTileBdLayout() {
  DmaBdLayout l;
  l.numWords = 11;
  l.stepBias = 0;
  l.bufferOffset = {0, 0, 24};
  l.lockAcqValue = {1, 25, 7};
  l.bufferLength = {1, 0, 23};
  l.lockAcqId = {2, 20, 10};
  l.lockRelValue = {2, 11, 7};
  l.lockRelId = {2, 1, 10};
  l.lockAcqEnable = {2, 0, 1};
  l.d1Stride = {3, 0, 23};
  l.d2Stride = {4, 0, 23};
  l.d3Stride = {5, 0, 23};
  l.iterationStride = {6, 0, 23};
  l.iterationCurrent = {7, 22, 8};
  l.enablePacket = {7, 21, 1};
  l.packetId = {7, 16, 5};
  l.d0ZeroAfter = {7, 8, 8};
  l.d0ZeroBefore = {7, 0, 8};
  l.d2ZeroAfter = {8, 24, 8};
  l.d2ZeroBefore = {8, 16, 8};
  l.d1ZeroAfter = {8, 8, 8};
  l.d1ZeroBefore = {8, 0, 8};
  l.d1Size = {9, 19, 12};
  l.d0Size = {9, 5, 12};
  l.outOfOrderId = {9, 0, 4};
  l.nextBd = {10, 27, 4};
  l.useNextBd = {10, 26, 1};
  l.d2Size = {10, 14, 12};
  l.iterationSize = {10, 0, 8};
  return l;
}

// Word 1 holds address bits [31:2] in place, so the byte offset goes there
// as on AIE2. The packet type is a channel setting on a shim.
static DmaBdLayout makeAIE4ShimBdLayout() {
  DmaBdLayout l;
  l.numWords = 9;
  l.stepBias = 0;
  l.bufferOffset = {1, 0, 32};
  l.bufferLength = {2, 0, 32};
  l.lockAcqId = {3, 27, 5};
  l.lockAcqEnable = {3, 26, 1};
  l.burstLength = {3, 24, 2};
  l.d1Size = {3, 12, 12};
  l.d2Size = {3, 0, 12};
  l.d0Size = {4, 19, 12};
  l.lockRelValue = {4, 12, 7};
  l.lockRelId = {4, 7, 5};
  l.lockAcqValue = {4, 0, 7};
  l.enablePacket = {5, 31, 1};
  l.nextBd = {5, 27, 4};
  l.useNextBd = {5, 26, 1};
  l.d1Stride = {5, 0, 22};
  l.iterationCurrent = {6, 24, 6};
  l.d2Stride = {6, 0, 22};
  l.axcache = {7, 28, 4};
  l.iterationSize = {7, 22, 6};
  l.iterationStride = {7, 0, 22};
  l.d3Stride = {8, 10, 22};
  l.outOfOrderId = {8, 5, 4};
  l.packetId = {8, 0, 5};
  return l;
}

// Control/trace BDs: data BD word positions, no dimensions or locks; control
// length is 24 bits, trace has no packet fields.
static DmaBdLayout makeAIE4ShimLinearBdLayout(bool control) {
  DmaBdLayout l;
  l.numWords = 9;
  l.stepBias = 0;
  l.bufferOffset = {1, 0, 32};
  l.bufferLength = {2, 0, uint8_t(control ? 24 : 32)};
  l.burstLength = {3, 24, 2};
  l.nextBd = {5, 27, 4};
  l.useNextBd = {5, 26, 1};
  l.iterationCurrent = {6, 24, 6};
  l.axcache = {7, 28, 4};
  l.iterationSize = {7, 22, 6};
  l.iterationStride = {7, 0, 22};
  if (control) {
    l.enablePacket = {5, 31, 1};
    l.outOfOrderId = {8, 5, 4};
    l.packetId = {8, 0, 5};
  }
  return l;
}

const DmaBdLayout *AIE4TargetModel::getDmaBdLayout(AIETileType tileType) const {
  static const DmaBdLayout shim = makeAIE4ShimBdLayout();
  static const DmaBdLayout mem = makeAIE4MemTileBdLayout();
  static const DmaBdLayout core = makeAIE4CoreTileBdLayout();
  switch (tileType) {
  case AIETileType::ShimNOCTile:
    return &shim;
  case AIETileType::MemTile:
    return &mem;
  case AIETileType::CoreTile:
    return &core;
  default:
    return nullptr;
  }
}

const DmaBdLayout *
AIE4TargetModel::getDmaBdLayout(AIETileType tileType,
                                DMAChannelDir direction) const {
  static const DmaBdLayout control = makeAIE4ShimLinearBdLayout(true);
  static const DmaBdLayout trace = makeAIE4ShimLinearBdLayout(false);
  if (direction == DMAChannelDir::ControlMM2S)
    return tileType == AIETileType::ShimNOCTile ? &control : nullptr;
  if (direction == DMAChannelDir::TraceS2MM)
    return tileType == AIETileType::ShimNOCTile ? &trace : nullptr;
  return getDmaBdLayout(tileType);
}

uint64_t AIE4TargetModel::getDmaBdAddress(int col, int row, uint32_t bd_id,
                                          int channel,
                                          AIE::DMAChannelDir direction) const {
  bool mm2s = isMM2S(direction);
  uint64_t offset = 0;
  if (isShimNOCTile(col, row) && channel < 0) {
    // A data BD id is global across the two 16-BD banks.
    if (getDMAChannelBundle(direction) != WireBundle::DMA)
      report_fatal_error("AIE4TargetModel::getDmaBdAddress: a shim control "
                         "or trace BD's address depends on its channel");
    if (bd_id >= getNumBDs(AIETileType::ShimNOCTile))
      report_fatal_error("AIE4TargetModel::getDmaBdAddress: shim BD " +
                         Twine(bd_id) + " does not exist");
    offset = (bd_id < 16 ? 0x00018000 : 0x00058000) + (bd_id % 16) * 0x30;
  } else if (isShimNOCTile(col, row)) {
    if (channel >= static_cast<int>(getNumDMAChannels(col, row, direction)))
      aie4ChannelOutOfRange("getDmaBdAddress", col, row, channel);
    if (!isBdChannelAccessible(col, row, bd_id, channel, direction))
      report_fatal_error("AIE4TargetModel::getDmaBdAddress: shim BD " +
                         Twine(bd_id) + " is not in the pool of channel " +
                         Twine(channel));
    if (direction == AIE::DMAChannelDir::ControlMM2S) {
      // ControlMM2S channel 1 is in the upper application bank.
      offset = (channel == 0 ? 0x00018300 : 0x00058300) + bd_id * 0x30;
    } else if (direction == AIE::DMAChannelDir::TraceS2MM) {
      offset = 0x00018480 + bd_id * 0x30;
    } else {
      // bd_id is global across the two 16-BD banks; the register is indexed
      // bank-locally.
      bool upper = getBdPoolId(col, row, channel, direction) == 1;
      offset = (upper ? 0x00058000 : 0x00018000) + (bd_id % 16) * 0x30;
    }
  } else if (isMemTile(col, row)) {
    if (channel < 0)
      report_fatal_error("AIE4TargetModel::getDmaBdAddress: a memtile BD's "
                         "pool depends on its channel and direction");
    if (channel >= static_cast<int>(getNumDMAChannels(col, row, direction)))
      aie4ChannelOutOfRange("getDmaBdAddress", col, row, channel);
    // Each of the two application banks has five MM2S and four S2MM channels;
    // every channel owns 16 BDs at a 0x30-byte stride.
    int channelsPerBank = mm2s ? 5 : 4;
    offset = mm2s ? 0x00008C00 : 0x00008000;
    offset += (channel % channelsPerBank) * 16 * 0x30 + bd_id * 0x30;
    if (channel >= channelsPerBank)
      offset += 0x40000;
  } else if (isCoreTile(col, row)) {
    offset = 0x000AC000 + bd_id * 0x20;
  } else {
    llvm_unreachable("AIE4TargetModel::getDmaBdAddress called for non-DMA "
                     "tile");
  }
  return getTileAddress(col, row) | offset;
}

uint32_t AIE4TargetModel::getDmaBdAddressOffset(int col, int row) const {
  if (isShimNOCTile(col, row))
    return 0x4;
  return 0x0;
}

uint32_t
AIE4TargetModel::getDmaControlAddress(int col, int row, int channel,
                                      AIE::DMAChannelDir direction) const {
  bool mm2s = isMM2S(direction);
  if (channel < 0 ||
      channel >= static_cast<int>(getNumDMAChannels(col, row, direction)))
    aie4ChannelOutOfRange("getDmaControlAddress", col, row, channel);
  uint32_t offset = 0;
  if (isShimNOCTile(col, row)) {
    static constexpr uint32_t s2mm[] = {0x00018540, 0x00058540};
    static constexpr uint32_t mm2s4[] = {0x00018550, 0x00018558, 0x00058550,
                                         0x00058558};
    static constexpr uint32_t control[] = {0x00018560, 0x00058560};
    if (direction == AIE::DMAChannelDir::ControlMM2S)
      offset = control[channel];
    else if (direction == AIE::DMAChannelDir::TraceS2MM)
      offset = 0x00018548;
    else
      offset = mm2s ? mm2s4[channel] : s2mm[channel];
  } else if (isMemTile(col, row)) {
    int channelsPerBank = mm2s ? 5 : 4;
    offset = mm2s ? 0x00009E60 : 0x00009E00;
    offset += (channel % channelsPerBank) * 0x8;
    if (channel >= channelsPerBank)
      offset += 0x40000;
  } else if (isCoreTile(col, row)) {
    offset = (mm2s ? 0x000ACE10 : 0x000ACE00) + channel * 0x8;
  } else {
    llvm_unreachable("AIE4TargetModel::getDmaControlAddress called for "
                     "non-DMA tile");
  }
  return getTileAddress(col, row) | offset;
}

std::optional<uint32_t>
AIE4TargetModel::getLocalLockAddress(uint32_t lockId, TileID tile) const {
  constexpr uint32_t lockAddrOffset = 0x10;
  if (lockId >= getNumLocks(tile.col, tile.row))
    return std::nullopt;
  // Compute-tile locks live in the memory module.
  if (isCoreTile(tile.col, tile.row))
    return 0x000AE000 + lockAddrOffset * lockId;
  // Memtile (2 x 32) and shim (2 x 16) locks are split over two banks; the
  // offsets restart in the upper bank.
  uint32_t bankSize = getNumLocks(tile.col, tile.row) / 2;
  if (isMemTile(tile.col, tile.row) || isShimNOCTile(tile.col, tile.row)) {
    if (lockId < bankSize)
      return 0x00010000 + lockAddrOffset * lockId;
    return 0x00050000 + lockAddrOffset * (lockId - bankSize);
  }
  return std::nullopt;
}

// Window index of memtile (memCol, memRow) seen from (localCol, localRow):
// 0 = seven columns west, 7 = local, 14 = seven columns east.
static std::optional<uint32_t> aie4MemTileWindow(const AIETargetModel &tm,
                                                 int localCol, int localRow,
                                                 int memCol, int memRow) {
  constexpr int reach = 7;
  if (!tm.isValidTile({memCol, memRow}) || !tm.isMemTile(memCol, memRow) ||
      localRow != memRow)
    return std::nullopt;
  int delta = memCol - localCol;
  if (delta < -reach || delta > reach)
    return std::nullopt;
  return delta + reach;
}

std::optional<uint32_t>
AIE4TargetModel::getLockLocalBaseIndex(int localCol, int localRow, int lockCol,
                                       int lockRow) const {
  if (!isMemTile(localCol, localRow))
    return AIETargetModel::getLockLocalBaseIndex(localCol, localRow, lockCol,
                                                 lockRow);
  if (auto window =
          aie4MemTileWindow(*this, localCol, localRow, lockCol, lockRow))
    return *window * getNumLocks(lockCol, lockRow);
  return std::nullopt;
}

std::optional<uint32_t>
AIE4TargetModel::getMemLocalBaseAddress(int localCol, int localRow, int memCol,
                                        int memRow) const {
  if (!isMemTile(localCol, localRow))
    return AIETargetModel::getMemLocalBaseAddress(localCol, localRow, memCol,
                                                  memRow);
  constexpr uint32_t memTileWindowBase = 0x00B00000;
  if (auto window =
          aie4MemTileWindow(*this, localCol, localRow, memCol, memRow))
    return memTileWindowBase + *window * getMemTileSize();
  return std::nullopt;
}

std::vector<std::pair<uint32_t, uint32_t>>
AIE4TargetModel::getShimBurstEncodingsAndLengths() const {
  return {std::pair(0, 64), std::pair(1, 128), std::pair(2, 256),
          std::pair(3, 512)};
}

// Manager ports
uint32_t
AIE4TargetModel::getNumDestSwitchboxConnections(int col, int row,
                                                WireBundle bundle) const {
  if (isMemTile(col, row))
    switch (bundle) {
    case WireBundle::DMA:
    case WireBundle::North:
      return 8;
    case WireBundle::South:
      return 4;
    case WireBundle::TileControl:
      return 1;
    case WireBundle::NorthControl:
    case WireBundle::Switch32:
    // 32 bit ports
    case WireBundle::South32:
    case WireBundle::North32:
    case WireBundle::Switch512:
      return 2;
    case WireBundle::West32:
    case WireBundle::East32:
    default:
      return 0;
    }

  if (isShimNOCTile(col, row))
    switch (bundle) {
    case WireBundle::DMATrace:
      return 1;
    case WireBundle::DMA:
      return 2;
    case WireBundle::North:
      return 4;
    case WireBundle::West: {
      if (col == 0)
        return 0;
      return 2;
    }
    case WireBundle::East: {
      if (col == columns() - 1)
        return 0;
      return 2;
    }
    case WireBundle::TileControl:
      return 1;
    case WireBundle::NorthControl:
    case WireBundle::Switch32:
    // 32 bit ports
    case WireBundle::North32:
    case WireBundle::Switch512:
    case WireBundle::Controller32:
      return 2;
    case WireBundle::West32:
      if (col == 0)
        return 0;
      return 1;
    case WireBundle::East32:
      if (col == columns() - 1)
        return 0;
      return 1;
    case WireBundle::PLIO32:
    default:
      return 0;
    }

  switch (bundle) {
  case WireBundle::Core:
  case WireBundle::DMA:
  case WireBundle::NorthControl:
    return 2;
  case WireBundle::North: {
    if (row == rows() - 1)
      return 0;
    return 8;
  }
  case WireBundle::West: {
    if (col == 0)
      return 0;
    return 2;
  }
  case WireBundle::South:
    return 4;
  case WireBundle::East: {
    if (col == columns() - 1)
      return 0;
    return 2;
  }
  case WireBundle::TileControl:
  case WireBundle::Switch32:
    return 1;
  // 32 bit ports
  case WireBundle::South32:
  case WireBundle::North32:
    return 2;
  case WireBundle::West32:
  case WireBundle::East32:
  case WireBundle::Switch512:
    return 1;
  default:
    return 0;
  }
}

// Subordinate ports
uint32_t
AIE4TargetModel::getNumSourceSwitchboxConnections(int col, int row,
                                                  WireBundle bundle) const {

  if (isMemTile(col, row))
    switch (bundle) {
    case WireBundle::DMA:
      return 10;
    case WireBundle::North:
    case WireBundle::South:
      return 4;
    case WireBundle::SouthControl:
    case WireBundle::Switch32:
      return 2;
    // 32-bit ports
    case WireBundle::Trace32:
      return 1;
    case WireBundle::Control32:
    case WireBundle::South32:
    case WireBundle::North32:
    case WireBundle::Switch512:
      return 2;
    case WireBundle::West32:
    case WireBundle::East32:
    default:
      return 0;
    }

  if (isShimNOCTile(col, row))
    switch (bundle) {
    case WireBundle::DMA:
    case WireBundle::North:
      return 4;
    case WireBundle::West: {
      if (col == 0)
        return 0;
      return 2;
    }
    case WireBundle::East: {
      if (col == columns() - 1)
        return 0;
      return 2;
    }
    case WireBundle::DMAControl:
    case WireBundle::Switch32:
      return 2;
    // 32-bit ports
    case WireBundle::Trace32:
      return 1;
    case WireBundle::Control32:
    case WireBundle::North32:
    case WireBundle::Switch512:
    case WireBundle::Controller32:
      return 2;
    case WireBundle::West32:
      if (col == 0)
        return 0;
      return 1;
    case WireBundle::East32:
      if (col == columns() - 1)
        return 0;
      return 1;
    default:
      return 0;
    }

  // compute/core tile
  switch (bundle) {
  case WireBundle::Core:
  case WireBundle::DMA:
    return 1;
  case WireBundle::North: {
    if (row == rows() - 1)
      return 0;
    return 4;
  }
  case WireBundle::West: {
    if (col == 0)
      return 0;
    return 2;
  }
  case WireBundle::South:
    return 8;
  case WireBundle::East: {
    if (col == columns() - 1)
      return 0;
    return 2;
  }
  case WireBundle::SouthControl:
    return 2;
  case WireBundle::Switch32:
    return 1;
  // 32-bit ports
  case WireBundle::Trace32:
  case WireBundle::South32:
  case WireBundle::North32:
    return 2;
  case WireBundle::Control32:
  case WireBundle::West32:
  case WireBundle::East32:
  case WireBundle::Switch512:
    return 1;
  default:
    return 0;
  }
}

uint32_t AIE4TargetModel::getNumDestShimMuxConnections(int, int,
                                                       WireBundle) const {
  return 0;
}

uint32_t AIE4TargetModel::getNumSourceShimMuxConnections(int, int,
                                                         WireBundle) const {
  return 0;
}

// src == subordinate
// dst == manager
bool AIE4TargetModel::isLegalTileConnection(int col, int row,
                                            WireBundle srcBundle, int srcChan,
                                            WireBundle dstBundle,
                                            int dstChan) const {
  if (srcChan >= int(getNumSourceSwitchboxConnections(col, row, srcBundle)))
    return false;
  if (dstChan >= int(getNumDestSwitchboxConnections(col, row, dstBundle)))
    return false;

  auto isBundleInList = [](WireBundle bundle,
                           std::initializer_list<WireBundle> bundles) -> bool {
    return llvm::is_contained(bundles, bundle);
  };

  auto isBundle32 = [&](WireBundle bundle) -> bool {
    return isBundleInList(
        bundle,
        {WireBundle::Control32, WireBundle::Controller32, WireBundle::Trace32,
         WireBundle::South32, WireBundle::West32, WireBundle::North32,
         WireBundle::East32, WireBundle::Switch512, WireBundle::PLIO32});
  };

  // 32-bit switch is fully connected
  if (isBundle32(srcBundle) && isBundle32(dstBundle))
    return true;

  // Crossing between the 32-bit and 512-bit switches is a bridge wire.
  if (isBundle32(srcBundle) != isBundle32(dstBundle))
    return false;

  // Memtile
  if (isMemTile(col, row)) {

    // DMA Subordinate
    if (srcBundle == WireBundle::DMA) {
      // DMA -> DMA
      if ((dstBundle == WireBundle::DMA) &&
          ((srcChan <= 3) || (srcChan >= 6 && srcChan <= 9)))
        return srcChan == dstChan;
      // DMA -> South
      if (dstBundle == WireBundle::South) {
        switch (srcChan) {
        case 0:
        case 2:
          return dstChan == 0;
        case 1:
        case 3:
          return dstChan == 1;
        case 5:
        case 7:
          return dstChan == 2;
        case 6:
        case 8:
          return dstChan == 3;
        case 4:
        case 9:
          return true;
        default:
          return false;
        }
      }
      // DMA -> North
      if (dstBundle == WireBundle::North) {
        if (srcChan == 4)
          return dstChan == 0;
        if (srcChan == 9)
          return dstChan == 4;
        return true;
      }
      // DMA -> Switch32
      if (dstBundle == WireBundle::Switch32)
        return true;
      // DMA -> NorthControl, Control
      if (isBundleInList(dstBundle,
                         {WireBundle::NorthControl, WireBundle::TileControl})) {
        if (srcChan == 3 || srcChan == 4)
          return dstChan == 0;
        if (srcChan == 9 || srcChan == 10)
          return dstChan == 1;
      }
      return false;
    }

    // South Subordinate
    if (srcBundle == WireBundle::South) {
      // South -> DMA
      if (dstBundle == WireBundle::DMA) {
        if (srcChan == 0)
          return dstChan == 0 || dstChan == 2 || dstChan == 3;
        if (srcChan == 1)
          return dstChan == 1 || dstChan == 2 || dstChan == 3;
        if (srcChan == 2)
          return dstChan == 4 || dstChan == 6 || dstChan == 7;
        if (srcChan == 3)
          return dstChan == 5 || dstChan == 6 || dstChan == 7;
      }
      // South -> South
      if (dstBundle == WireBundle::South)
        return srcChan == dstChan;
      // South -> North, Switch32
      return isBundleInList(dstBundle,
                            {WireBundle::North, WireBundle::Switch32});
    }

    // North Subordinate
    if (srcBundle == WireBundle::North) {
      // North -> DMA
      if (dstBundle == WireBundle::DMA) {
        if (dstChan <= 1)
          return true;
        if (srcChan == 0)
          return dstChan == 2;
        if (srcChan == 1)
          return dstChan == 3;
        if (srcChan == 2)
          return dstChan == 4 || dstChan == 5 || dstChan == 6;
        if (srcChan == 3)
          return dstChan == 4 || dstChan == 5 || dstChan == 7;
      }
      // North -> North
      if (dstBundle == WireBundle::North) {
        if (srcChan == 0 && dstChan == 0)
          return true;
        if (srcChan == 1 && dstChan == 1)
          return true;
        if (srcChan == 2 && dstChan == 4)
          return true;
        if (srcChan == 3 && dstChan == 5)
          return true;
      }
      // North -> Control
      if (dstBundle == WireBundle::TileControl) {
        if (srcChan == 1 && dstChan == 0)
          return true;
        if (srcChan == 3)
          return true;
      }
      // North -> South, Switch32
      return isBundleInList(dstBundle,
                            {WireBundle::South, WireBundle::Switch32});
    }

    // SouthControl Subordinate
    if (srcBundle == WireBundle::SouthControl) {
      // SouthControl -> DMA
      if (dstBundle == WireBundle::DMA) {
        if (srcChan == 0 && dstChan == 3)
          return true;
        if (srcChan == 1 && dstChan == 7)
          return true;
      }
      // SouthControl -> NorthControl
      if (dstBundle == WireBundle::NorthControl)
        return srcChan == dstChan;
      // SouthControl -> Control
      if (dstBundle == WireBundle::TileControl)
        return srcChan == 1 || dstChan == 0;
      // SouthControl -> Switch32
      if (dstBundle == WireBundle::Switch32)
        return true;
      return false;
    }

    // Switch32 Subordinate
    if (srcBundle == WireBundle::Switch32) {
      // Switch32 and Switch512 are joined by the bridge, not a crossbar hop.
      if (isBundleInList(dstBundle,
                         {WireBundle::Switch32, WireBundle::Switch512}))
        return false;
      if (isBundleInList(dstBundle,
                         {WireBundle::TileControl, WireBundle::NorthControl}))
        return srcChan == dstChan;
      return true;
    }

    return false;
  }

  // Shimtile
  if (isShimNOCorPLTile(col, row)) {
    // The trace DMA accepts cardinal inputs and the 32b bridge only.
    if (dstBundle == WireBundle::DMATrace)
      return isBundleInList(srcBundle,
                            {WireBundle::North, WireBundle::East,
                             WireBundle::West, WireBundle::Switch32});

    // DMA subordinate
    if (srcBundle == WireBundle::DMA) {
      if (dstBundle == WireBundle::DMA) {
        if (srcChan == 0 || srcChan == 2)
          return srcChan == dstChan;
        return false;
      }
      if (isBundleInList(dstBundle,
                         {WireBundle::NorthControl, WireBundle::TileControl})) {
        if (srcChan <= 1 && dstChan == 0)
          return true;
        if (srcChan >= 2 && dstChan == 1)
          return true;
        return false;
      }
      return isBundleInList(dstBundle,
                            {WireBundle::West, WireBundle::North,
                             WireBundle::East, WireBundle::Switch32});
    }
    // North, East, West subordinate
    if (isBundleInList(srcBundle, {WireBundle::West, WireBundle::North,
                                   WireBundle::East})) {
      if (srcBundle == dstBundle)
        return srcChan == dstChan;
      if (isBundleInList(dstBundle,
                         {WireBundle::DMA, WireBundle::West, WireBundle::North,
                          WireBundle::East, WireBundle::Switch32}))
        return true;
      if (dstBundle == WireBundle::TileControl) {
        if (dstChan == 1)
          return (srcBundle == WireBundle::North) && (srcChan == 3);
        if (srcBundle == WireBundle::North)
          return (srcChan == 1) || (srcChan == 3);
        return true;
      }
      if (dstBundle == WireBundle::NorthControl) {
        if (srcBundle != WireBundle::North)
          return true;
        if (srcChan == 3)
          return true;
        if (srcChan == 1 && dstChan == 0)
          return true;
        return false;
      }
      return false;
    }
    // Control mm2s subordinate
    if (srcBundle == WireBundle::DMAControl) {
      if (isBundleInList(dstBundle, {WireBundle::West, WireBundle::East}))
        return (srcChan == 0) || (dstChan == 1);
      if (dstBundle == WireBundle::North) {
        if (dstChan <= 1)
          return srcChan == 0;
        if (dstChan >= 2)
          return srcChan == 1;
      }
      if (isBundleInList(dstBundle,
                         {WireBundle::NorthControl, WireBundle::TileControl,
                          WireBundle::Switch32})) {
        if (srcChan == dstChan)
          return true;
        if (dstBundle == WireBundle::TileControl)
          return dstChan == 0;
        return false;
      }
    }
    // Switch32 subordinate
    if (srcBundle == WireBundle::Switch32) {
      if (isBundleInList(dstBundle,
                         {WireBundle::DMA, WireBundle::West, WireBundle::North,
                          WireBundle::East, WireBundle::NorthControl}))
        return true;
      if (dstBundle == WireBundle::TileControl)
        return srcChan == dstChan;
    }
    // Switch512 is a 32-bit switch port; handled by the rule above.
    return false;
  }

  // Coretile
  if (isCoreTile(col, row)) {
    // Core subordinate
    switch (srcBundle) {
    default:
      return false;
    case WireBundle::Core:
      if (dstBundle == WireBundle::DMA)
        return dstChan == 1;
      if (dstBundle == WireBundle::NorthControl)
        return dstChan == 0;
      return isBundleInList(dstBundle,
                            {WireBundle::South, WireBundle::East,
                             WireBundle::West, WireBundle::North,
                             WireBundle::TileControl, WireBundle::Switch32});
    // DMA subordinate
    case WireBundle::DMA:
      if (dstBundle == WireBundle::DMA)
        return dstChan == 0;
      return isBundleInList(dstBundle,
                            {WireBundle::Core, WireBundle::South,
                             WireBundle::East, WireBundle::West,
                             WireBundle::North, WireBundle::NorthControl,
                             WireBundle::TileControl, WireBundle::Switch32});
    // North, South subordinate
    case WireBundle::North:
    case WireBundle::South:
      if (srcBundle == dstBundle) {
        if (srcChan == 0 || srcChan == 1)
          return srcChan == dstChan;
        if (srcChan == 4 || srcChan == 5)
          return (srcChan - 2) == dstChan;
        return false;
      }
      return isBundleInList(dstBundle, {WireBundle::Core, WireBundle::DMA,
                                        WireBundle::West, WireBundle::North,
                                        WireBundle::South, WireBundle::East,
                                        WireBundle::Switch32});
    // East, West subordinate
    case WireBundle::East:
    case WireBundle::West:
      if (dstBundle == srcBundle)
        return srcChan == dstChan;
      return isBundleInList(
          dstBundle, {WireBundle::Core, WireBundle::DMA, WireBundle::South,
                      WireBundle::East, WireBundle::West, WireBundle::North,
                      WireBundle::NorthControl, WireBundle::TileControl,
                      WireBundle::Switch32});
    // SouthControl subordinate
    case WireBundle::SouthControl:
      if (isBundleInList(dstBundle, {WireBundle::Core, WireBundle::DMA}))
        return srcChan == dstChan;
      if (isBundleInList(dstBundle, {WireBundle::East, WireBundle::West}))
        return dstChan == 1 || srcChan == 0;
      if (dstBundle == WireBundle::NorthControl)
        return srcChan == 1 || dstChan == 0;
      return isBundleInList(dstBundle,
                            {WireBundle::TileControl, WireBundle::Switch32});
    // Switch512 is a 32-bit switch port; handled by the rule above.
    case (WireBundle::Switch512):
      return false;
    // Switch32 subordinate (port on the 512-bit switch fed by the bridge)
    case (WireBundle::Switch32):
      return (isBundleInList(
          dstBundle, {WireBundle::Core, WireBundle::DMA, WireBundle::South,
                      WireBundle::East, WireBundle::West, WireBundle::North,
                      WireBundle::NorthControl, WireBundle::TileControl,
                      WireBundle::Switch512}));
    }
  }
  return false;
}

} // namespace AIE
} // namespace xilinx
