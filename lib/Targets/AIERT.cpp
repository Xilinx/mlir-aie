//===- AIERT.cpp ------------------------------------------------*- C++ -*-===//
//
// Copyright (C) 2024 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "aie/Targets/AIERT.h"
#include "aie/Targets/AIETargetShared.h"

#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallSet.h"

extern "C" {
#include "aie_codegen.h"
#include "aie_codegen_inc/xaie_helper.h"
}

#include <algorithm>
#include <array>
#include <filesystem>
#include <set>

#define AIERC_STR(x) x, #x
static const std::map<AieRC, std::string> AIERCTOSTR = {
    {AIERC_STR(XAIE_OK)},
    {AIERC_STR(XAIE_ERR)},
    {AIERC_STR(XAIE_INVALID_DEVICE)},
    {AIERC_STR(XAIE_INVALID_RANGE)},
    {AIERC_STR(XAIE_INVALID_ARGS)},
    {AIERC_STR(XAIE_INVALID_TILE)},
    {AIERC_STR(XAIE_ERR_STREAM_PORT)},
    {AIERC_STR(XAIE_INVALID_DMA_TILE)},
    {AIERC_STR(XAIE_INVALID_BD_NUM)},
    {AIERC_STR(XAIE_ERR_OUTOFBOUND)},
    {AIERC_STR(XAIE_INVALID_DATA_MEM_ADDR)},
    {AIERC_STR(XAIE_INVALID_ELF)},
    {AIERC_STR(XAIE_CORE_STATUS_TIMEOUT)},
    {AIERC_STR(XAIE_INVALID_CHANNEL_NUM)},
    {AIERC_STR(XAIE_INVALID_LOCK)},
    {AIERC_STR(XAIE_INVALID_DMA_DIRECTION)},
    {AIERC_STR(XAIE_INVALID_PLIF_WIDTH)},
    {AIERC_STR(XAIE_INVALID_LOCK_ID)},
    {AIERC_STR(XAIE_INVALID_LOCK_VALUE)},
    {AIERC_STR(XAIE_LOCK_RESULT_FAILED)},
    {AIERC_STR(XAIE_INVALID_DMA_DESC)},
    {AIERC_STR(XAIE_INVALID_ADDRESS)},
    {AIERC_STR(XAIE_FEATURE_NOT_SUPPORTED)},
    {AIERC_STR(XAIE_INVALID_BURST_LENGTH)},
    {AIERC_STR(XAIE_INVALID_BACKEND)},
    {AIERC_STR(XAIE_INSUFFICIENT_BUFFER_SIZE)},
    {AIERC_STR(XAIE_INVALID_API_POINTER)},
    {AIERC_STR(XAIE_NOT_SUPPORTED)},
    {AIERC_STR(XAIE_INVALID_APP_MODE)},
    {AIERC_STR(XAIE_ERR_MAX)}};
#undef AIERC_STR

static const std::map<xilinx::AIE::WireBundle, StrmSwPortType>
    WIRE_BUNDLE_TO_STRM_SW_PORT_TYPE = {
        {xilinx::AIE::WireBundle::Core, StrmSwPortType::CORE},
        {xilinx::AIE::WireBundle::DMA, StrmSwPortType::DMA},
        {xilinx::AIE::WireBundle::TileControl, StrmSwPortType::CTRL},
        {xilinx::AIE::WireBundle::FIFO, StrmSwPortType::FIFO},
        {xilinx::AIE::WireBundle::South, StrmSwPortType::SOUTH},
        {xilinx::AIE::WireBundle::West, StrmSwPortType::WEST},
        {xilinx::AIE::WireBundle::North, StrmSwPortType::NORTH},
        {xilinx::AIE::WireBundle::East, StrmSwPortType::EAST},
        // missing PLIO from WireBundle
        // missing NOC from WireBundle
        {xilinx::AIE::WireBundle::Trace, StrmSwPortType::TRACE},
        // AIE4 ports of the 512-bit switch.
        {xilinx::AIE::WireBundle::DMATrace, StrmSwPortType::DMA_Trace},
        {xilinx::AIE::WireBundle::DMAControl, StrmSwPortType::DMA_CTRL},
        {xilinx::AIE::WireBundle::NorthControl, StrmSwPortType::NORTH_CTRL},
        {xilinx::AIE::WireBundle::SouthControl, StrmSwPortType::SOUTH_CTRL},
        {xilinx::AIE::WireBundle::Switch32, StrmSwPortType::SWITCH_32b},
        // AIE4 ports of the 32-bit switch.
        {xilinx::AIE::WireBundle::Control32, StrmSwPortType::_32B_CTRL},
        {xilinx::AIE::WireBundle::Trace32, StrmSwPortType::_32B_TRACE},
        {xilinx::AIE::WireBundle::South32, StrmSwPortType::_32B_SOUTH},
        {xilinx::AIE::WireBundle::West32, StrmSwPortType::_32B_WEST},
        {xilinx::AIE::WireBundle::North32, StrmSwPortType::_32B_NORTH},
        {xilinx::AIE::WireBundle::East32, StrmSwPortType::_32B_EAST},
        {xilinx::AIE::WireBundle::Switch512, StrmSwPortType::_32B_SWITCH_512b},
        {xilinx::AIE::WireBundle::Controller32, StrmSwPortType::_32B_UCTRLR},
        {xilinx::AIE::WireBundle::PLIO32, StrmSwPortType::_32B_PL},
};

static XAie_DmaDirection toXAieDmaDirection(xilinx::AIE::DMAChannelDir dir) {
  switch (dir) {
  case xilinx::AIE::DMAChannelDir::S2MM:
    return DMA_S2MM;
  case xilinx::AIE::DMAChannelDir::MM2S:
    return DMA_MM2S;
  case xilinx::AIE::DMAChannelDir::ControlMM2S:
    return DMA_MM2S_CTRL;
  case xilinx::AIE::DMAChannelDir::TraceS2MM:
    return DMA_S2MM_TRACE;
  }
  llvm_unreachable("unknown DMAChannelDir");
}

#ifndef NDEBUG

// https://stackoverflow.com/a/32230306
template <typename H1>
static llvm::raw_ostream &showAIEXRTArgs(llvm::raw_ostream &out,
                                         const char *label, H1 &&value) {
  return out << label << "=" << std::forward<H1>(value);
}

template <typename H1, typename... T>
static llvm::raw_ostream &showAIEXRTArgs(llvm::raw_ostream &out,
                                         const char *label, H1 &&value,
                                         T &&...rest) {
  const char *pcomma = strchr(label, ',');
  return showAIEXRTArgs(out.write(label, pcomma - label)
                            << "=" << std::forward<H1>(value) << ',',
                        pcomma + 1, std::forward<T>(rest)...);
}

static llvm::raw_ostream &operator<<(llvm::raw_ostream &os,
                                     const XAie_LocType &loc);

static llvm::raw_ostream &operator<<(llvm::raw_ostream &os,
                                     const XAie_Lock &lock);

static llvm::raw_ostream &operator<<(llvm::raw_ostream &os,
                                     const XAie_Packet &packet);

#define SHOW_AIERT_ARGS(os, ...) showAIEXRTArgs(os, #__VA_ARGS__, __VA_ARGS__)

// So that we can use the pattern if(auto r = TRY_XAIE_API...) { // r is nonzero
// }
static_assert(XAIE_OK == 0);

#define TRY_XAIE_API_FATAL_ERROR(API, ...)                                     \
  do {                                                                         \
    LLVM_DEBUG(llvm::dbgs() << "trying XAIE API: " << #API << " with args: "); \
    LLVM_DEBUG(SHOW_AIERT_ARGS(llvm::dbgs(), __VA_ARGS__));                    \
    LLVM_DEBUG(llvm::dbgs() << "\n");                                          \
    if (auto r = API(__VA_ARGS__))                                             \
      llvm::report_fatal_error(llvm::Twine(#API " failed with ") +             \
                               AIERCTOSTR.at(r));                              \
  } while (0)

#define TRY_XAIE_API_EMIT_ERROR(OP, API, ...)                                  \
  do {                                                                         \
    LLVM_DEBUG(llvm::dbgs() << "trying XAIE API: " << #API << " with args: "); \
    LLVM_DEBUG(SHOW_AIERT_ARGS(llvm::dbgs(), __VA_ARGS__));                    \
    LLVM_DEBUG(llvm::dbgs() << "\n");                                          \
    if (auto r = API(__VA_ARGS__))                                             \
      return OP.emitOpError() << #API " failed with " << AIERCTOSTR.at(r);     \
  } while (0)

#define TRY_XAIE_API_LOGICAL_RESULT(API, ...)                                  \
  do {                                                                         \
    LLVM_DEBUG(llvm::dbgs() << "trying XAIE API: " << #API << " with args: "); \
    LLVM_DEBUG(SHOW_AIERT_ARGS(llvm::dbgs(), __VA_ARGS__));                    \
    LLVM_DEBUG(llvm::dbgs() << "\n");                                          \
    if (auto r = API(__VA_ARGS__)) {                                           \
      llvm::errs() << #API " failed with " << AIERCTOSTR.at(r);                \
      return failure();                                                        \
    }                                                                          \
  } while (0)

#else

#define TRY_XAIE_API_FATAL_ERROR(API, ...)                                     \
  do {                                                                         \
    if (auto r = API(__VA_ARGS__))                                             \
      llvm::report_fatal_error(llvm::Twine(#API " failed with ") +             \
                               AIERCTOSTR.at(r));                              \
  } while (0)

#define TRY_XAIE_API_EMIT_ERROR(OP, API, ...)                                  \
  do {                                                                         \
    if (auto r = API(__VA_ARGS__))                                             \
      return OP.emitOpError() << #API " failed with " << AIERCTOSTR.at(r);     \
  } while (0)

#define TRY_XAIE_API_LOGICAL_RESULT(API, ...)                                  \
  do {                                                                         \
    if (auto r = API(__VA_ARGS__)) {                                           \
      llvm::errs() << #API " failed with " << AIERCTOSTR.at(r);                \
      return failure();                                                        \
    }                                                                          \
  } while (0)

#endif

using namespace mlir;
using namespace xilinx;

#define DEBUG_TYPE "aie-aiert"

llvm::raw_ostream &operator<<(llvm::raw_ostream &os, const XAie_LocType &loc) {
  os << "XAie_LocType(col: " << std::to_string(loc.Col)
     << ", row: " << std::to_string(loc.Row) << ")";
  return os;
}

llvm::raw_ostream &operator<<(llvm::raw_ostream &os, const XAie_Lock &lock) {
  os << "XAie_Lock(id: " << std::to_string(lock.LockId)
     << ", val: " << std::to_string(lock.LockVal) << ")";
  return os;
}

llvm::raw_ostream &operator<<(llvm::raw_ostream &os,
                              const XAie_Packet &packet) {
  os << "XAie_Packet(id: " << std::to_string(packet.PktId)
     << ", type: " << std::to_string(packet.PktType) << ")";
  return os;
}

#define XAIE_BASE_ADDR 0x40000000
#define XAIE_SHIM_ROW 0
#define XAIE_MEM_TILE_ROW_START 1
#define XAIE_PARTITION_BASE_ADDR 0x0
// Base address of the AIE array on Versal devices, as used by
// AIETargetXAIEV2.cpp. CDO addresses for these devices are absolute.
#define XAIE_VERSAL_BASE_ADDR 0x20000000000ULL

#define NPI_ADDR 0x0
#define EVEN_BD_NUM_START 0
#define ODD_BD_NUM_START 24

// Per-channel packet type where it is a channel setting, keyed by
// (col, row, channel).
using ChannelPacketTypes = llvm::DenseMap<std::tuple<int, int, int>, int>;

struct xilinx::AIE::AIERTControl::AIERtImpl {
  XAie_Config configPtr;
  XAie_DevInst devInst;

  // One Location per recorded XAie_TxnCmd, indexed by position in
  // XAie_TxnInst::CmdBuf. Populated by TxnLocBracket scopes.
  std::vector<mlir::Location> txnCmdLocs;

  // One Location per operation in the exported transaction binary. Derived
  // from txnCmdLocs by exportSerializedTransaction().
  std::vector<mlir::Location> txnOpLocs;

  ChannelPacketTypes channelPacketTypes;
};

// Walk DevInst->TxnList to find the active XAie_TxnInst (single-threaded
// compilation: at most one). Returns null if no transaction is being
// recorded. The XAie_TxnInst struct and TxnList layout are part of
// aie-codegen's public xaiegbl.h, so this only depends on the public header.
static XAie_TxnInst *getActiveTxnInst(XAie_DevInst &devInst) {
  XAie_List *node = devInst.TxnList.Next;
  if (!node)
    return nullptr;
  return reinterpret_cast<XAie_TxnInst *>(reinterpret_cast<char *>(node) -
                                          offsetof(XAie_TxnInst, Node));
}

static uint32_t getActiveTxnNumCmds(XAie_DevInst &devInst) {
  XAie_TxnInst *inst = getActiveTxnInst(devInst);
  return inst ? inst->NumCmds : 0;
}

xilinx::AIE::TxnLocBracket::TxnLocBracket(AIERTControl &c, mlir::Location l)
    : ctl(c), loc(l), startCmds(c.getCurrentTxnNumCmds()) {}

xilinx::AIE::TxnLocBracket::~TxnLocBracket() {
  uint32_t endCmds = ctl.getCurrentTxnNumCmds();
  if (endCmds <= startCmds)
    return;
  // Only record meaningful locations. Falling through (no entry) lets the
  // downstream emitter use its fallback (device.getLoc()), which preserves
  // the pre-existing behavior for source ops that don't carry a real loc.
  if (mlir::isa<mlir::UnknownLoc>(loc))
    return;
  ctl.recordTxnLocRange(startCmds, endCmds, loc);
}

xilinx::AIE::AIERTControl::~AIERTControl() { XAie_Finish(&aiert->devInst); }

LogicalResult xilinx::AIE::AIERTControl::isSupported(Operation *op,
                                                     const AIETargetModel &tm) {
  if (!isa<AIE4TargetModel>(tm))
    return success();
  // Refuse what cannot be configured on AIE4 yet rather than drop it.
  WalkResult result = op->walk<WalkOrder::PreOrder>([&](Operation *inner) {
    if (isa<RuntimeSequenceOp>(inner))
      return WalkResult::skip();
    if (auto buffer = dyn_cast<BufferOp>(inner)) {
      // aie-codegen writes data memory at its offset from the tile base,
      // without the data memory's own offset within the tile window.
      TileOp tile = buffer.getTileOp();
      if (buffer.getInitialValue() &&
          tm.getDataMemoryOffset(tile.colIndex(), tile.rowIndex()) != 0) {
        buffer.emitOpError("initial values of buffers on tile (")
            << tile.colIndex() << ", " << tile.rowIndex()
            << ") cannot be written through aie-codegen on the AIE4 "
               "architecture yet: aie-codegen does not offset them by the "
               "tile's data memory base";
        return WalkResult::interrupt();
      }
    }
    return WalkResult::advance();
  });
  return failure(result.wasInterrupted());
}

xilinx::AIE::AIERTControl::AIERTControl(const AIE::AIETargetModel &tm)
    : targetModel(tm), aiert(std::make_unique<AIERtImpl>()) {
  // The first column in the NPU lacks a shim tile.  AIE-RT exposes some of
  // the internals about how this is modeled in a somewhat awkward way.
  size_t partitionStartCol =
      tm.hasProperty(AIE::AIETargetModel::IsVirtualized) ? 1 : 0;
  size_t partitionNumCols = tm.columns();
  size_t deviceRows = tm.rows();
  size_t deviceCols = tm.columns() + partitionStartCol;
  bool isNPU = tm.hasProperty(AIE::AIETargetModel::IsNPU);
  uint64_t baseAddr = isNPU ? XAIE_BASE_ADDR : XAIE_VERSAL_BASE_ADDR;
  uint64_t partBaseAddr =
      isNPU ? XAIE_PARTITION_BASE_ADDR : XAIE_VERSAL_BASE_ADDR;

  // Don't put this in the target model, because it's XAIE specific.
  unsigned char devGen = XAIE_DEV_GEN_AIE;
  switch (tm.getTargetArch()) {
  case AIEArch::AIE1: // probably unreachable.
    devGen = XAIE_DEV_GEN_AIE;
    break;
  case AIEArch::AIE2:
    // aie-codegen models non-NPU (Versal AIE-ML) devices as AIEML, as
    // AIETargetXAIEV2.cpp does.
    devGen = isNPU ? XAIE_DEV_GEN_AIE2IPU : XAIE_DEV_GEN_AIEML;
    break;
  case AIEArch::AIE2p:
    devGen = XAIE_DEV_GEN_AIE2P_STRIX_B0;
    break;
  case AIEArch::AIE2ps:
    // AIE2PS configures the array through a CERT ELF instead of CDO or an
    // xclbin (see AIE2PSTargetModel), so it has no aie-codegen device
    // generation. Listed here so that a new AIEArch still raises -Wswitch.
    llvm::report_fatal_error(
        "aie-codegen configuration is not supported for the "
        "AIE2PS architecture");
  case AIEArch::AIE4:
    // Callers diagnose what is not supported yet (see isSupported()).
    devGen = XAIE_DEV_GEN_AIE4;
    break;
  }
  aiert->configPtr = XAie_Config{
      /*AieGen*/ devGen,
      /*BaseAddr*/ baseAddr,
      /*ColShift*/ static_cast<uint8_t>(tm.getColumnShift()),
      /*RowShift*/ static_cast<uint8_t>(tm.getRowShift()),
      /*NumRows*/ static_cast<uint8_t>(deviceRows),
      /*NumCols*/ static_cast<uint8_t>(deviceCols),
      /*ShimRowNum*/ XAIE_SHIM_ROW,
      /*MemTileRowStart*/ XAIE_MEM_TILE_ROW_START,
      /*MemTileNumRows*/ static_cast<uint8_t>(tm.getNumMemTileRows()),
      /*AieTileRowStart*/
      static_cast<uint8_t>(XAIE_MEM_TILE_ROW_START + tm.getNumMemTileRows()),
      /*AieTileNumRows*/
      static_cast<uint8_t>(tm.rows() - tm.getNumMemTileRows() - 1),
      /*PartProp*/ {},
      /*ShimTileNumRowsNorth*/ 0,
      /*ShimTileNumRowsSouth*/ 0};
  // Value-initialize instead of using XAie_InstDeclare, whose `= { 0 }`
  // trips -Wmissing-field-initializers. Both zero every field.
  aiert->devInst = XAie_DevInst{};
  TRY_XAIE_API_FATAL_ERROR(XAie_SetupPartitionConfig, &aiert->devInst,
                           partBaseAddr, partitionStartCol, partitionNumCols);
  TRY_XAIE_API_FATAL_ERROR(XAie_CfgInitialize, &aiert->devInst,
                           &aiert->configPtr);
  TRY_XAIE_API_FATAL_ERROR(XAie_UpdateNpiAddr, &aiert->devInst, NPI_ADDR);
}

LogicalResult xilinx::AIE::AIERTControl::setIOBackend(bool aieSim,
                                                      bool xaieDebug) {
  // Quoting: The instance of a device must be always declared using this
  // macro. In the future, the same macro will be expanded to
  // allocate more memory from the user application for resource
  // management.
  if (aieSim) {
    TRY_XAIE_API_FATAL_ERROR(XAie_SetIOBackend, &aiert->devInst,
                             XAIE_IO_BACKEND_SIM);
  } else if (xaieDebug)
    TRY_XAIE_API_FATAL_ERROR(XAie_SetIOBackend, &aiert->devInst,
                             XAIE_IO_BACKEND_DEBUG);
  else
    TRY_XAIE_API_FATAL_ERROR(XAie_SetIOBackend, &aiert->devInst,
                             XAIE_IO_BACKEND_CDO);
  return success();
}

static LogicalResult
configureLocksInBdBlock(const AIE::AIETargetModel &targetModel,
                        XAie_DmaDesc &dmaTileBd, Block &block, int col, int row,
                        bool outOfOrder) {
  LLVM_DEBUG(llvm::dbgs() << "\nstart configuring bds\n");
  AIE::UseLockOp acquire, release;
  if (failed(AIE::verifyBdLockPair(block, outOfOrder, acquire, release)))
    return failure();
  std::optional<int> acqValue, relValue, acqLockId, relLockId;
  bool acqEn = false;

  // A memtile BD may use locks of its neighbours, so each lock ID is offset
  // by the base index of the tile that owns that lock.
  auto lockIdFor = [&](AIE::LockOp lock) {
    int id = lock.getLockIDValue();
    if (targetModel.isMemTile(col, row))
      if (auto offset = targetModel.getLockLocalBaseIndex(
              col, row, lock.colIndex(), lock.rowIndex()))
        id += *offset;
    return id;
  };
  for (auto op : block.getOps<AIE::UseLockOp>()) {
    auto lock = cast<AIE::LockOp>(op.getLock().getDefiningOp());
    switch (op.getAction()) {
    case AIE::LockAction::Acquire:
    case AIE::LockAction::AcquireGreaterEqual: {
      acqEn = op.getAcqEn();
      acqLockId = lockIdFor(lock);
      auto value = op.getConstantValue();
      if (failed(value))
        return failure();
      int32_t v = *value; // NOLINT(bugprone-unchecked-optional-access)
      if (op.acquireGE())
        v = -v;
      acqValue = v;
      break;
    }
    case AIE::LockAction::Release: {
      relLockId = lockIdFor(lock);
      auto value = op.getConstantValue();
      if (failed(value))
        return failure();
      relValue = value;
      break;
    }
    }
  }

  // no RelEn in the arch spec even though the API requires you to set it?
  bool relEn = false;
  if (!acqLockId) {
    // Release-only BD: point the disabled acquire lock at the release lock
    // so XAie_LockInit gets a valid id.
    acqLockId = relLockId;
    acqValue = 0;
  }
  if (!relLockId) {
    // Acquire-only BD: a release value of 0 releases nothing.
    relLockId = acqLockId;
    relValue = 0;
  }
  if (!acqLockId || !acqValue || !relLockId || !relValue)
    llvm::reportFatalInternalError("lock values must be resolved before init");
  XAie_Lock acqLock = XAie_LockInit(acqLockId.value(), acqValue.value());
  XAie_Lock relLock = XAie_LockInit(relLockId.value(), relValue.value());
  TRY_XAIE_API_EMIT_ERROR((*block.getOps<AIE::UseLockOp>().begin()),
                          dmaTileBd.DmaMod->SetLock, &dmaTileBd, acqLock,
                          relLock, acqEn, relEn);
  return success();
}

// aie-codegen takes a shim BD's burst length in beats of the shim's AXI data
// bus rather than in bytes: 16-byte beats before AIE4, 64-byte beats on AIE4.
static uint32_t getXAieBurstBeatBytes(const AIE::AIETargetModel &targetModel) {
  return isa<AIE::AIE4TargetModel>(targetModel) ? 64 : 16;
}

// Whether the channel's BDs come from a private pool
// (XAie_DmaWriteBdPvtBuffPool).
static bool usesPrivateBdPool(const AIE::AIETargetModel &targetModel, int col,
                              int row, AIE::DMAChannelDir dir) {
  return targetModel.hasChannelLocalBdIds(col, row) ||
         AIE::getDMAChannelBundle(dir) != AIE::WireBundle::DMA;
}

// Whether the packet type is a channel setting rather than a BD field.
static bool hasChannelPacketType(const AIE::AIETargetModel &targetModel,
                                 int col, int row, AIE::DMAChannelDir dir) {
  const AIE::DmaBdLayout *layout = targetModel.getDmaBdLayout(col, row, dir);
  return layout && !layout->packetType.exists();
}

static LogicalResult
configureBdInBlock(const AIE::AIETargetModel &targetModel,
                   XAie_DevInst *devInst, XAie_DmaDesc &dmaTileBd, Block &block,
                   int col, int row, int channel, AIE::DMAChannelDir dir,
                   int bdId, std::optional<int> nextBdId,
                   ChannelPacketTypes &channelPacketTypes, bool writeBd) {
  std::optional<int> packetType;
  std::optional<int> packetID;

  // Below should go
  auto maybePacketOps = block.getOps<AIE::DMABDPACKETOp>();
  if (!maybePacketOps.empty()) {
    if (llvm::range_size(maybePacketOps) != 1)
      return (*std::next(maybePacketOps.begin()))
          .emitOpError("is a second aie.dma_bd_packet in this buffer "
                       "descriptor block");
    auto packetOp = *maybePacketOps.begin();
    packetType = packetOp.getPacketType();
    packetID = packetOp.getPacketID();
  }

  auto bdOp = *block.getOps<AIE::DMABDOp>().begin();

  if (targetModel.isShimNOCTile(col, row)) {
    // write them out like this so they show up with names in debug prints
    uint8_t smid = 0;
    uint32_t burstLen =
        getShimBurstLengthBytes(targetModel, bdOp.getBurstLength());
    uint8_t qOs = 0;
    uint8_t cache = static_cast<uint8_t>(bdOp.getAxcacheOrDefault());
    uint8_t secure = 0;
    TRY_XAIE_API_EMIT_ERROR(bdOp, XAie_DmaSetAxi, &dmaTileBd, smid,
                            burstLen / getXAieBurstBeatBytes(targetModel), qOs,
                            cache, secure);
  }

  // get address from BufferOp (core,mem) or ExternalBufferOp (shim)
  uint64_t baseAddr = 0;
  if (targetModel.isShimNOCTile(col, row)) {
    auto bufferOp =
        cast<AIE::ExternalBufferOp>(bdOp.getBuffer().getDefiningOp());
    // external buffers aren't required to have an address here because the
    // address might get patched later or the default of zero might be a valid
    // address.
    if (auto addr = bufferOp.getAddress())
      baseAddr = *addr; // NOLINT(bugprone-unchecked-optional-access)
  } else {
    auto bufferOp = cast<AIE::BufferOp>(bdOp.getBuffer().getDefiningOp());
    auto addr = bufferOp.getAddress();
    if (!addr)
      return bufferOp.emitError("buffer must have address assigned");
    baseAddr = *addr; // NOLINT(bugprone-unchecked-optional-access)
  }

  if (targetModel.isMemTile(col, row)) {
    // check if buffer is allocated on the same memtile, the west, or the east
    // one
    auto bufferOp = cast<AIE::BufferOp>(bdOp.getBuffer().getDefiningOp());
    auto bufferRow = bufferOp.getTileOp().getRow();
    auto bufferCol = bufferOp.getTileOp().getCol();
    auto addrOffset =
        targetModel.getMemLocalBaseAddress(col, row, bufferCol, bufferRow);
    if (addrOffset)
      baseAddr += addrOffset.value();
  }

  // Runtime-valued sizes/strides are not supported on this static lowering
  // path.
  for (mlir::OpFoldResult s : bdOp.getMixedSizes())
    if (!mlir::getConstantIntValue(s))
      return bdOp->emitOpError(
          "runtime-valued BD size/stride is not supported on the static XAIE "
          "lowering path; use compile-time constant sizes");
  for (mlir::OpFoldResult s : bdOp.getMixedStrides())
    if (!mlir::getConstantIntValue(s))
      return bdOp->emitOpError(
          "runtime-valued BD size/stride is not supported on the static XAIE "
          "lowering path; use compile-time constant sizes");
  // The owning storage must outlive the ArrayRef used below.
  std::optional<llvm::SmallVector<AIE::BDDimLayoutAttr>> dimsStorage =
      bdOp.getConstantDimensions();
  if (!dimsStorage)
    return bdOp->emitOpError("internal error folding BD dimensions");
  std::optional<llvm::ArrayRef<AIE::BDDimLayoutAttr>> dims;
  if (!dimsStorage->empty())
    dims = llvm::ArrayRef<AIE::BDDimLayoutAttr>(*dimsStorage);
  uint64_t lenInBytes = bdOp.getLenInBytes();
  uint64_t basePlusOffsetInBytes = baseAddr + bdOp.getOffsetInBytes();
  if (!dims) {
    TRY_XAIE_API_EMIT_ERROR(bdOp, XAie_DmaSetAddrLen, &dmaTileBd,
                            basePlusOffsetInBytes, lenInBytes);
  } else {
    llvm::SmallVector<XAie_DmaDimDesc, 4> dimDescs(dims->size());
    XAie_DmaTensor dmaTileBdTensor = {};
    dmaTileBdTensor.NumDim = dimDescs.size();
    dmaTileBdTensor.Dim = dimDescs.data();
    // libxaie requires stride in multiples of 32b
    double elementWidthIn32bWords =
        static_cast<double>(bdOp.getBufferElementTypeWidthInBytes()) / 4.0;
    for (size_t i = 0; i < dims->size(); i++) {
      // Pass down dimensions in reverse order; in the MLIR, this allows
      // us to specify step sizes/wraps in the same order as we would
      // access a multi-dim C array, with the highest dimension first.
      int j = dims->size() - i - 1;
      uint16_t size;
      uint32_t stride;
      if (j > 0) {
        stride = static_cast<uint32_t>(dims.value()[i].getStride() *
                                       elementWidthIn32bWords);
        size = dims.value()[i].getSize();
      } else {
        stride = dims.value()[i].getStride();
        size = static_cast<uint16_t>(dims.value()[i].getSize() *
                                     elementWidthIn32bWords);
      }
      stride = stride > 0 ? stride : 1;
      // Assume AIE-ML architecture (ie use AieMlDimDesc instead of AieDimDesc);
      // asserted in AIETranslateToCDODirect).
      dmaTileBdTensor.Dim[j].AieMlDimDesc = {stride, size};
    }
    TRY_XAIE_API_EMIT_ERROR(bdOp, XAie_DmaSetMultiDimAddr, &dmaTileBd,
                            &dmaTileBdTensor, basePlusOffsetInBytes,
                            lenInBytes);
  }

  // BD iteration.
  if (auto iter = bdOp.getIteration(); iter && iter->getSize() > 1) {
    if (iter->getStride() > 0) {
      double elementWidthIn32bWords =
          static_cast<double>(bdOp.getBufferElementTypeWidthInBytes()) / 4.0;
      uint32_t stepInWords =
          static_cast<uint32_t>(iter->getStride() * elementWidthIn32bWords);
      uint16_t wrap = static_cast<uint16_t>(iter->getSize());
      uint8_t iterCurr = static_cast<uint8_t>(iter->getCurrent());
      TRY_XAIE_API_EMIT_ERROR(bdOp, XAie_DmaSetBdIteration, &dmaTileBd,
                              stepInWords, wrap, iterCurr);
    }
  }

  // ND zero padding.
  std::optional<llvm::ArrayRef<AIE::BDPadLayoutAttr>> padDims =
      bdOp.getPadDimensions();

  if (padDims) {
    // The verifier leaves the dims past the tile's pad fields unpadded.
    llvm::SmallVector<XAie_PadDesc, 3> padDescs(
        std::min(padDims->size(),
                 targetModel.getDmaBdLayout(col, row)->padFields().size()));
    XAie_DmaPadTensor dmaPadTensor = {};
    dmaPadTensor.NumDim = padDescs.size();
    dmaPadTensor.PadDesc = padDescs.data();
    // libxaie requires stride in multiples of 32b
    double elementWidthIn32bWords =
        static_cast<double>(bdOp.getBufferElementTypeWidthInBytes()) / 4.0;
    for (size_t i = 0; i < padDims->size(); i++) {
      // Pass down dimensions in reverse order.
      int j = padDims->size() - i - 1;
      if (j >= static_cast<int>(padDescs.size()))
        continue;
      uint8_t before;
      uint8_t after;
      if (j > 0) {
        before = static_cast<uint8_t>(padDims.value()[i].getConstPadBefore());
        after = static_cast<uint8_t>(padDims.value()[i].getConstPadAfter());
      } else {
        before = static_cast<uint8_t>(padDims.value()[i].getConstPadBefore() *
                                      elementWidthIn32bWords);
        after = static_cast<uint8_t>(padDims.value()[i].getConstPadAfter() *
                                     elementWidthIn32bWords);
      }
      dmaPadTensor.PadDesc[j] = {before, after};
    }
    TRY_XAIE_API_EMIT_ERROR(bdOp, XAie_DmaSetPadding, &dmaTileBd,
                            &dmaPadTensor);
  }
  if (nextBdId) {
    auto enableNextBd = 1;
    TRY_XAIE_API_EMIT_ERROR(bdOp, XAie_DmaSetNextBd, &dmaTileBd,
                            nextBdId.value(), enableNextBd);
  }

  if (auto packetInfo = bdOp.getPacket()) {
    packetType = packetInfo->getPktType();
    packetID = packetInfo->assignedId();
  }

  const AIE::DmaBdLayout *layout = targetModel.getDmaBdLayout(col, row, dir);
  bool channelPacketType = hasChannelPacketType(targetModel, col, row, dir);
  if (packetID) {
    if (!packetType)
      return bdOp.emitError("must have packetType with packetID");
    if (channelPacketType && dir != AIE::DMAChannelDir::MM2S && *packetType)
      return bdOp.emitOpError("packet type ")
             << *packetType << " on " << AIE::stringifyDMAChannelDir(dir)
             << " channel " << channel << " of tile (" << col << ", " << row
             << "): the packet type is a setting of the MM2S channels that "
                "send the packets on this tile";
    // getConstantLen() is nullopt for a runtime len operand, so this guard only
    // catches a compile-time-zero length. A runtime len that happens to be 0 is
    // not diagnosed here (runtime len is not yet reachable on this static
    // path).
    if (bdOp.getConstantLen() == 0)
      return bdOp.emitOpError(
          "For MM2S channels, if Buffer_Length=0 then Enable_Packet must be "
          "set to 0, otherwise behavior is undefined (3.7.8 arch spec)");
    TRY_XAIE_API_EMIT_ERROR(bdOp, XAie_DmaSetPkt, &dmaTileBd,
                            XAie_PacketInit(*packetID, *packetType));
  }
  if (std::optional<int32_t> oooId = bdOp.getOutOfOrderId())
    TRY_XAIE_API_EMIT_ERROR(bdOp, XAie_DmaSetOutofOrderBdId, &dmaTileBd,
                            static_cast<uint8_t>(*oooId));
  // A BD without a Valid_BD field is always valid.
  if (!layout || layout->validBd.exists())
    TRY_XAIE_API_EMIT_ERROR(bdOp, XAie_DmaEnableBd, &dmaTileBd);
  auto tileLoc = XAie_TileLoc(col, row);
  if (writeBd) {
    if (usesPrivateBdPool(targetModel, col, row, dir))
      TRY_XAIE_API_EMIT_ERROR(
          bdOp, XAie_DmaWriteBdPvtBuffPool, devInst, &dmaTileBd, tileLoc,
          static_cast<uint8_t>(channel), toXAieDmaDirection(dir), bdId);
    else
      TRY_XAIE_API_EMIT_ERROR(bdOp, XAie_DmaWriteBd, devInst, &dmaTileBd,
                              tileLoc, bdId);
  }
  // Written with the channel's first packet BD; later ones must match.
  if (packetID && channelPacketType && dir == AIE::DMAChannelDir::MM2S) {
    auto [it, inserted] =
        channelPacketTypes.try_emplace({col, row, channel}, *packetType);
    if (!inserted && it->second != *packetType)
      return bdOp.emitOpError("has packet type ")
             << *packetType << ", but another BD of MM2S channel " << channel
             << " has " << it->second
             << ": the packet type is a setting of the channel on tile (" << col
             << ", " << row << ")";
    if (inserted)
      TRY_XAIE_API_EMIT_ERROR(bdOp, XAie_DmaChannelWritePktType, devInst,
                              &dmaTileBd, tileLoc,
                              static_cast<uint8_t>(channel), DMA_MM2S);
  }
  LLVM_DEBUG(llvm::dbgs() << "\nend configuring bds\n");
  return success();
};

LogicalResult xilinx::AIE::AIERTControl::pushToBdQueueAndEnable(
    Operation &op, int col, int row, int chNum, const DMAChannelDir &channelDir,
    int bdId, int repeatCount, uint32_t padValue, bool outOfOrder,
    bool configureChannel, bool pushTask) {
  TxnLocBracket bracket(*this, op.getLoc());
  XAie_DmaDirection direction = toXAieDmaDirection(channelDir);
  auto tileLoc = XAie_TileLoc(col, row);
  if (configureChannel && padValue != 0 && direction == DMA_MM2S &&
      targetModel.isMemTile(col, row)) {
    TRY_XAIE_API_EMIT_ERROR(op, XAie_DmaSetPadValue, &aiert->devInst, tileLoc,
                            static_cast<uint8_t>(chNum), padValue);
  }
  // in english repeat_count==0 means "do it once" and don't repeat but
  // libxaie treats repeat_count=1 as do it once.
  repeatCount += 1;
  if (outOfOrder) {
    if (configureChannel) {
      XAie_DmaChannelDesc dmaChannelDesc;
      TRY_XAIE_API_EMIT_ERROR(op, XAie_DmaChannelDescInit, &aiert->devInst,
                              &dmaChannelDesc, tileLoc);
      TRY_XAIE_API_EMIT_ERROR(op, XAie_DmaChannelEnOutofOrder, &dmaChannelDesc,
                              static_cast<uint8_t>(XAIE_ENABLE));
      TRY_XAIE_API_EMIT_ERROR(op, XAie_DmaWriteChannel, &aiert->devInst,
                              &dmaChannelDesc, tileLoc,
                              static_cast<uint8_t>(chNum), direction);
    }
    // StartBd=0 (ignored) and skip the BD/channel validity check.
    // Disable TCT because the bd lookup id aliases the token bits.
    XAie_DmaDeclareQueueConfig(startQueueCfg, /*StartBd=*/0, repeatCount,
                               /*EnToken=*/static_cast<uint8_t>(XAIE_DISABLE),
                               static_cast<uint8_t>(XAIE_ENABLE));
    if (pushTask)
      TRY_XAIE_API_EMIT_ERROR(op, XAie_DmaChannelSetStartQueueGeneric,
                              &aiert->devInst, tileLoc, chNum, direction,
                              &startQueueCfg);
  } else if (pushTask) {
    bool enTokenIssue = tileLoc.Row == 0 && isS2MM(channelDir);
    TRY_XAIE_API_EMIT_ERROR(op, XAie_DmaChannelSetStartQueue, &aiert->devInst,
                            tileLoc, chNum, direction, bdId, repeatCount,
                            enTokenIssue);
  }
  if (configureChannel) {
    // AIE4 channels have no enable bit: aie-codegen reports
    // XAIE_NOT_SUPPORTED and the channel runs whatever is queued.
    LLVM_DEBUG(llvm::dbgs() << "trying XAIE API: XAie_DmaChannelEnable\n");
    AieRC rc =
        XAie_DmaChannelEnable(&aiert->devInst, tileLoc, chNum, direction);
    if (rc != XAIE_OK && rc != XAIE_NOT_SUPPORTED)
      return op.emitOpError()
             << "XAie_DmaChannelEnable failed with " << AIERCTOSTR.at(rc);
  }
  return success();
};

LogicalResult
xilinx::AIE::AIERTControl::configureLocksAndBd(Block &block, int col, int row,
                                               int channel, DMAChannelDir dir,
                                               bool outOfOrder, bool writeBd) {
  DMABDOp bd = *block.getOps<DMABDOp>().begin();
  auto bdId = bd.getBdId();
  if (!bdId.has_value())
    return bd.emitOpError("has no bd_id; run --aie-assign-bd-ids first");
  TxnLocBracket bracket(*this, bd.getLoc());
  XAie_DmaDesc dmaTileBd;
  auto tileLoc = XAie_TileLoc(col, row);
  TRY_XAIE_API_EMIT_ERROR(bd, XAie_DmaDescInit, &aiert->devInst, &dmaTileBd,
                          tileLoc);
  if (!block.getOps<UseLockOp>().empty() &&
      failed(configureLocksInBdBlock(targetModel, dmaTileBd, block, col, row,
                                     outOfOrder)))
    return failure();
  // Out-of-order ignores Use_Next_BD; the IR chain exists only so every
  // receive BD gets configured.
  std::optional<int> nextBdId =
      outOfOrder ? std::optional<int>() : bd.getNextBdId();
  if (!block.getOps<DMABDOp>().empty() &&
      failed(configureBdInBlock(
          targetModel, &aiert->devInst, dmaTileBd, block, col, row, channel,
          dir, *bdId, // NOLINT(bugprone-unchecked-optional-access)
          nextBdId, aiert->channelPacketTypes, writeBd)))
    return failure();
  return success();
}

LogicalResult xilinx::AIE::AIERTControl::initLocks(DeviceOp &targetOp) {
  for (auto tileOp : targetOp.getOps<TileOp>()) {
    auto tileLoc = XAie_TileLoc(tileOp.colIndex(), tileOp.rowIndex());
    if (!tileOp.isShimTile() && tileOp.getCoreOp()) {
      TxnLocBracket bracket(*this, tileOp.getLoc());
      TRY_XAIE_API_EMIT_ERROR(tileOp, XAie_CoreReset, &aiert->devInst, tileLoc);
      TRY_XAIE_API_EMIT_ERROR(tileOp, XAie_CoreUnreset, &aiert->devInst,
                              tileLoc);
      // Set locks to zero
      uint32_t numLocks =
          targetModel.getNumLocks(tileOp.colIndex(), tileOp.rowIndex());
      for (uint8_t l = 0; l < numLocks; l++) {
        auto locInit = XAie_LockInit(l, 0);
        TRY_XAIE_API_EMIT_ERROR(tileOp, XAie_LockSetValue, &aiert->devInst,
                                tileLoc, locInit);
      }
    }
  }

  // Set locks with explicit initializers
  targetOp.walkOutsideRuntimeSequences<LockOp>([&](LockOp lockOp) {
    TileOp tileOp = lockOp.getTileOp();
    if (lockOp.getLockID() && lockOp.getInit()) {
      TxnLocBracket bracket(*this, lockOp.getLoc());
      auto tileLoc = XAie_TileLoc(tileOp.colIndex(), tileOp.rowIndex());
      auto locInit = XAie_LockInit(*lockOp.getLockID(), *lockOp.getInit());
      TRY_XAIE_API_FATAL_ERROR(XAie_LockSetValue, &aiert->devInst, tileLoc,
                               locInit);
    } else if (zeroUninitializedLocks && lockOp.getLockID() &&
               !tileOp.isShimTile() && !tileOp.getCoreOp()) {
      // Tiles with a core already zeroed all their locks above.
      TxnLocBracket bracket(*this, lockOp.getLoc());
      auto tileLoc = XAie_TileLoc(tileOp.colIndex(), tileOp.rowIndex());
      auto locInit = XAie_LockInit(*lockOp.getLockID(), 0);
      TRY_XAIE_API_FATAL_ERROR(XAie_LockSetValue, &aiert->devInst, tileLoc,
                               locInit);
    } else
      LLVM_DEBUG(llvm::dbgs()
                 << "lock op missing either id or init" << lockOp << "\n");
  });
  return success();
}

LogicalResult xilinx::AIE::AIERTControl::initBuffers(DeviceOp &targetOp) {
  // Set buffers with explicit initializers
  targetOp.walkOutsideRuntimeSequences<BufferOp>([&](BufferOp bufferOp) {
    auto initialValue = bufferOp.getInitialValue();
    if (!initialValue)
      return;
    TxnLocBracket bracket(*this, bufferOp.getLoc());
    mlir::DenseElementsAttr denseInit =
        dyn_cast<mlir::DenseElementsAttr>(initialValue.value());
    if (!denseInit)
      return;
    auto tileLoc = XAie_TileLoc(bufferOp.getTileOp().colIndex(),
                                bufferOp.getTileOp().rowIndex());
    std::optional<std::vector<char>> byteVec = denseAttrToBytes(denseInit);
    if (!byteVec) {
      llvm::outs() << "buffer op type not supported for initialization "
                   << bufferOp << "\n";
      return;
    }
    TRY_XAIE_API_FATAL_ERROR(XAie_DataMemBlockWrite, &aiert->devInst, tileLoc,
                             bufferOp.getAddress().value(), byteVec->data(),
                             byteVec->size());
  });
  return success();
}

LogicalResult
xilinx::AIE::AIERTControl::configureSwitches(DeviceOp &targetOp,
                                             bool skipCtrlPktOverlay) {
  AIEDialect::IsCtrlPktOverlayAttrHelper overlay(targetOp.getContext());

  // StreamSwitch (switchbox) configuration
  for (auto switchboxOp : targetOp.getOps<SwitchboxOp>()) {
    int32_t col = switchboxOp.colIndex();
    int32_t row = switchboxOp.rowIndex();
    XAie_LocType tileLoc = XAie_TileLoc(col, row);
    if (!targetModel.hasProperty(AIETargetModel::IsNPU) &&
        targetModel.getTargetArch() != AIEArch::AIE2)
      llvm::reportFatalInternalError(
          "Only NPU and AIE-ML (AIE2) devices currently supported");

    Block &b = switchboxOp.getConnections().front();
    for (auto connectOp : b.getOps<ConnectOp>()) {
      if (skipCtrlPktOverlay && overlay.isAttrPresent(connectOp))
        continue;
      TxnLocBracket bracket(*this, connectOp.getLoc());
      TRY_XAIE_API_EMIT_ERROR(
          switchboxOp, XAie_StrmConnCctEnable, &aiert->devInst, tileLoc,
          WIRE_BUNDLE_TO_STRM_SW_PORT_TYPE.at(connectOp.getSourceBundle()),
          connectOp.sourceIndex(),
          WIRE_BUNDLE_TO_STRM_SW_PORT_TYPE.at(connectOp.getDestBundle()),
          connectOp.destIndex());
    }

    for (auto masterSetOp : b.getOps<MasterSetOp>()) {
      if (skipCtrlPktOverlay && overlay.isAttrPresent(masterSetOp))
        continue;
      TxnLocBracket bracket(*this, masterSetOp.getLoc());
      int mask = 0;
      int arbiter = -1;

      // MasterSetOp::verify guarantees every amsel names the same arbiter, so
      // folding them into one arbiter plus msel mask is safe here.
      for (auto val : masterSetOp.getAmsels()) {
        AMSelOp amsel = cast<AMSelOp>(val.getDefiningOp());
        arbiter = amsel.arbiterIndex();
        int msel = amsel.getMselValue();
        mask |= (1 << msel);
      }

      auto dropHeader = masterSetOp.keepsPktHeader()
                            ? XAIE_SS_PKT_DONOT_DROP_HEADER
                            : XAIE_SS_PKT_DROP_HEADER;
      TRY_XAIE_API_EMIT_ERROR(
          masterSetOp, XAie_StrmPktSwMstrPortEnable, &aiert->devInst, tileLoc,
          WIRE_BUNDLE_TO_STRM_SW_PORT_TYPE.at(masterSetOp.getDestBundle()),
          masterSetOp.destIndex(), dropHeader, arbiter, mask);
    }

    for (auto packetRulesOp : b.getOps<PacketRulesOp>()) {
      if (skipCtrlPktOverlay && overlay.isAttrPresent(packetRulesOp))
        continue;
      TxnLocBracket bracket(*this, packetRulesOp.getLoc());
      int slot = 0;
      Block &block = packetRulesOp.getRules().front();
      // The overlay's rules take the first slots of a port they share with the
      // design's rules, and the overlay already enabled the port.
      bool overlayPort =
          skipCtrlPktOverlay &&
          llvm::any_of(block.getOps<PacketRuleOp>(), [&](PacketRuleOp rule) {
            return overlay.isAttrPresent(rule);
          });
      for (auto slotOp : block.getOps<PacketRuleOp>()) {
        if (skipCtrlPktOverlay && overlay.isAttrPresent(slotOp)) {
          slot++;
          continue;
        }
        AMSelOp amselOp = cast<AMSelOp>(slotOp.getAmsel().getDefiningOp());
        int arbiter = amselOp.arbiterIndex();
        int msel = amselOp.getMselValue();
        if (!overlayPort)
          TRY_XAIE_API_EMIT_ERROR(packetRulesOp, XAie_StrmPktSwSlavePortEnable,
                                  &aiert->devInst, tileLoc,
                                  WIRE_BUNDLE_TO_STRM_SW_PORT_TYPE.at(
                                      packetRulesOp.getSourceBundle()),
                                  packetRulesOp.sourceIndex());
        auto packetInit = XAie_PacketInit(slotOp.valueInt(), /*PktType*/ 0);
        // TODO Need to better define packet id,type used here
        TRY_XAIE_API_EMIT_ERROR(packetRulesOp, XAie_StrmPktSwSlaveSlotEnable,
                                &aiert->devInst, tileLoc,
                                WIRE_BUNDLE_TO_STRM_SW_PORT_TYPE.at(
                                    packetRulesOp.getSourceBundle()),
                                packetRulesOp.sourceIndex(), slot, packetInit,
                                slotOp.maskInt(), msel, arbiter);
        slot++;
      }
    }
  }

  bool isNPU = targetModel.hasProperty(AIETargetModel::IsNPU);
  for (auto muxOp : targetOp.getOps<ShimMuxOp>()) {
    // NOTE ShimMux always connects from the south as directions are
    // defined relative to the tile stream switch.
    auto tileLoc =
        XAie_TileLoc(muxOp.getTileOp().getCol(), muxOp.getTileOp().getRow());
    Block &b = muxOp.getConnections().front();
    for (auto connectOp : b.getOps<ConnectOp>()) {
      if (skipCtrlPktOverlay && overlay.isAttrPresent(connectOp))
        continue;
      // Only shim DMA ports are configured below. PLIO and NOC connections
      // need the PL interface API, which this path does not emit, so reject
      // them rather than configure them as DMA ports.
      if (!isNPU) {
        WireBundle src = connectOp.getSourceBundle();
        WireBundle dst = connectOp.getDestBundle();
        bool isDma = (src == WireBundle::DMA && dst == WireBundle::North) ||
                     (src == WireBundle::North && dst == WireBundle::DMA);
        if (!isDma)
          return connectOp.emitOpError()
                 << "shim_mux connection " << stringifyWireBundle(src) << ":"
                 << connectOp.sourceIndex() << " -> "
                 << stringifyWireBundle(dst) << ":" << connectOp.destIndex()
                 << " is not supported by CDO generation for this device; "
                    "only DMA connections are";
      }
      TxnLocBracket bracket(*this, connectOp.getLoc());
      // demux!
      if (connectOp.getSourceBundle() == WireBundle::North)
        TRY_XAIE_API_EMIT_ERROR(muxOp, XAie_EnableAieToShimDmaStrmPort,
                                &aiert->devInst, tileLoc,
                                connectOp.sourceIndex());
      // mux
      if (connectOp.getDestBundle() == WireBundle::North)
        TRY_XAIE_API_EMIT_ERROR(muxOp, XAie_EnableShimDmaToAieStrmPort,
                                &aiert->devInst, tileLoc,
                                connectOp.destIndex());
    }
  }

  // Cascade configuration
  if (isa<AIE2TargetModel, AIE4TargetModel>(targetModel)) {
    for (auto configOp : targetOp.getOps<ConfigureCascadeOp>()) {
      TxnLocBracket bracket(*this, configOp.getLoc());
      TileOp tile = cast<TileOp>(configOp.getTile().getDefiningOp());
      auto tileLoc = XAie_TileLoc(tile.getCol(), tile.getRow());
      TRY_XAIE_API_EMIT_ERROR(
          targetOp, XAie_CoreConfigAccumulatorControl, &aiert->devInst, tileLoc,
          WIRE_BUNDLE_TO_STRM_SW_PORT_TYPE.at(
              static_cast<WireBundle>(configOp.getInputDir())),
          WIRE_BUNDLE_TO_STRM_SW_PORT_TYPE.at(
              static_cast<WireBundle>(configOp.getOutputDir())));
    }
  }

  return success();
}

LogicalResult
xilinx::AIE::AIERTControl::teardownSwitches(DeviceOp &targetOp,
                                            bool skipCtrlPktOverlay) {
  AIEDialect::IsCtrlPktOverlayAttrHelper overlay(targetOp.getContext());
  auto skip = [&](Operation *op) {
    return skipCtrlPktOverlay && overlay.isAttrPresent(op);
  };
  for (auto switchboxOp : targetOp.getOps<SwitchboxOp>()) {
    XAie_LocType tileLoc =
        XAie_TileLoc(switchboxOp.colIndex(), switchboxOp.rowIndex());
    Block &b = switchboxOp.getConnections().front();
    for (auto connectOp : b.getOps<ConnectOp>()) {
      if (skip(connectOp))
        continue;
      TxnLocBracket bracket(*this, connectOp.getLoc());
      TRY_XAIE_API_EMIT_ERROR(
          switchboxOp, XAie_StrmConnCctDisable, &aiert->devInst, tileLoc,
          WIRE_BUNDLE_TO_STRM_SW_PORT_TYPE.at(connectOp.getSourceBundle()),
          connectOp.sourceIndex(),
          WIRE_BUNDLE_TO_STRM_SW_PORT_TYPE.at(connectOp.getDestBundle()),
          connectOp.destIndex());
    }
    for (auto masterSetOp : b.getOps<MasterSetOp>()) {
      if (skip(masterSetOp))
        continue;
      TxnLocBracket bracket(*this, masterSetOp.getLoc());
      TRY_XAIE_API_EMIT_ERROR(
          masterSetOp, XAie_StrmPktSwMstrPortDisable, &aiert->devInst, tileLoc,
          WIRE_BUNDLE_TO_STRM_SW_PORT_TYPE.at(masterSetOp.getDestBundle()),
          masterSetOp.destIndex());
    }
    for (auto packetRulesOp : b.getOps<PacketRulesOp>()) {
      auto rules = packetRulesOp.getRules().front().getOps<PacketRuleOp>();
      if (rules.empty() || skip(packetRulesOp))
        continue;
      TxnLocBracket bracket(*this, packetRulesOp.getLoc());
      StrmSwPortType port =
          WIRE_BUNDLE_TO_STRM_SW_PORT_TYPE.at(packetRulesOp.getSourceBundle());
      if (llvm::none_of(rules, skip))
        TRY_XAIE_API_EMIT_ERROR(packetRulesOp, XAie_StrmPktSwSlavePortDisable,
                                &aiert->devInst, tileLoc, port,
                                packetRulesOp.sourceIndex());
      // A slot stays enabled when its port is disabled.
      for (auto [slot, rule] : llvm::enumerate(rules))
        if (!skip(rule))
          TRY_XAIE_API_EMIT_ERROR(packetRulesOp, XAie_StrmPktSwSlaveSlotDisable,
                                  &aiert->devInst, tileLoc, port,
                                  packetRulesOp.sourceIndex(), slot);
    }
  }
  return success();
}

LogicalResult xilinx::AIE::AIERTControl::disableCores(DeviceOp &targetOp) {
  for (auto coreOp : targetOp.getOps<CoreOp>()) {
    TileID tile = coreOp.getTileID();
    TxnLocBracket bracket(*this, coreOp.getLoc());
    TRY_XAIE_API_EMIT_ERROR(coreOp, XAie_CoreDisable, &aiert->devInst,
                            XAie_TileLoc(tile.col, tile.row));
  }
  return success();
}

LogicalResult xilinx::AIE::AIERTControl::resetDmaChannels(DeviceOp &targetOp) {
  auto memOps = llvm::to_vector_of<TileElement>(targetOp.getOps<MemOp>());
  llvm::append_range(memOps, targetOp.getOps<MemTileDMAOp>());
  for (TileElement memOp : memOps) {
    TileID tile = memOp.getTileID();
    XAie_LocType tileLoc = XAie_TileLoc(tile.col, tile.row);
    llvm::SmallSet<std::pair<DMAChannelDir, int>, 4> reset;
    auto resetChannel = [&](Operation *op, DMAChannelDir dir,
                            int channel) -> LogicalResult {
      if (!reset.insert({dir, channel}).second)
        return success();
      TxnLocBracket bracket(*this, op->getLoc());
      XAie_DmaDirection direction = toXAieDmaDirection(dir);
      TRY_XAIE_API_EMIT_ERROR((*op), XAie_DmaChannelReset, &aiert->devInst,
                              tileLoc, channel, direction,
                              XAie_DmaChReset::DMA_CHANNEL_RESET);
      // Writing a fresh descriptor ends the reset and returns every field of
      // the control register, such as out-of-order mode, to its reset value.
      XAie_DmaChannelDesc defaults;
      TRY_XAIE_API_EMIT_ERROR((*op), XAie_DmaChannelDescInit, &aiert->devInst,
                              &defaults, tileLoc);
      TRY_XAIE_API_EMIT_ERROR((*op), XAie_DmaWriteChannel, &aiert->devInst,
                              &defaults, tileLoc, channel, direction);
      return success();
    };
    Region &region = memOp.getOperation()->getRegion(0);
    for (auto dmaOp : region.getOps<DMAOp>())
      if (failed(resetChannel(dmaOp, dmaOp.getChannelDir(),
                              dmaOp.getChannelIndex())))
        return failure();
    for (Block *block : getOrderedChainOfBlocks(&region))
      for (auto startOp : block->getOps<DMAStartOp>())
        if (failed(resetChannel(startOp, startOp.getChannelDir(),
                                startOp.getChannelIndex())))
          return failure();
  }
  return success();
}

LogicalResult
xilinx::AIE::AIERTControl::addInitConfig(DeviceOp &targetOp,
                                         bool skipCtrlPktOverlay) {

  if (failed(verifyDMAChannelsResolved(targetOp)))
    return failure();

  // aie-npu-to-cert's AIE4 configuration chains rely on this order: all that
  // another tile's DMA or core can depend on is written before the first queue
  // push.
  if (failed(initLocks(targetOp))) {
    return failure();
  }

  if (failed(initBuffers(targetOp))) {
    return failure();
  }

  // A DMA whose lock is already satisfied streams as soon as it is enabled, so
  // its route must exist first.
  if (failed(configureSwitches(targetOp, skipCtrlPktOverlay))) {
    return failure();
  }

  auto memOps = llvm::to_vector_of<TileElement>(targetOp.getOps<MemOp>());
  llvm::append_range(memOps, targetOp.getOps<MemTileDMAOp>());
  llvm::append_range(memOps, targetOp.getOps<ShimDMAOp>());
  for (TileElement memOp : memOps) {
    int col = memOp.getTileID().col;
    int row = memOp.getTileID().row;

    // Get the region's entry block, then start traversing through the chain of
    // blocks.
    llvm::SetVector<Block *> blockVector =
        getOrderedChainOfBlocks(&memOp.getOperation()->getRegion(0));

    llvm::SmallPtrSet<Block *, 8> unchainedBlocks =
        collectUnchainedBlocks(blockVector);

    // handle DMA ops separately
    auto dmaOps = llvm::to_vector_of<DMAOp>(
        memOp.getOperation()->getRegion(0).getOps<DMAOp>());
    if (!dmaOps.empty()) {
      for (auto dmaOp : dmaOps)
        for (auto &bdRegion : dmaOp.getBds()) {
          Block &block = bdRegion.getBlocks().front();
          if (failed(configureLocksAndBd(
                  block, col, row, dmaOp.getChannelIndex(),
                  dmaOp.getChannelDir(), dmaOp.getOutOfOrder())))
            return failure();
        }
    } else {
      // The channels whose chains reach each BD block. A private-pool BD is
      // written into every such channel's pool; otherwise it is written once.
      llvm::MapVector<Block *, SmallVector<std::pair<int, DMAChannelDir>, 1>>
          blockChannels;
      for (Block *block : blockVector)
        for (auto startOp : block->getOps<DMAStartOp>()) {
          std::pair<int, DMAChannelDir> channel = {startOp.getChannelIndex(),
                                                   startOp.getChannelDir()};
          llvm::SmallPtrSet<Block *, 8> visited;
          Block *bd = startOp.getDest();
          while (bd && !bd->getOps<DMABDOp>().empty() &&
                 visited.insert(bd).second) {
            auto &channels = blockChannels[bd];
            if (!llvm::is_contained(channels, channel))
              channels.push_back(channel);
            auto next = dyn_cast<NextBDOp>(bd->getTerminator());
            bd = next ? next.getDest() : nullptr;
          }
        }
      for (Block *block : blockVector) {
        if (block->getOps<DMABDOp>().empty())
          continue;
        bool outOfOrder = unchainedBlocks.contains(block);
        auto *it = blockChannels.find(block);
        if (it == blockChannels.end()) {
          // Unreached BDs are only addressable where BD ids are tile-wide.
          if (targetModel.hasChannelLocalBdIds(col, row))
            return (*block->getOps<DMABDOp>().begin())
                .emitOpError("is not reached from any dma_start, so it names "
                             "no channel's buffer descriptor pool");
          if (failed(configureLocksAndBd(*block, col, row, /*channel=*/0,
                                         DMAChannelDir::MM2S, outOfOrder)))
            return failure();
          continue;
        }
        // Each channel still gets its packet type where that is a channel
        // setting.
        bool tileBdWritten = false;
        for (auto [channel, dir] : it->second) {
          bool privatePool = usesPrivateBdPool(targetModel, col, row, dir);
          bool writeBd = privatePool || !tileBdWritten;
          if (!writeBd && !hasChannelPacketType(targetModel, col, row, dir))
            continue;
          if (failed(configureLocksAndBd(*block, col, row, channel, dir,
                                         outOfOrder, writeBd)))
            return failure();
          tileBdWritten |= !privatePool;
        }
      }
    }
  }
  return success();
}

LogicalResult xilinx::AIE::AIERTControl::addDmaActivation(DeviceOp &targetOp) {
  auto memOps = llvm::to_vector_of<TileElement>(targetOp.getOps<MemOp>());
  llvm::append_range(memOps, targetOp.getOps<MemTileDMAOp>());
  llvm::append_range(memOps, targetOp.getOps<ShimDMAOp>());
  for (TileElement memOp : memOps) {
    int col = memOp.getTileID().col;
    int row = memOp.getTileID().row;
    auto dmaOps = memOp.getOperation()->getRegion(0).getOps<DMAOp>();
    if (!dmaOps.empty()) {
      for (auto dmaOp : dmaOps) {
        DMABDOp bd = *dmaOp.getBds().front().front().getOps<DMABDOp>().begin();
        auto bdId = bd.getBdId();
        if (!bdId)
          return bd.emitOpError("requires a BD ID before DMA activation");
        if (failed(pushToBdQueueAndEnable(
                *dmaOp.getOperation(), col, row, dmaOp.getChannelIndex(),
                dmaOp.getChannelDir(), *bdId, dmaOp.getRepeatCount(),
                dmaOp.getPadValue(), dmaOp.getOutOfOrder())))
          return failure();
      }
    } else {
      for (Block *block :
           getOrderedChainOfBlocks(&memOp.getOperation()->getRegion(0))) {
        for (auto op : block->getOps<DMAStartOp>()) {
          DMABDOp bd = *op.getDest()->getOps<DMABDOp>().begin();
          auto bdId = bd.getBdId();
          if (!bdId)
            return bd.emitOpError("requires a BD ID before DMA activation");
          if (failed(pushToBdQueueAndEnable(
                  *bd.getOperation(), col, row, op.getChannelIndex(),
                  op.getChannelDir(), *bdId, op.getRepeatCount(),
                  op.getPadValue(), op.getOutOfOrder(),
                  /*configureChannel=*/true, /*pushTask=*/!op.getCorePushes())))
            return failure();
        }
      }
    }
  }
  return success();
}

LogicalResult xilinx::AIE::AIERTControl::addCoreEnable(DeviceOp &targetOp) {
  // Start execution of all the cores.
  for (auto tileOp : targetOp.getOps<TileOp>()) {
    auto tileLoc = XAie_TileLoc(tileOp.colIndex(), tileOp.rowIndex());
    if (!tileOp.isShimTile() && tileOp.getCoreOp()) {
      CoreOp coreOp = tileOp.getCoreOp();
      // The AIE4 partition reset keeps program memory: a core not loaded
      // here would run an earlier design's program.
      if (isa<AIE4TargetModel>(targetModel) && !coreOp.getElfFile())
        continue;
      TxnLocBracket bracket(*this, coreOp.getLoc());
      // A core reaching its own tile's registers goes through the processor
      // bus, which starts disabled: an access made before this stalls the
      // core. Only the cores that ask for it pay for it.
      if (coreOp.getProcessorBus())
        TRY_XAIE_API_EMIT_ERROR(targetOp, XAie_CoreProcessorBusEnable,
                                &aiert->devInst, tileLoc);
      TRY_XAIE_API_EMIT_ERROR(targetOp, XAie_CoreEnable, &aiert->devInst,
                              tileLoc);
    }
  }
  return success();
}

LogicalResult xilinx::AIE::AIERTControl::addAieElf(uint8_t col, uint8_t row,
                                                   const StringRef elfPath,
                                                   bool aieSim) {
  // loadSym: Load symbols from .map file. This argument is not used when
  // __AIESIM__ is not defined.
  TRY_XAIE_API_LOGICAL_RESULT(XAie_LoadElf, &aiert->devInst,
                              XAie_TileLoc(col, row), elfPath.str().c_str(),
                              /*loadSym*/ aieSim);

  return success();
}

// Upper bound for each core reset readback. aie-codegen does not serialize it:
// aiex.npu.maskpoll and cert MASK_POLL_32 carry no timeout.
static constexpr uint32_t kResetPollTimeoutUs = 1000;

// Every tile in the partition is reset, not only declared ones: a previous
// design may have left cores running or channels armed on unused tiles. Each
// phase completes over all tiles before the next starts.
LogicalResult xilinx::AIE::AIERTControl::addPartitionReset(DeviceOp &targetOp,
                                                           DeviceOp incoming) {
  if (!isa<AIE4TargetModel>(targetModel))
    return targetOp.emitOpError(
        "the partition reset is only written as registers on AIE4; elsewhere "
        "aie-expand-load-pdi lowers aiex.npu.write_reset to the load of an "
        "empty device");
  TxnLocBracket bracket(*this, targetOp.getLoc());

  int numCols = targetModel.columns();
  int numRows = targetModel.rows();
  // Register offsets are identical in every column; resolve them on column 0.
  auto firstRow = [&](auto isKind) -> std::optional<TileID> {
    for (int row = 0; row < numRows; row++)
      if (isKind(0, row))
        return TileID{0, row};
    return std::nullopt;
  };
  std::optional<TileID> coreTile = firstRow(
      [&](int col, int row) { return targetModel.isCoreTile(col, row); });
  std::optional<TileID> memTile = firstRow(
      [&](int col, int row) { return targetModel.isMemTile(col, row); });
  std::optional<TileID> shimTile = firstRow(
      [&](int col, int row) { return targetModel.isShimNOCTile(col, row); });
  if (!coreTile || !memTile || !shimTile)
    return targetOp.emitOpError(
        "the partition reset needs core, memory and shim tiles");

  const RegisterInfo *coreCtl =
      targetModel.lookupRegister("Core_Control", *coreTile, /*isMem=*/false);
  if (!coreCtl)
    return targetOp.emitOpError(
        "register database has no Core_Control for core tiles");
  const BitFieldInfo *coreReset = coreCtl->getField("Reset");
  const BitFieldInfo *coreEnable = coreCtl->getField("Enable");
  if (!coreReset || !coreEnable)
    return targetOp.emitOpError(
        "Core_Control has no Reset or Enable field in the register database");
  std::optional<uint32_t> coreResetMask = targetModel.getFieldMask(*coreReset);
  std::optional<uint32_t> coreEnableMask =
      targetModel.getFieldMask(*coreEnable);
  if (!coreResetMask || !coreEnableMask)
    return targetOp.emitOpError(
        "Core_Control Reset or Enable field does not fit in 32 bits");
  // Reset asserted, enable clear; the readback checks both.
  auto coreAssert = targetModel.encodeFieldValue(*coreReset, 1);
  auto coreRelease = targetModel.encodeFieldValue(*coreReset, 0);
  auto coreDisabled = targetModel.encodeFieldValue(*coreEnable, 0);
  if (!coreAssert || !coreRelease || !coreDisabled)
    return targetOp.emitOpError(
        "Core_Control Reset or Enable value does not fit in the register "
        "field");
  uint32_t corePollMask = *coreResetMask | *coreEnableMask;
  // Core_Control is written whole, so Reset and Enable must be its only fields.
  uint32_t coreFieldMasks = 0;
  for (const BitFieldInfo &field : coreCtl->bit_fields) {
    std::optional<uint32_t> mask = targetModel.getFieldMask(field);
    if (!mask)
      return targetOp.emitOpError() << "Core_Control field " << field.name
                                    << " does not fit in 32 bits";
    coreFieldMasks |= *mask;
  }
  if (coreFieldMasks != corePollMask)
    return targetOp.emitOpError(
        "Core_Control has fields besides Reset and Enable in the register "
        "database");
  uint32_t coreHeld = *coreAssert | *coreDisabled;
  uint32_t coreReleased = *coreRelease | *coreDisabled;
  // Enable_Events selects an event that sets Core_Control's Enable and one
  // that clears it. Nothing else in the reset returns it to its reset value
  // (0: no event), so a selector left by an earlier design would survive: if
  // its event fired while a core is held, the core would be enabled in reset
  // and its readback would never pass. It is written 0 ahead of each hold.
  const RegisterInfo *coreEnableEvents =
      targetModel.lookupRegister("Enable_Events", *coreTile, /*isMem=*/false);
  uint64_t enableEventsReset;
  if (!coreEnableEvents || coreEnableEvents->width != 32 ||
      StringRef(coreEnableEvents->reset).getAsInteger(0, enableEventsReset) ||
      enableEventsReset != 0)
    return targetOp.emitOpError(
        "register database has no 32-bit Enable_Events that resets to 0 for "
        "core tiles");

  // Data channels counted from DMA_{S2MM,MM2S}_<n>_Ctrl. aie-codegen numbers
  // the shim's control-packet and trace channels after them.
  struct DmaChannels {
    int s2mm = 0, mm2s = 0;
  };
  auto countDmaChannels = [&](TileID tile, StringRef kind,
                              DmaChannels &channels) -> LogicalResult {
    for (auto [prefix, count] :
         {std::pair<StringRef, int *>{"DMA_S2MM_", &channels.s2mm},
          std::pair<StringRef, int *>{"DMA_MM2S_", &channels.mm2s}}) {
      while (targetModel.lookupRegister(
          (Twine(prefix) + Twine(*count) + "_Ctrl").str(), tile,
          /*isMem=*/true))
        ++*count;
      if (*count == 0)
        return targetOp.emitOpError() << "register database has no " << prefix
                                      << "0_Ctrl for " << kind << " tiles";
    }
    return success();
  };
  // Each data channel's Ctrl register with only Reset set.
  struct ChannelReset {
    uint32_t offset;
    uint32_t value;
  };
  auto collectChannelResets =
      [&](TileID tile, StringRef kind, const DmaChannels &channels,
          SmallVectorImpl<ChannelReset> &resets) -> LogicalResult {
    for (auto [prefix, count] :
         {std::pair<StringRef, int>{"DMA_S2MM_", channels.s2mm},
          std::pair<StringRef, int>{"DMA_MM2S_", channels.mm2s}})
      for (int ch = 0; ch < count; ch++) {
        const RegisterInfo *ctrl = targetModel.lookupRegister(
            (Twine(prefix) + Twine(ch) + "_Ctrl").str(), tile, /*isMem=*/true);
        const BitFieldInfo *reset = ctrl ? ctrl->getField("Reset") : nullptr;
        if (!reset)
          return targetOp.emitOpError()
                 << "register database has no Reset field in " << prefix << ch
                 << "_Ctrl for " << kind << " tiles";
        std::optional<uint32_t> value = targetModel.encodeFieldValue(*reset, 1);
        if (!value)
          return targetOp.emitOpError()
                 << prefix << ch << "_Ctrl Reset value does not fit in the "
                 << "register field";
        resets.push_back({ctrl->offset, *value});
      }
    return success();
  };
  // Memtile MM2S constant pad values: a BD queue start only writes a non-zero
  // pad, so a previous design's pad would otherwise leak into this one.
  SmallVector<uint32_t> memPadValue;
  for (int n = 0;; n++) {
    std::string name =
        (Twine("DMA_MM2S_") + Twine(n) + "_Constant_Pad_Value").str();
    const RegisterInfo *reg =
        targetModel.lookupRegister(name, *memTile, /*isMem=*/true);
    if (!reg)
      break;
    memPadValue.push_back(reg->offset);
  }
  if (memPadValue.empty())
    return targetOp.emitOpError(
        "register database has no DMA_MM2S_0_Constant_Pad_Value for memory "
        "tiles");
  auto memMm2sCtrl = [&](size_t n) {
    return targetModel.lookupRegister(
        (Twine("DMA_MM2S_") + Twine(n) + "_Ctrl").str(), *memTile,
        /*isMem=*/true);
  };
  if (!memMm2sCtrl(memPadValue.size() - 1) || memMm2sCtrl(memPadValue.size()))
    return targetOp.emitOpError(
        "register database has a different number of memory tile MM2S "
        "channels and constant pad value registers");
  // Stream switch registers (512b and 32b switches) all reset to 0, so
  // writing 0 restores a fresh switch. Runs of consecutive offsets never
  // cover a hole: accessing one is a slave error.
  struct SwitchRun {
    uint32_t offset;
    uint32_t words;
  };
  // Slots matter only on ports in packet mode, which S clears, so they need
  // clearing only where the incoming device has packet rules.
  auto collectSwitchRuns =
      [&](TileID tile, StringRef kind, bool slots,
          SmallVectorImpl<SwitchRun> &runs) -> LogicalResult {
    for (const RegisterInfo *reg : targetModel.getStreamSwitchRegisters(tile)) {
      StringRef name = reg->name;
      if (!slots && name.contains_insensitive("_Slot"))
        continue;
      uint64_t resetValue;
      if (reg->width != 32 ||
          StringRef(reg->reset).getAsInteger(0, resetValue) || resetValue != 0)
        return targetOp.emitOpError()
               << name << " of " << kind
               << " tiles is not a 32-bit register that resets to 0 in the "
                  "register database";
      if (!runs.empty() &&
          runs.back().offset + 4 * runs.back().words == reg->offset)
        runs.back().words++;
      else
        runs.push_back({reg->offset, 1});
    }
    if (runs.empty())
      return targetOp.emitOpError()
             << "register database has no stream switch registers for " << kind
             << " tiles";
    return success();
  };
  // Indexed by whether the runs include the slots.
  std::array<SmallVector<SwitchRun>, 2> coreSwitch, memSwitch, shimSwitch;
  for (bool slots : {false, true})
    if (failed(
            collectSwitchRuns(*coreTile, "core", slots, coreSwitch[slots])) ||
        failed(
            collectSwitchRuns(*memTile, "memory", slots, memSwitch[slots])) ||
        failed(collectSwitchRuns(*shimTile, "shim", slots, shimSwitch[slots])))
      return failure();
  std::set<std::pair<int, int>> packetTiles;
  if (incoming)
    for (auto switchbox : incoming.getOps<SwitchboxOp>())
      if (!switchbox.getConnections().front().getOps<PacketRulesOp>().empty())
        packetTiles.insert({switchbox.colIndex(), switchbox.rowIndex()});
  auto clearsSlots = [&](int col, int row) {
    return !incoming || packetTiles.count({col, row});
  };

  DmaChannels coreChannels, memChannels, shimChannels;
  if (failed(countDmaChannels(*coreTile, "core", coreChannels)) ||
      failed(countDmaChannels(*memTile, "memory", memChannels)) ||
      failed(countDmaChannels(*shimTile, "shim", shimChannels)))
    return failure();
  SmallVector<ChannelReset> coreResets, memResets;
  if (failed(
          collectChannelResets(*coreTile, "core", coreChannels, coreResets)) ||
      failed(collectChannelResets(*memTile, "memory", memChannels, memResets)))
    return failure();

  SmallVector<XAie_LocType> coreTiles, memTiles, shimTiles;
  struct DmaTile {
    XAie_LocType tile;
    DmaChannels channels;
    ArrayRef<ChannelReset> resets;
  };
  SmallVector<DmaTile> dmaTiles;
  SmallVector<std::pair<XAie_LocType, ArrayRef<SwitchRun>>> switchTiles;
  for (int col = 0; col < numCols; col++) {
    for (int row = 0; row < numRows; row++) {
      XAie_LocType tile = XAie_TileLoc(col, row);
      if (targetModel.isCoreTile(col, row)) {
        coreTiles.push_back(tile);
        dmaTiles.push_back({tile, coreChannels, coreResets});
        switchTiles.push_back({tile, coreSwitch[clearsSlots(col, row)]});
      } else if (targetModel.isMemTile(col, row)) {
        memTiles.push_back(tile);
        dmaTiles.push_back({tile, memChannels, memResets});
        switchTiles.push_back({tile, memSwitch[clearsSlots(col, row)]});
      } else if (targetModel.isShimNOCTile(col, row)) {
        // PL shim layouts may differ; undefined offsets are slave errors.
        shimTiles.push_back(tile);
        switchTiles.push_back({tile, shimSwitch[clearsSlots(col, row)]});
      }
    }
  }
  auto forEachChannel = [&](DmaChannels channels, auto fn) -> LogicalResult {
    for (auto [dir, count] : {std::pair{DMA_S2MM, channels.s2mm},
                              std::pair{DMA_MM2S, channels.mm2s}})
      for (int ch = 0; ch < count; ch++)
        if (failed(fn(static_cast<u8>(ch), dir)))
          return failure();
    return success();
  };
  // The default descriptor clears Reset and every other control field.
  auto writeDefaultChannel = [&](XAie_LocType tile, u8 ch,
                                 XAie_DmaDirection dir) -> LogicalResult {
    XAie_DmaChannelDesc defaults;
    TRY_XAIE_API_EMIT_ERROR(targetOp, XAie_DmaChannelDescInit, &aiert->devInst,
                            &defaults, tile);
    TRY_XAIE_API_EMIT_ERROR(targetOp, XAie_DmaWriteChannel, &aiert->devInst,
                            &defaults, tile, ch, dir);
    return success();
  };

  auto tileAddress = [&](XAie_LocType tile) {
    return targetModel.getTileAddress(tile.Col, tile.Row);
  };
  // Hold every core in reset, disabled (Core_Control written whole), after
  // clearing its enable events so that no event enables it before the
  // readback.
  for (XAie_LocType tile : coreTiles) {
    TRY_XAIE_API_EMIT_ERROR(targetOp, XAie_Write32, &aiert->devInst,
                            tileAddress(tile) + coreEnableEvents->offset, 0);
    TRY_XAIE_API_EMIT_ERROR(targetOp, XAie_Write32, &aiert->devInst,
                            tileAddress(tile) + coreCtl->offset, coreHeld);
  }
  // Read back Core_Control so core resets land before channel resets.
  for (XAie_LocType tile : coreTiles)
    TRY_XAIE_API_EMIT_ERROR(targetOp, XAie_MaskPoll, &aiert->devInst,
                            tileAddress(tile) + coreCtl->offset, corePollMask,
                            coreHeld, kResetPollTimeoutUs);
  // Clear every stream switch. Data left in switch FIFOs is not removed:
  // the outgoing design must have drained its streams.
  for (auto [tile, runs] : switchTiles)
    for (const SwitchRun &run : runs)
      TRY_XAIE_API_EMIT_ERROR(targetOp, XAie_BlockSet32, &aiert->devInst,
                              targetModel.getTileAddress(tile.Col, tile.Row) +
                                  run.offset,
                              0, run.words);
  // Reset every core-tile and memtile data channel (its Ctrl written with only
  // Reset set), then release it with its default descriptor, which rewrites
  // the whole register.
  for (const DmaTile &dma : dmaTiles)
    for (const ChannelReset &reset : dma.resets)
      TRY_XAIE_API_EMIT_ERROR(targetOp, XAie_Write32, &aiert->devInst,
                              tileAddress(dma.tile) + reset.offset,
                              reset.value);
  for (const DmaTile &dma : dmaTiles)
    if (failed(forEachChannel(
            dma.channels, [&](u8 ch, XAie_DmaDirection dir) -> LogicalResult {
              return writeDefaultChannel(dma.tile, ch, dir);
            })))
      return failure();
  // Clear memtile MM2S constant pad values.
  for (XAie_LocType tile : memTiles)
    for (uint32_t offset : memPadValue)
      TRY_XAIE_API_EMIT_ERROR(
          targetOp, XAie_Write32, &aiert->devInst,
          targetModel.getTileAddress(tile.Col, tile.Row) + offset, 0);
  // Shim channels have no Reset field; return their modes to default.
  for (XAie_LocType tile : shimTiles)
    if (failed(forEachChannel(
            shimChannels, [&](u8 ch, XAie_DmaDirection dir) -> LogicalResult {
              return writeDefaultChannel(tile, ch, dir);
            })))
      return failure();
  // Release core resets, still disabled; the configuration enables the cores
  // it loads.
  for (XAie_LocType tile : coreTiles)
    TRY_XAIE_API_EMIT_ERROR(targetOp, XAie_Write32, &aiert->devInst,
                            tileAddress(tile) + coreCtl->offset, coreReleased);
  return success();
}

LogicalResult xilinx::AIE::AIERTControl::resetPartition() {
  TRY_XAIE_API_LOGICAL_RESULT(XAie_ResetPartition, &aiert->devInst);
  return success();
}

LogicalResult xilinx::AIE::AIERTControl::resetDMA(int col, int row, bool on) {
  auto tileLoc = XAie_TileLoc(col, row);
  XAie_DmaDesc dmaTileBd;
  TRY_XAIE_API_LOGICAL_RESULT(XAie_DmaDescInit, &aiert->devInst, &dmaTileBd,
                              tileLoc);
  TRY_XAIE_API_LOGICAL_RESULT(XAie_DmaDisableBd, &dmaTileBd);
  TRY_XAIE_API_LOGICAL_RESULT(XAie_DmaChannelResetAll, &aiert->devInst, tileLoc,
                              on ? XAie_DmaChReset::DMA_CHANNEL_UNRESET
                                 : XAie_DmaChReset::DMA_CHANNEL_RESET);
  return success();
}

LogicalResult xilinx::AIE::AIERTControl::resetCore(int col, int row) {
  auto tileLoc = XAie_TileLoc(col, row);
  TRY_XAIE_API_LOGICAL_RESULT(XAie_CoreReset, &aiert->devInst, tileLoc);
  return success();
}

LogicalResult xilinx::AIE::AIERTControl::resetSwitch(int col, int row) {
  XAie_LocType tileLoc = XAie_TileLoc(col, row);

  // Reset all combinations of input/output routing in the switchbox
  for (auto endpoint_a : WIRE_BUNDLE_TO_STRM_SW_PORT_TYPE) {
    for (auto endpoint_b : WIRE_BUNDLE_TO_STRM_SW_PORT_TYPE) {
      unsigned n_a_connections = targetModel.getNumSourceSwitchboxConnections(
          col, row, endpoint_a.first);
      unsigned n_b_connections = targetModel.getNumDestSwitchboxConnections(
          col, row, endpoint_b.first);
      for (unsigned a_index = 0; a_index < n_a_connections; a_index++) {
        for (unsigned b_index = 0; b_index < n_b_connections; b_index++) {
          if (!targetModel.isLegalTileConnection(col, row, endpoint_a.first,
                                                 a_index, endpoint_b.first,
                                                 b_index)) {
            continue;
          }
          TRY_XAIE_API_FATAL_ERROR(XAie_StrmConnCctDisable, &aiert->devInst,
                                   tileLoc, endpoint_a.second, a_index,
                                   endpoint_b.second, b_index);
        }
      }
    }
  }

  return success();
}

LogicalResult xilinx::AIE::AIERTControl::resetCoreUnreset(int col, int row) {
  auto tileLoc = XAie_TileLoc(col, row);
  TRY_XAIE_API_LOGICAL_RESULT(XAie_CoreUnreset, &aiert->devInst, tileLoc);
  return success();
}

LogicalResult xilinx::AIE::AIERTControl::resetLock(int col, int row,
                                                   int lockId) {
  auto tileLoc = XAie_TileLoc(col, row);
  // Reset a single lock to value 0
  XAie_Lock lock;
  lock.LockId = lockId;
  lock.LockVal = 0;
  TRY_XAIE_API_LOGICAL_RESULT(XAie_LockSetValue, &aiert->devInst, tileLoc,
                              lock);
  return success();
}

LogicalResult xilinx::AIE::AIERTControl::resetSwitchConnection(
    int col, int row, WireBundle sourceBundle, int sourceChannel,
    WireBundle destBundle, int destChannel) {
  auto tileLoc = XAie_TileLoc(col, row);

  // Helper lambda to map WireBundle to StrmSwPortType
  auto mapBundle = [](WireBundle bundle) -> StrmSwPortType {
    switch (bundle) {
    case WireBundle::Core:
      return CORE;
    case WireBundle::DMA:
      return DMA;
    case WireBundle::FIFO:
      return FIFO;
    case WireBundle::South:
      return SOUTH;
    case WireBundle::West:
      return WEST;
    case WireBundle::North:
      return NORTH;
    case WireBundle::East:
      return EAST;
    case WireBundle::Trace:
      return TRACE;
    default:
      return SOUTH;
    }
  };

  StrmSwPortType sourcePortType = mapBundle(sourceBundle);
  StrmSwPortType destPortType = mapBundle(destBundle);

  // Disconnect the specific connection from source to destination
  TRY_XAIE_API_LOGICAL_RESULT(XAie_StrmConnCctDisable, &aiert->devInst, tileLoc,
                              sourcePortType, sourceChannel, destPortType,
                              destChannel);

  return success();
}

LogicalResult xilinx::AIE::AIERTControl::resetPerfCounters(int col, int row) {
  auto tileLoc = XAie_TileLoc(col, row);
  // Reset performance counters in all modules
  // Try core module counters (if applicable)
  for (int counterId = 0; counterId < 4; counterId++) {
    // Ignore errors as not all tiles have all counter types
    (void)XAie_PerfCounterReset(&aiert->devInst, tileLoc, XAIE_CORE_MOD,
                                counterId);
  }
  // Try mem module counters
  for (int counterId = 0; counterId < 4; counterId++) {
    (void)XAie_PerfCounterReset(&aiert->devInst, tileLoc, XAIE_MEM_MOD,
                                counterId);
  }
  // Try PL module counters (for shim tiles)
  for (int counterId = 0; counterId < 4; counterId++) {
    (void)XAie_PerfCounterReset(&aiert->devInst, tileLoc, XAIE_PL_MOD,
                                counterId);
  }
  return success();
}

LogicalResult xilinx::AIE::AIERTControl::addAieElfs(DeviceOp &targetOp,
                                                    const StringRef elfPath,
                                                    bool aieSim) {
  auto reset = [&](bool asserted) -> LogicalResult {
    for (auto core : targetOp.getOps<CoreOp>()) {
      if (!core.getElfFile())
        continue;
      auto tile = core.getTileOp();
      auto tileLoc = XAie_TileLoc(tile.colIndex(), tile.rowIndex());
      TxnLocBracket bracket(*this, core.getLoc());
      if (asserted)
        TRY_XAIE_API_EMIT_ERROR(core, XAie_CoreDisable, &aiert->devInst,
                                tileLoc);
      TRY_XAIE_API_EMIT_ERROR(core, XAie_DmaChannelResetAll, &aiert->devInst,
                              tileLoc,
                              asserted ? XAie_DmaChReset::DMA_CHANNEL_RESET
                                       : XAie_DmaChReset::DMA_CHANNEL_UNRESET);
    }
    return success();
  };
  if (failed(reset(true)))
    return failure();
  for (auto tileOp : targetOp.getOps<TileOp>())
    if (tileOp.isShimNOCorPLTile()) {
      // Resets no needed with V2 kernel driver
    } else {
      int col = tileOp.colIndex();
      int row = tileOp.rowIndex();
      if (auto coreOp = tileOp.getCoreOp()) {
        std::string fileName;
        if (auto fileAttr = coreOp.getElfFile()) {
          fileName = fileAttr->str();
        } else {
          // Skip cores without elf_file (e.g., lightweight reset
          // devices that only need DMA/lock reconfiguration).
          continue;
        }
        // Check if fileName is already an absolute path.
        // If so, use it directly. Otherwise, concatenate with elfPath.
        std::string fullPath;
        if (std::filesystem::path(fileName).is_absolute()) {
          fullPath = fileName;
        } else {
          auto ps = std::filesystem::path::preferred_separator;
          fullPath =
              (llvm::Twine(elfPath) + std::string(1, ps) + fileName).str();
        }
        if (failed(addAieElf(col, row, fullPath, aieSim)))
          return failure();
      }
    }
  return reset(false);
}

void xilinx::AIE::AIERTControl::dmaUpdateBdAddr(int col, int row, size_t addr,
                                                size_t bdId) {
  auto tileLoc = XAie_TileLoc(col, row);
  TRY_XAIE_API_FATAL_ERROR(XAie_DmaUpdateBdAddr, &aiert->devInst, tileLoc, addr,
                           bdId);
}

void xilinx::AIE::AIERTControl::startTransaction() {
  aiert->txnCmdLocs.clear();
  aiert->txnOpLocs.clear();
  TRY_XAIE_API_FATAL_ERROR(XAie_StartTransaction, &aiert->devInst,
                           XAIE_TRANSACTION_DISABLE_AUTO_FLUSH);
}

void xilinx::AIE::AIERTControl::clearTransaction() {
  TRY_XAIE_API_FATAL_ERROR(XAie_ClearTransaction, &aiert->devInst);
}

// Project the per-XAie_TxnCmd locations in `cmdLocs` onto the operations
// aie-codegen's serializer actually emits, mirroring
// _XAie_TxnExportSerialized's command-to-operation mapping. That mapping is not
// 1:1: the serializer buffers block writes and collapses a run of
// address-contiguous XAIE_IO_BLOCKWRITE commands into a single block-write
// operation, holds that pending run across intervening DDR-patch commands (so a
// patch is emitted *before* the block write it follows in CmdBuf), and drops
// XAIE_IO_LOAD_PM_END_INTERNAL entirely. Everything else emits one operation
// in command order.
static std::vector<mlir::Location>
projectCmdLocsOntoSerializedOps(const XAie_TxnInst &inst,
                                const std::vector<mlir::Location> &cmdLocs) {
  std::vector<mlir::Location> opLocs;
  opLocs.reserve(inst.NumCmds);

  mlir::Location unknown = mlir::UnknownLoc::get(cmdLocs.front().getContext());
  bool pendingBlockWrite = false;
  mlir::Location pendingBlockWriteLoc = unknown;
  uint64_t blockWriteEndOff = 0;

  for (uint32_t i = 0; i < inst.NumCmds; ++i) {
    const XAie_TxnCmd &cmd = inst.CmdBuf[i];
    mlir::Location loc = i < cmdLocs.size() ? cmdLocs[i] : unknown;

    if (cmd.Opcode == XAIE_IO_BLOCKWRITE) {
      // A command that extends the run in flight emits nothing of its own;
      // the run keeps the location of the command that started it.
      if (!pendingBlockWrite || cmd.RegOff != blockWriteEndOff) {
        if (pendingBlockWrite)
          opLocs.push_back(pendingBlockWriteLoc);
        pendingBlockWrite = true;
        pendingBlockWriteLoc = loc;
      }
      blockWriteEndOff = cmd.RegOff + cmd.Size * sizeof(uint32_t);
      continue;
    }

    if (cmd.Opcode == XAIE_IO_LOAD_PM_END_INTERNAL)
      continue;

    if (pendingBlockWrite && cmd.Opcode != XAIE_IO_CUSTOM_OP_DDR_PATCH) {
      opLocs.push_back(pendingBlockWriteLoc);
      pendingBlockWrite = false;
    }
    opLocs.push_back(loc);
  }
  if (pendingBlockWrite)
    opLocs.push_back(pendingBlockWriteLoc);

  return opLocs;
}

std::vector<uint8_t> xilinx::AIE::AIERTControl::exportSerializedTransaction() {
  // Export the transactions to a binary buffer
  uint8_t *txn_ptr = XAie_ExportSerializedTransaction(&aiert->devInst, 0, 0);
  XAie_TxnHeader *hdr = (XAie_TxnHeader *)txn_ptr;
  std::vector<uint8_t> txn_data(txn_ptr, txn_ptr + hdr->TxnSize);
  free(txn_ptr);

  // Exporting leaves the recorded commands intact, so the loc projection can
  // still walk CmdBuf here. With nothing bracketed there is no location to
  // project and every emitted op falls back to the device location.
  XAie_TxnInst *inst = getActiveTxnInst(aiert->devInst);
  if (inst && !aiert->txnCmdLocs.empty())
    aiert->txnOpLocs =
        projectCmdLocsOntoSerializedOps(*inst, aiert->txnCmdLocs);

  return txn_data;
}

const std::vector<mlir::Location> &
xilinx::AIE::AIERTControl::getTxnOpLocs() const {
  return aiert->txnOpLocs;
}

uint32_t xilinx::AIE::AIERTControl::getCurrentTxnNumCmds() const {
  return getActiveTxnNumCmds(aiert->devInst);
}

void xilinx::AIE::AIERTControl::recordTxnLocRange(uint32_t startCmds,
                                                  uint32_t endCmds,
                                                  mlir::Location loc) {
  if (endCmds <= startCmds)
    return;
  if (aiert->txnCmdLocs.size() < endCmds)
    aiert->txnCmdLocs.resize(endCmds, mlir::UnknownLoc::get(loc.getContext()));
  for (uint32_t i = startCmds; i < endCmds; ++i)
    aiert->txnCmdLocs[i] = loc;
}
