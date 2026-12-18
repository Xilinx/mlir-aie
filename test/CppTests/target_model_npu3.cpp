//===- target_model_npu3.cpp ------------------------------------*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// The npu3 target models, including the queries that report "unsupported".

#include "aie/Dialect/AIE/IR/AIEDialect.h"
#include "aie/Dialect/AIE/IR/AIETargetModel.h"
#include "aie/Dialect/AIE/Util/AIERegisterDatabase.h"

#include <cstdint>
#include <exception>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace xilinx;
using namespace xilinx::AIE;

static void check(bool cond, const std::string &what) {
  if (!cond)
    throw std::runtime_error("Failed: " + what);
}

static constexpr uint64_t tileAddr(uint64_t col, uint64_t addrRow) {
  return (col << 25) | (addrRow << 20);
}

static void testDevices() {
  struct {
    AIEDevice device;
    int cols;
    bool virtualized;
  } devices[] = {{AIEDevice::npu3, 3, false},
                 {AIEDevice::npu3_1col, 1, true},
                 {AIEDevice::npu3_2col, 2, true}};
  for (auto [device, cols, virtualized] : devices) {
    const AIETargetModel &tm = getTargetModel(device);
    std::string name = stringifyAIEDevice(device).str();
    check(tm.getTargetArch() == AIEArch::AIE4, name + " arch");
    check(llvm::isa<AIE4TargetModel>(tm), name + " isa<AIE4TargetModel>");
    check(llvm::isa<BaseNPU3TargetModel>(tm),
          name + " isa<BaseNPU3TargetModel>");
    check(llvm::isa<NPU3TargetModel>(tm) == !virtualized,
          name + " isa<NPU3TargetModel>");
    check(llvm::isa<VirtualizedNPU3TargetModel>(tm) == virtualized,
          name + " isa<VirtualizedNPU3TargetModel>");
    check(!llvm::isa<AIE1TargetModel, AIE2TargetModel, AIE2PSTargetModel>(tm),
          name + " !isa<AIE1/AIE2/AIE2PS>");
    check(tm.hasProperty(AIETargetModel::UsesSemaphoreLocks) &&
              tm.hasProperty(AIETargetModel::UsesMultiDimensionalBDs) &&
              tm.hasProperty(AIETargetModel::UsesBDIteration) &&
              tm.hasProperty(AIETargetModel::SupportsOutOfOrderDMA) &&
              tm.hasProperty(AIETargetModel::IsNPU),
          name + " properties");
    check(tm.hasProperty(AIETargetModel::IsVirtualized) == virtualized,
          name + " IsVirtualized");
    check(tm.columns() == cols && tm.rows() == 6, name + " shape");
    check(tm.getNumMemTileRows() == 1, name + " memtile rows");
    for (int c = 0; c < cols; ++c) {
      check(tm.isShimNOCTile(c, 0), name + " shim row");
      check(tm.isMemTile(c, 1), name + " memtile row");
      for (int r = 2; r < 6; ++r)
        check(tm.isCoreTile(c, r), name + " core rows");
    }
    check(tm.getNumControllersPerColumn() == 2 &&
              tm.getNumControllers() == static_cast<uint32_t>(2 * cols),
          name + " controllers");
    check(txnDeviceGen(tm) == 42, name + " txnDeviceGen");
    tm.validate();
  }
  check(txnDeviceGen(getTargetModel(AIEDevice::npu1)) == 3, "npu1 devGen");
  check(txnDeviceGen(getTargetModel(AIEDevice::npu2)) == 4, "npu2 devGen");
  check(getTargetModel(AIEDevice::npu2).getTargetArch() == AIEArch::AIE2p,
        "npu2 arch");
}

static void testMemoryAndLocks() {
  const AIETargetModel &tm = getTargetModel(AIEDevice::npu3);
  // A core reaches only its own data memory.
  check(tm.isLegalMemAffinity(1, 3, 1, 3), "core own memory");
  for (auto [c, r] : {std::pair{0, 3}, {2, 3}, {1, 2}, {1, 4}})
    check(!tm.isLegalMemAffinity(1, 3, c, r), "core neighbour memory");
  check(tm.getLocalMemorySize() == 0x20000, "local memory size");
  check(tm.getProgramMemorySize() == 0x8000, "program memory size");
  // Code stays out of the top 256 bytes of program memory.
  for (AIEDevice dev :
       {AIEDevice::npu3, AIEDevice::npu3_1col, AIEDevice::npu3_2col}) {
    const AIETargetModel &m = getTargetModel(dev);
    check(m.getProgramMemoryTopReserve() == 0x100 &&
              m.getUsableProgramMemorySize() == 0x7F00,
          "program memory top reserve");
  }
  check(tm.getMemTileSize() == 0x300000, "memtile size");
  check(tm.getAccumulatorCascadeSize() == 512, "cascade size");
  check(tm.getNumLocks(2, 2) == 16 && tm.getNumLocks(1, 1) == 64 &&
            tm.getNumLocks(1, 0) == 32,
        "lock counts");
  check(tm.getMaxLockValue() == 63, "max lock value");
  check(tm.getLocalLockAddress(1, {1, 2}) == 0xAE010u, "core lock address");
  check(tm.getLocalLockAddress(33, {1, 1}) == 0x50010u,
        "memtile upper-bank lock address");
  check(tm.getLocalLockAddress(17, {1, 0}) == 0x50010u,
        "shim upper-bank lock address");
  check(!tm.getLocalLockAddress(16, {1, 2}), "core lock out of range");
}

static void testDma() {
  const AIETargetModel &tm = getTargetModel(AIEDevice::npu3);
  check(tm.getNumDMAChannels(0, 0, DMAChannelDir::MM2S) == 4 &&
            tm.getNumDMAChannels(0, 0, DMAChannelDir::S2MM) == 2,
        "shim DMA channels");
  check(tm.getNumDMAChannels(0, 1, DMAChannelDir::MM2S) == 10 &&
            tm.getNumDMAChannels(0, 1, DMAChannelDir::S2MM) == 8,
        "memtile DMA channels");
  check(tm.getNumDMAChannels(0, 2, DMAChannelDir::MM2S) == 1 &&
            tm.getNumDMAChannels(0, 2, DMAChannelDir::S2MM) == 2,
        "core DMA channels");

  check(tm.getNumBDs(0, 0) == 32 && tm.getNumBDs(0, 1) == 16 &&
            tm.getNumBDs(0, 2) == 16,
        "BD counts");
  check(tm.getBDMaxDims(0, 0) == 4 && tm.getBDMaxDims(0, 1) == 4 &&
            tm.getBDMaxDims(0, 2) == 3,
        "BD dimensions");
  check(tm.getMaxRepeatCount() == 4095, "repeat count");
  check(tm.getMaxOutOfOrderId() == 15, "out-of-order id");
  check(tm.getDmaTaskQueueDepth() == 16, "task queue depth");
  for (auto [col, row] : {std::pair(0, 0), std::pair(0, 1), std::pair(0, 2)})
    for (auto dir : {DMAChannelDir::MM2S, DMAChannelDir::S2MM})
      check(tm.getDmaTaskQueueDepth(col, row, 0, dir) == 16,
            "per-channel task queue depth");
  check(tm.getDmaTaskQueueDepth(0, 0, 0, DMAChannelDir::ControlMM2S) == 8 &&
            tm.getDmaTaskQueueDepth(0, 0, 1, DMAChannelDir::ControlMM2S) == 8,
        "control MM2S task queue depth");
  check(!tm.hasCoreIssuedDmaTasks(), "no core-issued tasks");
  // BD layouts are covered by target_model_bd_layout_npu3.
  check(tm.getDmaBdLayout(0, 0) && tm.getDmaBdLayout(0, 1) &&
            tm.getDmaBdLayout(0, 2),
        "BD layouts");

  // BD pools are covered by target_model_bd_pools.
  check(tm.isBdChannelAccessible(0, 2, 15, 0, DMAChannelDir::S2MM) &&
            !tm.isBdChannelAccessible(0, 2, 16, 0, DMAChannelDir::S2MM),
        "core BD access");
  check(tm.isBdChannelAccessible(0, 0, 3, 1, DMAChannelDir::MM2S) &&
            tm.isBdChannelAccessible(0, 0, 19, 1, DMAChannelDir::S2MM) &&
            !tm.isBdChannelAccessible(0, 0, 3, 1, DMAChannelDir::S2MM),
        "shim channel 1 BD access");
  check(tm.getNumBDsForChannel(0, 1, 9, DMAChannelDir::MM2S) == 16 &&
            tm.getNumBDsForChannel(0, 1, 7, DMAChannelDir::S2MM) == 16,
        "memtile channels have 16 BDs");

  // Core row r sits at address row r + 4 (memtiles span five rows).
  check(tm.getDmaBdAddress(1, 2, 3, 0, DMAChannelDir::S2MM) ==
            (tileAddr(1, 6) | (0xAC000 + 3 * 0x20)),
        "core BD address");
  check(tm.getDmaBdAddress(2, 5, 0, 0, DMAChannelDir::MM2S) ==
            (tileAddr(2, 9) | 0xAC000),
        "top core BD address");
  check(tm.getDmaBdAddress(1, 1, 2, 6, DMAChannelDir::MM2S) ==
            (tileAddr(1, 1) | (0x40000 + 0x8C00 + 16 * 0x30 + 2 * 0x30)),
        "memtile MM2S BD address");
  check(tm.getDmaBdAddress(0, 1, 0, 3, DMAChannelDir::S2MM) ==
            (tileAddr(0, 1) | (0x8000 + 3 * 16 * 0x30)),
        "memtile S2MM BD address");
  check(tm.getDmaBdAddress(2, 0, 17, 3, DMAChannelDir::MM2S) ==
            (tileAddr(2, 0) | (0x58000 + 0x30)),
        "shim upper-bank BD address");
  check(tm.getDmaBdAddress(2, 0, 17, 1, DMAChannelDir::S2MM) ==
            (tileAddr(2, 0) | (0x58000 + 0x30)),
        "shim S2MM channel 1 BD address");
  check(tm.getDmaControlAddress(0, 3, 1, DMAChannelDir::S2MM) ==
            (tileAddr(0, 7) | 0xACE08),
        "core control address");
  check(tm.getDmaControlAddress(1, 1, 7, DMAChannelDir::MM2S) ==
            (tileAddr(1, 1) | (0x40000 + 0x9E60 + 2 * 8)),
        "memtile control address");
  check(tm.getDmaControlAddress(0, 0, 3, DMAChannelDir::MM2S) ==
            (tileAddr(0, 0) | 0x58558),
        "shim control address");
  check(tm.getLocalDmaControlAddress(0, 3, 1, DMAChannelDir::S2MM) == 0xACE08,
        "local control address");
}

static void testStreamSwitch() {
  const AIETargetModel &tm = getTargetModel(AIEDevice::npu3);
  // 512-bit switch.
  check(tm.getNumSourceSwitchboxConnections(1, 2, WireBundle::South) == 8 &&
            tm.getNumDestSwitchboxConnections(1, 1, WireBundle::North) == 8,
        "memtile to core bus");
  check(tm.getNumSourceSwitchboxConnections(1, 0, WireBundle::DMAControl) ==
                2 &&
            tm.getNumDestSwitchboxConnections(1, 0, WireBundle::DMATrace) == 1,
        "shim control and trace DMA ports");
  check(
      tm.isLegalTileConnection(1, 2, WireBundle::DMA, 0, WireBundle::South, 0),
      "core DMA to South");
  check(!tm.isLegalTileConnection(1, 2, WireBundle::DMA, 0, WireBundle::South32,
                                  0),
        "no crossbar hop between the 512-bit and 32-bit switches");
  // 32-bit switch.
  check(tm.isLegalTileConnection(1, 2, WireBundle::South32, 0,
                                 WireBundle::North32, 1),
        "32-bit switch is fully connected");
  check(getConnectingBundle(WireBundle::North32) == WireBundle::South32 &&
            getConnectingBundle(WireBundle::NorthControl) ==
                WireBundle::SouthControl,
        "connecting bundles");
  // The event port map is not modelled.
  check(!tm.getStreamSwitchPortIndex(1, 2, WireBundle::DMA, 0, true),
        "stream switch port index unsupported");
  check(static_cast<int>(WireBundle::Controller32) == 11, "Controller32 = 11");
  check(static_cast<int>(WireBundle::DMAControl) == 24, "DMAControl = 24");
}

// Port count = number of STREAM_SWITCH_[32B_]{MANAGER,SUBORDINATE}_CONFIG_
// <name>[_<i>] registers.
static unsigned countPortRegisters(const RegisterDatabase &db,
                                   llvm::StringRef module, bool manager,
                                   bool is32b, llvm::StringRef name) {
  std::string prefix = std::string("STREAM_SWITCH_") + (is32b ? "32B_" : "") +
                       (manager ? "MANAGER" : "SUBORDINATE") + "_CONFIG_" +
                       name.str();
  unsigned n = db.lookupRegister(prefix, module) ? 1 : 0;
  for (int i = 0; i < 16; ++i)
    if (db.lookupRegister(prefix + "_" + std::to_string(i), module))
      ++n;
  return n;
}

static void testStreamSwitchPortsMatchRegisterDatabase() {
  const AIETargetModel &tm = getTargetModel(AIEDevice::npu3);
  std::unique_ptr<RegisterDatabase> db = RegisterDatabase::loadAIE4();
  check(db != nullptr, "AIE4 register database");

  using Names = std::vector<std::pair<bool, const char *>>;
  struct Tile {
    const char *what;
    int col, row;
    const char *module;
    std::map<WireBundle, Names> managers, subordinates;
  };
  Tile tiles[] = {
      {"shim",
       1,
       0,
       "shim",
       {{WireBundle::DMA, {{false, "DMA"}}},
        {WireBundle::DMATrace, {{false, "DMA_TRACE"}}},
        {WireBundle::West, {{false, "WEST"}}},
        {WireBundle::North, {{false, "NORTH"}}},
        {WireBundle::East, {{false, "EAST"}}},
        {WireBundle::NorthControl, {{false, "NORTH_CONTROL"}}},
        {WireBundle::TileControl, {{false, "TILE_CTRL"}}},
        {WireBundle::Switch32, {{false, "32B_SWITCH"}}},
        {WireBundle::Controller32, {{true, "UCONTROLLER"}}},
        {WireBundle::West32, {{true, "WEST"}}},
        {WireBundle::North32, {{true, "NORTH"}}},
        {WireBundle::East32, {{true, "EAST"}}},
        {WireBundle::Switch512, {{true, "512B_SWITCH"}}}},
       {{WireBundle::DMA, {{false, "DMA"}}},
        {WireBundle::DMAControl, {{false, "DMA_CONTROL"}}},
        {WireBundle::West, {{false, "WEST"}}},
        {WireBundle::North, {{false, "NORTH"}}},
        {WireBundle::East, {{false, "EAST"}}},
        {WireBundle::Switch32, {{false, "32B_SWITCH"}}},
        {WireBundle::Control32, {{true, "TILE_CONTROL_RSP"}}},
        {WireBundle::Trace32, {{true, "TRACE"}}},
        {WireBundle::Controller32, {{true, "UCONTROLLER"}}},
        {WireBundle::West32, {{true, "WEST"}}},
        {WireBundle::North32, {{true, "NORTH"}}},
        {WireBundle::East32, {{true, "EAST"}}},
        {WireBundle::Switch512, {{true, "512B_SWITCH"}}}}},
      {"memtile",
       1,
       1,
       "memory_tile",
       {{WireBundle::DMA, {{false, "DMA"}}},
        {WireBundle::South, {{false, "SOUTH"}}},
        {WireBundle::North, {{false, "NORTH"}}},
        {WireBundle::NorthControl, {{false, "NORTH_CONTROL"}}},
        {WireBundle::TileControl, {{false, "TILE_CTRL"}}},
        {WireBundle::Switch32, {{false, "32B_SWITCH"}}},
        {WireBundle::South32, {{true, "SOUTH"}}},
        {WireBundle::North32, {{true, "NORTH"}}},
        {WireBundle::Switch512, {{true, "512B_SWITCH"}}}},
       {{WireBundle::DMA, {{false, "DMA"}}},
        {WireBundle::South, {{false, "SOUTH"}}},
        {WireBundle::North, {{false, "NORTH"}}},
        {WireBundle::SouthControl, {{false, "SOUTH_CONTROL"}}},
        {WireBundle::Switch32, {{false, "32B_SWITCH"}}},
        {WireBundle::Control32, {{true, "TILE_CONTROL_RSP"}}},
        {WireBundle::Trace32, {{true, "TRACE"}}},
        {WireBundle::South32, {{true, "SOUTH"}}},
        {WireBundle::North32, {{true, "NORTH"}}},
        {WireBundle::Switch512, {{true, "512B_SWITCH"}}}}},
      {"core",
       1,
       2,
       "core",
       {{WireBundle::Core, {{false, "AIE_CORE"}}},
        {WireBundle::DMA, {{false, "DMA"}}},
        {WireBundle::South, {{false, "SOUTH"}}},
        {WireBundle::West, {{false, "WEST"}}},
        {WireBundle::North, {{false, "NORTH"}}},
        {WireBundle::East, {{false, "EAST"}}},
        {WireBundle::NorthControl, {{false, "NORTH_CONTROL"}}},
        {WireBundle::TileControl, {{false, "TILE_CONTROL"}}},
        {WireBundle::Switch32, {{false, "32B_SWITCH"}}},
        {WireBundle::South32, {{true, "SOUTH"}}},
        {WireBundle::West32, {{true, "WEST"}}},
        {WireBundle::North32, {{true, "NORTH"}}},
        {WireBundle::East32, {{true, "EAST"}}},
        {WireBundle::Switch512, {{true, "512B_SWITCH"}}}},
       {{WireBundle::Core, {{false, "AIE_CORE"}}},
        {WireBundle::DMA, {{false, "DMA"}}},
        {WireBundle::South, {{false, "SOUTH"}}},
        {WireBundle::West, {{false, "WEST"}}},
        {WireBundle::North, {{false, "NORTH"}}},
        {WireBundle::East, {{false, "EAST"}}},
        {WireBundle::SouthControl, {{false, "SOUTH_CONTROL"}}},
        {WireBundle::Switch32, {{false, "32B_SWITCH"}}},
        {WireBundle::Control32, {{true, "TILE_CONTROL_RSP"}}},
        {WireBundle::Trace32, {{true, "AIE_TRACE"}, {true, "MEM_TRACE"}}},
        {WireBundle::South32, {{true, "SOUTH"}}},
        {WireBundle::West32, {{true, "WEST"}}},
        {WireBundle::North32, {{true, "NORTH"}}},
        {WireBundle::East32, {{true, "EAST"}}},
        {WireBundle::Switch512, {{true, "512B_SWITCH"}}}}},
  };
  for (const Tile &tile : tiles)
    for (bool manager : {true, false}) {
      const auto &bundles = manager ? tile.managers : tile.subordinates;
      for (int b = 0; b <= static_cast<int>(WireBundle::DMAControl); ++b) {
        auto bundle = static_cast<WireBundle>(b);
        unsigned expected = 0;
        if (auto it = bundles.find(bundle); it != bundles.end())
          for (auto [is32b, name] : it->second)
            expected +=
                countPortRegisters(*db, tile.module, manager, is32b, name);
        unsigned actual =
            manager
                ? tm.getNumDestSwitchboxConnections(tile.col, tile.row, bundle)
                : tm.getNumSourceSwitchboxConnections(tile.col, tile.row,
                                                      bundle);
        check(actual == expected, std::string(tile.what) + " " +
                                      (manager ? "manager " : "subordinate ") +
                                      stringifyWireBundle(bundle).str() +
                                      ": model " + std::to_string(actual) +
                                      ", regdb " + std::to_string(expected));
      }
    }

  check(tm.getNumDestSwitchboxConnections(1, 1, WireBundle::TileControl) == 1 &&
            tm.getNumDestSwitchboxConnections(1, 0, WireBundle::TileControl) ==
                1,
        "memtile and shim have one TileControl manager");
  check(tm.getNumSourceSwitchboxConnections(1, 1, WireBundle::Trace32) == 1 &&
            tm.getNumSourceSwitchboxConnections(1, 0, WireBundle::Trace32) == 1,
        "memtile and shim have one Trace32 subordinate");
  check(tm.getNumSourceSwitchboxConnections(1, 0, WireBundle::SouthControl) ==
            0,
        "shim has no SouthControl subordinate");
  check(tm.getNumSourceSwitchboxConnections(1, 2, WireBundle::West32) == 1 &&
            tm.getNumSourceSwitchboxConnections(1, 2, WireBundle::East32) == 1,
        "core has West32 and East32 subordinates");
}

static void testShimMux() {
  // AIE4 has no shim mux; shim DMAs attach to the stream switch directly.
  const AIETargetModel &tm = getTargetModel(AIEDevice::npu3);
  for (int c = 0; c < tm.columns(); ++c)
    for (int r = 0; r < tm.rows(); ++r)
      check(!tm.hasShimMux(c, r), "npu3 has no shim mux");
  check(tm.getNumSourceShimMuxConnections(0, 0, WireBundle::DMA) == 0 &&
            tm.getNumDestShimMuxConnections(0, 0, WireBundle::DMA) == 0,
        "npu3 shim mux has no ports");
  check(tm.getNumSourceSwitchboxConnections(0, 0, WireBundle::DMA) == 4 &&
            tm.getNumDestSwitchboxConnections(0, 0, WireBundle::DMA) == 2,
        "npu3 shim switchbox DMA ports");
  for (int c = 0; c < tm.columns(); ++c)
    check(tm.getNumDMAChannels(c, 0, DMAChannelDir::MM2S) == 4 &&
              tm.getNumDMAChannels(c, 0, DMAChannelDir::S2MM) == 2,
          "npu3 shim DMA channels without a shim mux");
  check(tm.isLegalTileConnection(0, 0, WireBundle::DMA, 0, WireBundle::North,
                                 0) &&
            tm.isLegalTileConnection(0, 0, WireBundle::North, 0,
                                     WireBundle::DMA, 0),
        "npu3 shim DMA to and from North");

  // Every shim tile of the other targets has a shim mux, and no other tile.
  for (AIEDevice device :
       {AIEDevice::xcvc1902, AIEDevice::xcve2302, AIEDevice::xcve2802,
        AIEDevice::npu1, AIEDevice::npu1_1col, AIEDevice::npu2,
        AIEDevice::npu2_1col, AIEDevice::xcve3858}) {
    const AIETargetModel &other = getTargetModel(device);
    std::string name = stringifyAIEDevice(device).str();
    for (int c = 0; c < other.columns(); ++c)
      for (int r = 0; r < other.rows(); ++r) {
        check(other.hasShimMux(c, r) == other.isShimNOCorPLTile(c, r),
              name + " shim mux on shim tiles");
        if (other.hasShimMux(c, r))
          check(
              other.getNumDMAChannels(c, r, DMAChannelDir::MM2S) ==
                      other.getNumSourceShimMuxConnections(c, r,
                                                           WireBundle::DMA) &&
                  other.getNumDMAChannels(c, r, DMAChannelDir::S2MM) ==
                      other.getNumDestShimMuxConnections(c, r, WireBundle::DMA),
              name + " shim DMA channels are the shim mux DMA ports");
      }
  }
}

// The control word of a control packet: AIE4 addresses 32-bit words in 21
// bits, counts up to 16 words in 4 bits and has no parity (AIE4 architecture
// specification, "Stream Control-packets"); the other targets keep the AIE2
// word.
static void testControlPackets() {
  auto fieldIs = [](const DmaBdField &f, unsigned shift, unsigned width) {
    return f.word == 0 && f.shift == shift && f.width == width;
  };
  for (AIEDevice device :
       {AIEDevice::npu3, AIEDevice::npu3_1col, AIEDevice::npu3_2col}) {
    const AIETargetModel &tm = getTargetModel(device);
    std::string name = stringifyAIEDevice(device).str();
    ControlPacketLayout l = tm.getControlPacketLayout();
    check(fieldIs(l.address, 0, 21) && l.addressGranuleBytes == 4 &&
              l.tileRelativeAddress,
          name + " control word address");
    check(fieldIs(l.beats, 21, 4) && fieldIs(l.opcode, 25, 2) &&
              fieldIs(l.streamId, 27, 5) && !l.oddParity,
          name + " control word fields");
    check(tm.getCtrlPktMaxPayloadWords() == 16, name + " max payload");
    // Every address in a tile's window fits the address field.
    check((5u << 20) / l.addressGranuleBytes <= l.address.mask() + 1,
          name + " memtile window fits the address field");
    // ControlMM2S and TraceS2MM BD ids are channel-local on the shim; data
    // BD ids are only on the memtile.
    check(tm.usesChannelLocalBdIds(0, 0, DMAChannelDir::ControlMM2S) &&
              tm.usesChannelLocalBdIds(0, 0, DMAChannelDir::TraceS2MM) &&
              !tm.usesChannelLocalBdIds(0, 0, DMAChannelDir::MM2S) &&
              !tm.usesChannelLocalBdIds(0, 0, DMAChannelDir::S2MM) &&
              tm.usesChannelLocalBdIds(0, 1, DMAChannelDir::MM2S) &&
              !tm.usesChannelLocalBdIds(0, 2, DMAChannelDir::S2MM),
          name + " channel-local BD ids");
  }
  for (AIEDevice device :
       {AIEDevice::xcvc1902, AIEDevice::xcve2302, AIEDevice::xcve2802,
        AIEDevice::npu1, AIEDevice::npu1_1col, AIEDevice::npu2,
        AIEDevice::npu2_1col, AIEDevice::xcve3858}) {
    const AIETargetModel &tm = getTargetModel(device);
    std::string name = stringifyAIEDevice(device).str();
    ControlPacketLayout l = tm.getControlPacketLayout();
    check(fieldIs(l.address, 0, 20) && l.addressGranuleBytes == 1 &&
              !l.tileRelativeAddress && fieldIs(l.beats, 20, 2) &&
              fieldIs(l.opcode, 22, 2) && fieldIs(l.streamId, 24, 5) &&
              l.oddParity,
          name + " control word");
    check(tm.getCtrlPktMaxPayloadWords() == 4, name + " max payload");
    check(!tm.usesChannelLocalBdIds(0, 0, DMAChannelDir::MM2S),
          name + " shim data BD ids are tile-wide");
  }
}

int main() {
  try {
    testDevices();
    testControlPackets();
    testMemoryAndLocks();
    testDma();
    testStreamSwitch();
    testStreamSwitchPortsMatchRegisterDatabase();
    testShimMux();
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "Test failed: " << e.what() << "\n";
    return 1;
  }
}
