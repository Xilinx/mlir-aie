//===- ControlPacketStream.h ------------------------------------*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef AIE_DIALECT_AIEX_IR_CONTROLPACKETSTREAM_H
#define AIE_DIALECT_AIEX_IR_CONTROLPACKETSTREAM_H

#include "aie/Dialect/AIEX/IR/AIEXDialect.h"

namespace xilinx::AIEX {

/// DMA lowering and binary translation visit separate copies of the same
/// sequence. Both must omit exactly the same routing words. AIE4 TileControl
/// interprets every word after the first routing header as control or data.
class ControlPacketStream {
public:
  static constexpr llvm::StringLiteral batchAttr = "aiex.batch_control_packets";
  static constexpr llvm::StringLiteral setupAttr = "aiex.batch_setup_write";

  ControlPacketStream(AIE::RuntimeSequenceOp seq, const AIE::AIETargetModel &tm)
      : tm(tm), batch(tm.getTargetArch() == AIE::AIEArch::AIE4 &&
                      seq->hasAttrOfType<mlir::UnitAttr>(batchAttr)) {}

  struct Encoding {
    bool routingHeader;
    unsigned words;
  };

  /// Call once per packet in block order. Any intervening operation (including
  /// a barrier or a change of overlay) starts a new transfer.
  Encoding next(NpuControlPacketOp packet,
                llvm::ArrayRef<ControlPacketMulticast> groups) {
    auto data = packet.getData();
    unsigned payload = data ? data->size() : 0;
    bool eligible = batch && packet.getOpcode() == 0 && payload &&
                    canBatchCoreWrite(packet, payload, groups);
    bool extend = eligible && previous && previous->getNextNode() == packet &&
                  count < maxPackets &&
                  previous.getTileFromAddr() == packet.getTileFromAddr() &&
                  previous.getMulticastId() == packet.getMulticastId();
    count = extend ? count + 1 : 1;
    previous = eligible ? packet : NpuControlPacketOp{};
    return {!extend, payload + (extend ? 1u : 2u)};
  }

private:
  bool canBatchCoreWrite(NpuControlPacketOp packet, unsigned words,
                         llvm::ArrayRef<ControlPacketMulticast> groups) const {
    auto isCore = [&](AIE::TileID tile) {
      return tm.isCoreTile(tile.col, tile.row);
    };
    if (auto id = packet.getMulticastId()) {
      if (*id >= groups.size() ||
          !llvm::all_of(groups[*id].tiles.getAsRange<AIE::TileAttr>(),
                        [&](AIE::TileAttr t) { return isCore(t.getTileID()); }))
        return false;
    } else if (!isCore(packet.getTileFromAddr())) {
      return false;
    }

    // Only configuration generation can identify setup writes made while
    // the cores and channels are idle. Do not infer this from independence.
    if (words == 1 && packet->hasAttrOfType<mlir::UnitAttr>(setupAttr))
      return true;

    // AIE4 core data and program windows.
    constexpr uint32_t programBase = 0x80000;
    uint32_t start = packet.getLocalAddress();
    uint64_t end = start + uint64_t(words) * sizeof(uint32_t);
    return end <= tm.getLocalMemorySize() ||
           (start >= programBase &&
            end <= programBase + tm.getProgramMemorySize());
  }

  // Bound the transfer to the tested 8 KiB of payload (2177 words including
  // headers for 128 full writes). This is not the per-packet beat limit.
  static constexpr unsigned maxPackets = 128;
  const AIE::AIETargetModel &tm;
  bool batch;
  unsigned count = 0;
  NpuControlPacketOp previous;
};

} // namespace xilinx::AIEX

#endif
