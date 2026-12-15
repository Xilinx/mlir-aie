//===- AIEToConfiguration.h -------------------------------------*- C++ -*-===//
//
// Copyright (C) 2024 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef AIE_CONVERSION_AIETOCONFIGURATION_AIETOCONFIGURATION_H
#define AIE_CONVERSION_AIETOCONFIGURATION_AIETOCONFIGURATION_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include <memory>

namespace xilinx::AIEX {
class BlockwriteData;
} // namespace xilinx::AIEX

namespace xilinx::AIE {

class DeviceOp;

// --------------------------------------------------------------------------
// Device configuration
// --------------------------------------------------------------------------

// an enum to represent the output type of the transaction binary
enum AIEToConfigurationOutputType {
  Transaction,
  ControlPacket,
};

std::unique_ptr<mlir::OperationPass<xilinx::AIE::DeviceOp>>
createConvertAIEToTransactionPass();

std::unique_ptr<mlir::OperationPass<xilinx::AIE::DeviceOp>>
createConvertAIEToControlPacketsPass();

std::optional<mlir::ModuleOp>
convertTransactionBinaryToMLIR(mlir::MLIRContext *ctx,
                               std::vector<uint8_t> &binary);

// Generate transaction binary and insert configuration operations at the
// current insertion point, their blockwrite payloads in `blockwriteData`'s
// device.
mlir::LogicalResult generateAndInsertConfigOps(
    mlir::OpBuilder &builder, xilinx::AIE::DeviceOp device,
    xilinx::AIEX::BlockwriteData &blockwriteData, llvm::StringRef clElfDir = "",
    AIEToConfigurationOutputType outputType =
        AIEToConfigurationOutputType::Transaction,
    bool skipCtrlPktOverlay = false);

// The ops a site's generated code cloned, `first` to `last` inclusive; both are
// null if it cloned none.
struct ClonedRange {
  mlir::Operation *first = nullptr;
  mlir::Operation *last = nullptr;
};

// What insertConfigOps cloned for an aiex.npu.write_config site, and for an
// aiex.npu.write_reset directly before it, if any. Valid once the sites are
// erased, when the two ranges are adjacent.
struct ClonedConfig {
  ClonedRange reset;
  ClonedRange config;
};

// Inserts, before each site in a runtime sequence, the configuration ops of
// its device. They are generated once per device and sequence-holding device,
// and a sequence's constants and payload globals are made once, at its head:
// a device reloaded hundreds of times would otherwise repeat each per reload.
// Control-packet output skips what is marked is_ctrl_pkt_overlay. A site that
// is an aiex.npu.write_teardown gets the device's teardown ops instead, and an
// aiex.npu.write_reset the reset of the device's partition. With `inlined`, a
// transaction-output write_config site adds what it cloned to it.
mlir::LogicalResult insertConfigOps(
    llvm::ArrayRef<std::pair<mlir::Operation *, xilinx::AIE::DeviceOp>> sites,
    AIEToConfigurationOutputType outputType,
    llvm::SmallVectorImpl<ClonedConfig> *inlined = nullptr);

// Inlines each aiex.npu.write_config, write_teardown and write_reset in
// `module`, reporting the configurations as insertConfigOps does. The arith and
// memref dialects must be loaded.
mlir::LogicalResult
inlineWriteConfigs(mlir::ModuleOp module,
                   llvm::SmallVectorImpl<ClonedConfig> *inlined = nullptr);

std::unique_ptr<mlir::OperationPass<mlir::ModuleOp>>
createAIEAnnotateCoreLockAcquiresPass();

// Insert the ops of `device`'s teardown (see aiex.npu.write_teardown).
mlir::LogicalResult
generateAndInsertTeardownOps(mlir::OpBuilder &builder,
                             xilinx::AIE::DeviceOp device,
                             xilinx::AIEX::BlockwriteData &blockwriteData,
                             AIEToConfigurationOutputType outputType =
                                 AIEToConfigurationOutputType::Transaction,
                             bool skipCtrlPktOverlay = false);

// Whether `device` is an AIE4 pure dispatcher: it configures other devices and
// nothing of its own beyond routing. It gets no configuration (so no reset);
// the devices it configures set up their own routes after their reset.
bool isPureDispatcher(xilinx::AIE::DeviceOp device);

// Insert the AIE4 reset of `device`'s partition (see aiex.npu.write_reset).
// `incoming`, if known, is the device configured next (see
// AIERTControl::addPartitionReset).
mlir::LogicalResult generateAndInsertPartitionResetOps(
    mlir::OpBuilder &builder, xilinx::AIE::DeviceOp device,
    xilinx::AIEX::BlockwriteData &blockwriteData,
    AIEToConfigurationOutputType outputType =
        AIEToConfigurationOutputType::Transaction,
    mlir::Operation *incoming = nullptr);

// --------------------------------------------------------------------------
// Device reset
// --------------------------------------------------------------------------

// Enum for specifying which tile types to reset
enum class ResetTileType : unsigned {
  None = 0,
  ShimNOC = 1 << 0,
  MemTile = 1 << 1,
  CoreTile = 1 << 2,
  All = ShimNOC | MemTile | CoreTile
};

inline bool hasFlag(ResetTileType value, ResetTileType flag) {
  return (static_cast<unsigned>(value) & static_cast<unsigned>(flag)) != 0;
}

// Enum for specifying when to reset
enum class ResetMode {
  Never,             // Never perform reset
  IfUsed,            // Reset only if the tile is used in the device
  IfUsedFineGrained, // Reset only individual locks/connections that are used
  IfChanged, // Reset only if the tile configuration changed from previous
  IfChangedFineGrained, // Reset only individual locks/connections that changed
  Always                // Reset all tiles of the specified type
};

// Configuration for different reset operations
struct ResetConfig {
  ResetTileType tileType;
  ResetMode mode;

  ResetConfig(ResetTileType tt = ResetTileType::None,
              ResetMode m = ResetMode::Never)
      : tileType(tt), mode(m) {}
};

// Insert reset operations at the current insertion point
mlir::LogicalResult generateAndInsertResetOps(
    mlir::OpBuilder &builder, xilinx::AIE::DeviceOp device,
    ResetConfig dmaConfig, ResetConfig switchConfig, ResetConfig lockConfig,
    ResetConfig coreConfig, xilinx::AIE::DeviceOp previousDevice);

} // namespace xilinx::AIE

#endif // AIE_CONVERSION_AIETOCONFIGURATION_AIETOCONFIGURATION_H
