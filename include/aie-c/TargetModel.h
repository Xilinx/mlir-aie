//===- TargetModel.h --------------------------------------------*- C++ -*-===//
//
// Copyright (C) 2024 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef AIE_C_TARGETMODEL_H
#define AIE_C_TARGETMODEL_H

#include "mlir-c/IR.h"

#ifdef __cplusplus
extern "C" {
#endif

//===----------------------------------------------------------------------===//
// Opaque type declarations.
//
// Types are exposed to C bindings as structs containing opaque pointers. They
// are not supposed to be inspected from C. This allows the underlying
// representation to change without affecting the API users. The use of structs
// instead of typedefs enables some type safety as structs are not implicitly
// convertible to each other.
//
// Instances of these types may or may not own the underlying object. The
// ownership semantics is defined by how an instance of the type was obtained.
//===----------------------------------------------------------------------===//

#define DEFINE_C_API_STRUCT(name, storage)                                     \
  struct name {                                                                \
    storage d;                                                                 \
  };                                                                           \
  typedef struct name name

DEFINE_C_API_STRUCT(AieTargetModel, uint64_t);

#undef DEFINE_C_API_STRUCT

MLIR_CAPI_EXPORTED AieTargetModel aieGetTargetModel(uint32_t device);

/// Returns the data bus width for the target model.
MLIR_CAPI_EXPORTED uint32_t
aieGetTargetModelAddressGenGranularity(AieTargetModel targetModel);

/// Returns the number of columns in the target model.
MLIR_CAPI_EXPORTED int aieTargetModelColumns(AieTargetModel targetModel);

/// Returns the number of rows in the target model.
MLIR_CAPI_EXPORTED int aieTargetModelRows(AieTargetModel targetModel);

/// Returns true if this is an NPU target model.
MLIR_CAPI_EXPORTED bool aieTargetModelIsNPU(AieTargetModel targetModel);

/// Returns true if a PDI load's array reset leaves tiles' data memory as it
/// was (it resets locks).
MLIR_CAPI_EXPORTED bool
aieTargetModelResetKeepsDataMemory(AieTargetModel targetModel);

/// Returns the AIE architecture (as the underlying value of
/// xilinx::AIE::AIEArch: AIE1=1, AIE2=2, AIE2p=3).
MLIR_CAPI_EXPORTED uint32_t
aieTargetModelGetTargetArch(AieTargetModel targetModel);

/// Returns the tile type for the given coordinates.
MLIR_CAPI_EXPORTED uint32_t
aieTargetModelGetTileType(AieTargetModel targetModel, int col, int row);

MLIR_CAPI_EXPORTED bool aieTargetModelIsCoreTile(AieTargetModel targetModel,
                                                 int col, int row);

MLIR_CAPI_EXPORTED bool aieTargetModelIsMemTile(AieTargetModel targetModel,
                                                int col, int row);

MLIR_CAPI_EXPORTED bool aieTargetModelIsShimNOCTile(AieTargetModel targetModel,
                                                    int col, int row);

MLIR_CAPI_EXPORTED bool aieTargetModelIsShimPLTile(AieTargetModel targetModel,
                                                   int col, int row);

MLIR_CAPI_EXPORTED bool
aieTargetModelIsShimNOCorPLTile(AieTargetModel targetModel, int col, int row);

MLIR_CAPI_EXPORTED bool aieTargetModelIsInternal(AieTargetModel targetModel,
                                                 int src_col, int src_row,
                                                 int dst_col, int dst_row);

MLIR_CAPI_EXPORTED bool aieTargetModelIsWest(AieTargetModel targetModel,
                                             int src_col, int src_row,
                                             int dst_col, int dst_row);

MLIR_CAPI_EXPORTED bool aieTargetModelIsEast(AieTargetModel targetModel,
                                             int src_col, int src_row,
                                             int dst_col, int dst_row);

MLIR_CAPI_EXPORTED bool aieTargetModelIsNorth(AieTargetModel targetModel,
                                              int src_col, int src_row,
                                              int dst_col, int dst_row);

MLIR_CAPI_EXPORTED bool aieTargetModelIsSouth(AieTargetModel targetModel,
                                              int src_col, int src_row,
                                              int dst_col, int dst_row);

MLIR_CAPI_EXPORTED bool aieTargetModelIsMemWest(AieTargetModel targetModel,
                                                int src_col, int src_row,
                                                int dst_col, int dst_row);

MLIR_CAPI_EXPORTED bool aieTargetModelIsMemEast(AieTargetModel targetModel,
                                                int src_col, int src_row,
                                                int dst_col, int dst_row);

MLIR_CAPI_EXPORTED bool aieTargetModelIsMemNorth(AieTargetModel targetModel,
                                                 int src_col, int src_row,
                                                 int dst_col, int dst_row);

MLIR_CAPI_EXPORTED bool aieTargetModelIsMemSouth(AieTargetModel targetModel,
                                                 int src_col, int src_row,
                                                 int dst_col, int dst_row);

MLIR_CAPI_EXPORTED bool
aieTargetModelIsLegalMemAffinity(AieTargetModel targetModel, int src_col,
                                 int src_row, int dst_col, int dst_row);

MLIR_CAPI_EXPORTED uint32_t
aieTargetModelGetMemSouthBaseAddress(AieTargetModel targetModel);

MLIR_CAPI_EXPORTED uint32_t
aieTargetModelGetMemNorthBaseAddress(AieTargetModel targetModel);

MLIR_CAPI_EXPORTED uint32_t
aieTargetModelGetMemEastBaseAddress(AieTargetModel targetModel);

MLIR_CAPI_EXPORTED uint32_t
aieTargetModelGetMemWestBaseAddress(AieTargetModel targetModel);

MLIR_CAPI_EXPORTED uint32_t
aieTargetModelGetLocalMemorySize(AieTargetModel targetModel);

/// The size in bytes of a core's program memory.
MLIR_CAPI_EXPORTED uint32_t
aieTargetModelGetProgramMemorySize(AieTargetModel targetModel);

/// The address of a core's program memory in its tile's address space.
MLIR_CAPI_EXPORTED uint32_t
aieTargetModelGetProgramMemoryAddress(AieTargetModel targetModel);

/// The alignment in bits a compute tile's buffer needs for a full-width
/// vector access.
MLIR_CAPI_EXPORTED uint32_t
aieTargetModelGetComputeTileMaxVectorAlignBits(AieTargetModel targetModel);

MLIR_CAPI_EXPORTED uint32_t
aieTargetModelGetDefaultCoreStackSize(AieTargetModel targetModel);

MLIR_CAPI_EXPORTED uint32_t
aieTargetModelGetNumLocks(AieTargetModel targetModel, int col, int row);

MLIR_CAPI_EXPORTED uint32_t aieTargetModelGetNumBDs(AieTargetModel targetModel,
                                                    int col, int row);

/// The half-open range [*first, *last) of buffer descriptor ids that channel
/// `channel` of the tile at (`col`, `row`) can submit. Returns false, leaving
/// both unset, when (`col`, `row`) is no tile of the device or `channel` is
/// past the tile's DMA channels in both directions.
MLIR_CAPI_EXPORTED bool
aieTargetModelGetBdIdRangeForChannel(AieTargetModel targetModel, int col,
                                     int row, int channel, uint32_t *first,
                                     uint32_t *last);

/// Largest value a lock register holds.
MLIR_CAPI_EXPORTED uint32_t
aieTargetModelGetMaxLockValue(AieTargetModel targetModel);

/// Largest repeat count one DMA task queue push can carry (unsupported = 0).
MLIR_CAPI_EXPORTED uint32_t
aieTargetModelGetMaxRepeatCount(AieTargetModel targetModel);

/// How many tasks one DMA channel's task queue holds (unsupported = 0).
MLIR_CAPI_EXPORTED uint32_t
aieTargetModelGetDmaTaskQueueDepth(AieTargetModel targetModel);

/// How many burst lengths a shim DMA's buffer descriptor selects among.
MLIR_CAPI_EXPORTED uint32_t
aieTargetModelGetNumShimBurstLengths(AieTargetModel targetModel);

/// The `index`th burst length a shim DMA's buffer descriptor selects, in bytes,
/// shortest first.
MLIR_CAPI_EXPORTED uint32_t
aieTargetModelGetShimBurstLength(AieTargetModel targetModel, uint32_t index);

/// Field widths of a DMA buffer descriptor, which differ by tile type. The step
/// field counts address granules, not elements -- see
/// aieGetTargetModelAddressGenGranularity.
MLIR_CAPI_EXPORTED uint32_t
aieTargetModelGetDmaBdWrapBits(AieTargetModel targetModel, int col, int row);

MLIR_CAPI_EXPORTED uint32_t
aieTargetModelGetDmaBdStepBits(AieTargetModel targetModel, int col, int row);

MLIR_CAPI_EXPORTED uint32_t
aieTargetModelGetDmaBdIterBits(AieTargetModel targetModel, int col, int row);

MLIR_CAPI_EXPORTED uint32_t
aieTargetModelGetNumMemTileRows(AieTargetModel targetModel);

MLIR_CAPI_EXPORTED uint32_t
aieTargetModelGetMemTileSize(AieTargetModel targetModel);

MLIR_CAPI_EXPORTED uint32_t
aieTargetModelGetNumBanks(AieTargetModel targetModel, int col, int row);

/// Whether one DMA buffer descriptor of tile (col, row) on `device` holds the
/// pattern, as aie-normalize-dma-bd-dims and the DMA lowerings take it.
/// `sizes` and `strides` are four dimensions, outermost first, and `len` the
/// descriptor's length, all in elements of `elementType`. With `iteration`,
/// the descriptor's iteration may take the outermost dimension, as a
/// runtime-sequence task's does; without it, as an objectfifo's walk, the
/// pattern takes the tile's descriptor dimensions alone.
MLIR_CAPI_EXPORTED bool aieDmaBdFits(uint32_t device, int col, int row,
                                     MlirType elementType, int64_t offset,
                                     const int64_t *sizes,
                                     const int64_t *strides, int64_t len,
                                     bool iteration);

/// The buffer descriptors an objectfifo end on tile (col, row) moves each
/// `length`-element object of `elementType` by, walking it by `rank`
/// dimensions (`sizes`, `strides`, outermost first), or in order where `rank`
/// is 0: 1 where one descriptor moves it, else the pieces of the chain the
/// lowering builds (xilinx::AIE::walkChain, or descriptorChain for an end with
/// no walk), each within a descriptor's limits. 0 where a piece is past a
/// descriptor's limits; -1 where it needs a chain and the tile's locks are
/// binary, which cannot chain one; -2 where the walk's innermost dimension
/// alone is past one descriptor's length.
MLIR_CAPI_EXPORTED int64_t aieObjectFifoWalkBDs(uint32_t device, int col,
                                                int row, MlirType elementType,
                                                const int64_t *sizes,
                                                const int64_t *strides,
                                                size_t rank, int64_t length);

MLIR_CAPI_EXPORTED uint32_t aieTargetModelGetMaxChannelNumForAdjacentTile(
    AieTargetModel targetModel, int col, int row);

MLIR_CAPI_EXPORTED uint32_t aieTargetModelGetNumDestSwitchboxConnections(
    AieTargetModel targetModel, int col, int row, uint32_t bundle);

MLIR_CAPI_EXPORTED uint32_t aieTargetModelGetNumSourceSwitchboxConnections(
    AieTargetModel targetModel, int col, int row, uint32_t bundle);

MLIR_CAPI_EXPORTED uint32_t aieTargetModelGetNumDestShimMuxConnections(
    AieTargetModel targetModel, int col, int row, uint32_t bundle);

MLIR_CAPI_EXPORTED uint32_t aieTargetModelGetNumSourceShimMuxConnections(
    AieTargetModel targetModel, int col, int row, uint32_t bundle);

/// Number of DMA channels of tile (col, row) in DMAChannelDir `dir`.
MLIR_CAPI_EXPORTED uint32_t aieTargetModelGetNumDMAChannels(
    AieTargetModel targetModel, int col, int row, uint32_t dir);

MLIR_CAPI_EXPORTED uint32_t
aieTargetModelGetColumnShift(AieTargetModel targetModel);

MLIR_CAPI_EXPORTED uint32_t
aieTargetModelGetRowShift(AieTargetModel targetModel);

/// Absolute address of offset 0 of tile (col, row).
MLIR_CAPI_EXPORTED uint32_t
aieTargetModelGetTileAddress(AieTargetModel targetModel, int col, int row);

/// Column of the tile whose window contains `address`.
MLIR_CAPI_EXPORTED uint32_t aieTargetModelGetColumnFromAddress(
    AieTargetModel targetModel, uint32_t address);

/// Row of the tile whose window contains `address`.
MLIR_CAPI_EXPORTED uint32_t
aieTargetModelGetRowFromAddress(AieTargetModel targetModel, uint32_t address);

/// Offset of tile (col, row)'s data memory within its window.
MLIR_CAPI_EXPORTED uint32_t
aieTargetModelGetDataMemoryOffset(AieTargetModel targetModel, int col, int row);

#ifdef __cplusplus
}
#endif

#endif // AIE_C_TARGETMODEL_H
