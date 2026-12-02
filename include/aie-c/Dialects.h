//===- Dialects.h -----------------------------------------------*- C++ -*-===//
//
// Copyright (C) 2022 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef AIE_C_DIALECTS_H
#define AIE_C_DIALECTS_H

#include "mlir-c/IR.h"
#include <string>

#ifdef __cplusplus
extern "C" {
#endif

MLIR_DECLARE_CAPI_DIALECT_REGISTRATION(AIE, aie);
MLIR_DECLARE_CAPI_DIALECT_REGISTRATION(AIEVec, aievec);
MLIR_DECLARE_CAPI_DIALECT_REGISTRATION(AIEX, aiex);
MLIR_DECLARE_CAPI_DIALECT_REGISTRATION(XLLVM, xllvm);

//===---------------------------------------------------------------------===//
// ObjectFifoType
//===---------------------------------------------------------------------===//

MLIR_CAPI_EXPORTED bool aieTypeIsObjectFifoType(MlirType type);
MLIR_CAPI_EXPORTED MlirType aieObjectFifoTypeGet(MlirType type);

//===---------------------------------------------------------------------===//
// BlockFloatType
//===---------------------------------------------------------------------===//

MLIR_CAPI_EXPORTED bool aieTypeIsBlockFloatType(MlirType type);
MLIR_CAPI_EXPORTED MlirType aieBlockFloatTypeGet(MlirContext ctx,
                                                 const std::string &blockType);

//===---------------------------------------------------------------------===//
// Data layout
//===---------------------------------------------------------------------===//

/// Size of \p type in bits under the default data layout, or 0 for a type that
/// does not describe one. A dialect type answers through its
/// DataLayoutTypeInterface, so a block floating-point type reports the bits one
/// block occupies rather than the bits of one value.
MLIR_CAPI_EXPORTED uint64_t aieTypeGetSizeInBits(MlirType type);

//===---------------------------------------------------------------------===//
// TileLike Interface
//===---------------------------------------------------------------------===//

MLIR_CAPI_EXPORTED bool aieOpImplementsTileLike(MlirOperation op);
MLIR_CAPI_EXPORTED bool aieTileLikeIsCoreTile(MlirOperation op);
MLIR_CAPI_EXPORTED bool aieTileLikeIsMemTile(MlirOperation op);
MLIR_CAPI_EXPORTED bool aieTileLikeIsShimNOCTile(MlirOperation op);
MLIR_CAPI_EXPORTED bool aieTileLikeIsShimPLTile(MlirOperation op);
MLIR_CAPI_EXPORTED bool aieTileLikeIsShimNOCorPLTile(MlirOperation op);

//===---------------------------------------------------------------------===//
// Channel turns
//===---------------------------------------------------------------------===//

/// Whether `op`, an aie.objectfifo, may take turns with others on one DMA
/// channel (`ObjectFifoCreateOp::canTakeTurns`), written to `canTakeTurns`.
/// Fails where `op` is no aie.objectfifo.
MLIR_CAPI_EXPORTED MlirLogicalResult
aieObjectFifoCanTakeTurns(MlirOperation op, bool *canTakeTurns);

/// The DMA channels of one direction `core`, an aie.core needing `need` of
/// them, spares by taking turns, as the sequential placer counts them
/// (`planCoreTurns`; with `colocate`, as under merge-logical-tiles, mem tiles
/// with no position yet placed as one where that helps), written to
/// `spared`. Where some candidates take no turns, the reason is passed to
/// `callback`. Fails where `core` is no aie.core.
MLIR_CAPI_EXPORTED MlirLogicalResult
aieCoreTurnSavings(MlirOperation core, bool coreDrains, int64_t need,
                   bool colocate, int64_t *spared, MlirStringCallback callback,
                   void *userData);

//===---------------------------------------------------------------------===//
// ObjectFifo pools
//===---------------------------------------------------------------------===//

/// The memref a core acquires through `op`, an aie.objectfifo.core_endpoint
/// (`ObjectFifoCoreEndpointOp::getAccessType`). A null type where `op` is no
/// core endpoint or its pool does not resolve.
MLIR_CAPI_EXPORTED MlirType
aieObjectFifoCoreEndpointGetAccessType(MlirOperation op);

//===---------------------------------------------------------------------===//
// TraceBufferAttr / TraceSliceAttr
//===---------------------------------------------------------------------===//

MLIR_CAPI_EXPORTED bool aieAttrIsTraceBuffer(MlirAttribute attr);
MLIR_CAPI_EXPORTED uint32_t aieTraceBufferGetArgIndex(MlirAttribute attr);
MLIR_CAPI_EXPORTED uint32_t aieTraceBufferGetOffset(MlirAttribute attr);
MLIR_CAPI_EXPORTED uint32_t aieTraceBufferGetSize(MlirAttribute attr);
MLIR_CAPI_EXPORTED bool aieTraceBufferGetDedicated(MlirAttribute attr);

MLIR_CAPI_EXPORTED bool aieAttrIsTraceSlice(MlirAttribute attr);
MLIR_CAPI_EXPORTED MlirStringRef aieTraceSliceGetDevice(MlirAttribute attr);
MLIR_CAPI_EXPORTED MlirStringRef aieTraceSliceGetSequence(MlirAttribute attr);
MLIR_CAPI_EXPORTED uint32_t aieTraceSliceGetOffset(MlirAttribute attr);
MLIR_CAPI_EXPORTED uint32_t aieTraceSliceGetSize(MlirAttribute attr);

#ifdef __cplusplus
}
#endif

#endif // AIE_C_DIALECTS_H
