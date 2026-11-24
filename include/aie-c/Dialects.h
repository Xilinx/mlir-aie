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

/// Whether `op`, which must be an aie.objectfifo, may take turns with others
/// on one DMA channel (`ObjectFifoCreateOp::canTakeTurns`).
MLIR_CAPI_EXPORTED bool aieObjectFifoCanTakeTurns(MlirOperation op);

/// Why one DMA channel of `core`, which must be an aie.core, cannot serve the
/// objectFIFOs `names` in turns through pools of `depths`, as the placer asks
/// (`CoreTurns::read`, then `CoreTurns::keepsUp`); empty where it can. The
/// core drains them (`coreDrains`) or fills them. The caller frees the data.
MLIR_CAPI_EXPORTED MlirStringRef aieCoreTurnsRefusal(MlirOperation core,
                                                    const MlirStringRef *names,
                                                    intptr_t numNames,
                                                    bool coreDrains,
                                                    const int64_t *depths);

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
