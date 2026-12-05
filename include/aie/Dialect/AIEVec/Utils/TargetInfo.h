//===- TargetInfo.h - AIEVec target parsing ---------------------*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Parsing of the `aie-target` option shared by the AIEVec passes.
//
//===----------------------------------------------------------------------===//

#ifndef AIE_DIALECT_AIEVEC_UTILS_TARGETINFO_H
#define AIE_DIALECT_AIEVEC_UTILS_TARGETINFO_H

#include "llvm/ADT/StringRef.h"

#include <optional>

namespace mlir {
class Operation;
} // namespace mlir

namespace xilinx::aievec {

// Named apart from xilinx::AIE::AIEArch, which several AIEVec sources also see.
// AIE4 is the AIE4b feature set; no lowering distinguishes AIE4a.
enum class AIEVecArch { AIE1, AIE2, AIE2P, AIE2PS, AIE4 };

struct AIEVecTargetInfo {
  AIEVecArch arch = AIEVecArch::AIE1;

  bool isAIE1() const { return arch == AIEVecArch::AIE1; }
  bool isAIE2() const { return arch == AIEVecArch::AIE2; }
  bool isAIE2P() const { return arch == AIEVecArch::AIE2P; }
  bool isAIE2PS() const { return arch == AIEVecArch::AIE2PS; }
  bool isAIE4() const { return arch == AIEVecArch::AIE4; }

  // Whether the vector-to-AIEVec passes support this target.
  bool hasVectorToAIEVecLowering() const { return !isAIE2PS(); }

  // Whether convert-aievec-to-llvm supports this target. AIE4 lowers a subset
  // of the AIEVec ops and reports the rest.
  bool hasAIEVecToLLVMLowering() const { return !isAIE2PS(); }
};

// Accepts "" and "aie" (AIE1), "aieml" and "aie2" (AIE2), "aie2p", "aie2ps",
// and "aie4" and "aie4b" (AIE4; "aie4" is canonical, "aie4b" is Peano's
// -mcpu). Returns std::nullopt for any other spelling.
std::optional<AIEVecTargetInfo> parseAIEVecTarget(llvm::StringRef spelling);

// As above, but also reports an unknown spelling as an error on `op`.
std::optional<AIEVecTargetInfo> parseAIEVecTarget(llvm::StringRef spelling,
                                                  mlir::Operation *op);

// As above, and also reports an error on `op` if the target has no
// vector-to-AIEVec lowering. Used by the vector-to-AIEVec passes.
std::optional<AIEVecTargetInfo>
parseAIEVecLoweringTarget(llvm::StringRef spelling, mlir::Operation *op);

llvm::StringRef getAIEVecTargetName(AIEVecTargetInfo info);

} // namespace xilinx::aievec

#endif // AIE_DIALECT_AIEVEC_UTILS_TARGETINFO_H
