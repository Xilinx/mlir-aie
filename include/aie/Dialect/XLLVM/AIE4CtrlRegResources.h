/* Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception */

//===- AIE4CtrlRegResources.h - AIE4 control-register resources ----C++ -*-===//
//
// Side-effect resources for AIE4 control/status registers that vector
// instructions implicitly access, shared by AIEVec and XLLVM.
//
//===----------------------------------------------------------------------===//

#ifndef AIE_DIALECT_XLLVM_AIE4CTRLREGRESOURCES_H
#define AIE_DIALECT_XLLVM_AIE4CTRLREGRESOURCES_H

#include "mlir/Interfaces/SideEffectInterfaces.h"

namespace xilinx::xllvm {

// Naming the register read lets identical ops merge when no write intervenes.
// The XLLVM SRS and UPS ops declare no effects, so MLIR treats them
// conservatively.

/// `crVecSat` -- vector saturation mode consulted by the integer VMAC.
struct AIE4CRVecSatResource
    : public mlir::SideEffects::Resource::Base<AIE4CRVecSatResource> {
  llvm::StringRef getName() const final { return "AIE4CRVecSat"; }
};

/// `crFPOrder` -- ordering mode consulted by native float min/max/compare.
struct AIE4CRFPOrderResource
    : public mlir::SideEffects::Resource::Base<AIE4CRFPOrderResource> {
  llvm::StringRef getName() const final { return "AIE4CRFPOrder"; }
};

/// `crRnd` -- SRS / conversion rounding mode.
struct AIE4CRRndResource
    : public mlir::SideEffects::Resource::Base<AIE4CRRndResource> {
  llvm::StringRef getName() const final { return "AIE4CRRnd"; }
};

/// `crSat` -- SRS / UPS / pack saturation mode.
struct AIE4CRSatResource
    : public mlir::SideEffects::Resource::Base<AIE4CRSatResource> {
  llvm::StringRef getName() const final { return "AIE4CRSat"; }
};

/// `srSRS_of` -- SRS overflow status.
struct AIE4SRSStatusResource
    : public mlir::SideEffects::Resource::Base<AIE4SRSStatusResource> {
  llvm::StringRef getName() const final { return "AIE4SRSStatus"; }
};

} // namespace xilinx::xllvm

#endif // AIE_DIALECT_XLLVM_AIE4CTRLREGRESOURCES_H
