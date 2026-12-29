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

// Naming the register read lets identical ops merge when no write intervenes;
// aievec.aie4.set_ctrl_reg writes the mode register's resource. The XLLVM SRS
// and UPS ops declare no effects, so MLIR treats them conservatively.

/// `crVecSat` -- vector saturation mode consulted by the integer VMAC.
struct AIE4CRVecSatResource
    : public mlir::SideEffects::Resource::Base<AIE4CRVecSatResource> {
  llvm::StringRef getName() const final { return "AIE4CRVecSat"; }
};

/// `crVecRnd` -- rounding mode of the float multiply, MAC and add.
struct AIE4CRVecRndResource
    : public mlir::SideEffects::Resource::Base<AIE4CRVecRndResource> {
  llvm::StringRef getName() const final { return "AIE4CRVecRnd"; }
};

/// `crFPConvSat` -- overflow mode of the narrowing float conversions.
struct AIE4CRFPConvSatResource
    : public mlir::SideEffects::Resource::Base<AIE4CRFPConvSatResource> {
  llvm::StringRef getName() const final { return "AIE4CRFPConvSat"; }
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

/// `lfsr_tile` -- the LFSR state that stochastic rounding (crRnd = 16) reads
/// and advances; the narrowing ops share it, so they keep their order.
struct AIE4StochasticStateResource
    : public mlir::SideEffects::Resource::Base<AIE4StochasticStateResource> {
  llvm::StringRef getName() const final { return "AIE4StochasticState"; }
};

/// `srUPS_of` -- UPS overflow status.
struct AIE4UPSStatusResource
    : public mlir::SideEffects::Resource::Base<AIE4UPSStatusResource> {
  llvm::StringRef getName() const final { return "AIE4UPSStatus"; }
};

/// `srFPVFlags` -- float multiply, MAC and add exception flags.
struct AIE4FPVFlagsResource
    : public mlir::SideEffects::Resource::Base<AIE4FPVFlagsResource> {
  llvm::StringRef getName() const final { return "AIE4FPVFlags"; }
};

/// `srF2FFlags` -- float -> float conversion exception flags.
struct AIE4F2FFlagsResource
    : public mlir::SideEffects::Resource::Base<AIE4F2FFlagsResource> {
  llvm::StringRef getName() const final { return "AIE4F2FFlags"; }
};

/// `srF2IFlags` -- float -> integer conversion exception flags.
struct AIE4F2IFlagsResource
    : public mlir::SideEffects::Resource::Base<AIE4F2IFlagsResource> {
  llvm::StringRef getName() const final { return "AIE4F2IFlags"; }
};

} // namespace xilinx::xllvm

#endif // AIE_DIALECT_XLLVM_AIE4CTRLREGRESOURCES_H
