# Copyright (C) 2022-2024 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
add_mlir_conversion_library(MLIRAIEVecToLLVM
  AIEVecToLLVM.cpp
  AIEVecToLLVMAIE4.cpp
  AIEVecToLLVMAIE4Mmac.cpp
  AIEVecAIE4CheckStaging.cpp

  ADDITIONAL_HEADER_DIRS
  $(CMAKE_CURRENT_SRC_DIR)/../../../../include/aie/Conversion/AIEVecToLLVM

  DEPENDS
  MLIRAIEConversionPassIncGen

  LINK_COMPONENTS
  Core

  LINK_LIBS PUBLIC
  MLIRAIEVecDialect
  MLIRAIEVecUtils
  MLIRLLVMCommonConversion
  MLIRLLVMDialect
  MLIRMemRefDialect
  MLIRSCFDialect
  MLIRTransforms
  MLIRXLLVMDialect
  )
