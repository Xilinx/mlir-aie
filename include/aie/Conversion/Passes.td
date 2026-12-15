//===-- Passes.td - Conversion pass definition file --------*- tablegen -*-===//
//
// Copyright (C) 2022 Xilinx, Inc.
// Copyright (C) 2022-2025 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef AIE_CONVERSION_PASSES
#define AIE_CONVERSION_PASSES

include "mlir/IR/EnumAttr.td"
include "mlir/Pass/PassBase.td"

//===----------------------------------------------------------------------===//
// AIEVecToLLVM
//===----------------------------------------------------------------------===//
def Aie2Fp32EmulationType
    : I32EnumAttr<"Aie2Fp32Emulation", "AIE2 FP32 Emulation",
                  [I32EnumAttrCase<"AccuracySafe", 0, "accuracy-safe">,
                   I32EnumAttrCase<"AccuracyFast", 1, "accuracy-fast">,
                   I32EnumAttrCase<"AccuracyLow", 2, "accuracy-low">]> {
  let cppNamespace = "xilinx::aievec";
}

def ConvertAIEVecToLLVM : Pass<"convert-aievec-to-llvm", "mlir::ModuleOp"> {
  let summary = "Convert AIEVec dialect to LLVM dialect";
  let description = [{
    This pass converts AIEVec dialect ops to LLVM dialect calls to builtins.

    On AIE4, an `arith.truncf` from f32 to bf16 or f16, or from vector<32xf32>
    to vector<32xbf16>, and an f32 or vector<32xf32> `arith.addf` or `subf`,
    that names a rounding mode lowers to an AIE4 intrinsic that rounds by crRnd
    or crVecRnd: it rounds by the register's current value, like the op without
    a mode (see `aievec.aie4.set_ctrl_reg` for overrides). Other ops that name a
    mode keep it. The pass warns where the register is known to hold a value
    other than the named mode (downward 0, upward 1, toward_zero 2,
    to_nearest_away 11, to_nearest_even 12). A value is known after a write of a
    constant that fits the register (`aievec.aie4.set_ctrl_reg`, its XLLVM form,
    or a call of `llvm.aie4.set.ctrl.reg` with constant arguments, such as the
    core-entry writes). It is unknown at function entry, after inline assembly,
    a call other than of an LLVM intrinsic or any other write, in and after an
    op whose regions (such as a loop body) may write it, and where control flow
    merges different values.
  }];
  let constructor = "xilinx::aievec::createConvertAIEVecToLLVMPass()";
  let dependentDialects = ["LLVM::LLVMDialect", "mlir::arith::ArithDialect",
                           "mlir::memref::MemRefDialect",
                           "mlir::vector::VectorDialect",
                           "xilinx::xllvm::XLLVMDialect"];
  let options =
      [Option<"aieTarget", "aie-target", "std::string",
              /*default=*/"\"aie2\"",
              "Select AIE version: \\\"aie\\\", \\\"aie2\\\", \\\"aie2p\\\", "
              "\\\"aie2ps\\\", or \\\"aie4\\\". This will determine which "
              "XLLVM intrinsics to use. \\\"aie2ps\\\" has no AIEVec "
              "lowering yet, and \\\"aie4\\\" lowers only some AIEVec ops: "
              "the pass rejects any other AIEVec op.">,
       Option<"aie4FlushSubnormals", "aie4-flush-subnormals", "bool",
              /*default=*/"false",
              "AIE4 only: accept that INV and INVSQRT treat subnormal inputs "
              "as zero and return zero for subnormal results. Without it an "
              "arcp+afn vector division keeps a real division, and an afn "
              "rsqrt stays generic. A <32xf32> -> <32xbf16> arith.truncf "
              "flushes either way: AIE4 has no f32 -> bf16 conversion that "
              "keeps subnormals.">,
       Option<"aie2Fp32Emulation", "aie2-fp32-emulation-strategy",
              "xilinx::aievec::Aie2Fp32Emulation",
              /*default=*/"xilinx::aievec::Aie2Fp32Emulation::AccuracySafe",
              "Set the AIE2 FP32 emulation strategy. Elementwise "
              "multiplication and matrix multiplication intrinsics for FP32 "
              "input type are emulated using bfloat16 data-path.",
              [{::llvm::cl::values(
               clEnumValN(xilinx::aievec::Aie2Fp32Emulation::AccuracySafe, "accuracy-safe",
                "Most accurate option since input fp32 number is split into 3 bfloat16 numbers. float a*b would require 9 mac operations due to 3 bfloat16 splits each."),
               clEnumValN(xilinx::aievec::Aie2Fp32Emulation::AccuracyFast, "accuracy-fast",
                "Fast and Accurate option. Input fp32 number is split in to 3 bfloat16 numbers. In the 9 mac operations to emulate fp32 mul, mac operations with LSBs are ignored. (3 last terms)."),
               clEnumValN(xilinx::aievec::Aie2Fp32Emulation::AccuracyLow, "accuracy-low",
                "Fast and least accurate option. Input fp32 number is split in to 2 bfloat16 numbers. In the 4 mac operations to emulate fp32 mul, mac operations with LSBs are ignored. (1 last term).")
              )}]>];
}

def AIEVecAIE4ExpandMatMul
    : Pass<"aievec-aie4-expand-matmul", "mlir::ModuleOp"> {
  let summary = "Expand aievec.aie4.matmul into a matrix region of row MMACs";
  let description = [{
    Rewrites each `aievec.aie4.matmul` into an `aievec.aie4.matrix_region`
    that holds the B tile and issues one `aievec.aie4.mmac` per output row.
    `convert-aievec-to-llvm` runs the same expansion for AIE4 before
    lowering; this pass exposes the intermediate form. It runs on the module
    so that matrix-state coexistence is checked across functions before
    any op is expanded.
  }];
  let constructor = "xilinx::aievec::createAIEVecAIE4ExpandMatMulPass()";
  let dependentDialects = ["mlir::vector::VectorDialect",
                           "xilinx::aievec::AIEVecDialect"];
}

def AIEVecAIE4ExpandMatrixRegion
    : Pass<"aievec-aie4-expand-matrix-region", "mlir::ModuleOp"> {
  let summary = "Expand aievec.aie4.matrix_region into staging, commit and "
                "mmac_active";
  let description = [{
    Rewrites each `aievec.aie4.matrix_region` into 32 `aievec.aie4.stage`
    ops that stage its B tile column pair by column pair, an
    `aievec.aie4.commit`, and its body inlined at the region's position with
    every `aievec.aie4.mmac` replaced by `aievec.aie4.mmac_active`. Warns
    when B is not supplied column-major, because staging then transposes it
    element by element. It runs on the module so that matrix-state
    coexistence is checked across functions before any op is expanded.

    `convert-aievec-to-llvm` runs the same expansion for AIE4 after
    `aievec-aie4-expand-matmul`.
  }];
  let constructor = "xilinx::aievec::createAIEVecAIE4ExpandMatrixRegionPass()";
  let dependentDialects = ["mlir::arith::ArithDialect",
                           "mlir::vector::VectorDialect",
                           "xilinx::aievec::AIEVecDialect"];
}

def AIEVecAIE4CheckStaging
    : Pass<"aievec-aie4-check-staging", "mlir::ModuleOp"> {
  let summary = "Check AIE4 flat staging and commit provenance, and the "
                "matmuls and matrix regions next to it";
  let description = [{
    Checks programs that use the flat AIE4 matrix-state ops
    (`aievec.aie4.stage`, `stage_stream`, `commit`, `mmac_active`), whose
    state persists from op to op within an execution scope: an `aie.core`, a
    function, or another op that is isolated from above.

    Co-existence within one execution scope:
    - An `aievec.aie4.matmul` must not appear with flat matrix-state ops,
      AIEVec or raw: it is pure, so transforms may move it between a prime
      and its commit.
    - An `aievec.aie4.matrix_region` must not appear with the raw staging,
      commit and MMAC intrinsics, which are not analysed: the XLLVM ops and
      direct calls (`func.call` or `llvm.call` of a declaration,
      `llvm.call_intrinsic`) to the LLVM staging, commit and MMAC
      intrinsics, including their MX and sparse variants. It may appear with
      flat AIEVec ops, since it is ordered by its effects and leaves its own
      tile staged and committed.
    - Neither may appear with a call to a function that uses flat matrix
      state, directly or through its callees (declarations without a body are
      not followed), since the provenance analysis does not look into calls.

    Provenance, a must-defined dataflow analysis per scope:
    - Every `commit` must read 32 staging slots written with its format (and
      int4 signedness), and every `mmac_active` a matrix committed with its
      format, on every path.
    - A `matrix_region` must not overwrite staging that no commit has read on
      some path, or a commit that no `mmac_active` has read on any path. A
      `matrix_region` or `matmul` defines all slots and the matrix.
    - An `mmac_active` must not read a flat commit on some paths and a
      `matrix_region`'s tile on others.
    - Other calls, inline assembly, unregistered ops, raw staging and commit
      intrinsics, and nested isolated-from-above ops holding matrix-state ops
      clobber the state.
    - Only `scf.for`, `scf.if` and `aievec.aie4.matrix_region` may surround
      matrix-state ops (calls count as such).
    Formats are checked, not tile identity.

    `convert-aievec-to-llvm` and the AIE4 expansion passes apply the same
    rules before expanding a matmul or a matrix region.
  }];
  let options = [Option<"strict", "strict", "bool", /*default=*/"true",
                        "Report findings as errors and fail the pass; false "
                        "reports warnings">];
  let constructor = "xilinx::aievec::createAIEVecAIE4CheckStagingPass()";
  let dependentDialects = ["xilinx::aievec::AIEVecDialect"];
}

//===----------------------------------------------------------------------===//
// AIEToTransaction
//===----------------------------------------------------------------------===//

def AIEAnnotateCoreLockAcquires
    : Pass<"aie-annotate-core-lock-acquires", "mlir::ModuleOp"> {
  let summary = "Record core lock acquires before ELF substitution";
  let description = [{
    Records each source core's acquire conditions in its typed `lock_acquires`
    summary after physical lock assignment. Precompiled cores retain their
    supplied summaries.

    The pass traverses defined functions without requiring an attribute.
    An external `func.func` with `aie.no_lock_acquires` declares that its body
    and every transitive callee perform no AIE lock acquisitions. This contract
    permits lock releases and other side effects. An external declaration
    without the attribute has unknown lock effects.

    The teardown generator emits a warning and skips lock draining for the
    device when any core summary is incomplete. It disables cores and resets
    DMA channels.
  }];
  let constructor = "xilinx::AIE::createAIEAnnotateCoreLockAcquiresPass()";
  let dependentDialects = ["xilinx::AIE::AIEDialect"];
}

def ConvertAIEToTransaction
    : Pass<"convert-aie-to-transaction", "xilinx::AIE::DeviceOp"> {
  let summary = "Convert AIE dialect to npu transaction operations";
  let description = [{
    This pass converts aie.device operations to a sequence of transaction binary
    operations (writes, masked writes, and block writes) that can be used to
    configure the npu device. The transaction operations are emitted as
    `npu.write32`, `npu.maskwrite32`, and `npu.blockwrite` operations. A new
    `aiex.runtime_sequence` operation is inserted into the `aie.device` to
    contain the new transaction operations sequence.
  }];
  let constructor = "xilinx::AIE::createConvertAIEToTransactionPass()";
  let dependentDialects = ["xilinx::AIE::AIEDialect",
                           "xilinx::AIEX::AIEXDialect"];
  let options = [Option<"clElfDir", "elf-dir", "std::string", /*default=*/"",
                        "Where to find ELF files">,
                 Option<"clDeviceName", "device-name", "std::string",
                        /*default=*/"",
                        "Which device to generate code for; if none specified, "
                        "process all devices">,
  ];
}

//===----------------------------------------------------------------------===//
// AIEXToEmitC
//===----------------------------------------------------------------------===//

def ConvertAIEXToEmitC : Pass<"convert-aiex-to-emitc", "mlir::ModuleOp"> {
  let summary =
      "Convert AIEX runtime sequence ops to EmitC for C++ TXN generation";
  let description = [{
    This pass converts the straight-line npu transaction ops in an
    `aie.runtime_sequence` (`npu.write32`, `npu.maskwrite32`, `npu.sync`,
    `npu.address_patch`, `npu.blockwrite`) into EmitC dialect calls naming the
    functions in `aie/Runtime/TxnEncoding.h`. Running MLIR's `translateToCpp()`
    on the result produces a standalone `generate_txn_<seq>(...)` C++ function
    that assembles the TXN binary at run time -- the same words the compile-time
    binary emitter (`AIETargetNPU.cpp`) produces, but from a C++ function so
    runtime-valued operands can flow through to a single compiled xclbin.

    Control flow (`scf.for`/`scf.if`) inside a runtime sequence is rejected with
    a diagnostic; it is handled by later passes in the dynamic-sequences work.
  }];
  let constructor = "xilinx::createConvertAIEXToEmitCPass()";
  let dependentDialects = ["mlir::arith::ArithDialect",
                           "mlir::emitc::EmitCDialect",
                           "mlir::memref::MemRefDialect",
                           "xilinx::AIE::AIEDialect",
                           "xilinx::AIEX::AIEXDialect"];
  let options =
      [Option<"foldDDRAddrOffset", "fold-ddr-addr-offset", "bool",
              /*default=*/"true",
              "Fold the AIE DDR-aperture offset into the arg_plus of DDR "
              "address patches for host arguments beyond the firmware-"
              "translated set (mirrors -aie-npu-fold-ddr-addr-offset on the "
              "static aie-npu-to-binary path). Required for the xclbin + "
              "instruction-buffer runtime; must be false for the full-ELF "
              "(xrt.ext.kernel) runtime and for HRX, which translate every "
              "host buffer address themselves.">,
       Option<"emitDispatchShim", "emit-dispatch-shim", "bool",
              /*default=*/"false",
              "Also emit the extern \"C\" dispatch_abi() / dispatch_generate() "
              "entry points the JIT dispatch bridge loads via ctypes. Requires "
              "exactly one aie.runtime_sequence. Off by default: these are "
              "definitions, so a header including them twice would not link.">];
}

//===----------------------------------------------------------------------===//
// AIEToControlPackets
//===----------------------------------------------------------------------===//

def ConvertAIEToControlPackets
    : Pass<"convert-aie-to-control-packets", "xilinx::AIE::DeviceOp"> {
  let summary = "Convert AIE dialect to npu control packet operations";
  let description = [{
    This pass converts aie.device operations to a sequence of control packet
    operations (`npu.control_packet`) that can be used to configure the npu
    device. A new `aiex.runtime_sequence` operation is inserted into the
    `aie.device` to contain the new control packet sequence.
  }];
  let constructor = "xilinx::AIE::createConvertAIEToControlPacketsPass()";
  let dependentDialects = ["xilinx::AIE::AIEDialect",
                           "xilinx::AIEX::AIEXDialect"];
  let options = [Option<"clElfDir", "elf-dir", "std::string", /*default=*/"",
                        "Where to find ELF files">,
                 Option<"clDeviceName", "device-name", "std::string",
                        /*default=*/"",
                        "Which device to generate code for; if none specified, "
                        "process all devices">,
  ];
}

#endif // AIE_CONVERSION_PASSES
