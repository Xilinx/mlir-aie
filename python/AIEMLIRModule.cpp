//===- AIEMLIRModule.cpp ----------------------------------------*- C++ -*-===//
//
// Copyright (C) 2022 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "aie-c/Dialects.h"
#include "aie-c/Registration.h"
#include "aie-c/TargetModel.h"
#include "aie-c/Translation.h"

#include "aie/Bindings/PyTypes.h"

#include "mlir-c/IR.h"
#include "mlir-c/Support.h"
#include "mlir/Bindings/Python/Diagnostics.h"
#include "mlir/Bindings/Python/NanobindAdaptors.h"
#include "llvm/ADT/Twine.h"

#include <nanobind/nanobind.h>

#include <cstdlib>
#include <stdexcept>
#include <string>
#include <unicodeobject.h>
#include <vector>

using namespace mlir::python;
namespace nb = nanobind;
using namespace nb::literals;

NB_MODULE(_aie, m) {

  aieRegisterAllPasses();

  m.def(
      "register_dialect",
      [](MlirDialectRegistry registry) {
        MlirDialectHandle aieHandle = mlirGetDialectHandle__aie__();
        MlirDialectHandle aiexHandle = mlirGetDialectHandle__aiex__();
        MlirDialectHandle aievecHandle = mlirGetDialectHandle__aievec__();
        mlirDialectHandleInsertDialect(aieHandle, registry);
        mlirDialectHandleInsertDialect(aiexHandle, registry);
        mlirDialectHandleInsertDialect(aievecHandle, registry);
      },
      "registry"_a);

  // AIE types bindings
  nanobind_adaptors::mlir_type_subclass(m, "ObjectFifoType",
                                        aieTypeIsObjectFifoType)
      .def_classmethod(
          "get",
          [](const nb::object &cls, const MlirType type) {
            return cls(aieObjectFifoTypeGet(type));
          },
          "Get an instance of ObjectFifoType with given element type.",
          "self"_a, "type"_a = nb::none());

  nanobind_adaptors::mlir_type_subclass(m, "blockFloatType",
                                        aieTypeIsBlockFloatType)
      .def_classmethod(
          "get",
          [](const nb::object &cls, const std::string &subtype,
             MlirContext ctx) {
            return cls(aieBlockFloatTypeGet(ctx, subtype));
          },
          "Get an instance of BlockFloat type with the specified subtype.",
          "self"_a, "subtype"_a, "ctx"_a = nb::none());

  m.def(
      "type_size_in_bits",
      [](MlirType type) { return aieTypeGetSizeInBits(type); },
      "Size of a type in bits under the default data layout, or 0 when the "
      "type does not describe one. A block floating-point type reports the "
      "bits one block occupies, not the bits of one value.",
      "type"_a);

  auto stealCStr = [](MlirStringRef mlirString) {
    if (!mlirString.data || mlirString.length == 0)
      throw std::runtime_error("couldn't translate");
    std::string cpp(mlirString.data, mlirString.length);
    free((void *)mlirString.data);
    nb::handle pyS = PyUnicode_DecodeLatin1(cpp.data(), cpp.length(), nullptr);
    if (!pyS)
      throw nb::python_error();
    return nb::steal<nb::str>(pyS);
  };

  m.def(
      "translate_mlir_to_llvmir",
      [&stealCStr](MlirOperation op) {
        return stealCStr(aieTranslateModuleToLLVMIR(op));
      },
      "module"_a);

  m.def(
      "generate_cdo",
      [](MlirOperation op, const std::string &workDirPath,
         const std::string &deviceName, bool bigendian, bool emitUnified,
         bool cdoDebug, bool aieSim, bool xaieDebug, bool enableCores) {
        mlir::python::CollectDiagnosticsToStringScope scope(
            mlirOperationGetContext(op));
        if (mlirLogicalResultIsFailure(aieTranslateToCDODirect(
                op, {workDirPath.data(), workDirPath.size()},
                {deviceName.data(), deviceName.size()}, bigendian, emitUnified,
                cdoDebug, aieSim, xaieDebug, enableCores)))
          throw nb::value_error(
              (llvm::Twine("Failed to generate cdo because: ") +
               llvm::Twine(scope.takeMessage()))
                  .str()
                  .c_str());
      },
      "module"_a, "work_dir_path"_a, "device_name"_a = "",
      "bigendian"_a = false, "emit_unified"_a = false, "cdo_debug"_a = false,
      "aiesim"_a = false, "xaie_debug"_a = false, "enable_cores"_a = true);

  m.def(
      "transaction_binary_to_mlir",
      [](MlirContext ctx, nb::bytes bytes) {
        MlirStringRef bin = {static_cast<const char *>(bytes.data()),
                             bytes.size()};
        return aieTranslateBinaryToTxn(ctx, bin);
      },
      "ctx"_a, "binary"_a);

  m.def(
      "translate_npu_to_binary",
      [](MlirOperation op, const std::string &device_name,
         const std::string &sequence_name) {
        MlirStringRef instStr = aieTranslateNpuToBinary(
            op, {device_name.data(), device_name.size()},
            {sequence_name.data(), sequence_name.size()});
        size_t num_insts = instStr.length / sizeof(uint32_t);
        std::vector<uint32_t> vec(
            reinterpret_cast<const uint32_t *>(instStr.data),
            reinterpret_cast<const uint32_t *>(instStr.data) + num_insts);
        free((void *)instStr.data);
        return vec;
      },
      "module"_a, "device_name"_a = "", "sequence_name"_a = "");

  m.def(
      "generate_control_packets",
      [](MlirOperation op, const std::string &deviceName) {
        MlirStringRef instStr = aieTranslateControlPacketsToUI32Vec(
            op, {deviceName.data(), deviceName.size()});
        size_t num_insts = instStr.length / sizeof(uint32_t);
        std::vector<uint32_t> vec(
            reinterpret_cast<const uint32_t *>(instStr.data),
            reinterpret_cast<const uint32_t *>(instStr.data) + num_insts);
        free((void *)instStr.data);
        return vec;
      },
      "module"_a, "device_name"_a = "");

  m.def(
      "generate_xaie",
      [&stealCStr](MlirOperation op, const std::string &deviceName) {
        return stealCStr(
            aieTranslateToXAIEV2(op, {deviceName.data(), deviceName.size()}));
      },
      "module"_a, "device_name"_a = "");

  m.def(
      "generate_bcf",
      [&stealCStr](MlirOperation op, int col, int row,
                   const std::string &deviceName) {
        return stealCStr(aieTranslateToBCF(
            op, col, row, {deviceName.data(), deviceName.size()}));
      },
      "module"_a, "col"_a, "row"_a, "device_name"_a = "");

  m.def(
      "aie_llvm_link",
      [&stealCStr](std::vector<std::string> moduleStrs) {
        std::vector<MlirStringRef> modules;
        modules.reserve(moduleStrs.size());
        for (auto &moduleStr : moduleStrs)
          modules.push_back({moduleStr.data(), moduleStr.length()});

        return stealCStr(aieLLVMLink(modules.data(), modules.size()));
      },
      "modules"_a);

  m.def("get_target_model",
        [](uint32_t d) -> PyAieTargetModel { return aieGetTargetModel(d); });

  m.def(
      "dma_bd_fits",
      [](uint32_t device, int col, int row, MlirType elementType,
         int64_t offset, const std::vector<int64_t> &sizes,
         const std::vector<int64_t> &strides, int64_t len, bool iteration) {
        if (sizes.size() != 4 || strides.size() != 4)
          throw nb::value_error("dma_bd_fits takes four sizes and strides");
        return aieDmaBdFits(device, col, row, elementType, offset, sizes.data(),
                            strides.data(), len, iteration);
      },
      "device"_a, "col"_a, "row"_a, "element_type"_a, "offset"_a, "sizes"_a,
      "strides"_a, "len"_a, "iteration"_a,
      "Whether one DMA buffer descriptor of a tile holds an access pattern: "
      "four sizes and strides, outermost first, and the descriptor's length; "
      "`iteration`, whether its iteration may take the outermost dimension, "
      "as a runtime-sequence task's does, not an objectfifo walk's.");

  m.def(
      "objectfifo_walk_bds",
      [](uint32_t device, int col, int row, MlirType elementType,
         const std::vector<int64_t> &sizes,
         const std::vector<int64_t> &strides, int64_t length) {
        if (sizes.size() != strides.size())
          throw nb::value_error(
              "objectfifo_walk_bds takes a stride for each size");
        return aieObjectFifoWalkBDs(device, col, row, elementType, sizes.data(),
                                    strides.data(), sizes.size(), length);
      },
      "device"_a, "col"_a, "row"_a, "element_type"_a, "sizes"_a, "strides"_a,
      "length"_a,
      "The buffer descriptors an objectfifo end on a tile moves each "
      "length-element object by, walking it by sizes and strides (outermost "
      "first; none, in order): 1, a chain's pieces, 0 where a piece is past a "
      "descriptor's limits, -1 where it needs a chain and the tile's locks are "
      "binary, or -2 where its innermost dimension alone is past one "
      "descriptor's length, or its dimensions are all of size one at a stride "
      "past 1, which moves the object's elements past its end.");

  nb::class_<PyAieTargetModel>(m, "AIETargetModel")
      .def(
          "columns",
          [](PyAieTargetModel &self) {
            return aieTargetModelColumns(self.get());
          },
          "Get the number of columns in the device.")
      .def(
          "rows",
          [](PyAieTargetModel &self) { return aieTargetModelRows(self.get()); },
          "Get the number of rows in the device.")
      .def("get_tile_type",
           [](PyAieTargetModel &self, int col, int row) {
             return aieTargetModelGetTileType(self.get(), col, row);
           })
      .def("is_core_tile",
           [](PyAieTargetModel &self, int col, int row) {
             return aieTargetModelIsCoreTile(self.get(), col, row);
           })
      .def("is_mem_tile",
           [](PyAieTargetModel &self, int col, int row) {
             return aieTargetModelIsMemTile(self.get(), col, row);
           })
      .def("is_shim_noc_tile",
           [](PyAieTargetModel &self, int col, int row) {
             return aieTargetModelIsShimNOCTile(self.get(), col, row);
           })
      .def("is_shim_pl_tile",
           [](PyAieTargetModel &self, int col, int row) {
             return aieTargetModelIsShimPLTile(self.get(), col, row);
           })
      .def("is_shim_noc_or_pl_tile",
           [](PyAieTargetModel &self, int col, int row) {
             return aieTargetModelIsShimNOCorPLTile(self.get(), col, row);
           })
      // .def("is_valid_tile")
      // .def("is_valid_trace_master")
      // .def("get_mem_west")
      // .def("get_mem_east")
      // .def("get_mem_north")
      // .def("get_mem_south")
      .def("is_internal",
           [](PyAieTargetModel &self, int src_col, int src_row, int dst_col,
              int dst_row) {
             return aieTargetModelIsInternal(self.get(), src_col, src_row,
                                             dst_col, dst_row);
           })
      .def("is_west",
           [](PyAieTargetModel &self, int src_col, int src_row, int dst_col,
              int dst_row) {
             return aieTargetModelIsWest(self.get(), src_col, src_row, dst_col,
                                         dst_row);
           })
      .def("is_east",
           [](PyAieTargetModel &self, int src_col, int src_row, int dst_col,
              int dst_row) {
             return aieTargetModelIsEast(self.get(), src_col, src_row, dst_col,
                                         dst_row);
           })
      .def("is_north",
           [](PyAieTargetModel &self, int src_col, int src_row, int dst_col,
              int dst_row) {
             return aieTargetModelIsNorth(self.get(), src_col, src_row, dst_col,
                                          dst_row);
           })
      .def("is_south",
           [](PyAieTargetModel &self, int src_col, int src_row, int dst_col,
              int dst_row) {
             return aieTargetModelIsSouth(self.get(), src_col, src_row, dst_col,
                                          dst_row);
           })
      .def("is_mem_west",
           [](PyAieTargetModel &self, int src_col, int src_row, int dst_col,
              int dst_row) {
             return aieTargetModelIsMemWest(self.get(), src_col, src_row,
                                            dst_col, dst_row);
           })
      .def("is_mem_east",
           [](PyAieTargetModel &self, int src_col, int src_row, int dst_col,
              int dst_row) {
             return aieTargetModelIsMemEast(self.get(), src_col, src_row,
                                            dst_col, dst_row);
           })
      .def("is_mem_north",
           [](PyAieTargetModel &self, int src_col, int src_row, int dst_col,
              int dst_row) {
             return aieTargetModelIsMemNorth(self.get(), src_col, src_row,
                                             dst_col, dst_row);
           })
      .def("is_mem_south",
           [](PyAieTargetModel &self, int src_col, int src_row, int dst_col,
              int dst_row) {
             return aieTargetModelIsMemSouth(self.get(), src_col, src_row,
                                             dst_col, dst_row);
           })
      .def("is_legal_mem_affinity",
           [](PyAieTargetModel &self, int src_col, int src_row, int dst_col,
              int dst_row) {
             return aieTargetModelIsLegalMemAffinity(self.get(), src_col,
                                                     src_row, dst_col, dst_row);
           })
      //.def("get_mem_internal_base_address")
      .def("get_mem_west_base_address",
           [](PyAieTargetModel &self) {
             return aieTargetModelGetMemWestBaseAddress(self.get());
           })
      .def("get_mem_east_base_address",
           [](PyAieTargetModel &self) {
             return aieTargetModelGetMemEastBaseAddress(self.get());
           })
      .def("get_mem_north_base_address",
           [](PyAieTargetModel &self) {
             return aieTargetModelGetMemNorthBaseAddress(self.get());
           })
      .def("get_mem_south_base_address",
           [](PyAieTargetModel &self) {
             return aieTargetModelGetMemSouthBaseAddress(self.get());
           })
      .def("get_local_memory_size",
           [](PyAieTargetModel &self) {
             return aieTargetModelGetLocalMemorySize(self.get());
           })
      .def(
          "get_program_memory_size",
          [](PyAieTargetModel &self) {
            return aieTargetModelGetProgramMemorySize(self.get());
          },
          "The size in bytes of a core's program memory.")
      .def(
          "get_program_memory_address",
          [](PyAieTargetModel &self) {
            return aieTargetModelGetProgramMemoryAddress(self.get());
          },
          "The address of a core's program memory in its tile's address "
          "space, where the host writes a program.")
      .def(
          "get_compute_tile_max_vector_align_bits",
          [](PyAieTargetModel &self) {
            return aieTargetModelGetComputeTileMaxVectorAlignBits(self.get());
          },
          "The alignment in bits a compute tile's buffer needs for a "
          "full-width vector access.")
      .def("get_default_core_stack_size",
           [](PyAieTargetModel &self) {
             return aieTargetModelGetDefaultCoreStackSize(self.get());
           })
      .def("get_num_locks",
           [](PyAieTargetModel &self, int col, int row) {
             return aieTargetModelGetNumLocks(self.get(), col, row);
           })
      .def("get_num_bds",
           [](PyAieTargetModel &self, int col, int row) {
             return aieTargetModelGetNumBDs(self.get(), col, row);
           })
      .def(
          "get_bd_id_range_for_channel",
          [](PyAieTargetModel &self, int col, int row, int channel) {
            uint32_t first, last;
            if (aieTargetModelGetBdIdRangeForChannel(self.get(), col, row,
                                                     channel, &first, &last))
              return nb::make_tuple(first, last);
            std::string tile = "(" + std::to_string(col) + ", " +
                               std::to_string(row) + ")";
            if (col < 0 || col >= aieTargetModelColumns(self.get()) ||
                row < 0 || row >= aieTargetModelRows(self.get()))
              throw nb::value_error(
                  (tile + " is not a tile of this device").c_str());
            throw nb::value_error(("tile " + tile + " has no DMA channel " +
                                   std::to_string(channel))
                                      .c_str());
          },
          "The half-open range (first, last) of buffer descriptor ids that "
          "channel `channel` of the tile at (col, row) can submit. Raises "
          "ValueError for a tile outside the device or a channel past the "
          "tile's DMA channels.")
      .def("get_max_lock_value",
           [](PyAieTargetModel &self) {
             return aieTargetModelGetMaxLockValue(self.get());
           })
      .def("get_max_repeat_count",
           [](PyAieTargetModel &self) {
             return aieTargetModelGetMaxRepeatCount(self.get());
           })
      .def("get_dma_task_queue_depth",
           [](PyAieTargetModel &self) {
             return aieTargetModelGetDmaTaskQueueDepth(self.get());
           })
      .def("get_shim_burst_lengths",
           [](PyAieTargetModel &self) {
             std::vector<uint32_t> lengths;
             for (uint32_t i = 0,
                           n = aieTargetModelGetNumShimBurstLengths(self.get());
                  i < n; ++i)
               lengths.push_back(
                   aieTargetModelGetShimBurstLength(self.get(), i));
             return lengths;
           })
      .def("get_dma_bd_wrap_bits",
           [](PyAieTargetModel &self, int col, int row) {
             return aieTargetModelGetDmaBdWrapBits(self.get(), col, row);
           })
      .def("get_dma_bd_step_bits",
           [](PyAieTargetModel &self, int col, int row) {
             return aieTargetModelGetDmaBdStepBits(self.get(), col, row);
           })
      .def("get_dma_bd_iter_bits",
           [](PyAieTargetModel &self, int col, int row) {
             return aieTargetModelGetDmaBdIterBits(self.get(), col, row);
           })
      .def("get_address_gen_granularity",
           [](PyAieTargetModel &self) {
             return aieGetTargetModelAddressGenGranularity(self.get());
           })
      .def("get_num_mem_tile_rows",
           [](PyAieTargetModel &self) {
             return aieTargetModelGetNumMemTileRows(self.get());
           })
      .def("get_mem_tile_size",
           [](PyAieTargetModel &self) {
             return aieTargetModelGetMemTileSize(self.get());
           })
      .def("get_num_banks",
           [](PyAieTargetModel &self, int col, int row) {
             return aieTargetModelGetNumBanks(self.get(), col, row);
           })
      .def("get_num_dest_switchbox_connections",
           [](PyAieTargetModel &self, int col, int row, uint32_t bundle) {
             return aieTargetModelGetNumDestSwitchboxConnections(
                 self.get(), col, row, bundle);
           })
      .def("get_num_source_switchbox_connections",
           [](PyAieTargetModel &self, int col, int row, uint32_t bundle) {
             return aieTargetModelGetNumSourceSwitchboxConnections(
                 self.get(), col, row, bundle);
           })
      .def("get_num_dest_shim_mux_connections",
           [](PyAieTargetModel &self, int col, int row, uint32_t bundle) {
             return aieTargetModelGetNumDestShimMuxConnections(self.get(), col,
                                                               row, bundle);
           })
      .def("get_num_source_shim_mux_connections",
           [](PyAieTargetModel &self, int col, int row, uint32_t bundle) {
             return aieTargetModelGetNumSourceShimMuxConnections(
                 self.get(), col, row, bundle);
           })
      .def(
          "get_num_dma_channels",
          [](PyAieTargetModel &self, int col, int row, uint32_t dir) {
            return aieTargetModelGetNumDMAChannels(self.get(), col, row, dir);
          },
          "col"_a, "row"_a, "dir"_a,
          "Number of DMA channels the tile has in direction `dir` (a "
          "DMAChannelDir).")
      // .def("is_legal_memtile_connection")
      .def("is_npu",
           [](PyAieTargetModel &self) {
             return aieTargetModelIsNPU(self.get());
           })
      .def("reset_keeps_data_memory",
           [](PyAieTargetModel &self) {
             return aieTargetModelResetKeepsDataMemory(self.get());
           })
      .def("get_target_arch",
           [](PyAieTargetModel &self) {
             return aieTargetModelGetTargetArch(self.get());
           })
      .def("get_column_shift",
           [](PyAieTargetModel &self) {
             return aieTargetModelGetColumnShift(self.get());
           })
      .def("get_row_shift",
           [](PyAieTargetModel &self) {
             return aieTargetModelGetRowShift(self.get());
           })
      .def(
          "get_tile_address",
          [](PyAieTargetModel &self, int col, int row) {
            return aieTargetModelGetTileAddress(self.get(), col, row);
          },
          "col"_a, "row"_a, "Absolute address of offset 0 of tile (col, row).")
      .def(
          "get_column_from_address",
          [](PyAieTargetModel &self, uint32_t address) {
            return aieTargetModelGetColumnFromAddress(self.get(), address);
          },
          "address"_a, "Column of the tile whose window contains the address.")
      .def(
          "get_row_from_address",
          [](PyAieTargetModel &self, uint32_t address) {
            return aieTargetModelGetRowFromAddress(self.get(), address);
          },
          "address"_a, "Row of the tile whose window contains the address.")
      .def(
          "get_data_memory_offset",
          [](PyAieTargetModel &self, int col, int row) {
            return aieTargetModelGetDataMemoryOffset(self.get(), col, row);
          },
          "col"_a, "row"_a,
          "Offset of tile (col, row)'s data memory within its window.");

  // TileLike interface bindings
  m.def(
      "tile_like_is_core_tile",
      [](MlirOperation op) { return aieTileLikeIsCoreTile(op); },
      "Returns true if the tile operation is a core tile.");
  m.def(
      "tile_like_is_mem_tile",
      [](MlirOperation op) { return aieTileLikeIsMemTile(op); },
      "Returns true if the tile operation is a mem tile.");
  m.def(
      "tile_like_is_shim_noc_tile",
      [](MlirOperation op) { return aieTileLikeIsShimNOCTile(op); },
      "Returns true if the tile operation is a shim NOC tile.");
  m.def(
      "tile_like_is_shim_pl_tile",
      [](MlirOperation op) { return aieTileLikeIsShimPLTile(op); },
      "Returns true if the tile operation is a shim PL tile.");
  m.def(
      "tile_like_is_shim_tile",
      [](MlirOperation op) { return aieTileLikeIsShimNOCorPLTile(op); },
      "Returns true if the tile operation is a shim tile (NOC or PL).");

  // The placer's channel turns (AIEChannelTurns.h).
  m.def(
      "object_fifo_can_take_turns",
      [](MlirOperation op) {
        bool canTakeTurns = false;
        if (mlirLogicalResultIsFailure(
                aieObjectFifoCanTakeTurns(op, &canTakeTurns)))
          throw nb::type_error("object_fifo_can_take_turns: not an "
                               "aie.objectfifo");
        return canTakeTurns;
      },
      "op"_a,
      "Whether an aie.objectfifo may take turns with others on one DMA "
      "channel (ObjectFifoCreateOp::canTakeTurns).");
  m.def(
      "core_turn_savings",
      [](MlirOperation core, bool coreDrains, int64_t need,
         bool colocate) -> std::pair<int64_t, nb::object> {
        int64_t spared = 0;
        std::string reason;
        auto collect = [](MlirStringRef text, void *userData) {
          static_cast<std::string *>(userData)->append(text.data, text.length);
        };
        if (mlirLogicalResultIsFailure(aieCoreTurnSavings(
                core, coreDrains, need, colocate, &spared, collect, &reason)))
          throw nb::type_error("core_turn_savings: not an aie.core");
        return {spared, reason.empty() ? nb::none() : nb::str(reason.c_str())};
      },
      "core"_a, "core_drains"_a, "need"_a, "colocate"_a = true,
      "The DMA channels of one direction an aie.core needing `need` of them "
      "spares by taking turns, as the sequential placer counts them, and why "
      "some candidates took none (None where all did). `colocate` is the "
      "placer's merge-logical-tiles, under which mem tiles with no position "
      "yet are placed as one where that helps.");

  m.def(
      "object_fifo_core_endpoint_access_type",
      [](MlirOperation op) {
        MlirType type = aieObjectFifoCoreEndpointGetAccessType(op);
        if (mlirTypeIsNull(type))
          throw nb::value_error("object_fifo_core_endpoint_access_type: not "
                                "an aie.objectfifo.core_endpoint whose pool "
                                "resolves");
        return type;
      },
      "op"_a,
      "The memref a core acquires through an aie.objectfifo.core_endpoint "
      "(ObjectFifoCoreEndpointOp::getAccessType).");

  // #aie.trace_buffer and #aie.trace_slice field access
  m.def(
      "trace_buffer_fields",
      [](MlirAttribute attr) {
        if (!aieAttrIsTraceBuffer(attr)) {
          throw nb::value_error("not a #aie.trace_buffer attribute");
        }
        return nb::make_tuple(
            aieTraceBufferGetArgIndex(attr), aieTraceBufferGetOffset(attr),
            aieTraceBufferGetSize(attr), aieTraceBufferGetDedicated(attr));
      },
      "Returns (arg_index, offset, size, dedicated) of a #aie.trace_buffer.");
  m.def(
      "trace_slice_fields",
      [](MlirAttribute attr) {
        if (!aieAttrIsTraceSlice(attr)) {
          throw nb::value_error("not a #aie.trace_slice attribute");
        }
        MlirStringRef device = aieTraceSliceGetDevice(attr);
        MlirStringRef sequence = aieTraceSliceGetSequence(attr);
        return nb::make_tuple(std::string(device.data, device.length),
                              std::string(sequence.data, sequence.length),
                              aieTraceSliceGetOffset(attr),
                              aieTraceSliceGetSize(attr));
      },
      "Returns (device, sequence, offset, size) of a #aie.trace_slice.");
}
