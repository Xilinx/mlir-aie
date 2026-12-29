#
# Copyright (C) 2021-2022 Xilinx, Inc.
# Copyright (C) 2022-2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#

# Stuff into the build area:
add_custom_target(aie-runtime-libs ALL)

function(add_aie_runtime_libs arch)
  # Precompile the intrinsic wrapper when chess-clang and AIETools are available.
  if(AIE_BUILD_CHESS_CLANG AND DEFINED VITIS_AIETOOLS_DIR AND arch IN_LIST AIE_VITIS_COMPONENTS
     AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/chess_intrinsic_wrapper.cpp)
    string(TOLOWER ${arch} aiearch)
    add_custom_target(${arch}_chess_intrinsic_wrapper ALL DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/chess_intrinsic_wrapper.ll)
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/chess_intrinsic_wrapper.ll
            COMMAND ${PROJECT_BINARY_DIR}/bin/xchesscc_wrapper ${arch}
            -aietools ${VITIS_AIETOOLS_DIR}
            -c ${CMAKE_CURRENT_SOURCE_DIR}/chess_intrinsic_wrapper.cpp
            -d # Disassemble output
            -f # Use LLVM frontend
            +f # ... and emit LLVMIR
            -o ${CMAKE_CURRENT_BINARY_DIR}/chess_intrinsic_wrapper.ll
            COMMAND sed -i s/^target.*//
            ${CMAKE_CURRENT_BINARY_DIR}/chess_intrinsic_wrapper.ll
            DEPENDS
            xchesscc_wrapper
            ${CMAKE_CURRENT_SOURCE_DIR}/chess_intrinsic_wrapper.cpp)
    install(FILES ${CMAKE_CURRENT_BINARY_DIR}/chess_intrinsic_wrapper.ll DESTINATION ${CMAKE_INSTALL_PREFIX}/aie_runtime_lib/${arch})
    add_dependencies(aie-runtime-libs ${arch}_chess_intrinsic_wrapper)
  endif()

  set(INSTALLS
      lut_based_ops.cpp
      lut_based_ops.h
      vec_math.h)
  # AIE1's lut_based_ops.cpp is a stub, so it needs no bank placement header.
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/aie_bank_placement.h)
    list(APPEND INSTALLS aie_bank_placement.h)
  endif()

  foreach(file ${INSTALLS})
      add_custom_target(aie-copy-${arch}-runtime-libs-${file} ALL DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/${file})
      add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/${file}
                      COMMAND ${CMAKE_COMMAND} -E copy ${CMAKE_CURRENT_SOURCE_DIR}/${file}
                      ${CMAKE_CURRENT_BINARY_DIR}/${file}
                      DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/${file})
      add_dependencies(aie-runtime-libs aie-copy-${arch}-runtime-libs-${file})
  endforeach()

  install(FILES ${INSTALLS} DESTINATION ${CMAKE_INSTALL_PREFIX}/aie_runtime_lib/${arch})

  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/aiesim/CMakeLists.txt)
    add_subdirectory(aiesim)
  endif()

endfunction()

# Peano needs the runtime helper payload for every architecture.
# Chess wrapper generation remains gated on xchesscc_wrapper and AIETools.
foreach(_aie_arch AIE AIE2 AIE2P AIE4)
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${_aie_arch}/CMakeLists.txt)
    add_subdirectory(${_aie_arch})
  endif()
endforeach()
