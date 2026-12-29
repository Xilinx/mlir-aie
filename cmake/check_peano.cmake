# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

# FindPeano checks AIE2 and AIE2P. Check both AIE4 tools once at configure
# time so lit can use the same peano feature for all three targets.
function(check_peano_target tool input)
  execute_process(
    COMMAND "${tool}" ${ARGN}
    INPUT_FILE "${input}"
    RESULT_VARIABLE result
    ERROR_VARIABLE error
    TIMEOUT 30
  )
  if(NOT result STREQUAL "0")
    message(FATAL_ERROR
      "AIE4 support is required for Peano. '${tool}' failed the AIE4 probe "
      "(${result}). Install the wheel from utils/peano-requirements.txt "
      "or unset PEANO_INSTALL_DIR to build without Peano.\n${error}")
  endif()
endfunction()

set(probe "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/check-peano")
file(WRITE "${probe}.ll" "define void @probe() { ret void }\n")
check_peano_target("${PEANO_LLC}" "${probe}.ll" -mtriple=aie4 -O0 -filetype=null -)
# C avoids the implicit AIE4 intrinsics header included in C++ mode.
file(WRITE "${probe}.c" "void probe(void) {}\n")
check_peano_target("${PEANO_CLANG}" "${probe}.c"
  --target=aie4-none-unknown-elf -O0 -x c -c - -o "${probe}.o")
unset(probe)
