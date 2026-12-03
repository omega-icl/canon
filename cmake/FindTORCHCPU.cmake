# Copyright (C) Benoit Chachuat, Imperial College London.
# All Rights Reserved.
# This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
# SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

# FindTORCHCPU -- the CPU libraries of PyTorch (torch_cpu and c10), for the Torch parts of MC++ (mc::NLPSLV_TORCH does
# not need them: extern/torch)
#
# As MC++ does, TorchConfig.cmake is NOT used: it brings in CUDA and the full dependency closure of PyTorch, where
# only torch_cpu and c10 are linked.
#
# Hints:   TORCH_PYTHON_PREFIX (cache): the torch Python package directory (.../site-packages/torch), or the CMake
#          prefix inside it (.../torch/share/cmake), or the TorchConfig directory (.../torch/share/cmake/Torch);
#          LIBTORCH_HOME (cache or environment variable, as in the Make setup): a libtorch directory holding include/
#          and lib/; otherwise the torch package of the Python interpreter (Python3_EXECUTABLE), when there is one.
# Results: TORCHCPU_FOUND, TORCHCPU_VERSION, TORCHCPU_PACKAGE_DIR, TORCHCPU_LIBRARY_DIR; imported target TORCHCPU::torch

include("${CMAKE_CURRENT_LIST_DIR}/CanonHelpers.cmake")
set(TORCH_PYTHON_PREFIX "" CACHE PATH "Torch Python package directory, CMake prefix, or TorchConfig directory")
canon_home(LIBTORCH_HOME "libtorch directory (holding include/ and lib/)")

set(TORCHCPU_PACKAGE_DIR "")
set(_torch_reason "")
set(_torch_python OFF)   # the package of the Python interpreter: its ABI setting can be asked
if(TORCH_PYTHON_PREFIX)
  file(TO_CMAKE_PATH "${TORCH_PYTHON_PREFIX}" _tp)
  if(EXISTS "${_tp}/include" AND EXISTS "${_tp}/lib")
    set(TORCHCPU_PACKAGE_DIR "${_tp}")
  elseif(EXISTS "${_tp}/TorchConfig.cmake")
    get_filename_component(TORCHCPU_PACKAGE_DIR "${_tp}/../../.." ABSOLUTE)
  elseif(EXISTS "${_tp}/Torch/TorchConfig.cmake")
    get_filename_component(TORCHCPU_PACKAGE_DIR "${_tp}/../.." ABSOLUTE)
  else()
    set(_torch_reason "TORCH_PYTHON_PREFIX='${TORCH_PYTHON_PREFIX}' is not a torch package directory, a Torch CMake prefix or a TorchConfig directory")
  endif()
elseif(LIBTORCH_HOME AND EXISTS "${LIBTORCH_HOME}/include" AND EXISTS "${LIBTORCH_HOME}/lib")
  set(TORCHCPU_PACKAGE_DIR "${LIBTORCH_HOME}")
elseif(Python3_EXECUTABLE)
  execute_process(
    COMMAND "${Python3_EXECUTABLE}" -c "import os, torch; print(os.path.dirname(torch.__file__))"
    RESULT_VARIABLE _torch_rc
    OUTPUT_VARIABLE _torch_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
  if(_torch_rc EQUAL 0 AND _torch_dir)
    file(TO_CMAKE_PATH "${_torch_dir}" TORCHCPU_PACKAGE_DIR)
    set(_torch_python ON)
  else()
    set(_torch_reason "torch cannot be imported by ${Python3_EXECUTABLE}: set TORCH_PYTHON_PREFIX or LIBTORCH_HOME")
  endif()
else()
  set(_torch_reason "set TORCH_PYTHON_PREFIX or LIBTORCH_HOME")
endif()

set(TORCHCPU_LIBRARY_DIR "")
set(TORCHCPU_INCLUDE_DIRS "")
set(TORCHCPU_VERSION "")
if(TORCHCPU_PACKAGE_DIR)
  set(TORCHCPU_LIBRARY_DIR "${TORCHCPU_PACKAGE_DIR}/lib")
  if(EXISTS "${TORCHCPU_PACKAGE_DIR}/include/torch/csrc/api/include/torch/torch.h")
    set(TORCHCPU_INCLUDE_DIRS "${TORCHCPU_PACKAGE_DIR}/include" "${TORCHCPU_PACKAGE_DIR}/include/torch/csrc/api/include")
  endif()
  find_library(TORCHCPU_LIBRARY NAMES torch_cpu PATHS "${TORCHCPU_LIBRARY_DIR}" NO_DEFAULT_PATH)
  find_library(TORCHCPU_C10_LIBRARY NAMES c10 PATHS "${TORCHCPU_LIBRARY_DIR}" NO_DEFAULT_PATH)
  if(EXISTS "${TORCHCPU_PACKAGE_DIR}/version.py")
    file(STRINGS "${TORCHCPU_PACKAGE_DIR}/version.py" _torch_line REGEX "^__version__ *= *")
    if("${_torch_line}" MATCHES "['\"]([0-9][^'\"]*)['\"]")
      set(TORCHCPU_VERSION "${CMAKE_MATCH_1}")
    endif()
  elseif(EXISTS "${TORCHCPU_PACKAGE_DIR}/build-version")
    file(STRINGS "${TORCHCPU_PACKAGE_DIR}/build-version" TORCHCPU_VERSION LIMIT_COUNT 1)
  endif()
endif()

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(TORCHCPU
  REQUIRED_VARS TORCHCPU_LIBRARY TORCHCPU_C10_LIBRARY TORCHCPU_INCLUDE_DIRS
  VERSION_VAR TORCHCPU_VERSION
  REASON_FAILURE_MESSAGE "${_torch_reason}")
set(TORCHCPU_REASON "${_torch_reason}")   # why it was not found, for the caller's summary
mark_as_advanced(TORCHCPU_LIBRARY TORCHCPU_C10_LIBRARY)

if(TORCHCPU_FOUND AND NOT TARGET TORCHCPU::torch)
  add_library(TORCHCPU::torch INTERFACE IMPORTED)
  # SYSTEM: PyTorch's headers are not held to CANON's warning flags
  set_target_properties(TORCHCPU::torch PROPERTIES
    INTERFACE_INCLUDE_DIRECTORIES "${TORCHCPU_INCLUDE_DIRS}"
    INTERFACE_SYSTEM_INCLUDE_DIRECTORIES "${TORCHCPU_INCLUDE_DIRS}"
    INTERFACE_LINK_LIBRARIES "${TORCHCPU_LIBRARY};${TORCHCPU_C10_LIBRARY}")
  # PyTorch's libstdc++ ABI (old builds use the pre-C++11 std::string), read from the Python package when there is one
  if(_torch_python AND NOT MSVC)
    execute_process(
      COMMAND "${Python3_EXECUTABLE}" -c "import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))"
      RESULT_VARIABLE _torch_rc
      OUTPUT_VARIABLE _torch_abi
      OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    if(_torch_rc EQUAL 0 AND _torch_abi MATCHES "^0$")
      set_property(TARGET TORCHCPU::torch PROPERTY INTERFACE_COMPILE_DEFINITIONS "_GLIBCXX_USE_CXX11_ABI=0")
    endif()
  endif()
endif()
