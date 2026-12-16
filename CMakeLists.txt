cmake_minimum_required(VERSION 3.18)
# CANON's version: here, in src/interface/canon.cpp (kVersion, used by the Make build) and, later, in pyproject.toml.
project(canon VERSION 5.0.0 LANGUAGES C CXX)

# Prefer BoostConfig.cmake with newer CMake/Boost versions.
if(POLICY CMP0167)
  cmake_policy(SET CMP0167 NEW)
endif()

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(CanonHelpers)

# The CANON headers need C++20 (as the Make setup: -std=c++20).
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# 1. Compilation Modes
message(STATUS "--------------------------------------------------------")
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  message(STATUS "Setting build type to 'Release' as none was specified")
  set(CMAKE_BUILD_TYPE
      Release
      CACHE STRING "Choose the type of build" FORCE)
  set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS "Debug" "Release")
elseif(CMAKE_BUILD_TYPE STREQUAL "Release")
  message(STATUS "Setting build type to 'Release'")
else()
  message(STATUS "Setting build type to 'Debug'")
endif()
message(STATUS "--------------------------------------------------------")

# Match the classical Make setup: Debug uses -O0 -g; Release uses -O2 without defining NDEBUG. CMake's default
# Release flags often include -O3 -DNDEBUG, so set the cache entries explicitly.
set(CMAKE_CXX_FLAGS_DEBUG
    "-O0 -g"
    CACHE STRING "Debug flags" FORCE)
set(CMAKE_CXX_FLAGS_RELEASE
    "-O2"
    CACHE STRING "Release flags" FORCE)

# An installed binary keeps the directories of the libraries it was linked with (HiGHS, CPLEX, Ipopt, ... outside
# the system directories) in its run path, as the Make setup does for HiGHS.  A wheel is repaired by auditwheel /
# delocate, which rewrite it.
if(NOT DEFINED CMAKE_INSTALL_RPATH_USE_LINK_PATH)
  set(CMAKE_INSTALL_RPATH_USE_LINK_PATH ON)
endif()

# 2. Options
#
# Solvers and model readers are three-state options, AUTO | ON | OFF: AUTO takes what is found, ON fails when the
# component is not found, OFF does not look for it.  Each is found from the variable the Make setup reads
# (HIGHS_HOME, IPOPT_HOME, SNOPT_HOME, SLSQP_HOME, AMPLMP_HOME, AMPL_HOME, GAMS_HOME), as a cache or an environment
# variable.  Gurobi and CPLEX need nothing at build time: their libraries are loaded when they run.  A table at the
# end of the configuration shows what was taken.
#
# MIP solvers (mc::MIPSLV selects among those compiled in at run time)
canon_option(GUROBI AUTO "MIP solver Gurobi (commercial), loaded at run time -- mc::MIPSLV_GUROBI, CANON__USE_GUROBI")
canon_option(CPLEX AUTO "MIP solver CPLEX (commercial), loaded at run time -- mc::MIPSLV_CPLEX, CANON__USE_CPLEX")
canon_option(HIGHS AUTO "MIP solver HiGHS (MIT) -- mc::MIPSLV_HIGHS, CANON__USE_HIGHS")
# NLP solvers (mc::NLPSLV selects among those compiled in at run time)
canon_option(IPOPT AUTO "NLP solver Ipopt (EPL-2.0) -- mc::NLPSLV_IPOPT, CANON__USE_IPOPT")
canon_option(SNOPT AUTO "NLP solver SNOPT (commercial) -- mc::NLPSLV_SNOPT, CANON__USE_SNOPT")
canon_option(SLSQP AUTO "NLP solver SLSQP (BSD), from SLSQP_HOME or built from extern/slsqp -- mc::NLPSLV_SLSQP, CANON__USE_SLSQP")
# mc::NLPSLV_TORCH runs the optimizers of PyTorch ported in extern/torch, and is always built.  CANON_WITH_TORCH is
# about LibTorch, for the test check_TORCH_OPTIM and the drivers of CANON_DRIVERS only (with MC__USE_TORCH, for the
# Torch parts of MC++): neither the canon module nor canon::headers link it, so canon works with a pymcpp built with or
# without Torch.  OFF unless asked for.
canon_option(TORCH OFF "LibTorch, for check_TORCH_OPTIM and the drivers of CANON_DRIVERS (MC__USE_TORCH) -- not the canon module")
# Model readers
canon_option(MP AUTO "Reader of .nl files through the AMPL MP library -- CANON__WITH_MP")
canon_option(AMPL AUTO "Reader of .mod files through the AMPL executable, at run time (needs CANON_WITH_MP) -- CANON__WITH_AMPL")
canon_option(GAMS AUTO "Reader of .gms files through the GAMS executable, at run time, and the GAMS C API -- CANON__WITH_GAMS")

option(CANON_REQUIRE_SOLVERS "Fail the configuration without at least one MIP solver and one NLP solver" ON)
option(CANON_WITH_SOBOL "Sobol' sequences of Boost.Random in the multistart searches (CANON__USE_SOBOL)" ON)
# Block decompositions (ffblock.hpp of CRONOS): HSL MC13/MC21/MC33 if CANON_WITH_HSL (licensed), otherwise SuiteSparse
# BTF (LGPL-2.1-or-later).
option(CANON_WITH_HSL "Block decompositions with HSL MC13/MC21/MC33 (licensed) instead of SuiteSparse BTF" OFF)
option(CANON_ARMA_WRAPPER "Link Armadillo's runtime wrapper library instead of BLAS/LAPACK directly" OFF)
option(CANON_LTO "Link-time optimization of the Python module (long, memory-hungry link)" OFF)
option(ENABLE_PYTHON "Build the canon Python extension module" ON)
option(CANON_BUILD_EXECUTABLE "Build the command-line solver canon (src/minlgo.cpp)" ON)
option(ENABLE_EXAMPLES "Build the check drivers of test/ and register them with CTest" OFF)

set(MC_INTERVAL_LIBRARY
    "BOOST"
    CACHE STRING
          "Interval library backend: BOOST, PROFIL, FILIB, or NONVERIFIED")
set_property(CACHE MC_INTERVAL_LIBRARY PROPERTY STRINGS BOOST PROFIL FILIB
                                                NONVERIFIED)

# 3. MC++ and CRONOS (required)
#
# Neither exports a CMake package, so CANON reads their headers from the source trees: MCPP_ROOT is the directory
# holding src/mc, CRONOS_ROOT the one holding src/ffblock.hpp (cache or environment variables).  Without them, the
# directories mcpp and cronos next to CANON's are tried.
#
# canon_source_tree(<VAR> <name> <file under the tree> <sibling directory>)
function(canon_source_tree var name probe sibling)
  set(${var} "$ENV{${var}}" CACHE PATH "${name} source tree (the directory holding ${probe})")
  set(_root "${${var}}")
  if(NOT _root)
    get_filename_component(_sib "${CMAKE_CURRENT_SOURCE_DIR}/../${sibling}" ABSOLUTE)
    if(EXISTS "${_sib}/${probe}")
      set(_root "${_sib}")
      message(STATUS "${var} not set: using ${_sib}")
    endif()
  endif()
  if(NOT _root OR NOT EXISTS "${_root}/${probe}")
    message(
      FATAL_ERROR
        "${name} not found: set ${var} (cache or environment variable) to the ${name} source tree, the directory "
        "holding ${probe} (${var}='${${var}}')")
  endif()
  file(TO_CMAKE_PATH "${_root}" _root)   # forward slashes (a Windows path from the environment has backslashes)
  get_filename_component(_root "${_root}" ABSOLUTE)
  set(CANON_${var} "${_root}" PARENT_SCOPE)
endfunction()
# canon_tree_version(<tree> <out var>): the version of pyproject.toml in a source tree
function(canon_tree_version root outvar)
  set(_ver "")
  if(EXISTS "${root}/pyproject.toml")
    file(STRINGS "${root}/pyproject.toml" _v REGEX "^version *= *\"[0-9]+\\.[0-9]+")
    string(REGEX MATCH "[0-9]+\\.[0-9]+(\\.[0-9]+)?" _ver "${_v}")
  endif()
  set(${outvar} "${_ver}" PARENT_SCOPE)
endfunction()

canon_source_tree(MCPP_ROOT "MC++" "src/mc/mcfunc.hpp" "mcpp")
canon_source_tree(CRONOS_ROOT "CRONOS" "src/ffblock.hpp" "cronos")
set(MCPP_INCLUDE_DIRS "${CANON_MCPP_ROOT}/src/mc")
set(CRONOS_INCLUDE_DIRS "${CANON_CRONOS_ROOT}/src")
# The MC++ version the module is compiled against: read from MC++'s pyproject.toml -- the version of the matching
# pymcpp.  The module refuses to import next to a pymcpp of another major.minor, whose shared objects (FFVar,
# FFGraph, the operations) may have another layout.  Override with -DCANON_MCPP_VERSION=x.y.z; empty: no check.
set(CANON_MCPP_VERSION "" CACHE STRING "MC++ version the canon module is compiled against (default: from MCPP_ROOT)")
set(_canon_mcpp_version "${CANON_MCPP_VERSION}")
if(NOT _canon_mcpp_version)
  canon_tree_version("${CANON_MCPP_ROOT}" _canon_mcpp_version)
endif()
canon_tree_version("${CANON_CRONOS_ROOT}" _canon_cronos_version)
message(STATUS "MC++ headers:   ${MCPP_INCLUDE_DIRS} (version ${_canon_mcpp_version})")
message(STATUS "CRONOS headers: ${CRONOS_INCLUDE_DIRS} (version ${_canon_cronos_version}; ffblock.hpp only)")

# 4. Python and pybind11

# Python 3 Configuration CUSTOM_PYTHON_PATH may be either: * an executable, e.g. /path/to/.venv/bin/python * a
# virtual-environment/root directory, e.g. /path/to/.venv Leave empty to let CMake find Python.
if(ENABLE_PYTHON)
  # Of type PATH: CMake then turns a relative path given on the command line into an absolute one, taken from the
  # directory cmake was run in.  Left relative, it would be read from the BUILD directory when the build
  # regenerates its files after a change of CMakeLists.txt, and no longer be found.  A value that an earlier
  # configuration left relative in the cache is resolved here, against the source directory, then the build
  # directory, and stored absolute.
  set(CUSTOM_PYTHON_PATH
      ""
      CACHE PATH "Custom Python root directory or Python executable")
  if(CUSTOM_PYTHON_PATH AND NOT IS_ABSOLUTE "${CUSTOM_PYTHON_PATH}")
    foreach(_base "${CMAKE_SOURCE_DIR}" "${CMAKE_BINARY_DIR}")
      get_filename_component(_abs "${CUSTOM_PYTHON_PATH}" ABSOLUTE BASE_DIR "${_base}")
      if(EXISTS "${_abs}")
        message(STATUS "CUSTOM_PYTHON_PATH='${CUSTOM_PYTHON_PATH}' taken as ${_abs}")
        set(CUSTOM_PYTHON_PATH "${_abs}" CACHE PATH "Custom Python root directory or Python executable" FORCE)
        break()
      endif()
    endforeach()
  endif()

  if(CUSTOM_PYTHON_PATH)
    if(EXISTS "${CUSTOM_PYTHON_PATH}" AND NOT IS_DIRECTORY
                                          "${CUSTOM_PYTHON_PATH}")
      set(Python3_EXECUTABLE
          "${CUSTOM_PYTHON_PATH}"
          CACHE FILEPATH "Python executable" FORCE)
      message(
        STATUS
          "Custom Python path recognized as executable: ${Python3_EXECUTABLE}")
    elseif(IS_DIRECTORY "${CUSTOM_PYTHON_PATH}")
      set(Python3_ROOT_DIR
          "${CUSTOM_PYTHON_PATH}"
          CACHE PATH "Python root directory" FORCE)
      find_program(
        Python3_EXECUTABLE_HINT
        NAMES python3 python
        PATHS "${CUSTOM_PYTHON_PATH}/bin" "${CUSTOM_PYTHON_PATH}"
        NO_DEFAULT_PATH NO_CMAKE_ENVIRONMENT_PATH NO_SYSTEM_ENVIRONMENT_PATH)
      if(Python3_EXECUTABLE_HINT)
        set(Python3_EXECUTABLE
            "${Python3_EXECUTABLE_HINT}"
            CACHE FILEPATH "Python executable" FORCE)
        message(
          STATUS "Found Python executable in custom root: ${Python3_EXECUTABLE}")
      else()
        message(
          FATAL_ERROR
            "CUSTOM_PYTHON_PATH='${CUSTOM_PYTHON_PATH}' is a directory, but no python/python3 executable was found in it"
        )
      endif()
    else()
      message(
        FATAL_ERROR "CUSTOM_PYTHON_PATH='${CUSTOM_PYTHON_PATH}' does not exist")
    endif()
  endif()

  # Find Python with the selected executable locked in. Development.Module is the appropriate component for building
  # extension modules; it avoids unnecessarily requesting the embedding library.
  set(Python3_FIND_VIRTUALENV FIRST)
  find_package(
    Python3
    COMPONENTS Interpreter Development.Module
    REQUIRED)

  execute_process(
    COMMAND "${Python3_EXECUTABLE}" -c
            "import sysconfig; print(sysconfig.get_path('platlib') or '')"
    OUTPUT_VARIABLE Python3_SITEARCH
    OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)

  message(STATUS "--------------------------------------------------------")
  message(STATUS "Python3 Interpreter: ${Python3_EXECUTABLE}")
  message(STATUS "Python3 Module libs: ${Python3_LIBRARIES}")
  message(STATUS "Python3 Includes:    ${Python3_INCLUDE_DIRS}")
  message(STATUS "Python3 site-packages: ${Python3_SITEARCH}")
  message(STATUS "--------------------------------------------------------")

  # pybind11 (>= 3.0.3, NOT 3.1.0; 3.0.4 recommended), as CRONOS: 3.0.3 brought the virtual-base detection and the
  # string-ownership fix (gh-5976); 3.1.0 has a keep_alive<0,N> regression on rejected overloads.
  # canon uses pymcpp's types (FFVar, FFGraph, ...) across the module boundary, which pybind11 shares only between
  # modules built against the SAME internals: build pymcpp with the same pybind11 release.
  # Order: the vendored extern/pybind11, else the one vendored in the MC++ tree (MCPP_ROOT/extern/pybind11 -- the one
  # a pymcpp built from that tree uses), else an installed pybind11 package, else (CANON_FETCH_PYBIND11) v3.0.4
  # fetched from GitHub.
  option(CANON_FETCH_PYBIND11 "Fetch pybind11 v3.0.4 when no acceptable pybind11 is vendored or installed" ON)
  option(CANON_MCPP_PYBIND11 "Use the pybind11 vendored in the MC++ tree (MCPP_ROOT/extern/pybind11) when there is one" ON)
  set(CANON_PYBIND11_TAG "v3.0.4" CACHE STRING "pybind11 release fetched by CANON_FETCH_PYBIND11")

  # canon_pybind11_version(<include dir> <out var>): the release, read from pybind11/detail/common.h
  function(canon_pybind11_version incdir outvar)
    set(_h "${incdir}/pybind11/detail/common.h")
    if(NOT EXISTS "${_h}")
      set(${outvar} "" PARENT_SCOPE)
      return()
    endif()
    file(STRINGS "${_h}" _l REGEX "#define PYBIND11_VERSION_(MAJOR|MINOR|PATCH) ")
    set(_v "")
    foreach(_k MAJOR MINOR PATCH)
      string(REGEX MATCH "PYBIND11_VERSION_${_k} ([0-9]+)" _m "${_l}")
      list(APPEND _v "${CMAKE_MATCH_1}")
    endforeach()
    string(REPLACE ";" "." _v "${_v}")
    set(${outvar} "${_v}" PARENT_SCOPE)
  endfunction()
  # canon_pybind11_ok(<version> <out var>): >= 3.0.3 and not 3.1.0
  function(canon_pybind11_ok ver outvar)
    if(ver AND NOT ver VERSION_LESS "3.0.3" AND NOT ver VERSION_EQUAL "3.1.0")
      set(${outvar} ON PARENT_SCOPE)
    else()
      set(${outvar} OFF PARENT_SCOPE)
    endif()
  endfunction()

  set(PYBIND11_FINDPYTHON ON)
  set(CANON_VENDORED_PYBIND11 "")   # the include directory of a vendored pybind11, put ahead of any other
  set(_pyb_src "")
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/extern/pybind11/CMakeLists.txt")
    canon_pybind11_version("${CMAKE_CURRENT_SOURCE_DIR}/extern/pybind11/include" _pyb_ver)
    canon_pybind11_ok("${_pyb_ver}" _pyb_ok)
    if(NOT _pyb_ok)
      message(FATAL_ERROR
        "extern/pybind11 is pybind11 ${_pyb_ver}: CANON needs >= 3.0.3 and not 3.1.0 (keep_alive regression on "
        "rejected overloads).  Check out v3.0.4 there (git -C extern/pybind11 checkout v3.0.4), or remove "
        "extern/pybind11 to use an installed or fetched pybind11.")
    endif()
    add_subdirectory(extern/pybind11)
    set(CANON_VENDORED_PYBIND11 "${CMAKE_CURRENT_SOURCE_DIR}/extern/pybind11/include")
    set(_pyb_src "vendored (extern/pybind11)")
  else()
    set(_pyb_ok OFF)
    if(CANON_MCPP_PYBIND11 AND EXISTS "${CANON_MCPP_ROOT}/extern/pybind11/CMakeLists.txt")
      canon_pybind11_version("${CANON_MCPP_ROOT}/extern/pybind11/include" _pyb_ver)
      canon_pybind11_ok("${_pyb_ver}" _pyb_ok)
      if(_pyb_ok)
        add_subdirectory("${CANON_MCPP_ROOT}/extern/pybind11" "${CMAKE_CURRENT_BINARY_DIR}/pybind11")
        set(CANON_VENDORED_PYBIND11 "${CANON_MCPP_ROOT}/extern/pybind11/include")
        set(_pyb_src "vendored in MC++ (${CANON_MCPP_ROOT}/extern/pybind11)")
      else()
        message(STATUS "pybind11 ${_pyb_ver} vendored in MC++ (${CANON_MCPP_ROOT}/extern/pybind11) is not acceptable (needs >= 3.0.3, not 3.1.0)")
      endif()
    endif()
    if(NOT _pyb_ok)
      find_package(pybind11 CONFIG QUIET)
      if(pybind11_FOUND)
        set(_pyb_ver "${pybind11_VERSION}")
        canon_pybind11_ok("${_pyb_ver}" _pyb_ok)
        if(_pyb_ok)
          set(_pyb_src "installed (${pybind11_DIR})")
        else()
          message(STATUS "Installed pybind11 ${_pyb_ver} (${pybind11_DIR}) is not acceptable (needs >= 3.0.3, not 3.1.0)")
        endif()
      endif()
    endif()
    if(NOT _pyb_ok)
      if(CANON_FETCH_PYBIND11)
        include(FetchContent)
        FetchContent_Declare(
          pybind11
          GIT_REPOSITORY https://github.com/pybind/pybind11.git
          GIT_TAG ${CANON_PYBIND11_TAG}
          GIT_SHALLOW TRUE)
        FetchContent_MakeAvailable(pybind11)
        canon_pybind11_version("${pybind11_SOURCE_DIR}/include" _pyb_ver)
        set(_pyb_src "fetched (${CANON_PYBIND11_TAG})")
      else()
        message(FATAL_ERROR
          "No acceptable pybind11 (>= 3.0.3, not 3.1.0): vendor v3.0.4 in extern/pybind11, install it, or pass "
          "-DCANON_FETCH_PYBIND11=ON")
      endif()
    endif()
  endif()
  message(STATUS "pybind11 ${_pyb_ver}: ${_pyb_src} -- must be the release pymcpp was built with")

  # A changed pybind11 release is not seen by CMake's dependency tracking when it sits under the same path (a
  # retargeted extern/pybind11, an upgraded package): some units would be rebuilt against the new release and others
  # kept from the old one, and a module mixing pybind11 internals misbehaves (garbage enum values, crashes).  Refuse
  # to continue in a build directory configured with another release.
  if(DEFINED CANON_PYBIND11_CONFIGURED AND NOT CANON_PYBIND11_CONFIGURED STREQUAL "${_pyb_ver}")
    message(FATAL_ERROR
      "pybind11 changed from ${CANON_PYBIND11_CONFIGURED} to ${_pyb_ver} since this build directory was configured. "
      "CMake does not track that change, so start from a CLEAN build directory (and rebuild pymcpp with the same "
      "release).")
  endif()
  set(CANON_PYBIND11_CONFIGURED "${_pyb_ver}" CACHE INTERNAL "pybind11 release this build directory was configured with")
endif()

# 5. Required dependencies

# Boost: headers (intervals, Boost.Random), and the Program_options library, which minlgo.hpp uses for the option files
find_package(Boost CONFIG REQUIRED COMPONENTS program_options)

# Armadillo, used HEADER-ONLY as CRONOS: ARMA_DONT_USE_WRAPPER, with BLAS and LAPACK linked directly.  Its runtime
# wrapper library also links whatever Armadillo was built with (ARPACK, SuperLU, possibly MPI), none of which CANON
# uses.  CANON_ARMA_WRAPPER=ON restores the wrapper.
find_package(Armadillo REQUIRED)
find_package(BLAS REQUIRED)
find_package(LAPACK REQUIRED)

# Threads (MC__USE_THREAD)
find_package(Threads REQUIRED)

# Eigen (header-only): the sparse LU and QR factorizations of nlpsens.hpp.  No version in the request: Eigen's
# package files accept only the SAME major version; CRONOS builds with Eigen 3.4 and 5.0.
find_package(Eigen3 CONFIG REQUIRED)
if(Eigen3_VERSION VERSION_LESS 3.3)
  message(FATAL_ERROR "Eigen ${Eigen3_VERSION} found; CANON needs Eigen 3.3 or later")
endif()
message(STATUS "Eigen: ${Eigen3_VERSION}")

# Block decompositions of ffblock.hpp (CRONOS): HSL MC13, MC21 and MC33 (Fortran 77) with CANON_WITH_HSL -- HSL_ROOT
# (cache or environment variable) is searched first, a library not found is assumed to be on the linker path --
# otherwise SuiteSparse BTF.  SuiteSparse >= 7 installs one CMake package per library; older releases are found by a
# library and header search (SUITESPARSE_ROOT).
set(CANON_BLOCK_LIBRARIES "")
set(CANON_BLOCK_INCLUDE_DIRS "")
if(CANON_WITH_HSL)
  message(STATUS "HSL (CANON_WITH_HSL=ON): MC13/MC21/MC33 for ffblock.hpp")
  set(HSL_ROOT
      "$ENV{HSL_ROOT}"
      CACHE PATH "Optional HSL installation prefix (MC13, MC21, MC33)")
  foreach(_mc mc13 mc21 mc33)
    string(TOUPPER ${_mc} _MC)
    find_library(LIB_${_MC} NAMES ${_mc} HINTS "${HSL_ROOT}/lib" "${HSL_ROOT}/lib64")
    if(LIB_${_MC})
      message(STATUS "  Found ${_MC}: ${LIB_${_MC}}")
      list(APPEND CANON_BLOCK_LIBRARIES ${LIB_${_MC}})
    else()
      message(STATUS "  ${_MC} not found via find_library, assuming '${_mc}' is in linker path")
      list(APPEND CANON_BLOCK_LIBRARIES ${_mc})
    endif()
  endforeach()
  canon_fortran_runtime(_hsl_fortran)
  list(APPEND CANON_BLOCK_LIBRARIES ${_hsl_fortran})
else()
  set(SUITESPARSE_ROOT
      "$ENV{SUITESPARSE_ROOT}"
      CACHE PATH "Optional SuiteSparse installation prefix")
  find_package(BTF CONFIG QUIET HINTS "${SUITESPARSE_ROOT}")
  if(TARGET SuiteSparse::BTF)
    set(CANON_BLOCK_LIBRARIES SuiteSparse::BTF)
    message(STATUS "SuiteSparse BTF: CMake package (SuiteSparse::BTF)")
  elseif(TARGET SuiteSparse::BTF_static)
    set(CANON_BLOCK_LIBRARIES SuiteSparse::BTF_static)
    message(STATUS "SuiteSparse BTF: CMake package (SuiteSparse::BTF_static)")
  else()
    find_path(BTF_INCLUDE_DIR btf.h HINTS "${SUITESPARSE_ROOT}/include" PATH_SUFFIXES suitesparse)
    find_library(BTF_LIBRARY NAMES btf HINTS "${SUITESPARSE_ROOT}/lib" "${SUITESPARSE_ROOT}/lib64")
    find_library(SUITESPARSECONFIG_LIBRARY NAMES suitesparseconfig HINTS "${SUITESPARSE_ROOT}/lib" "${SUITESPARSE_ROOT}/lib64")
    if(NOT BTF_INCLUDE_DIR OR NOT BTF_LIBRARY)
      message(FATAL_ERROR "SuiteSparse BTF (btf.h, libbtf) not found -- set SUITESPARSE_ROOT, or pass "
                          "-DCANON_WITH_HSL=ON to use the HSL routines instead")
    endif()
    set(CANON_BLOCK_LIBRARIES "${BTF_LIBRARY}")
    if(SUITESPARSECONFIG_LIBRARY)
      list(APPEND CANON_BLOCK_LIBRARIES "${SUITESPARSECONFIG_LIBRARY}")
    endif()
    set(CANON_BLOCK_INCLUDE_DIRS "${BTF_INCLUDE_DIR}")
    message(STATUS "SuiteSparse BTF: library search (${BTF_LIBRARY})")
  endif()
endif()

# Interval Library Configuration (as MC++)
message(STATUS "--------------------------------------------------------")
message(STATUS "Active Interval Library Backend: ${MC_INTERVAL_LIBRARY}")
message(STATUS "--------------------------------------------------------")

set(INTERVAL_LIBRARIES "")
set(INTERVAL_INCLUDE_DIRS "")
set(INTERVAL_DEFINITIONS "")
set(INTERVAL_COMPILE_OPTIONS "")

if(MC_INTERVAL_LIBRARY STREQUAL "BOOST")
  list(APPEND INTERVAL_DEFINITIONS MC__USE_BOOST)
elseif(MC_INTERVAL_LIBRARY STREQUAL "PROFIL")
  if(NOT DEFINED PROFIL_HOME)
    if(DEFINED ENV{PROFIL_HOME})
      set(PROFIL_HOME $ENV{PROFIL_HOME})
    else()
      message(
        FATAL_ERROR
          "PROFIL_HOME not set. Please set PROFIL_HOME environment variable or cmake variable."
      )
    endif()
  endif()
  list(APPEND INTERVAL_INCLUDE_DIRS ${PROFIL_HOME}/include)
  list(
    APPEND
    INTERVAL_LIBRARIES
    -L${PROFIL_HOME}/lib
    ProfilPackages
    Profil
    Bias
    lr)
  list(APPEND INTERVAL_DEFINITIONS MC__USE_PROFIL)
elseif(MC_INTERVAL_LIBRARY STREQUAL "FILIB")
  if(NOT DEFINED FILIB_HOME)
    if(DEFINED ENV{FILIB_HOME})
      set(FILIB_HOME $ENV{FILIB_HOME})
    else()
      message(
        FATAL_ERROR
          "FILIB_HOME not set. Please set FILIB_HOME environment variable or cmake variable."
      )
    endif()
  endif()
  list(APPEND INTERVAL_INCLUDE_DIRS ${FILIB_HOME}/include
       ${FILIB_HOME}/include/interval)
  list(APPEND INTERVAL_LIBRARIES -L${FILIB_HOME}/lib prim)
  list(APPEND INTERVAL_DEFINITIONS MC__USE_FILIB)
  list(APPEND INTERVAL_COMPILE_OPTIONS -frounding-math)
elseif(MC_INTERVAL_LIBRARY STREQUAL "NONVERIFIED")
  # No interval library
else()
  message(
    FATAL_ERROR
      "Invalid MC_INTERVAL_LIBRARY: ${MC_INTERVAL_LIBRARY}. Must be one of BOOST, PROFIL, FILIB, NONVERIFIED.")
endif()

# 6. Solvers and model readers
#
# Each component <NAME> ends with CANON_HAVE_<NAME> (ON/OFF), CANON_VERSION_<NAME>, CANON_WHERE_<NAME> (what was
# found) and CANON_NOTE_<NAME> (why it is off), which the table at the end of the configuration prints; the targets
# to link are collected in CANON_SOLVER_TARGETS and the definitions in CANON_SOLVER_DEFINITIONS.
set(CANON_SOLVER_TARGETS "")
set(CANON_SOLVER_DEFINITIONS "")

# canon_component_off(<NAME> <what> <hint>): the component was not found -- an error with ON, a note with AUTO
macro(canon_component_off name what hint)
  if(CANON_REQ_${name} STREQUAL "ON")
    message(FATAL_ERROR "CANON_WITH_${name}=ON, but ${what} was not found: ${hint}")
  endif()
  set(CANON_HAVE_${name} OFF)
  set(CANON_NOTE_${name} "not found: ${hint}")
endmacro()

# canon_find_solver(<NAME> <package> <imported target> <definition> <hint when not found>)
#
# A solver found through one of the modules of cmake/ (Find<package>.cmake).
macro(canon_find_solver name pkg target definition hint)
  set(CANON_HAVE_${name} OFF)
  set(CANON_VERSION_${name} "")
  set(CANON_WHERE_${name} "")
  set(CANON_NOTE_${name} "")
  if(CANON_REQ_${name} STREQUAL "OFF")
    set(CANON_NOTE_${name} "disabled (CANON_WITH_${name}=OFF)")
  else()
    find_package(${pkg} QUIET)
    if(${pkg}_FOUND)
      set(CANON_HAVE_${name} ON)
      set(CANON_VERSION_${name} "${${pkg}_VERSION}")
      list(APPEND CANON_SOLVER_TARGETS ${target})
      list(APPEND CANON_SOLVER_DEFINITIONS ${definition})
    else()
      set(_why "${hint}")
      if(${pkg}_REASON)   # set by the module when it knows why
        set(_why "${${pkg}_REASON}")
      endif()
      canon_component_off(${name} "${pkg}" "${_why}")
    endif()
  endif()
endmacro()

# -- MIP solvers
# Gurobi is called through its C API, loaded at run time (src/grbapi.hpp): nothing of Gurobi is needed to build, and
# it is compiled in unless CANON_WITH_GUROBI=OFF.  Its library (Gurobi 12 or later) is found when the first model is
# built -- from CANON_GUROBI_LIBRARY, GUROBI_HOME, the Python package gurobipy or the library search path -- and
# mc::MIPSLV::available(GUROBI) tells whether it was found and found a licence.  The table shows the library of
# GUROBI_HOME, if there is one, for information only.
set(CANON_HAVE_GUROBI OFF)
set(CANON_VERSION_GUROBI "")
set(CANON_WHERE_GUROBI "")
set(CANON_NOTE_GUROBI "")
if(CANON_REQ_GUROBI STREQUAL "OFF")
  set(CANON_NOTE_GUROBI "disabled (CANON_WITH_GUROBI=OFF)")
else()
  set(CANON_HAVE_GUROBI ON)
  list(APPEND CANON_SOLVER_DEFINITIONS CANON__USE_GUROBI)
  set(CANON_WHERE_GUROBI "loaded at run time")
  set(_grb_home "${GUROBI_HOME}")
  if(NOT _grb_home AND DEFINED ENV{GUROBI_HOME})
    set(_grb_home "$ENV{GUROBI_HOME}")
  endif()
  if(_grb_home)
    file(GLOB _grb_libs "${_grb_home}/lib/libgurobi[0-9]*.so" "${_grb_home}/lib/libgurobi[0-9]*.dylib"
                        "${_grb_home}/bin/gurobi[0-9]*.dll")
    if(_grb_libs)
      list(SORT _grb_libs COMPARE NATURAL ORDER DESCENDING)
      list(GET _grb_libs 0 _grb_lib)
      set(CANON_WHERE_GUROBI "loaded at run time; GUROBI_HOME holds ${_grb_lib}")
    endif()
  endif()
endif()
# CPLEX likewise is called through its C callable library, loaded at run time (src/cpxapi.hpp), and compiled in
# unless CANON_WITH_CPLEX=OFF.  Its library (CPLEX 20.1 or later) is found when the first model is built -- from
# CANON_CPLEX_LIBRARY, CPLEX_HOME, CPLEX_STUDIO_DIR<release>, the Python package cplex (Community Edition, limited to
# 1000 variables and constraints) or the library search path -- and mc::MIPSLV::available(CPLEX) tells whether it was
# found.  The table shows the library of CPLEX_HOME, if there is one, for information only.
set(CANON_HAVE_CPLEX OFF)
set(CANON_VERSION_CPLEX "")
set(CANON_WHERE_CPLEX "")
set(CANON_NOTE_CPLEX "")
if(CANON_REQ_CPLEX STREQUAL "OFF")
  set(CANON_NOTE_CPLEX "disabled (CANON_WITH_CPLEX=OFF)")
else()
  set(CANON_HAVE_CPLEX ON)
  list(APPEND CANON_SOLVER_DEFINITIONS CANON__USE_CPLEX)
  set(CANON_WHERE_CPLEX "loaded at run time")
  set(_cpx_home "${CPLEX_HOME}")
  if(NOT _cpx_home AND DEFINED ENV{CPLEX_HOME})
    set(_cpx_home "$ENV{CPLEX_HOME}")
  endif()
  if(_cpx_home)
    file(GLOB _cpx_libs "${_cpx_home}/cplex/bin/*/libcplex[0-9]*.so" "${_cpx_home}/cplex/bin/*/libcplex[0-9]*.dylib"
                        "${_cpx_home}/cplex/bin/*/cplex[0-9]*.dll" "${_cpx_home}/bin/*/libcplex[0-9]*.so"
                        "${_cpx_home}/bin/*/libcplex[0-9]*.dylib" "${_cpx_home}/bin/*/cplex[0-9]*.dll")
    if(_cpx_libs)
      list(SORT _cpx_libs COMPARE NATURAL ORDER DESCENDING)
      list(GET _cpx_libs 0 _cpx_lib)
      set(CANON_WHERE_CPLEX "loaded at run time; CPLEX_HOME holds ${_cpx_lib}")
    endif()
  endif()
endif()

# HiGHS installs a CMake package (highs-config.cmake, target highs::highs); a library and header search otherwise.
#
# A HiGHS built with GPU support (CUPDLP_GPU) exports a package that cannot be used as it is: highs::highs names
# highs::cudalin among its dependent libraries, whose link interface names the targets CUDA::cudart, CUDA::cublas and
# CUDA::cusparse, and highs-config.cmake does not look for the CUDA toolkit that defines them -- CMake then stops
# when it generates the build files.  CANON needs none of that to link a SHARED libhighs, whose own dependencies are
# the business of the loader: the library, include directories and compile options are taken from highs::highs, and
# the target itself is left alone (as the Make setup does, which links -lhighs).  A STATIC libhighs needs those
# libraries on the link line, and the CUDA toolkit is then looked for.
#
# canon_unresolved_targets(<target> <out var>): the names of the form A::B that are not targets, among the libraries
# that <target> links or depends on, recursively
function(canon_unresolved_targets target outvar)
  set(_todo ${target})
  set(_seen "")
  set(_missing "")
  while(_todo)
    list(POP_FRONT _todo _t)
    if(_t IN_LIST _seen)
      continue()
    endif()
    list(APPEND _seen ${_t})
    set(_props INTERFACE_LINK_LIBRARIES IMPORTED_LINK_DEPENDENT_LIBRARIES)
    get_target_property(_cfgs ${_t} IMPORTED_CONFIGURATIONS)
    if(_cfgs)
      foreach(_c IN LISTS _cfgs)
        list(APPEND _props IMPORTED_LINK_DEPENDENT_LIBRARIES_${_c} IMPORTED_LINK_INTERFACE_LIBRARIES_${_c})
      endforeach()
    endif()
    foreach(_p IN LISTS _props)
      get_target_property(_libs ${_t} ${_p})
      if(NOT _libs)
        continue()
      endif()
      foreach(_l IN LISTS _libs)
        string(REGEX REPLACE "^\\$<LINK_ONLY:(.*)>$" "\\1" _l "${_l}")
        if(TARGET "${_l}")
          list(APPEND _todo "${_l}")
        elseif(_l MATCHES "^[A-Za-z0-9_.+-]+::[A-Za-z0-9_.+:-]+$")
          list(APPEND _missing "${_l}")
        endif()
      endforeach()
    endforeach()
  endwhile()
  if(_missing)
    list(REMOVE_DUPLICATES _missing)
  endif()
  set(${outvar} "${_missing}" PARENT_SCOPE)
endfunction()
# canon_imported_location(<target> <out var>): the library file of an imported target
function(canon_imported_location target outvar)
  get_target_property(_loc ${target} IMPORTED_LOCATION)
  if(NOT _loc)
    get_target_property(_cfgs ${target} IMPORTED_CONFIGURATIONS)
    foreach(_c RELEASE ${_cfgs})
      get_target_property(_loc ${target} IMPORTED_LOCATION_${_c})
      if(_loc)
        break()
      endif()
    endforeach()
  endif()
  if(NOT _loc)
    set(_loc "")
  endif()
  set(${outvar} "${_loc}" PARENT_SCOPE)
endfunction()

set(CANON_HAVE_HIGHS OFF)
set(CANON_VERSION_HIGHS "")
set(CANON_WHERE_HIGHS "")
set(CANON_NOTE_HIGHS "")
if(CANON_REQ_HIGHS STREQUAL "OFF")
  set(CANON_NOTE_HIGHS "disabled (CANON_WITH_HIGHS=OFF)")
else()
  canon_home(HIGHS_HOME "HiGHS installation prefix (holding include/highs/Highs.h and lib/)")
  find_package(highs CONFIG QUIET HINTS "${HIGHS_HOME}")
  set(_highs_why "set HIGHS_HOME to the HiGHS installation prefix")
  if(TARGET highs::highs)
    canon_unresolved_targets(highs::highs _highs_missing)
    canon_imported_location(highs::highs _highs_lib)
    get_target_property(_highs_type highs::highs TYPE)
    if(_highs_missing AND NOT _highs_type STREQUAL "SHARED_LIBRARY" AND "${_highs_missing}" MATCHES "CUDA::")
      # static libhighs with GPU support: its CUDA libraries go on the link line
      find_package(CUDAToolkit QUIET)
      canon_unresolved_targets(highs::highs _highs_missing)
    endif()
    string(REPLACE ";" ", " _highs_missing_txt "${_highs_missing}")
    if(NOT _highs_missing)
      set(CANON_HAVE_HIGHS ON)
      set(CANON_WHERE_HIGHS "${highs_DIR}")
      list(APPEND CANON_SOLVER_TARGETS highs::highs)
    elseif(_highs_type STREQUAL "SHARED_LIBRARY" AND _highs_lib)
      message(STATUS "HiGHS: the package of ${highs_DIR} refers to targets that are not defined (${_highs_missing_txt}) -- "
                     "a HiGHS built with GPU support; linking ${_highs_lib} itself")
      add_library(canon_highs INTERFACE IMPORTED)
      set_target_properties(canon_highs PROPERTIES INTERFACE_LINK_LIBRARIES "${_highs_lib}")
      foreach(_p INTERFACE_INCLUDE_DIRECTORIES INTERFACE_COMPILE_OPTIONS INTERFACE_COMPILE_DEFINITIONS)
        get_target_property(_v highs::highs ${_p})
        if(_v)
          set_property(TARGET canon_highs PROPERTY ${_p} "${_v}")
        endif()
      endforeach()
      set(CANON_HAVE_HIGHS ON)
      set(CANON_WHERE_HIGHS "${_highs_lib} (GPU build: ${_highs_missing_txt} left to the loader)")
      list(APPEND CANON_SOLVER_TARGETS canon_highs)
    else()
      set(_highs_why "the HiGHS package of ${highs_DIR} is a static library that needs ${_highs_missing_txt}: make the CUDA toolkit visible to CMake (CUDAToolkit_ROOT), or build HiGHS without GPU support")
    endif()
    if(CANON_HAVE_HIGHS)
      set(CANON_VERSION_HIGHS "${highs_VERSION}")
    endif()
  else()
    find_path(HIGHS_INCLUDE_DIR Highs.h HINTS "${HIGHS_HOME}/include" PATH_SUFFIXES highs)
    find_library(HIGHS_LIBRARY NAMES highs HINTS "${HIGHS_HOME}/lib" "${HIGHS_HOME}/lib64")
    if(HIGHS_INCLUDE_DIR AND HIGHS_LIBRARY)
      add_library(canon_highs INTERFACE IMPORTED)
      set_target_properties(canon_highs PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES "${HIGHS_INCLUDE_DIR}"
        INTERFACE_LINK_LIBRARIES "${HIGHS_LIBRARY}")
      set(CANON_HAVE_HIGHS ON)
      set(CANON_WHERE_HIGHS "${HIGHS_LIBRARY}")
      list(APPEND CANON_SOLVER_TARGETS canon_highs)
    endif()
  endif()
  if(CANON_HAVE_HIGHS)
    list(APPEND CANON_SOLVER_DEFINITIONS CANON__USE_HIGHS)
  else()
    canon_component_off(HIGHS "HiGHS" "${_highs_why}")
  endif()
endif()

# -- NLP solvers
canon_find_solver(IPOPT IPOPT IPOPT::IPOPT CANON__USE_IPOPT
                  "set IPOPT_HOME to the Ipopt installation prefix, or make ipopt.pc visible to pkg-config")
if(CANON_HAVE_IPOPT)
  set(CANON_WHERE_IPOPT "${IPOPT_LIBRARY}")
endif()
canon_find_solver(SNOPT SNOPT SNOPT::SNOPT CANON__USE_SNOPT
                  "set SNOPT_HOME to the SNOPT installation prefix")
if(CANON_HAVE_SNOPT)
  set(CANON_WHERE_SNOPT "${SNOPT_CPP_LIBRARY}")
endif()
# SLSQP: a library with the C binding of its reverse-communication routine (slsqp_c.F90), or the sources of
# extern/slsqp -- SLSQP 1.6.2 with that binding -- compiled into a static library when a Fortran compiler is at hand.
# The library of SLSQP_HOME comes first when SLSQP_HOME is given; otherwise the sources, then a library on the
# default search path.  CANON_SLSQP_VENDORED=ON takes the sources regardless.
option(CANON_SLSQP_VENDORED "Build SLSQP from extern/slsqp even when SLSQP_HOME holds a library" OFF)
set(CANON_HAVE_SLSQP OFF)
set(CANON_VERSION_SLSQP "")
set(CANON_WHERE_SLSQP "")
set(CANON_NOTE_SLSQP "")
if(CANON_REQ_SLSQP STREQUAL "OFF")
  set(CANON_NOTE_SLSQP "disabled (CANON_WITH_SLSQP=OFF)")
else()
  canon_home(SLSQP_HOME "SLSQP installation prefix (holding lib/libslsqp)")
  set(_slsqp_dir "${CMAKE_CURRENT_SOURCE_DIR}/extern/slsqp")
  set(_slsqp_why "")
  # 1. the library of SLSQP_HOME
  if(SLSQP_HOME AND NOT CANON_SLSQP_VENDORED)
    find_package(SLSQP QUIET)
    if(SLSQP_FOUND)
      set(CANON_HAVE_SLSQP ON)
      set(CANON_WHERE_SLSQP "${SLSQP_LIBRARY}")
    elseif(SLSQP_REASON)
      set(_slsqp_why "${SLSQP_REASON}")
      message(STATUS "SLSQP: ${SLSQP_REASON}")
    else()
      message(STATUS "SLSQP: no library found in SLSQP_HOME=${SLSQP_HOME}")
    endif()
  endif()
  # 2. the sources of extern/slsqp
  if(NOT CANON_HAVE_SLSQP AND EXISTS "${_slsqp_dir}/src/slsqp_c.F90")
    include(CheckLanguage)
    check_language(Fortran)
    if(CMAKE_Fortran_COMPILER)
      enable_language(Fortran)
      add_library(canon_slsqp STATIC
                  "${_slsqp_dir}/src/slsqp_kinds.F90"
                  "${_slsqp_dir}/src/slsqp_support.F90"
                  "${_slsqp_dir}/src/bvls_module.f90"
                  "${_slsqp_dir}/src/slsqp_core.f90"
                  "${_slsqp_dir}/src/slsqp_c.F90")
      set_target_properties(canon_slsqp PROPERTIES
                            Fortran_MODULE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/slsqp_mod"
                            POSITION_INDEPENDENT_CODE ON)
      # Separate SLSQP states are driven from separate threads (multistart, branch-and-bound): the local arrays must
      # not be in static storage, where gfortran and the Intel compilers put the large ones by default
      if(CMAKE_Fortran_COMPILER_ID STREQUAL "GNU")
        target_compile_options(canon_slsqp PRIVATE -frecursive)
      elseif(CMAKE_Fortran_COMPILER_ID MATCHES "^Intel")
        if(WIN32)
          target_compile_options(canon_slsqp PRIVATE /recursive)
        else()
          target_compile_options(canon_slsqp PRIVATE -recursive)
        endif()
      endif()
      add_library(SLSQP::SLSQP ALIAS canon_slsqp)
      set(CANON_HAVE_SLSQP ON)
      set(CANON_VERSION_SLSQP "1.6.2")
      set(CANON_WHERE_SLSQP "built from extern/slsqp (${CMAKE_Fortran_COMPILER_ID} Fortran ${CMAKE_Fortran_COMPILER_VERSION})")
    else()
      set(_slsqp_why "no Fortran compiler to build extern/slsqp, and no library with the C binding: install gfortran, or set SLSQP_HOME")
    endif()
  endif()
  # 3. a library on the default search path
  if(NOT CANON_HAVE_SLSQP AND NOT SLSQP_HOME AND NOT CANON_SLSQP_VENDORED)
    find_package(SLSQP QUIET)
    if(SLSQP_FOUND)
      set(CANON_HAVE_SLSQP ON)
      set(CANON_WHERE_SLSQP "${SLSQP_LIBRARY}")
    endif()
  endif()
  if(CANON_HAVE_SLSQP)
    list(APPEND CANON_SOLVER_TARGETS SLSQP::SLSQP)
    list(APPEND CANON_SOLVER_DEFINITIONS CANON__USE_SLSQP)
  else()
    if(NOT _slsqp_why)
      set(_slsqp_why "set SLSQP_HOME to an SLSQP library built with the C binding, or restore extern/slsqp")
    endif()
    canon_component_off(SLSQP "SLSQP" "${_slsqp_why}")
    set(CANON_NOTE_SLSQP "${_slsqp_why}")
  endif()
endif()
# LibTorch: NOT in CANON_SOLVER_TARGETS / CANON_SOLVER_DEFINITIONS, so neither canon::headers nor the canon module link
# it -- the module includes none of the headers of MC++ that depend on Torch (ann.hpp, annfit.hpp, netio.hpp), and
# mc::NLPSLV_TORCH runs the port of extern/torch.  The target canon_torch (LibTorch and MC__USE_TORCH) is linked by
# check_TORCH_OPTIM and the drivers of CANON_DRIVERS (section 12).
set(CANON_HAVE_TORCH OFF)
set(CANON_VERSION_TORCH "")
set(CANON_WHERE_TORCH "")
set(CANON_NOTE_TORCH "")
if(CANON_REQ_TORCH STREQUAL "OFF")
  set(CANON_NOTE_TORCH "disabled (CANON_WITH_TORCH=OFF)")
else()
  find_package(TORCHCPU QUIET)
  if(TORCHCPU_FOUND)
    set(CANON_HAVE_TORCH ON)
    set(CANON_VERSION_TORCH "${TORCHCPU_VERSION}")
    set(CANON_WHERE_TORCH "${TORCHCPU_LIBRARY}")
    add_library(canon_torch INTERFACE)
    target_link_libraries(canon_torch INTERFACE TORCHCPU::torch)
    target_compile_definitions(canon_torch INTERFACE MC__USE_TORCH)
  else()
    set(_why "set TORCH_PYTHON_PREFIX or LIBTORCH_HOME, or install torch in the Python environment")
    if(TORCHCPU_REASON)
      set(_why "${TORCHCPU_REASON}")
    endif()
    canon_component_off(TORCH "TORCHCPU" "${_why}")
  endif()
endif()

# -- Model readers
canon_find_solver(MP AMPLMP AMPLMP::mp CANON__WITH_MP
                  "set AMPLMP_HOME to the AMPL MP installation prefix")
if(CANON_HAVE_MP)
  set(CANON_WHERE_MP "${AMPLMP_LIBRARY}")
endif()

# .mod files: read by the AMPL executable at RUN time, which writes the .nl file that MP reads -- nothing more to
# compile or link.  The executable is the environment variable AMPL_EXE at run time, else the one compiled in
# (CANON_AMPL_EXECUTABLE: by default the ampl found now, from AMPL_HOME or the PATH), else ampl from the PATH.
set(CANON_HAVE_AMPL OFF)
set(CANON_VERSION_AMPL "")
set(CANON_WHERE_AMPL "")
set(CANON_NOTE_AMPL "")
if(CANON_REQ_AMPL STREQUAL "OFF")
  set(CANON_NOTE_AMPL "disabled (CANON_WITH_AMPL=OFF)")
elseif(NOT CANON_HAVE_MP)
  canon_component_off(AMPL "the AMPL MP library" "the reader of .mod files needs CANON_WITH_MP")
else()
  canon_home(AMPL_HOME "AMPL directory (holding the ampl executable)")
  if(NOT DEFINED CANON_AMPL_EXECUTABLE)
    find_program(CANON_AMPL_FOUND NAMES ampl HINTS "${AMPL_HOME}")
    mark_as_advanced(CANON_AMPL_FOUND)
    set(_canon_ampl "")
    if(CANON_AMPL_FOUND)
      set(_canon_ampl "${CANON_AMPL_FOUND}")
    endif()
    set(CANON_AMPL_EXECUTABLE "${_canon_ampl}" CACHE STRING
        "AMPL executable compiled in (empty: ampl from the PATH at run time); AMPL_EXE overrides it at run time")
  endif()
  set(CANON_HAVE_AMPL ON)
  if(CANON_AMPL_EXECUTABLE)
    list(APPEND CANON_SOLVER_DEFINITIONS "CANON__WITH_AMPL=\"${CANON_AMPL_EXECUTABLE}\"")
    set(CANON_WHERE_AMPL "${CANON_AMPL_EXECUTABLE}")
  else()
    list(APPEND CANON_SOLVER_DEFINITIONS CANON__WITH_AMPL)
    set(CANON_WHERE_AMPL "ampl of AMPL_EXE, ampl_module_base or the PATH, at run time")
  endif()
endif()

# .gms files: read by the GAMS executable at RUN time (solver CONVERT), then through the GAMS C API -- the four
# files gmomcc.c, gevmcc.c, optcc.c and palmcc.c of the GAMS distribution (apifiles/C/api, MIT licence), compiled
# into CANON, which load the GAMS libraries at run time from the directory of the gams executable.
# CANON_GAMS_API_DIR is the directory holding them (default: under GAMS_HOME, or under the directory of the gams
# found in the PATH, or else the copy in extern/gams-api: the reader is then compiled without a GAMS installation);
# CANON_GAMS_SYSDIR the GAMS system directory compiled in (default: that of the GAMS installation found; empty: the
# gams of the Python package gamspy_base, or of the PATH, at run time).  GAMS_EXE overrides it at run time.
set(CANON_HAVE_GAMS OFF)
set(CANON_VERSION_GAMS "")
set(CANON_WHERE_GAMS "")
set(CANON_NOTE_GAMS "")
set(CANON_GAMS_API_SOURCES "")
if(CANON_REQ_GAMS STREQUAL "OFF")
  set(CANON_NOTE_GAMS "disabled (CANON_WITH_GAMS=OFF)")
else()
  canon_home(GAMS_HOME "GAMS system directory (holding the gams executable and apifiles/)")
  set(_gams_home "${GAMS_HOME}")
  if(NOT _gams_home)
    find_program(CANON_GAMS_FOUND NAMES gams)
    mark_as_advanced(CANON_GAMS_FOUND)
    if(CANON_GAMS_FOUND)
      get_filename_component(_canon_gams "${CANON_GAMS_FOUND}" REALPATH)
      get_filename_component(_gams_home "${_canon_gams}" DIRECTORY)
    endif()
  endif()
  if(NOT CANON_GAMS_API_DIR)   # unset, or left empty by an earlier configuration that found none
    set(_api "")
    if(_gams_home AND EXISTS "${_gams_home}/apifiles/C/api/gmomcc.c")
      set(_api "${_gams_home}/apifiles/C/api")
    elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/extern/gams-api/gmomcc.c")
      set(_api "${CMAKE_CURRENT_SOURCE_DIR}/extern/gams-api")   # vendored (MIT): no GAMS installation needed
    endif()
    set(CANON_GAMS_API_DIR "${_api}" CACHE PATH "Directory holding the GAMS C API files (gmomcc.c, gmomcc.h, ...)" FORCE)
  endif()
  if(NOT DEFINED CANON_GAMS_SYSDIR)
    set(CANON_GAMS_SYSDIR "${_gams_home}" CACHE STRING
        "GAMS system directory compiled in (empty: gams from the PATH at run time); GAMS_EXE overrides it at run time")
  endif()
  set(_gams_missing "")
  foreach(_f gmomcc.c gevmcc.c optcc.c palmcc.c gmomcc.h gevmcc.h palmcc.h)
    if(NOT CANON_GAMS_API_DIR OR NOT EXISTS "${CANON_GAMS_API_DIR}/${_f}")
      list(APPEND _gams_missing ${_f})
    endif()
  endforeach()
  if(_gams_missing)
    if(CANON_GAMS_API_DIR)
      string(REPLACE ";" " " _gams_missing "${_gams_missing}")
      message(STATUS "GAMS C API: ${_gams_missing} not in ${CANON_GAMS_API_DIR}")
    endif()
    canon_component_off(GAMS "the GAMS C API"
      "set GAMS_HOME to the GAMS system directory, or CANON_GAMS_API_DIR to the directory of its C API files (apifiles/C/api)")
  else()
    set(CANON_HAVE_GAMS ON)
    foreach(_f gmomcc.c gevmcc.c optcc.c palmcc.c)
      list(APPEND CANON_GAMS_API_SOURCES "${CANON_GAMS_API_DIR}/${_f}")
    endforeach()
    if(CANON_GAMS_SYSDIR)
      list(APPEND CANON_SOLVER_DEFINITIONS "CANON__WITH_GAMS=\"${CANON_GAMS_SYSDIR}\"")
      set(CANON_WHERE_GAMS "${CANON_GAMS_SYSDIR} (API files: ${CANON_GAMS_API_DIR})")
    else()
      list(APPEND CANON_SOLVER_DEFINITIONS CANON__WITH_GAMS)
      set(CANON_WHERE_GAMS "gams of GAMS_EXE, gamspy_base or the PATH, at run time (API files: ${CANON_GAMS_API_DIR})")
    endif()
  endif()
endif()

if(CANON_WITH_SOBOL)
  list(APPEND CANON_SOLVER_DEFINITIONS CANON__USE_SOBOL)
endif()

# 7. CANON Library (Interface)
#
# The Python module is named 'canon', so the header-only library target is canon_headers (alias canon::headers):
# link it to build a driver against CANON.
add_library(canon_headers INTERFACE)
add_library(canon::headers ALIAS canon_headers)

# CANON's own headers first, then MC++'s, then CRONOS's (ffblock.hpp)
target_include_directories(
  canon_headers
  INTERFACE $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/extern/torch>
            $<INSTALL_INTERFACE:include>
            ${MCPP_INCLUDE_DIRS}
            ${CRONOS_INCLUDE_DIRS}
            ${Boost_INCLUDE_DIRS}
            ${ARMADILLO_INCLUDE_DIRS}
            ${INTERVAL_INCLUDE_DIRS}
            ${CANON_BLOCK_INCLUDE_DIRS})

# Compile definitions: MC++'s, CRONOS's, then the solvers and readers
target_compile_definitions(
  canon_headers INTERFACE MC__USE_THREAD MC__USE_ARMADILLO ${INTERVAL_DEFINITIONS} ${CANON_SOLVER_DEFINITIONS})
if(NOT CANON_ARMA_WRAPPER)
  target_compile_definitions(
    canon_headers INTERFACE ARMA_DONT_USE_WRAPPER ARMA_USE_LAPACK ARMA_USE_BLAS ARMA_DONT_USE_ARPACK)
endif()
if(CANON_WITH_HSL)
  target_compile_definitions(canon_headers INTERFACE CRONOS__WITH_HSL)
endif()

# Match the classical Make warning flags and add backend-specific compile options such as -frounding-math only
# when required, e.g. with FILIB.
if(WIN32)
  # windows.h (included by the run-time loaders of Gurobi and CPLEX) defines min and max as macros unless NOMINMAX,
  # which breaks std::min, std::numeric_limits<T>::max and the headers of HiGHS
  target_compile_definitions(canon_headers INTERFACE NOMINMAX)
endif()
if(MSVC)
  # /bigobj: the template-heavy translation units exceed the default COFF section limit (MSVC and ClangCL accept it);
  # _CRT_SECURE_NO_WARNINGS: std::getenv is standard C++, not to be replaced by _dupenv_s
  target_compile_options(canon_headers INTERFACE ${INTERVAL_COMPILE_OPTIONS} /bigobj)
  target_compile_definitions(canon_headers INTERFACE _CRT_SECURE_NO_WARNINGS)
else()
  target_compile_options(
    canon_headers
    INTERFACE -Wall
              -Wno-misleading-indentation
              -Wno-unknown-pragmas
              -Wno-parentheses
              -Wno-unused-result
              -Wno-return-type
              ${INTERVAL_COMPILE_OPTIONS})
endif()

# The GAMS C API files, compiled once into a static library that every binary linking canon_headers gets
if(CANON_HAVE_GAMS)
  add_library(canon_gamsapi STATIC ${CANON_GAMS_API_SOURCES})
  target_include_directories(canon_gamsapi PUBLIC "${CANON_GAMS_API_DIR}")
  target_link_libraries(canon_gamsapi PUBLIC Threads::Threads ${CMAKE_DL_LIBS})
  if(MSVC)
    target_compile_options(canon_gamsapi PRIVATE /w)   # third-party sources
  else()
    target_compile_options(canon_gamsapi PRIVATE -w)   # third-party sources
  endif()
  target_link_libraries(canon_headers INTERFACE canon_gamsapi)
endif()

# Link libraries: the solvers and readers first, then what they and the headers use
target_link_libraries(
  canon_headers
  INTERFACE ${CANON_SOLVER_TARGETS}
            Boost::program_options
            Eigen3::Eigen
            ${CANON_BLOCK_LIBRARIES}
            ${LAPACK_LIBRARIES}
            ${BLAS_LIBRARIES}
            ${INTERVAL_LIBRARIES}
            Threads::Threads
            ${CMAKE_DL_LIBS})
if(CANON_ARMA_WRAPPER)
  target_link_libraries(canon_headers INTERFACE ${ARMADILLO_LIBRARIES})
endif()

# What this build holds: CANON_MIP_SOLVERS and CANON_NLP_SOLVERS, the names mc::MIPSLV and mc::NLPSLV go by
set(CANON_MIP_SOLVERS "")
foreach(_s GUROBI CPLEX HIGHS)
  if(CANON_HAVE_${_s})
    list(APPEND CANON_MIP_SOLVERS ${_s})
  endif()
endforeach()
set(CANON_NLP_SOLVERS "")
foreach(_s SNOPT IPOPT SLSQP)
  if(CANON_HAVE_${_s})
    list(APPEND CANON_NLP_SOLVERS ${_s})
  endif()
endforeach()
list(APPEND CANON_NLP_SOLVERS TORCH)             # extern/torch: always
set(_canon_nlp_constrained ${CANON_NLP_SOLVERS})
list(REMOVE_ITEM _canon_nlp_constrained TORCH)   # bound constraints only
if(CANON_REQUIRE_SOLVERS)
  if(NOT CANON_MIP_SOLVERS)
    message(FATAL_ERROR
      "No MIP solver found (Gurobi, CPLEX, HiGHS): the relaxations of CANON need one.  Gurobi and CPLEX are disabled: "
      "leave CANON_WITH_GUROBI or CANON_WITH_CPLEX on, or set HIGHS_HOME -- or pass -DCANON_REQUIRE_SOLVERS=OFF to "
      "build without (see the table of -DCANON_WITH_* options).")
  endif()
  if(NOT _canon_nlp_constrained)
    message(FATAL_ERROR
      "No NLP solver found (Ipopt, SNOPT, SLSQP): the local searches of CANON need one.  Set IPOPT_HOME, SNOPT_HOME or "
      "SLSQP_HOME -- or pass -DCANON_REQUIRE_SOLVERS=OFF to build without (see the table of -DCANON_WITH_* options).")
  endif()
endif()

# The checks (`make check`, CTest) run the local searches with the default linear solver of mc::NLPSLV_IPOPT -- the
# first available of MA57, MA27 and MUMPS -- unless CANON_CHECK_IPOPT_LINMETH names one in particular.  It is passed
# to the checks that take it.
set(CANON_CHECK_IPOPT_LINMETH "" CACHE STRING
    "Linear solver of Ipopt in the checks: MA27, MA57, MA77, MA86, MA97, PARDISO, WSMP, MUMPS, PARDISOMKL, SPRAL (empty: the default)")
set_property(CACHE CANON_CHECK_IPOPT_LINMETH PROPERTY STRINGS "" MA27 MA57 MA77 MA86 MA97 PARDISO WSMP MUMPS PARDISOMKL SPRAL)
set(_canon_linmeth "")
if(CANON_HAVE_IPOPT AND CANON_CHECK_IPOPT_LINMETH)
  set(_canon_linmeth "${CANON_CHECK_IPOPT_LINMETH}")
endif()
set(_canon_linmeth_pychecks check_NLPSLV.py check_FFNLPSLV.py check_MINLPSLV.py check_MINLGO.py)
set(_canon_linmeth_checks check_NLPSLV check_FFNLPSLV check_MINLPSLV check_MINLGO)

# 8. Python Library
if(ENABLE_PYTHON)
  set(CANON_PY_SOURCES
      src/interface/base.cpp
      src/interface/reader.cpp
      src/interface/mipslv.cpp
      src/interface/nlpslv.cpp
      src/interface/ffnlpslv.cpp
      src/interface/minlpslv.cpp
      src/interface/squadopt.cpp
      src/interface/selim.cpp
      src/interface/sred.cpp
      src/interface/minlpref.cpp
      src/interface/minlpbnd.cpp
      src/interface/minlgo.cpp
      src/interface/minlcp.cpp
      src/interface/canon.cpp)

  # pybind11_add_module turns link-time optimization on unless CMAKE_INTERPROCEDURAL_OPTIMIZATION is set: the
  # binders are large template instantiations, and their LTO link takes long and much memory (CANON_LTO)
  if(NOT DEFINED CMAKE_INTERPROCEDURAL_OPTIMIZATION)
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION ${CANON_LTO})
  endif()
  pybind11_add_module(canon ${CANON_PY_SOURCES})
  target_compile_definitions(canon PRIVATE CANON_VERSION="${PROJECT_VERSION}")
  if(_canon_mcpp_version)
    target_compile_definitions(canon PRIVATE CANON_MCPP_VERSION="${_canon_mcpp_version}")
  endif()
  if(_canon_cronos_version)
    target_compile_definitions(canon PRIVATE CANON_CRONOS_VERSION="${_canon_cronos_version}")
  endif()

  # Keep the vendored pybind11 include directory ahead of any other
  if(CANON_VENDORED_PYBIND11)
    target_include_directories(canon BEFORE PRIVATE "${CANON_VENDORED_PYBIND11}")
  endif()
  target_link_libraries(canon PRIVATE canon_headers)

  # Type stub: auto-generated at build time, as for pymcpp and cronos.  pybind11-stubgen IMPORTS the freshly-built
  # module, which imports pymcpp (FFVar, FFGraph, ... are pymcpp's types), so both pybind11-stubgen and pymcpp must be
  # importable by the build interpreter; PYMCPP_DIR is the directory holding the pymcpp module, if it is not on the
  # interpreter's path.  This step cannot run when cross-compiling: pass -DCANON_STUBS=OFF then.
  option(CANON_STUBS "Generate and install the .pyi type stub" ON)
  set(PYMCPP_DIR
      ""
      CACHE PATH "Directory holding the pymcpp module (for stub generation and the checks), if not on the Python path")

  # PYTHONPATH entries are joined with ";" on Windows and ":" elsewhere.
  if(WIN32)
    set(_stub_pathsep "$<SEMICOLON>")
    set(_probe_pathsep ";")
  else()
    set(_stub_pathsep ":")
    set(_probe_pathsep ":")
  endif()

  # CANON_STUBS records what the user ASKED for; probe the build interpreter at configure time and keep the
  # verdict apart, so a missing pybind11-stubgen or pymcpp does not fail the build after canon has linked.
  set(_canon_stubs_ok ${CANON_STUBS})
  if(CANON_STUBS)
    execute_process(
      COMMAND ${CMAKE_COMMAND} -E env "PYTHONPATH=${PYMCPP_DIR}${_probe_pathsep}$ENV{PYTHONPATH}"
              "${Python3_EXECUTABLE}" -c "import pybind11_stubgen, pymcpp"
      RESULT_VARIABLE _canon_stubgen_rc
      OUTPUT_QUIET ERROR_QUIET)
    if(NOT _canon_stubgen_rc EQUAL 0)
      set(_canon_stubs_ok OFF)
      message(WARNING
        "pybind11-stubgen and pymcpp are not both importable by ${Python3_EXECUTABLE} -- the canon.pyi type stub "
        "will not be generated or installed.  The extension module itself is unaffected.  To enable it:\n"
        "    pip install pybind11-stubgen\n"
        "    and set -DPYMCPP_DIR=<directory holding the pymcpp module> if pymcpp is not on the Python path.\n"
        "Pass -DCANON_STUBS=OFF to silence this warning.")
    endif()
  endif()

  # Windows, as in CRONOS: Python (>= 3.8) loads the DLLs of an extension module only from the directory of the
  # module, the system directories and directories registered explicitly -- not from the PATH.  So that the stub
  # generator (which imports the module just built) and the Python checks can load it, the DLLs of the dependencies
  # are copied next to the module in the BUILD directory, before the stub is generated.  They are not installed: in
  # a wheel, delvewheel bundles them.  The directories are bin/ and lib/ of HIGHS_HOME, IPOPT_HOME, SLSQP_HOME,
  # AMPLMP_HOME and SUITESPARSE_ROOT, those of the BLAS and LAPACK libraries, and CANON_RUNTIME_DLL_DIRS.
  if(WIN32)
    set(CANON_RUNTIME_DLL_DIRS "" CACHE STRING "Windows: more directories holding DLLs the canon module needs (;-list)")
    set(_dll_dirs ${CANON_RUNTIME_DLL_DIRS})
    foreach(_root HIGHS_HOME IPOPT_HOME SLSQP_HOME AMPLMP_HOME SUITESPARSE_ROOT)
      set(_r "${${_root}}")
      if(NOT _r)
        set(_r "$ENV{${_root}}")
      endif()
      if(_r)
        file(TO_CMAKE_PATH "${_r}" _r)
        list(APPEND _dll_dirs "${_r}/bin" "${_r}/lib")
      endif()
    endforeach()
    foreach(_lib ${BLAS_LIBRARIES} ${LAPACK_LIBRARIES})
      if(EXISTS "${_lib}")
        get_filename_component(_d "${_lib}" DIRECTORY)
        list(APPEND _dll_dirs "${_d}" "${_d}/bin" "${_d}/../bin")
      endif()
    endforeach()
    set(_canon_dlls "")
    foreach(_d ${_dll_dirs})
      if(IS_DIRECTORY "${_d}")
        file(GLOB _found "${_d}/*.dll")
        list(APPEND _canon_dlls ${_found})
      endif()
    endforeach()
    if(_canon_dlls)
      list(REMOVE_DUPLICATES _canon_dlls)
      list(LENGTH _canon_dlls _n)
      message(STATUS "Windows: ${_n} dependency DLL(s) to copy next to the module in the build directory")
      add_custom_command(
        TARGET canon
        POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different ${_canon_dlls} $<TARGET_FILE_DIR:canon>
        COMMENT "Copying dependency DLLs next to the canon module (Windows)"
        VERBATIM)
    endif()
  endif()

  if(_canon_stubs_ok)
    set(_stub_out ${CMAKE_CURRENT_BINARY_DIR}/stubs)
    add_custom_command(
      TARGET canon
      POST_BUILD
      COMMAND
        ${CMAKE_COMMAND} -E env
        "PYTHONPATH=$<TARGET_FILE_DIR:canon>${_stub_pathsep}${PYMCPP_DIR}${_stub_pathsep}$ENV{PYTHONPATH}"
        ${Python3_EXECUTABLE} -m pybind11_stubgen canon -o ${_stub_out}
      BYPRODUCTS ${_stub_out}/canon.pyi
      COMMENT "Generating canon.pyi type stub"
      VERBATIM)
  endif()
endif()

# 9. Command-line solver: canon <model file> [options], from src/minlgo.cpp.  The target is canon_exe -- canon is
# the Python module -- and the executable is <build>/bin/canon.
if(CANON_BUILD_EXECUTABLE)
  add_executable(canon_exe src/minlgo.cpp)
  set_target_properties(canon_exe PROPERTIES OUTPUT_NAME canon RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin")
  target_link_libraries(canon_exe PRIVATE canon_headers)
endif()

# Documentation (after CRONOS).  `doc` builds the Doxygen pages into <build>/doc/html; with Doxygen installed,
# `make check` fails on ANY Doxygen warning, and is skipped with a note otherwise.  Both run docs/doxygen/CANON.dox
# through a wrapper that only redirects the output and sets the warning handling, so the project's configuration stays
# the single source (`cd docs/doxygen && doxygen CANON.dox` writes docs/doxygen/html); Read the Docs runs it the same
# way (docs/conf.py) and publishes the pages at cpp/.  Without Graphviz's `dot`, `doc` leaves the diagrams out rather
# than failing on each (CMake 3.28 does not set DOXYGEN_DOT_FOUND: the component is tested through its target).
find_package(Doxygen QUIET OPTIONAL_COMPONENTS dot)
if(DOXYGEN_FOUND)
  set(_canon_dox_dir "${CMAKE_CURRENT_SOURCE_DIR}/docs/doxygen")
  set(_canon_dox_doc "${CMAKE_CURRENT_BINARY_DIR}/CANON-doc.dox")
  set(_canon_dox_chk "${CMAKE_CURRENT_BINARY_DIR}/CANON-check.dox")
  set(_canon_dox_doc_text
      "@INCLUDE = ${_canon_dox_dir}/CANON.dox\nOUTPUT_DIRECTORY = ${CMAKE_CURRENT_BINARY_DIR}/doc\n")
  if(NOT TARGET Doxygen::dot)
    string(APPEND _canon_dox_doc_text "HAVE_DOT = NO\n")
  endif()
  file(WRITE "${_canon_dox_doc}" "${_canon_dox_doc_text}")
  file(WRITE "${_canon_dox_chk}"
       "@INCLUDE = ${_canon_dox_dir}/CANON.dox\nOUTPUT_DIRECTORY = ${CMAKE_CURRENT_BINARY_DIR}/doc-check\n"
       "HAVE_DOT = NO\nQUIET = YES\nWARN_AS_ERROR = FAIL_ON_WARNINGS\n")
  add_custom_target(
    doc
    COMMAND ${DOXYGEN_EXECUTABLE} "${_canon_dox_doc}"
    COMMAND ${CMAKE_COMMAND} -E echo "C++ documentation: ${CMAKE_CURRENT_BINARY_DIR}/doc/html/index.html"
    WORKING_DIRECTORY ${_canon_dox_dir}
    COMMENT "Building the Doxygen documentation into ${CMAKE_CURRENT_BINARY_DIR}/doc"
    VERBATIM)
endif()

# 10. `make check` (or `cmake --build <dir> --target check`): checks the versions, the licence headers, the
# Doxygen pages (no warning) and the documentation of the environment variables, then the type stub, then runs the Python check scripts against the
# freshly built canon module, in order, stopping at the first failure (a script exits non-zero when one of its checks
# fails; 77 means that nothing could be tested in this build, and the script is reported as skipped).  The scripts
# that take a MIP solver are run once for each MIP solver compiled in.  The scripts put the directories of
# CANON_PYPATH -- the canon build directory, then PYMCPP_DIR -- first on the module search path, ahead of their own
# directory, where the canon and pymcpp modules of the Make setup may sit; each prints the modules it runs.
if(ENABLE_PYTHON)
  set(CANON_PYCHECK_DIR
      "${CMAKE_CURRENT_SOURCE_DIR}/src/interface"
      CACHE PATH "Directory holding the Python check scripts (check_*.py)")
  # scripts run once: they go through the solvers compiled in themselves
  set(CANON_PYCHECKS check_READER.py check_MIPSLV.py check_NLPSLV.py check_FFNLPSLV.py check_MINLPSLV.py check_SQUAD.py)
  # scripts taking a MIP solver: GUROBI, CPLEX or HIGHS
  set(CANON_PYCHECKS_MIP check_SELIM.py check_SRED.py check_MINLPREF.py check_MINLPBND.py check_MINLGO.py check_MINLCP.py)
  set(_check_cmds "")
  set(_check_missing "")
  # canon_add_pycheck(<script> [solver])
  macro(canon_add_pycheck chk)
    if(EXISTS "${CANON_PYCHECK_DIR}/${chk}")
      set(_args ${ARGN})
      if("${chk}" IN_LIST _canon_linmeth_pychecks)
        list(APPEND _args ${_canon_linmeth})
      endif()
      string(REPLACE ";" " " _args "${_args}")
      list(APPEND _check_cmds
           COMMAND ${CMAKE_COMMAND} -E env
                   "CANON_PYPATH=$<TARGET_FILE_DIR:canon>${_stub_pathsep}${PYMCPP_DIR}"
                   "PYTHONPATH=$<TARGET_FILE_DIR:canon>${_stub_pathsep}${PYMCPP_DIR}${_stub_pathsep}$ENV{PYTHONPATH}"
                   "MPLBACKEND=Agg"
                   "PYTHONDONTWRITEBYTECODE=1"   # no __pycache__ left in the source tree
                   ${CMAKE_COMMAND} "-DCANON_CHECK_PYTHON=${Python3_EXECUTABLE}"
                   "-DCANON_CHECK_SCRIPT=${CANON_PYCHECK_DIR}/${chk}" "-DCANON_CHECK_ARGS=${_args}"
                   -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/CanonRunCheck.cmake")
    else()
      list(APPEND _check_missing ${chk})
    endif()
  endmacro()
  foreach(_chk IN LISTS CANON_PYCHECKS)
    canon_add_pycheck(${_chk})
  endforeach()
  foreach(_chk IN LISTS CANON_PYCHECKS_MIP)
    foreach(_slv IN LISTS CANON_MIP_SOLVERS)
      canon_add_pycheck(${_chk} ${_slv})
    endforeach()
  endforeach()
  if(_check_missing)
    list(REMOVE_DUPLICATES _check_missing)
    message(WARNING "make check: not found in CANON_PYCHECK_DIR (${CANON_PYCHECK_DIR}): ${_check_missing}")
  endif()
  # The type stub must come out without an error: pybind11-stubgen reports the signatures that hold the C++ name of
  # a type (a property defined before its type is registered) or a default value that is not a Python expression
  # (an enumerator given without py::arg_v), where the stub is then wrong.  It must also parse as Python, which
  # pybind11-stubgen does not check: an argument without a default after arguments with one is written as declared
  # (CRONOS's FFModel.add_equation, 2026-12-10).  Runs before the Python checks.
  if(_canon_stubs_ok)
    set(_check_cmds
        COMMAND ${CMAKE_COMMAND} -E echo "== pybind11-stubgen (no error allowed)"
        COMMAND ${CMAKE_COMMAND} -E env
                "PYTHONPATH=$<TARGET_FILE_DIR:canon>${_stub_pathsep}${PYMCPP_DIR}${_stub_pathsep}$ENV{PYTHONPATH}"
                ${Python3_EXECUTABLE} -m pybind11_stubgen canon -o "${CMAKE_CURRENT_BINARY_DIR}/stubs-check" --exit-code
        COMMAND ${CMAKE_COMMAND} -E echo "== canon.pyi parses as Python"
        COMMAND ${Python3_EXECUTABLE} -c
                "import ast, sys$<SEMICOLON> ast.parse(open(sys.argv[1], encoding='utf-8').read(), sys.argv[1])"
                "${CMAKE_CURRENT_BINARY_DIR}/stubs-check/canon.pyi"
        ${_check_cmds})
  endif()
  # docs/doxygen/ENVIRONMENT.md documents every environment variable the code reads (getenv in src/, os.environ in the
  # check scripts); it is generated by tools/gen_environment.py from a curated registry.  `gen-environment` regenerates
  # it; `make check` fails when the code reads an undocumented variable, when the registry documents one no code reads,
  # or when the document is out of date.
  set(CANON_GEN_ENVIRONMENT "${CMAKE_CURRENT_SOURCE_DIR}/tools/gen_environment.py")
  if(EXISTS "${CANON_GEN_ENVIRONMENT}")
    add_custom_target(
      gen-environment
      COMMAND ${Python3_EXECUTABLE} "${CANON_GEN_ENVIRONMENT}" --write "${CMAKE_CURRENT_SOURCE_DIR}"
      WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
      COMMENT "Regenerating docs/doxygen/ENVIRONMENT.md from the code and the registry"
      VERBATIM)
    set(_check_cmds
        COMMAND ${CMAKE_COMMAND} -E echo "== gen_environment.py --check"
        COMMAND ${Python3_EXECUTABLE} "${CANON_GEN_ENVIRONMENT}" --check "${CMAKE_CURRENT_SOURCE_DIR}"
        ${_check_cmds})
  endif()
  # The Doxygen pages must come out without a warning (the comments of the headers were brought to zero).
  if(DOXYGEN_FOUND)
    set(_check_cmds
        COMMAND ${CMAKE_COMMAND} -E echo "== doxygen (no warning allowed)"
        COMMAND ${CMAKE_COMMAND} -E chdir "${_canon_dox_dir}" ${DOXYGEN_EXECUTABLE} "${_canon_dox_chk}"
        ${_check_cmds})
  else()
    set(_check_cmds
        COMMAND ${CMAKE_COMMAND} -E echo "== doxygen: not found, documentation check skipped"
        ${_check_cmds})
  endif()
  # Every .hpp and .cpp file of src/ and test/ carries the project's header, which states the licence as LICENSE does
  # (EPL-2.0 with GPL-2.0-or-later as a Secondary License, plus the SPDX line); tools/update_licence_header.py adds or
  # updates it, `make check` verifies.  Third-party files (another copyright line) are left alone.
  set(CANON_LICENCE_HEADER "${CMAKE_CURRENT_SOURCE_DIR}/tools/update_licence_header.py")
  if(EXISTS "${CANON_LICENCE_HEADER}")
    set(_check_cmds
        COMMAND ${CMAKE_COMMAND} -E echo "== update_licence_header.py --check"
        COMMAND ${Python3_EXECUTABLE} "${CANON_LICENCE_HEADER}" "${CMAKE_CURRENT_SOURCE_DIR}" --check
        ${_check_cmds})
  endif()
  # CANON's version is written in six places (CMakeLists.txt, canon.cpp, CANON.dox, src/makefile, pyproject.toml, and
  # the canon-mcpp pin of docs/requirements.txt, the release Read the Docs documents), and the MC++, CRONOS and
  # pybind11 releases it is built against in several: tools/ci/check_version.py requires each set to agree; the MC++
  # and CRONOS trees a local build compiles against may be later patch releases of the lines pinned.  Runs FIRST.
  set(CANON_CHECK_VERSION "${CMAKE_CURRENT_SOURCE_DIR}/tools/ci/check_version.py")
  if(EXISTS "${CANON_CHECK_VERSION}")
    set(_check_cmds
        COMMAND ${CMAKE_COMMAND} -E echo "== check_version.py"
        COMMAND ${Python3_EXECUTABLE} "${CANON_CHECK_VERSION}" "${CMAKE_CURRENT_SOURCE_DIR}"
                --mcpp-root "${CANON_MCPP_ROOT}" --cronos-root "${CANON_CRONOS_ROOT}"
        ${_check_cmds})
  endif()
  if(_check_cmds)
    add_custom_target(
      check
      ${_check_cmds}
      DEPENDS canon
      WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
      COMMENT "Running the canon checks: versions, licence headers, Doxygen, environment variables, type stub, Python checks"
      USES_TERMINAL VERBATIM)
  endif()
endif()

# 11. Installation
#
# Direct CMake installs default to: ${CMAKE_INSTALL_PREFIX}/include for the CANON headers,
# ${CMAKE_INSTALL_PREFIX}/lib for the compiled canon extension module, ${CMAKE_INSTALL_PREFIX}/bin for the
# command-line solver, ${CMAKE_INSTALL_PREFIX}/notebook for the notebooks and Python scripts.  For wheel builds with
# scikit-build-core, override CANON_INSTALL_DIR with -DCANON_INSTALL_DIR=. and select only the python_modules
# component.
set(CANON_INSTALL_DIR
    "lib"
    CACHE STRING "Installation directory for the canon module")
set(CANON_NOTEBOOK_INSTALL_DIR
    "notebook"
    CACHE STRING "Installation directory for notebooks and Python scripts")

# Install headers
set(CANON_HEADERS
    aebnd.hpp
    amplio.hpp
    base_ae.hpp
    base_nlp.hpp
    base_opt.hpp
    cpxapi.hpp
    extcall.hpp
    ffnlpslv.hpp
    gamsio.hpp
    GamsNLinstr.h
    gamswriter.hpp
    grbapi.hpp
    minlcp.hpp
    minlgo.hpp
    minlpbnd.hpp
    minlpref.hpp
    minlpslv.hpp
    mipslv.hpp
    mipslv_cplex.hpp
    mipslv_gurobi.hpp
    mipslv_highs.hpp
    nlpsens.hpp
    nlpslv.hpp
    nlpslv_ipopt.hpp
    nlpslv_slsqp.hpp
    nlpslv_snopt.hpp
    nlpslv_torch.hpp
    reader.hpp
    sbbslv.hpp
    sbpslv.hpp
    selim.hpp
    squadopt.hpp
    sred.hpp)

set(CANON_HEADERS_FULL "")
foreach(HEADER ${CANON_HEADERS})
  list(APPEND CANON_HEADERS_FULL "src/${HEADER}")
endforeach()

install(
  FILES ${CANON_HEADERS_FULL}
  DESTINATION include
  COMPONENT headers)
# The optimizers of PyTorch ported for mc::NLPSLV_TORCH, with their licence (BSD-3-Clause)
install(
  FILES extern/torch/torch_optim.hpp
  DESTINATION include
  COMPONENT headers)
install(
  FILES extern/torch/LICENSE
  DESTINATION include
  RENAME torch_optim.LICENSE
  COMPONENT headers)

if(ENABLE_PYTHON)
  install(
    TARGETS canon
    DESTINATION ${CANON_INSTALL_DIR}
    COMPONENT python_modules)
  # Tests the configure-time verdict, not the option, so a missing pybind11-stubgen does not leave install()
  # looking for a stub that was never generated.
  if(_canon_stubs_ok)
    install(
      FILES ${CMAKE_CURRENT_BINARY_DIR}/stubs/canon.pyi
      DESTINATION ${CANON_INSTALL_DIR}
      COMPONENT python_modules)
  endif()
endif()

if(CANON_BUILD_EXECUTABLE)
  install(
    TARGETS canon_exe
    RUNTIME DESTINATION bin
    COMPONENT executables)
endif()

# Install notebooks and Python scripts, with the model files that they read, if the notebook/ directory exists.
# Left out: the checkpoints of Jupyter, and gams.gms, which the reader of GAMS files writes where it runs.
install(
  DIRECTORY notebook/
  DESTINATION ${CANON_NOTEBOOK_INSTALL_DIR}
  COMPONENT notebooks
  OPTIONAL FILES_MATCHING
  PATTERN "*.ipynb"
  PATTERN "*.py"
  PATTERN "*.md"
  PATTERN "*.nl"
  PATTERN "*.col"
  PATTERN "*.row"
  PATTERN "*.mod"
  PATTERN "*.gms"
  PATTERN "*.pt"
  PATTERN "gams.gms" EXCLUDE
  PATTERN ".ipynb_checkpoints" EXCLUDE
  PATTERN "__pycache__" EXCLUDE)
# The network files that NeuralNet_optimization reads are kept with the driver they came with (test/MINLGO): they
# are installed next to the notebook.
if(IS_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/notebook")
  file(GLOB _canon_notebook_networks "${CMAKE_CURRENT_SOURCE_DIR}/test/MINLGO/ackley2d_*.pt")
  if(_canon_notebook_networks)
    install(
      FILES ${_canon_notebook_networks}
      DESTINATION ${CANON_NOTEBOOK_INSTALL_DIR}
      COMPONENT notebooks)
  endif()
endif()

# 12. Examples: the check drivers of test/ (check_X from check_X.cpp, as the Make setup), registered with CTest.  A
# driver exits 0 when all its checks pass, and 77 when it has nothing to test in this build (a solver that is not
# compiled in), which CTest reports as skipped.  The drivers that take a MIP solver are registered once for each
# MIP solver compiled in, as check_X.<SOLVER>.  Labels: the directory, the MIP solver, and "slow" for the long ones
# (CANON_SLOW_TESTS) -- `ctest -LE slow` runs the quick set.  A driver runs in <build>/test/<directory>, where it
# leaves its output files.
#
# Other drivers of test/ (examples, most of which need a particular solver, GAMS or Torch) are built on request:
# -DCANON_DRIVERS="MINLCP/ann_peaks;MINLGO/main" builds test/MINLCP/ann_peaks.cpp as target MINLCP_ann_peaks, the
# executable being <build>/test/MINLCP/ann_peaks.  They are not registered with CTest.
set(CANON_SLOW_TESTS
    check_MINLGO check_MINLCP
    CACHE STRING "Check drivers labelled 'slow' (the two that take 10 s or more for one MIP solver)")
set(CANON_TEST_TIMEOUT 300 CACHE STRING "CTest timeout (s) for a driver")
set(CANON_SLOW_TEST_TIMEOUT 1800 CACHE STRING "CTest timeout (s) for a 'slow' driver")
set(CANON_DRIVERS "" CACHE STRING "More drivers of test/ to build, as <directory>/<name> (;-list)")

# canon_link_torch(<target>): LibTorch and MC__USE_TORCH (CANON_WITH_TORCH), for a driver only
function(canon_link_torch target)
  target_link_libraries(${target} PRIVATE canon_torch)
  set_property(TARGET ${target} APPEND PROPERTY BUILD_RPATH "${TORCHCPU_LIBRARY_DIR}")
endfunction()

# canon_add_driver(<target> <directory> <name>): executable <name> from test/<directory>/<name>.cpp
function(canon_add_driver target dir name)
  set(_src "${CMAKE_CURRENT_SOURCE_DIR}/test/${dir}/${name}.cpp")
  if(NOT EXISTS "${_src}")
    message(FATAL_ERROR "Driver test/${dir}/${name}.cpp not found")
  endif()
  add_executable(${target} "${_src}")
  set_target_properties(${target} PROPERTIES OUTPUT_NAME "${name}"
                                             RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/test/${dir}")
  target_link_libraries(${target} PRIVATE canon_headers)
  # helpers shared by the drivers of a directory
  target_include_directories(${target} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/test/${dir}")
endfunction()

foreach(_drv IN LISTS CANON_DRIVERS)
  if(NOT _drv MATCHES "^([^/]+)/([^/]+)$")
    message(FATAL_ERROR "CANON_DRIVERS: '${_drv}' is not of the form <directory>/<name>")
  endif()
  set(_dir "${CMAKE_MATCH_1}")
  string(REGEX REPLACE "\\.cpp$" "" _name "${CMAKE_MATCH_2}")
  canon_add_driver("${_dir}_${_name}" "${_dir}" "${_name}")
  if(CANON_HAVE_TORCH)                            # the Torch parts of MC++, for the drivers that use them
    canon_link_torch("${_dir}_${_name}")
  endif()
endforeach()

if(ENABLE_EXAMPLES)
  enable_testing()
  # canon_add_check(<directory> <name> [MIP])
  function(canon_add_check dir name)
    if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/${dir}/${name}.cpp")
      message(WARNING "ENABLE_EXAMPLES: test/${dir}/${name}.cpp not found")
      return()
    endif()
    canon_add_driver(${name} ${dir} ${name})
    file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/test/${dir}")
    set(_labels ${dir})
    set(_timeout ${CANON_TEST_TIMEOUT})
    if("${name}" IN_LIST CANON_SLOW_TESTS)
      list(APPEND _labels slow)
      set(_timeout ${CANON_SLOW_TEST_TIMEOUT})
    endif()
    set(_args "")
    if("${name}" IN_LIST _canon_linmeth_checks)
      set(_args ${_canon_linmeth})
    endif()
    if("${ARGN}" STREQUAL "MIP")
      foreach(_slv IN LISTS CANON_MIP_SOLVERS)
        add_test(NAME ${name}.${_slv} COMMAND ${name} ${_slv} ${_args}
                 WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/test/${dir}")
        set_tests_properties(${name}.${_slv} PROPERTIES LABELS "${_labels};${_slv}" TIMEOUT ${_timeout}
                                                        SKIP_RETURN_CODE 77)
      endforeach()
    else()
      add_test(NAME ${name} COMMAND ${name} ${_args} WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/test/${dir}")
      set_tests_properties(${name} PROPERTIES LABELS "${_labels}" TIMEOUT ${_timeout} SKIP_RETURN_CODE 77)
    endif()
  endfunction()

  canon_add_check(MIPSLV check_MIPSLV)        # every MIP solver compiled in
  canon_add_check(MIPSLV check_SAFEBND MIP)
  canon_add_check(NLPSLV check_NLPSLV)        # every NLP solver compiled in
  canon_add_check(NLPSLV check_FFNLPSLV)
  canon_add_check(NLPSLV check_TORCH_OPTIM)   # extern/torch against LibTorch (skipped without CANON_WITH_TORCH)
  if(CANON_HAVE_TORCH AND TARGET check_TORCH_OPTIM)
    canon_link_torch(check_TORCH_OPTIM)
  endif()
  canon_add_check(MINLPSLV check_MINLPSLV)    # every pair of NLP and MIP solvers compiled in
  canon_add_check(POLYSYMB check_SQUAD)
  canon_add_check(POLYSYMB check_SELIM MIP)
  canon_add_check(POLYSYMB check_SRED MIP)
  canon_add_check(MINLPBND check_MINLPBND MIP)
  canon_add_check(MINLGO check_SBBSLV)        # no MIP or NLP solver
  canon_add_check(MINLGO check_MINLGO MIP)
  canon_add_check(MINLCP check_SBPSLV)        # no MIP or NLP solver
  canon_add_check(MINLCP check_MINLCP MIP)

  # The model file roots.nl through the reader of AMPL files: 16 solutions (exit code 77 without CANON_WITH_MP)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/MINLCP/test_roots.cpp")
    canon_add_driver(test_roots MINLCP test_roots)
    add_test(NAME test_roots.nl COMMAND test_roots "${CMAKE_CURRENT_SOURCE_DIR}/test/MINLCP/roots.nl"
             WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/test/MINLCP")
    set_tests_properties(test_roots.nl PROPERTIES LABELS "MINLCP;reader" TIMEOUT ${CANON_TEST_TIMEOUT} SKIP_RETURN_CODE 77)
  endif()

  # The model readers (label reader).  test/Reader/test_reader reads each model of test/Reader in each format the
  # build reads: .nl (CANON_WITH_MP), .gms (CANON_WITH_GAMS, with a GAMS system found at configuration) and .mod
  # (CANON_WITH_AMPL, with an AMPL executable found at configuration); tests reader.<model>.<format>, each in a
  # directory of its own.  A .mod file is read from a copy in that directory, since the reader replaces the .nl
  # file of the same name next to it.
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/Reader/test_reader.cpp" AND (CANON_HAVE_MP OR CANON_HAVE_GAMS))
    canon_add_driver(test_reader Reader test_reader)
    set(_rdir "${CMAKE_CURRENT_BINARY_DIR}/test/Reader")
    file(MAKE_DIRECTORY "${_rdir}")
    set(_formats "")
    if(CANON_HAVE_MP)
      list(APPEND _formats nl)
    endif()
    if(CANON_HAVE_GAMS AND CANON_GAMS_SYSDIR)
      list(APPEND _formats gms)
    endif()
    if(CANON_HAVE_AMPL AND CANON_AMPL_EXECUTABLE)
      list(APPEND _formats mod)
    endif()
    foreach(_fmt IN LISTS _formats)
      file(GLOB _models "${CMAKE_CURRENT_SOURCE_DIR}/test/Reader/*.${_fmt}")
      foreach(_model IN LISTS _models)
        get_filename_component(_stem "${_model}" NAME_WE)
        set(_w "${_rdir}/${_stem}.${_fmt}.d")
        file(MAKE_DIRECTORY "${_w}")
        if(_fmt STREQUAL "mod")
          configure_file("${_model}" "${_w}/${_stem}.mod" COPYONLY)
          set(_model "${_w}/${_stem}.mod")
        endif()
        add_test(NAME reader.${_stem}.${_fmt} COMMAND test_reader "${_model}" WORKING_DIRECTORY "${_w}")
        set_tests_properties(reader.${_stem}.${_fmt} PROPERTIES LABELS "Reader;reader" TIMEOUT ${CANON_TEST_TIMEOUT})
      endforeach()
    endforeach()
  endif()

  # Reading a second model with the same reader object (test/AMPLIO/check_reread): the constraints of the second
  # model must not refer to the DAG of the first, which the second read deletes.
  if(CANON_HAVE_MP AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/AMPLIO/check_reread.cpp")
    canon_add_driver(check_reread AMPLIO check_reread)
    file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/test/AMPLIO")
    add_test(NAME check_reread
             COMMAND check_reread "${CMAKE_CURRENT_SOURCE_DIR}/test/Reader/ex7_2_2.nl"
                     "${CMAKE_CURRENT_SOURCE_DIR}/test/MINLCP/roots.nl"
             WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/test/AMPLIO")
    set_tests_properties(check_reread PROPERTIES LABELS "AMPLIO;reader" TIMEOUT ${CANON_TEST_TIMEOUT}
                         PASS_REGULAR_EXPRESSION "second: vars 8  constraints 8"
                         FAIL_REGULAR_EXPRESSION "deleted DAG")
  endif()

  # The compile-time switches of the readers (the cases of test/AMPLIO/check_flags.sh): test/AMPLIO/
  # check_reader_flags.cpp compiled without a reader switch, with CANON__WITH_MP, and with CANON__WITH_AMPL without a
  # value, naming an executable, naming a directory and naming a missing executable; each reads ex7_2_2 as .nl or
  # .mod, the AMPL executable being a stand-in (test/AMPLIO/fake_ampl, run by Python) that copies the .nl file of the
  # same name.  Tests reader_flags.<case>, run with a PATH of /usr/bin:/bin -- plus the stand-in where the case says
  # so -- and without AMPL_EXE unless the case sets it.  POSIX only.
  if(CANON_HAVE_MP AND NOT WIN32 AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/AMPLIO/check_reader_flags.cpp")
    if(Python3_EXECUTABLE)
      set(_fpy "${Python3_EXECUTABLE}")
    else()
      find_program(_fpy NAMES python3 python)
    endif()
    if(_fpy)
      set(_fdir "${CMAKE_CURRENT_BINARY_DIR}/test/AMPLIO/flags")
      file(MAKE_DIRECTORY "${_fdir}/bin" "${_fdir}/ampldir" "${_fdir}/fix")
      # the stand-in, as `ampl` in a directory for the PATH and in a directory compiled in
      foreach(_d bin ampldir)
        file(WRITE "${_fdir}/${_d}/ampl"
             "#!/bin/sh\nexec \"${_fpy}\" \"${CMAKE_CURRENT_SOURCE_DIR}/test/AMPLIO/fake_ampl\" \"$@\"\n")
        execute_process(COMMAND chmod +x "${_fdir}/${_d}/ampl")
      endforeach()
      configure_file("${CMAKE_CURRENT_SOURCE_DIR}/test/Reader/ex7_2_2.nl" "${_fdir}/fix/ex7_2_2.nl" COPYONLY)
      # the compile definitions of canon_headers without those of the solvers and readers, so that each variant has
      # only the reader switch of its case
      set(_fdefs "$<FILTER:$<TARGET_PROPERTY:canon_headers,INTERFACE_COMPILE_DEFINITIONS>,EXCLUDE,^CANON__>")
      set(_fvariants none mp ampl exe dir bad)
      set(_fdef_none "")
      set(_fdef_mp "CANON__WITH_MP")
      set(_fdef_ampl "CANON__WITH_AMPL")
      set(_fdef_exe "CANON__WITH_AMPL=\"${_fdir}/ampldir/ampl\"")
      set(_fdef_dir "CANON__WITH_AMPL=\"${_fdir}/ampldir\"")
      set(_fdef_bad "CANON__WITH_AMPL=\"/nonexistent/ampl\"")
      foreach(_v IN LISTS _fvariants)
        set(_t AMPLIO_reader_flags_${_v})
        add_executable(${_t} "${CMAKE_CURRENT_SOURCE_DIR}/test/AMPLIO/check_reader_flags.cpp")
        set_target_properties(${_t} PROPERTIES OUTPUT_NAME "reader_flags_${_v}"
                                               RUNTIME_OUTPUT_DIRECTORY "${_fdir}")
        target_include_directories(${_t} PRIVATE $<TARGET_PROPERTY:canon_headers,INTERFACE_INCLUDE_DIRECTORIES>)
        target_compile_definitions(${_t} PRIVATE ${_fdefs} ${_fdef_${_v}})
        target_compile_options(${_t} PRIVATE $<TARGET_PROPERTY:canon_headers,INTERFACE_COMPILE_OPTIONS>)
        target_link_libraries(${_t} PRIVATE AMPLMP::mp ${INTERVAL_LIBRARIES} ${LAPACK_LIBRARIES} ${BLAS_LIBRARIES}
                                            Threads::Threads ${CMAKE_DL_LIBS})
      endforeach()
      # canon_reader_flags_test(<case> <variant> <PATH: 0 = /usr/bin:/bin, 1 = with the stand-in> <AMPL_EXE or "">
      #                         <pass regex> <arguments...>): each case in a directory of its own, holding ex7_2_2.nl
      #                         and an ex7_2_2.mod that only the stand-in reads
      function(canon_reader_flags_test name variant withampl amplexe pass)
        set(_w "${_fdir}/${name}")
        file(MAKE_DIRECTORY "${_w}")
        configure_file("${CMAKE_CURRENT_SOURCE_DIR}/test/Reader/ex7_2_2.nl" "${_w}/ex7_2_2.nl" COPYONLY)
        file(WRITE "${_w}/ex7_2_2.mod" "# model, not read by the stand-in\n")
        set(_path "/usr/bin:/bin")
        if(withampl)
          set(_path "${_fdir}/bin:/usr/bin:/bin")
        endif()
        set(_env --unset=AMPL_EXE "PATH=${_path}" "FAKE_AMPL_FIXTURES=${_fdir}/fix" "FAKE_AMPL_LOG=${_w}/ampl.log")
        if(amplexe)
          list(APPEND _env "AMPL_EXE=${amplexe}")
        endif()
        add_test(NAME reader_flags.${name}
                 COMMAND ${CMAKE_COMMAND} -E env ${_env} $<TARGET_FILE:AMPLIO_reader_flags_${variant}> ${ARGN}
                 WORKING_DIRECTORY "${_w}")
        set_tests_properties(reader_flags.${name} PROPERTIES LABELS "AMPLIO;reader" TIMEOUT ${CANON_TEST_TIMEOUT}
                                                              PASS_REGULAR_EXPRESSION "${pass}")
      endfunction()
      set(_ok "read true  6 variables, 5 constraints")
      canon_reader_flags_test(no_flag none 0 ""
        "ex7_2_2.nl: [^\n]*compiled without AMPL MP[^\n]*\n[^\n]*ex7_2_2.mod: [^\n]*compiled without the AMPL executable"
        ex7_2_2.nl ex7_2_2.mod)
      canon_reader_flags_test(mp mp 0 ""
        "ex7_2_2.nl: ${_ok}\n[^\n]*ex7_2_2.mod: [^\n]*compiled without the AMPL executable" ex7_2_2.nl ex7_2_2.mod)
      canon_reader_flags_test(ampl_in_path ampl 1 "" "ex7_2_2.mod: ${_ok}" ex7_2_2.mod)
      canon_reader_flags_test(ampl_not_in_path ampl 0 "" "ex7_2_2.mod: read false" ex7_2_2.mod)
      canon_reader_flags_test(ampl_exe_env ampl 0 "${_fdir}/ampldir/ampl" "ex7_2_2.mod: ${_ok}" ex7_2_2.mod)
      canon_reader_flags_test(executable exe 0 "" "ex7_2_2.mod: ${_ok}\n[^\n]*ex7_2_2.nl: ${_ok}" ex7_2_2.mod ex7_2_2.nl)
      canon_reader_flags_test(directory dir 0 "" "ex7_2_2.mod: ${_ok}" ex7_2_2.mod)
      canon_reader_flags_test(missing_executable bad 1 "" "ex7_2_2.mod: read false" ex7_2_2.mod)
      canon_reader_flags_test(missing_executable_env bad 0 "${_fdir}/ampldir" "ex7_2_2.mod: ${_ok}" ex7_2_2.mod)
      # the presolve of AMPL: off in the script that AMPL runs, unless mc::AMPLIO::options.PRESOLVE is set; the
      # stand-in logs it, and the test prints the log after the read
      foreach(_p off on)
        set(_w "${_fdir}/presolve_${_p}")
        file(MAKE_DIRECTORY "${_w}")
        file(WRITE "${_w}/ex7_2_2.mod" "# model, not read by the stand-in\n")
        set(_arg "")
        if(_p STREQUAL "on")
          set(_arg "--presolve")
        endif()
        add_test(NAME reader_flags.presolve_${_p}
                 COMMAND ${CMAKE_COMMAND} -E env --unset=AMPL_EXE "PATH=${_fdir}/bin:/usr/bin:/bin"
                         "FAKE_AMPL_FIXTURES=${_fdir}/fix" "FAKE_AMPL_LOG=${_w}/ampl.log"
                         sh -c "rm -f ampl.log && \"$1\" $2 ex7_2_2.mod && cat ampl.log" sh
                         $<TARGET_FILE:AMPLIO_reader_flags_ampl> "${_arg}"
                 WORKING_DIRECTORY "${_w}")
        set_tests_properties(reader_flags.presolve_${_p} PROPERTIES LABELS "AMPLIO;reader" TIMEOUT ${CANON_TEST_TIMEOUT}
                             PASS_REGULAR_EXPRESSION "ex7_2_2.mod: ${_ok}.*PRESOLVE ${_p}")
      endforeach()
    else()
      message(STATUS "ENABLE_EXAMPLES: no Python interpreter for the stand-in of AMPL: reader_flags tests not added")
    endif()
  endif()
endif()

# 13. What was configured
#
# canon_summary_line(<group> <NAME>)
function(canon_summary_line group name)
  string(SUBSTRING "${name}        " 0 7 _padded)
  string(SUBSTRING "${group}               " 0 15 _group)
  if(CANON_HAVE_${name})
    set(_txt "ON ")
    if(CANON_VERSION_${name})
      set(_txt "${_txt}  ${CANON_VERSION_${name}}")
    endif()
    if(CANON_WHERE_${name})
      set(_txt "${_txt}  ${CANON_WHERE_${name}}")
    endif()
  else()
    set(_txt "OFF  ${CANON_NOTE_${name}}")
  endif()
  message(STATUS "  ${_group}${_padded}${_txt}")
endfunction()

message(STATUS "--------------------------------------------------------")
message(STATUS "CANON ${PROJECT_VERSION} -- solvers and model readers (-DCANON_WITH_<NAME>=AUTO|ON|OFF)")
canon_summary_line("MIP solvers" GUROBI)
canon_summary_line("" CPLEX)
canon_summary_line("" HIGHS)
canon_summary_line("NLP solvers" IPOPT)
canon_summary_line("" SNOPT)
canon_summary_line("" SLSQP)
message(STATUS "                 TORCH  ON   the optimizers of PyTorch, ported (extern/torch)")
canon_summary_line("Model readers" MP)
canon_summary_line("" AMPL)
canon_summary_line("" GAMS)
if(CANON_WITH_HSL)
  set(_blocks "HSL MC13/MC21/MC33")
else()
  set(_blocks "SuiteSparse BTF")
endif()
message(STATUS "  Other          Sobol=${CANON_WITH_SOBOL}  blocks=${_blocks}  intervals=${MC_INTERVAL_LIBRARY}")
canon_summary_line("LibTorch" TORCH)
if(CANON_HAVE_TORCH)
  message(STATUS "                 (for check_TORCH_OPTIM and CANON_DRIVERS only: the canon module does not link it)")
endif()
message(STATUS "Installation Prefix (CMAKE_INSTALL_PREFIX): ${CMAKE_INSTALL_PREFIX}")
message(STATUS "Headers will be installed to: ${CMAKE_INSTALL_PREFIX}/include")
if(ENABLE_PYTHON)
  message(
    STATUS
      "canon module will be installed to: ${CMAKE_INSTALL_PREFIX}/${CANON_INSTALL_DIR}")
endif()
if(CANON_BUILD_EXECUTABLE)
  message(STATUS "canon executable will be installed to: ${CMAKE_INSTALL_PREFIX}/bin")
endif()
message(
  STATUS
    "Notebooks/scripts will be installed to: ${CMAKE_INSTALL_PREFIX}/${CANON_NOTEBOOK_INSTALL_DIR}"
)
message(STATUS "--------------------------------------------------------")
