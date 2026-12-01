# Copyright (C) Benoit Chachuat, Imperial College London.
# All Rights Reserved.
# This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
# SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

# FindIPOPT -- Ipopt (https://github.com/coin-or/Ipopt), for mc::NLPSLV_IPOPT
#
# Hint:    IPOPT_HOME (cache or environment variable): the installation prefix, holding include/coin-or/ and lib/
# Results: IPOPT_FOUND, IPOPT_VERSION, IPOPT_INCLUDE_DIR (the directory HOLDING coin-or/), IPOPT_LIBRARY,
#          IPOPT_LIBRARIES; imported target IPOPT::IPOPT
#
# The library and the headers are searched under IPOPT_HOME, then in the directories given by pkg-config (ipopt.pc)
# and in the standard places.  pkg-config also supplies Ipopt's compile definitions and, for a STATIC libipopt, the
# libraries it depends on (MUMPS, HSL, METIS, LAPACK, ...).  Without pkg-config, list them in IPOPT_EXTRA_LIBRARIES.
# A shared libipopt carries its own dependencies.
#
# CANON includes "coin-or/IpIpoptApplication.hpp": the layout of Ipopt >= 3.13.  An older Ipopt, with its headers
# under coin/, is not accepted.

include("${CMAKE_CURRENT_LIST_DIR}/CanonHelpers.cmake")
canon_home(IPOPT_HOME "Ipopt installation prefix (holding include/coin-or/ and lib/)")
set(IPOPT_EXTRA_LIBRARIES "" CACHE STRING "Libraries to link after a static libipopt when pkg-config does not give them (;-list)")

# pkg-config, with IPOPT_HOME first on its path
set(_ipopt_pc OFF)
find_package(PkgConfig QUIET)
if(PkgConfig_FOUND)
  set(_ipopt_saved_pcpath "$ENV{PKG_CONFIG_PATH}")
  if(IPOPT_HOME)
    if(WIN32)
      set(_sep ";")
    else()
      set(_sep ":")
    endif()
    set(ENV{PKG_CONFIG_PATH} "${IPOPT_HOME}/lib/pkgconfig${_sep}${IPOPT_HOME}/lib64/pkgconfig${_sep}$ENV{PKG_CONFIG_PATH}")
  endif()
  pkg_check_modules(PC_IPOPT QUIET ipopt)
  set(ENV{PKG_CONFIG_PATH} "${_ipopt_saved_pcpath}")
  if(PC_IPOPT_FOUND)
    set(_ipopt_pc ON)
    # with IPOPT_HOME given, an ipopt.pc of ANOTHER installation (the system's) is not used
    if(IPOPT_HOME AND PC_IPOPT_PREFIX)
      get_filename_component(_a "${IPOPT_HOME}" REALPATH)
      get_filename_component(_b "${PC_IPOPT_PREFIX}" REALPATH)
      if(NOT _a STREQUAL _b)
        set(_ipopt_pc OFF)
      endif()
    endif()
  endif()
endif()

# headers: the directory holding coin-or/
set(_ipopt_inc_hints "")
if(IPOPT_HOME)
  list(APPEND _ipopt_inc_hints "${IPOPT_HOME}/include")
endif()
if(_ipopt_pc)
  foreach(_d IN LISTS PC_IPOPT_INCLUDE_DIRS)
    get_filename_component(_p "${_d}" DIRECTORY)
    list(APPEND _ipopt_inc_hints "${_p}" "${_d}")
  endforeach()
endif()
find_path(IPOPT_INCLUDE_DIR coin-or/IpIpoptApplication.hpp HINTS ${_ipopt_inc_hints})

set(_ipopt_lib_hints "")
if(IPOPT_HOME)
  list(APPEND _ipopt_lib_hints "${IPOPT_HOME}/lib" "${IPOPT_HOME}/lib64" "${IPOPT_HOME}/bin")
endif()
if(_ipopt_pc)
  list(APPEND _ipopt_lib_hints ${PC_IPOPT_LIBRARY_DIRS})
endif()
find_library(IPOPT_LIBRARY NAMES ipopt ipopt-3 libipopt ipopt.dll HINTS ${_ipopt_lib_hints})

# version: IpoptConfig.h, else pkg-config
set(IPOPT_VERSION "")
if(IPOPT_INCLUDE_DIR AND EXISTS "${IPOPT_INCLUDE_DIR}/coin-or/IpoptConfig.h")
  file(STRINGS "${IPOPT_INCLUDE_DIR}/coin-or/IpoptConfig.h" _ipopt_line REGEX "#define +IPOPT_VERSION +\"")
  if("${_ipopt_line}" MATCHES "IPOPT_VERSION +\"([0-9.]+)")
    set(IPOPT_VERSION "${CMAKE_MATCH_1}")
  endif()
endif()
if(NOT IPOPT_VERSION AND _ipopt_pc)
  set(IPOPT_VERSION "${PC_IPOPT_VERSION}")
endif()

# why not: headers of an older Ipopt
set(_ipopt_reason "")
if(NOT IPOPT_INCLUDE_DIR)
  find_path(IPOPT_OLD_INCLUDE_DIR coin/IpIpoptApplication.hpp HINTS ${_ipopt_inc_hints})
  mark_as_advanced(IPOPT_OLD_INCLUDE_DIR)
  if(IPOPT_OLD_INCLUDE_DIR)
    set(_ipopt_reason "the headers found are under ${IPOPT_OLD_INCLUDE_DIR}/coin: an Ipopt older than 3.13, which CANON does not support (it includes coin-or/IpIpoptApplication.hpp)")
  endif()
endif()

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(IPOPT
  REQUIRED_VARS IPOPT_LIBRARY IPOPT_INCLUDE_DIR
  VERSION_VAR IPOPT_VERSION
  REASON_FAILURE_MESSAGE "${_ipopt_reason}")
set(IPOPT_REASON "${_ipopt_reason}")   # why it was not found, for the caller's summary
mark_as_advanced(IPOPT_INCLUDE_DIR IPOPT_LIBRARY)

if(IPOPT_FOUND)
  set(IPOPT_LIBRARIES "${IPOPT_LIBRARY}")
  set(_ipopt_cflags "")
  canon_is_static("${IPOPT_LIBRARY}" _ipopt_static)
  if(_ipopt_pc)
    set(_ipopt_cflags ${PC_IPOPT_CFLAGS_OTHER})
    if(_ipopt_static)
      list(APPEND IPOPT_LIBRARIES ${PC_IPOPT_STATIC_LDFLAGS})
    endif()
  endif()
  list(APPEND IPOPT_LIBRARIES ${IPOPT_EXTRA_LIBRARIES})
  if(_ipopt_static AND NOT _ipopt_pc AND NOT IPOPT_EXTRA_LIBRARIES AND NOT IPOPT_FIND_QUIETLY)
    message(STATUS "  NOTE: ${IPOPT_LIBRARY} is static and pkg-config gives no ipopt.pc for it: list the libraries "
                   "it depends on (MUMPS, HSL, METIS, LAPACK, BLAS, Fortran runtime) in IPOPT_EXTRA_LIBRARIES")
  endif()
  if(NOT TARGET IPOPT::IPOPT)
    add_library(IPOPT::IPOPT INTERFACE IMPORTED)
    set_target_properties(IPOPT::IPOPT PROPERTIES
      INTERFACE_INCLUDE_DIRECTORIES "${IPOPT_INCLUDE_DIR}"
      INTERFACE_LINK_LIBRARIES "${IPOPT_LIBRARIES}")
    if(_ipopt_cflags)
      set_property(TARGET IPOPT::IPOPT PROPERTY INTERFACE_COMPILE_OPTIONS "${_ipopt_cflags}")
    endif()
  endif()
endif()
