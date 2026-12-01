# Copyright (C) Benoit Chachuat, Imperial College London.
# All Rights Reserved.
# This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
# SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

# FindCPLEX -- IBM ILOG CPLEX with Concert Technology (ilcplex/ilocplex.h), for mc::MIPSLV_CPLEX
#
# Hint:    CPLEX_HOME (cache or environment variable): the CPLEX Optimization Studio directory, the one holding
#          cplex/ and concert/, e.g. /opt/ibm/ILOG/CPLEX_Studio2211.  The variables CPLEX_STUDIO_DIR<release> that the
#          installer of CPLEX sets are read too.
# Results: CPLEX_FOUND, CPLEX_VERSION, CPLEX_INCLUDE_DIRS, CPLEX_LIBRARIES; imported target CPLEX::ILOCPLEX
#
# The static libraries built as position-independent code are taken (static_pic; stat_mda on Windows), as the Make
# setup does: they can be linked into the Python module.

include("${CMAKE_CURRENT_LIST_DIR}/CanonHelpers.cmake")
canon_home(CPLEX_HOME "CPLEX Optimization Studio directory (holding cplex/ and concert/)")

set(_cplex_roots "${CPLEX_HOME}")
foreach(_v 2212 2211 2210 221 201 2010 1210 129 128)
  if(DEFINED ENV{CPLEX_STUDIO_DIR${_v}})
    file(TO_CMAKE_PATH "$ENV{CPLEX_STUDIO_DIR${_v}}" _d)
    list(APPEND _cplex_roots "${_d}")
  endif()
endforeach()
list(REMOVE_ITEM _cplex_roots "")

set(_cplex_inc "")
set(_cplex_lib "")
set(_concert_inc "")
set(_concert_lib "")
foreach(_r IN LISTS _cplex_roots)
  list(APPEND _cplex_inc "${_r}/cplex/include")
  list(APPEND _cplex_lib "${_r}/cplex/lib")
  list(APPEND _concert_inc "${_r}/concert/include")
  list(APPEND _concert_lib "${_r}/concert/lib")
endforeach()
set(_cplex_suffixes
    x86-64_linux/static_pic arm64_linux/static_pic
    x86-64_osx/static_pic arm64_osx/static_pic
    x64_windows_msvc14/stat_mda x64_windows_vs2017/stat_mda x64_windows_vs2015/stat_mda)

find_path(CPLEX_INCLUDE_DIR ilcplex/ilocplex.h HINTS ${_cplex_inc})
find_path(CPLEX_CONCERT_INCLUDE_DIR ilconcert/iloenv.h HINTS ${_concert_inc})

# release: CPX_VERSION is VVRRMMFF (22010100 for 22.1.1.0)
set(CPLEX_VERSION "")
set(_cplex_names cplex)
if(CPLEX_INCLUDE_DIR AND EXISTS "${CPLEX_INCLUDE_DIR}/ilcplex/cpxconst.h")
  file(STRINGS "${CPLEX_INCLUDE_DIR}/ilcplex/cpxconst.h" _cpx_lines
       REGEX "#define +CPX_VERSION_(VERSION|RELEASE|MODIFICATION|FIX) ")
  set(_cpx_v "")
  foreach(_k VERSION RELEASE MODIFICATION FIX)
    if("${_cpx_lines}" MATCHES "CPX_VERSION_${_k} +([0-9]+)")
      list(APPEND _cpx_v "${CMAKE_MATCH_1}")
      set(_cpx_${_k} "${CMAKE_MATCH_1}")
    endif()
  endforeach()
  string(REPLACE ";" "." CPLEX_VERSION "${_cpx_v}")
  if(DEFINED _cpx_VERSION AND DEFINED _cpx_RELEASE AND DEFINED _cpx_MODIFICATION)
    # Windows names the library after the release: cplex2211.lib
    list(APPEND _cplex_names "cplex${_cpx_VERSION}${_cpx_RELEASE}${_cpx_MODIFICATION}"
                             "cplex${_cpx_VERSION}${_cpx_RELEASE}${_cpx_MODIFICATION}0")
  endif()
endif()

find_library(CPLEX_ILOCPLEX_LIBRARY NAMES ilocplex HINTS ${_cplex_lib} PATH_SUFFIXES ${_cplex_suffixes})
find_library(CPLEX_LIBRARY NAMES ${_cplex_names} HINTS ${_cplex_lib} PATH_SUFFIXES ${_cplex_suffixes})
find_library(CPLEX_CONCERT_LIBRARY NAMES concert HINTS ${_concert_lib} PATH_SUFFIXES ${_cplex_suffixes})

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(CPLEX
  REQUIRED_VARS CPLEX_ILOCPLEX_LIBRARY CPLEX_LIBRARY CPLEX_CONCERT_LIBRARY CPLEX_INCLUDE_DIR CPLEX_CONCERT_INCLUDE_DIR
  VERSION_VAR CPLEX_VERSION)
mark_as_advanced(CPLEX_INCLUDE_DIR CPLEX_CONCERT_INCLUDE_DIR CPLEX_ILOCPLEX_LIBRARY CPLEX_LIBRARY CPLEX_CONCERT_LIBRARY)

if(CPLEX_FOUND)
  set(CPLEX_INCLUDE_DIRS "${CPLEX_INCLUDE_DIR}" "${CPLEX_CONCERT_INCLUDE_DIR}")
  set(CPLEX_LIBRARIES "${CPLEX_ILOCPLEX_LIBRARY}" "${CPLEX_CONCERT_LIBRARY}" "${CPLEX_LIBRARY}")
  if(NOT TARGET CPLEX::ILOCPLEX)
    find_package(Threads REQUIRED)
    add_library(CPLEX::ILOCPLEX INTERFACE IMPORTED)
    set_target_properties(CPLEX::ILOCPLEX PROPERTIES
      INTERFACE_INCLUDE_DIRECTORIES "${CPLEX_INCLUDE_DIRS}"
      INTERFACE_COMPILE_DEFINITIONS "IL_STD"
      INTERFACE_LINK_LIBRARIES "${CPLEX_LIBRARIES};Threads::Threads;${CMAKE_DL_LIBS}")
    if(NOT MSVC)
      # Concert's headers trip -Wignored-attributes with GCC (as in the Make setup)
      set_property(TARGET CPLEX::ILOCPLEX PROPERTY INTERFACE_COMPILE_OPTIONS "-Wno-ignored-attributes")
      set_property(TARGET CPLEX::ILOCPLEX APPEND PROPERTY INTERFACE_LINK_LIBRARIES "m")
    endif()
  endif()
endif()
