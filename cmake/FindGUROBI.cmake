# Copyright (C) Benoit Chachuat, Imperial College London.
# All Rights Reserved.
# This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
# SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

# FindGUROBI -- the Gurobi Optimizer with its C++ interface (gurobi_c++.h), for mc::MIPSLV_GUROBI
#
# Hint:    GUROBI_HOME (cache or environment variable): the directory holding include/ and lib/, e.g.
#          /opt/gurobi1400/linux64
# Results: GUROBI_FOUND, GUROBI_VERSION, GUROBI_INCLUDE_DIR, GUROBI_CXX_LIBRARY (the C++ interface, static),
#          GUROBI_LIBRARY (the solver, shared); imported target GUROBI::GUROBI_CXX
#
# The solver library is named after the release (gurobi140 for 14.0): the release is read from gurobi_c.h, and any
# gurobi<digits> library of GUROBI_HOME is taken when the header does not give it.

include("${CMAKE_CURRENT_LIST_DIR}/CanonHelpers.cmake")
canon_home(GUROBI_HOME "Gurobi installation (the directory holding include/ and lib/)")

find_path(GUROBI_INCLUDE_DIR gurobi_c++.h HINTS "${GUROBI_HOME}/include")

set(GUROBI_VERSION "")
set(_grb_names "")
if(GUROBI_INCLUDE_DIR AND EXISTS "${GUROBI_INCLUDE_DIR}/gurobi_c.h")
  file(STRINGS "${GUROBI_INCLUDE_DIR}/gurobi_c.h" _grb_lines REGEX "#define +GRB_VERSION_(MAJOR|MINOR|TECHNICAL) ")
  set(_grb_v "")
  foreach(_k MAJOR MINOR TECHNICAL)
    if("${_grb_lines}" MATCHES "GRB_VERSION_${_k} +([0-9]+)")
      list(APPEND _grb_v "${CMAKE_MATCH_1}")
      set(_grb_${_k} "${CMAKE_MATCH_1}")
    endif()
  endforeach()
  string(REPLACE ";" "." GUROBI_VERSION "${_grb_v}")
  if(DEFINED _grb_MAJOR AND DEFINED _grb_MINOR)
    list(APPEND _grb_names "gurobi${_grb_MAJOR}${_grb_MINOR}")
  endif()
endif()
# any other release installed under GUROBI_HOME, the newest first
if(GUROBI_HOME)
  file(GLOB _grb_files "${GUROBI_HOME}/lib/*gurobi[0-9]*" "${GUROBI_HOME}/bin/gurobi[0-9]*.dll")
  set(_grb_more "")
  foreach(_f IN LISTS _grb_files)
    get_filename_component(_n "${_f}" NAME)
    if(_n MATCHES "^(lib)?(gurobi[0-9]+)\\.(so|dylib|lib|dll)")
      list(APPEND _grb_more "${CMAKE_MATCH_2}")
    endif()
  endforeach()
  if(_grb_more)
    list(REMOVE_DUPLICATES _grb_more)
    list(SORT _grb_more COMPARE NATURAL ORDER DESCENDING)
    list(APPEND _grb_names ${_grb_more})
  endif()
endif()
foreach(_v 140 130 120 110 100 95 91 90)
  list(APPEND _grb_names "gurobi${_v}")
endforeach()

find_library(GUROBI_LIBRARY NAMES ${_grb_names} HINTS "${GUROBI_HOME}/lib" "${GUROBI_HOME}/bin")
# The C++ interface: libgurobi_c++.a (Linux, macOS; libgurobi_g++X.Y.a are builds for other GCC releases),
# gurobi_c++md<year>.lib (Windows, dynamic runtime)
find_library(GUROBI_CXX_LIBRARY
  NAMES gurobi_c++ gurobi_g++8.5 gurobi_g++5.2 gurobi_c++md2019 gurobi_c++md2017 gurobi_c++md2015
  HINTS "${GUROBI_HOME}/lib")

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(GUROBI
  REQUIRED_VARS GUROBI_LIBRARY GUROBI_CXX_LIBRARY GUROBI_INCLUDE_DIR
  VERSION_VAR GUROBI_VERSION)
mark_as_advanced(GUROBI_INCLUDE_DIR GUROBI_LIBRARY GUROBI_CXX_LIBRARY)

if(GUROBI_FOUND AND NOT TARGET GUROBI::GUROBI_CXX)
  find_package(Threads REQUIRED)
  add_library(GUROBI::GUROBI_CXX INTERFACE IMPORTED)
  set_target_properties(GUROBI::GUROBI_CXX PROPERTIES
    INTERFACE_INCLUDE_DIRECTORIES "${GUROBI_INCLUDE_DIR}"
    INTERFACE_LINK_LIBRARIES "${GUROBI_CXX_LIBRARY};${GUROBI_LIBRARY};Threads::Threads")
endif()
