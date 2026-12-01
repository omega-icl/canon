# Copyright (C) Benoit Chachuat, Imperial College London.
# All Rights Reserved.
# This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
# SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

# FindAMPLMP -- the AMPL MP library (https://github.com/ampl/mp), for reading .nl files (mc::AMPLIO)
#
# Hint:    AMPLMP_HOME (cache or environment variable): the installation prefix, holding include/mp/ and lib/
# Results: AMPLMP_FOUND, AMPLMP_INCLUDE_DIR, AMPLMP_LIBRARY; imported target AMPLMP::mp

include("${CMAKE_CURRENT_LIST_DIR}/CanonHelpers.cmake")
canon_home(AMPLMP_HOME "AMPL MP installation prefix (holding include/mp/nl.h and lib/)")

find_path(AMPLMP_INCLUDE_DIR mp/nl.h HINTS "${AMPLMP_HOME}/include")
find_library(AMPLMP_LIBRARY NAMES mp HINTS "${AMPLMP_HOME}/lib" "${AMPLMP_HOME}/lib64")

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(AMPLMP REQUIRED_VARS AMPLMP_LIBRARY AMPLMP_INCLUDE_DIR)
mark_as_advanced(AMPLMP_INCLUDE_DIR AMPLMP_LIBRARY)

if(AMPLMP_FOUND AND NOT TARGET AMPLMP::mp)
  add_library(AMPLMP::mp INTERFACE IMPORTED)
  set(_mp_libs "${AMPLMP_LIBRARY}" ${CMAKE_DL_LIBS})
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    list(APPEND _mp_libs rt)
  endif()
  # SYSTEM: the headers of MP are not held to CANON's warning flags (-isystem in the Make setup)
  set_target_properties(AMPLMP::mp PROPERTIES
    INTERFACE_INCLUDE_DIRECTORIES "${AMPLMP_INCLUDE_DIR}"
    INTERFACE_SYSTEM_INCLUDE_DIRECTORIES "${AMPLMP_INCLUDE_DIR}"
    INTERFACE_LINK_LIBRARIES "${_mp_libs}")
endif()
