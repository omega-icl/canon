# Copyright (C) Benoit Chachuat, Imperial College London.
# All Rights Reserved.
# This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
# SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

# FindSLSQP -- SLSQP (modern Fortran edition, https://github.com/jacobwilliams/slsqp) built WITH the C binding of
# its reverse-communication routine (slsqp_c.f90: slsqp_c_create, slsqp_c_iterate, ...), for mc::NLPSLV_SLSQP
#
# Hint:    SLSQP_HOME (cache or environment variable): the installation prefix, holding lib/
# Results: SLSQP_FOUND, SLSQP_LIBRARIES; imported target SLSQP::SLSQP
#
# A library without the C binding is not accepted: the link of CANON would fail on slsqp_c_create.

include("${CMAKE_CURRENT_LIST_DIR}/CanonHelpers.cmake")
canon_home(SLSQP_HOME "SLSQP installation prefix (holding lib/libslsqp)")

find_library(SLSQP_LIBRARY NAMES slsqp HINTS "${SLSQP_HOME}/lib" "${SLSQP_HOME}/lib64" "${SLSQP_HOME}")

set(_slsqp_reason "")
if(SLSQP_LIBRARY)
  set(SLSQP_LIBRARIES "${SLSQP_LIBRARY}")
  canon_is_static("${SLSQP_LIBRARY}" _slsqp_static)
  if(_slsqp_static)
    canon_fortran_runtime(_slsqp_fortran)
    list(APPEND SLSQP_LIBRARIES ${_slsqp_fortran})
  endif()
  # the C binding
  if(NOT DEFINED SLSQP_HAS_C_BINDING OR NOT "${SLSQP_LIBRARY}" STREQUAL "${SLSQP_CHECKED_LIBRARY}")
    unset(SLSQP_HAS_C_BINDING CACHE)
    include(CheckCSourceCompiles)
    set(_slsqp_saved_libs "${CMAKE_REQUIRED_LIBRARIES}")
    set(_slsqp_saved_quiet "${CMAKE_REQUIRED_QUIET}")
    set(CMAKE_REQUIRED_LIBRARIES ${SLSQP_LIBRARIES})
    set(CMAKE_REQUIRED_QUIET ON)
    check_c_source_compiles(
      "void* slsqp_c_create(int, int, int); void slsqp_c_destroy(void*);
       int main(void){ void* h = slsqp_c_create(1, 0, 0); slsqp_c_destroy(h); return 0; }"
      SLSQP_HAS_C_BINDING)
    set(CMAKE_REQUIRED_LIBRARIES "${_slsqp_saved_libs}")
    set(CMAKE_REQUIRED_QUIET "${_slsqp_saved_quiet}")
    set(SLSQP_CHECKED_LIBRARY "${SLSQP_LIBRARY}" CACHE INTERNAL "SLSQP library the C binding was looked for in")
  endif()
  if(NOT SLSQP_HAS_C_BINDING)
    set(_slsqp_reason "${SLSQP_LIBRARY} does not provide the C binding (slsqp_c_create): build SLSQP with slsqp_c.f90")
  endif()
endif()

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(SLSQP
  REQUIRED_VARS SLSQP_LIBRARY SLSQP_HAS_C_BINDING
  REASON_FAILURE_MESSAGE "${_slsqp_reason}")
set(SLSQP_REASON "${_slsqp_reason}")   # why it was not found, for the caller's summary
mark_as_advanced(SLSQP_LIBRARY)

if(SLSQP_FOUND AND NOT TARGET SLSQP::SLSQP)
  add_library(SLSQP::SLSQP INTERFACE IMPORTED)
  set_target_properties(SLSQP::SLSQP PROPERTIES INTERFACE_LINK_LIBRARIES "${SLSQP_LIBRARIES}")
endif()
