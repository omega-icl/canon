# Copyright (C) Benoit Chachuat, Imperial College London.
# All Rights Reserved.
# This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
# SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

# FindSNOPT -- SNOPT 7 with its C++ interface (snoptProblem.hpp), for mc::NLPSLV_SNOPT
#
# Hint:    SNOPT_HOME (cache or environment variable): the installation prefix, holding include/ and lib/ (SNOPT
#          configured --with-cpp)
# Results: SNOPT_FOUND, SNOPT_INCLUDE_DIR, SNOPT_LIBRARIES; imported target SNOPT::SNOPT

include("${CMAKE_CURRENT_LIST_DIR}/CanonHelpers.cmake")
canon_home(SNOPT_HOME "SNOPT installation prefix (holding include/snoptProblem.hpp and lib/)")

find_path(SNOPT_INCLUDE_DIR snoptProblem.hpp HINTS "${SNOPT_HOME}/include" "${SNOPT_HOME}/include/snopt7")
find_library(SNOPT_CPP_LIBRARY NAMES snopt7_cpp HINTS "${SNOPT_HOME}/lib" "${SNOPT_HOME}/lib64")
# the solver itself: a dependency of the shared snopt7_cpp, and needed on the link line with static libraries
find_library(SNOPT_LIBRARY NAMES snopt7 HINTS "${SNOPT_HOME}/lib" "${SNOPT_HOME}/lib64")

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(SNOPT REQUIRED_VARS SNOPT_CPP_LIBRARY SNOPT_INCLUDE_DIR)
mark_as_advanced(SNOPT_INCLUDE_DIR SNOPT_CPP_LIBRARY SNOPT_LIBRARY)

if(SNOPT_FOUND)
  set(SNOPT_LIBRARIES "${SNOPT_CPP_LIBRARY}")
  if(SNOPT_LIBRARY)
    list(APPEND SNOPT_LIBRARIES "${SNOPT_LIBRARY}")
  endif()
  canon_is_static("${SNOPT_CPP_LIBRARY}" _snopt_static)
  if(_snopt_static)
    canon_fortran_runtime(_snopt_fortran)
    list(APPEND SNOPT_LIBRARIES ${_snopt_fortran})
  endif()
  if(NOT TARGET SNOPT::SNOPT)
    add_library(SNOPT::SNOPT INTERFACE IMPORTED)
    set_target_properties(SNOPT::SNOPT PROPERTIES
      INTERFACE_INCLUDE_DIRECTORIES "${SNOPT_INCLUDE_DIR}"
      INTERFACE_LINK_LIBRARIES "${SNOPT_LIBRARIES}")
  endif()
endif()
