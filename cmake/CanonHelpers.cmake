# Copyright (C) Benoit Chachuat, Imperial College London.
# All Rights Reserved.
# This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
# SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

# Helpers of the CANON build: three-state options, hints from <NAME>_HOME variables, the Fortran runtime.

include_guard(GLOBAL)

# canon_option(<NAME> <default> <doc>)
#
# Three-state cache option CANON_WITH_<NAME>, AUTO | ON | OFF:  AUTO uses the component when it is found and goes on
# without it otherwise; ON requires it (the configuration fails when it is not found); OFF does not look for it.
# Any CMake boolean is accepted for ON and OFF.  Sets CANON_REQ_<NAME> to AUTO, ON or OFF in the caller's scope.
function(canon_option name default doc)
  set(_opt CANON_WITH_${name})
  set(${_opt} "${default}" CACHE STRING "${doc} (AUTO, ON or OFF)")
  set_property(CACHE ${_opt} PROPERTY STRINGS AUTO ON OFF)
  string(TOUPPER "${${_opt}}" _v)
  if(_v STREQUAL "AUTO")
    set(_r AUTO)
  elseif(_v MATCHES "^(ON|YES|TRUE|Y|[1-9][0-9]*)$")
    set(_r ON)
  elseif(_v MATCHES "^(OFF|NO|FALSE|N|0|)$")
    set(_r OFF)
  else()
    message(FATAL_ERROR "${_opt}='${${_opt}}': expected AUTO, ON or OFF")
  endif()
  set(CANON_REQ_${name} ${_r} PARENT_SCOPE)
endfunction()

# canon_home(<NAME>_HOME <doc>)
#
# Cache variable <NAME>_HOME, an installation prefix, initialised from the environment variable of the same name --
# the variable the Make setup (src/makeoptions.mk) reads.  Backslashes are turned into forward slashes.
macro(canon_home var doc)
  set(${var} "$ENV{${var}}" CACHE PATH "${doc}")
  if(${var})
    file(TO_CMAKE_PATH "${${var}}" ${var})
  endif()
endmacro()

# canon_fortran_runtime(<out var>)
#
# Libraries to link after a static library written in Fortran (SLSQP, SNOPT, HSL).  CANON_FORTRAN_RUNTIME (cache)
# overrides the search.  Otherwise the libgfortran of the gfortran found in the PATH, by its full path -- needed with
# a C++ compiler other than GCC, whose driver does not search GCC's directories; failing that the bare name
# "gfortran", which GCC's driver resolves on its own.
function(canon_fortran_runtime outvar)
  set(CANON_FORTRAN_RUNTIME "" CACHE STRING "Fortran runtime libraries for the static Fortran libraries (default: libgfortran)")
  if(CANON_FORTRAN_RUNTIME)
    set(${outvar} ${CANON_FORTRAN_RUNTIME} PARENT_SCOPE)
    return()
  endif()
  if(NOT DEFINED CANON_GFORTRAN_LIBRARY)
    set(_lib "gfortran")
    if(NOT MSVC)
      find_program(CANON_GFORTRAN NAMES gfortran)
      mark_as_advanced(CANON_GFORTRAN)
      if(CANON_GFORTRAN)
        foreach(_suffix "${CMAKE_SHARED_LIBRARY_SUFFIX}" "${CMAKE_STATIC_LIBRARY_SUFFIX}")
          execute_process(
            COMMAND "${CANON_GFORTRAN}" "-print-file-name=libgfortran${_suffix}"
            OUTPUT_VARIABLE _f
            OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
          if(IS_ABSOLUTE "${_f}" AND EXISTS "${_f}")
            get_filename_component(_lib "${_f}" REALPATH)
            break()
          endif()
        endforeach()
      endif()
    endif()
    set(CANON_GFORTRAN_LIBRARY "${_lib}" CACHE INTERNAL "Fortran runtime library found for CANON")
  endif()
  set(${outvar} ${CANON_GFORTRAN_LIBRARY} PARENT_SCOPE)
endfunction()

# canon_is_static(<library file> <out var>): ON when the file is a static library (.a; a .lib is as likely an
# import library, and is not taken as static)
function(canon_is_static lib outvar)
  get_filename_component(_ext "${lib}" LAST_EXT)
  if(_ext STREQUAL ".a")
    set(${outvar} ON PARENT_SCOPE)
  else()
    set(${outvar} OFF PARENT_SCOPE)
  endif()
endfunction()
