# Copyright (C) Benoit Chachuat, Imperial College London.
# All Rights Reserved.
# This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
# SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

# Run one check of `make check` (script mode):
#   cmake -DCANON_CHECK_PYTHON=<python> -DCANON_CHECK_SCRIPT=<check_X.py> [-DCANON_CHECK_ARGS="a b"] -P CanonRunCheck.cmake
# The exit code 77 of a check means "nothing to test in this build" (a solver that is not compiled in): the check
# is reported as skipped and the run goes on.  Any other non-zero code stops it.

if(NOT CANON_CHECK_PYTHON OR NOT CANON_CHECK_SCRIPT)
  message(FATAL_ERROR "CanonRunCheck.cmake: CANON_CHECK_PYTHON and CANON_CHECK_SCRIPT are required")
endif()
set(_args "")
if(CANON_CHECK_ARGS)
  separate_arguments(_args UNIX_COMMAND "${CANON_CHECK_ARGS}")
endif()
get_filename_component(_name "${CANON_CHECK_SCRIPT}" NAME)
string(REPLACE ";" " " _shown "${_name};${_args}")
message("== ${_shown}")
execute_process(COMMAND "${CANON_CHECK_PYTHON}" "${CANON_CHECK_SCRIPT}" ${_args} RESULT_VARIABLE _rc)
if(_rc STREQUAL "77")
  message("== ${_shown}: SKIPPED (exit code 77: nothing to test in this build)")
elseif(NOT _rc STREQUAL "0")
  message(FATAL_ERROR "${_shown}: FAILED (exit code ${_rc})")
endif()
