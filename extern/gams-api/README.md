# GAMS C API, as CANON uses it

The files through which `mc::GAMSIO` (`src/gamsio.hpp`) reads the model that GAMS compiles, so that the reader of
GAMS files can be built without a GAMS installation -- in the Python wheels in particular.  They hold no part of GAMS:
they load the GAMS libraries (`joatdclib`, `optdclib`) at run time, from the directory of the `gams` executable that
the reader calls (`GAMS_EXE`, the GAMS system compiled in, the Python package gamspy_base, or the PATH).

## What is here

| file | origin |
|---|---|
| `gmomcc.c`, `gmomcc.h`, `gevmcc.c`, `gevmcc.h`, `optcc.c`, `optcc.h`, `palmcc.c`, `palmcc.h`, `gclgms.h` | GAMS 54.5 (`apifiles/C/api`), **unchanged** (GMO API version 29) |
| `LICENSE` | their licence (MIT), as stated in each file |

A build finds the API files of a GAMS installation first (`GAMS_HOME`, or the `gams` of the PATH, or
`CANON_GAMS_API_DIR`), and takes these otherwise.  The libraries of the GAMS system loaded at run time must accept
the API version of the files compiled in, which the files check when they load them (tested with GAMS 54.5 and
gamspy_base 54.7; an older GAMS may refuse them -- a source build then takes the API files of that GAMS).  To update them, copy the nine files of a
newer GAMS release here and change the release above.
