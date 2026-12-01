# Building CANON with CMake

The CMake build mirrors those of MC++ and CRONOS: a header-only interface target (`canon_headers`, alias
`canon::headers`) carrying the include paths, compile definitions and link libraries; the `canon` Python extension
module with its `canon.pyi` type stub; the command-line solver `canon`; the check drivers registered with CTest.
The Make setup (`src/makefile`, `src/makeoptions.mk`) is unchanged and still works.

What is particular to CANON is the choice of solvers: each MIP solver, NLP solver and model reader is an option
that is taken when found, and the configuration ends with a table of what the build holds.

## Layout expected

```
<canonroot>/CMakeLists.txt
<canonroot>/cmake/                         find modules of the solvers, helpers
<canonroot>/src/*.hpp                      the CANON headers
<canonroot>/src/minlgo.cpp                 the command-line solver
<canonroot>/src/interface/*.cpp            the 13 binders (base mipslv nlpslv ffnlpslv minlpslv squad selim sred minlpref minlpbnd minlgo minlcp canon)
<canonroot>/src/interface/check_*.py       the Python checks
<canonroot>/test/<DIR>/check_*.cpp         the C++ check drivers
<canonroot>/extern/pybind11                optional vendored pybind11
<canonroot>/extern/slsqp                   SLSQP 1.6.2 with the C binding that mc::NLPSLV_SLSQP calls (see its README.md)
<mcpproot>/src/mc                          the MC++ headers                  (MCPP_ROOT)
<cronosroot>/src/ffblock.hpp               the one CRONOS header CANON uses  (CRONOS_ROOT)
```

## Configure, build, install

```
cmake -S <canonroot> -B build \
      -DMCPP_ROOT=<MC++ source tree, holding src/mc> \
      -DCRONOS_ROOT=<CRONOS source tree, holding src> \
      -DPYMCPP_DIR=<directory holding the pymcpp module> \
      -DCUSTOM_PYTHON_PATH=<virtual environment or python executable>
cmake --build build -j 4
cmake --build build --target check
cmake --install build --prefix <prefix>
```

`MCPP_ROOT` and `CRONOS_ROOT` are also read from the environment; without them, the directories `mcpp` and `cronos`
next to CANON's are tried.  The solvers are found from the variables that the Make setup reads, as environment or
cache variables (next section), so a shell where `make` works needs no more.

The binders are large template instantiations: each takes a few minutes and a few GB of memory to compile, so keep
`-j` well below the number of cores on a laptop.

The install step copies the headers to `<prefix>/include`, the module `canon` and its stub `canon.pyi` to
`<prefix>/lib` (`CANON_INSTALL_DIR`), the executable `canon` to `<prefix>/bin`, and the notebooks to
`<prefix>/notebook` (`CANON_NOTEBOOK_INSTALL_DIR`) with the model and network files that they read. One part
alone: `cmake --install build --prefix <prefix> --component <headers|python_modules|executables|notebooks>`.

## Solvers and model readers

Each is a three-state option `CANON_WITH_<NAME>`:

* `AUTO` (the default): used when found, left out otherwise;
* `ON`: required -- the configuration fails when it is not found;
* `OFF`: not looked for.

| option | found from | what it enables | licence |
|---|---|---|---|
| `CANON_WITH_GUROBI` | `GUROBI_HOME` (holding `include/`, `lib/`) | `mc::MIPSLV_GUROBI` (`CANON__USE_GUROBI`): MILP, MIQCP incl. nonconvex | commercial |
| `CANON_WITH_CPLEX` | `CPLEX_HOME` (the Studio directory, holding `cplex/`, `concert/`), `CPLEX_STUDIO_DIR<release>` | `mc::MIPSLV_CPLEX` (`CANON__USE_CPLEX`): MILP, convex MIQCP | commercial |
| `CANON_WITH_HIGHS` | `HIGHS_HOME`, or HiGHS's CMake package on `CMAKE_PREFIX_PATH` | `mc::MIPSLV_HIGHS` (`CANON__USE_HIGHS`): MILP | MIT |
| `CANON_WITH_IPOPT` | `IPOPT_HOME` (holding `include/coin-or/`, `lib/`), or `ipopt.pc` through pkg-config | `mc::NLPSLV_IPOPT` (`CANON__USE_IPOPT`) | EPL-2.0 |
| `CANON_WITH_SNOPT` | `SNOPT_HOME` | `mc::NLPSLV_SNOPT` (`CANON__USE_SNOPT`) | commercial |
| `CANON_WITH_SLSQP` | the library of `SLSQP_HOME` if given (it must hold the C binding `slsqp_c.F90`), otherwise built from `extern/slsqp` with a Fortran compiler | `mc::NLPSLV_SLSQP` (`CANON__USE_SLSQP`) | BSD |
| `CANON_WITH_TORCH` (default `OFF`) | `TORCH_PYTHON_PREFIX`, `LIBTORCH_HOME`, or the torch of the Python environment | `mc::NLPSLV_TORCH` and the Torch readers of MC++ (`MC__USE_TORCH`) | BSD |
| `CANON_WITH_MP` | `AMPLMP_HOME` | `.nl` files through the AMPL MP library (`CANON__WITH_MP`) | open source |
| `CANON_WITH_AMPL` | needs `CANON_WITH_MP`; `AMPL_HOME` or the `PATH` for the executable | `.mod` files through the AMPL executable, at run time (`CANON__WITH_AMPL`) | AMPL is commercial |
| `CANON_WITH_GAMS` | `GAMS_HOME` (the GAMS system directory), or the `gams` of the `PATH` | `.gms` files through the GAMS executable, at run time, and the GAMS C API (`CANON__WITH_GAMS`) | GAMS is commercial |

The configuration prints what it took, with the release and the library found, and why a component is left out:

```
-- CANON 5.0.0 -- solvers and model readers (-DCANON_WITH_<NAME>=AUTO|ON|OFF)
--   MIP solvers    GUROBI ON   14.0.0  /opt/gurobi1400/linux64/lib/libgurobi140.so
--                  CPLEX  OFF  not found: set CPLEX_HOME to the CPLEX Studio directory holding cplex/ and concert/
--                  HIGHS  ON   1.16.0  /opt/highs/lib/cmake/highs
--   NLP solvers    IPOPT  ON   3.14.20  /opt/ipopt/lib/libipopt.so
--   ...
```

Notes:

* **At least one MIP solver and one NLP solver** (Ipopt, SNOPT or SLSQP) are required; `-DCANON_REQUIRE_SOLVERS=OFF`
  lifts that.  mc::MIPSLV and mc::NLPSLV select among the solvers compiled in at run time; `canon.build_info()`,
  `MIPSLV.available` and `NLPSLV.available` report them.
* **Ipopt**: version 3.13 or later (headers under `coin-or/`).  A shared `libipopt` carries its own dependencies.  For
  a static one, pkg-config supplies them when `ipopt.pc` is installed; otherwise list them in
  `-DIPOPT_EXTRA_LIBRARIES="coinmumps;coinhsl;metis;lapack;blas;gfortran"`.
* **Linear solver of Ipopt**: nothing to configure.  The default of `mc::NLPSLV_IPOPT` (`LINMETH = AUTO`) is the first
  solver that can be used among MA57, MA27 and MUMPS, found at run time.  The HSL codes may not be redistributed, so
  a packaged Ipopt comes with MUMPS alone; an Ipopt 3.14 or later built without HSL loads the HSL routines from a
  shared library when there is one -- named by the option `HSLLIB`, else by the environment variable `CANON_HSLLIB`,
  else `libhsl` on the library search path.
* **SLSQP** is built from `extern/slsqp` (five Fortran files, a few seconds) unless `SLSQP_HOME` holds a library with
  the C binding; `-DCANON_SLSQP_VENDORED=ON` takes the sources regardless.  With gfortran they are compiled with
  `-frecursive`, which the use of SLSQP on several threads needs.
* **Gurobi**: the solver library is named after the release (`gurobi140`); it is read from `gurobi_c.h`.
* **HiGHS built with GPU support** (`CUPDLP_GPU`): its CMake package names the targets `CUDA::cudart`, `CUDA::cublas`
  and `CUDA::cusparse` without looking for the CUDA toolkit that defines them, and CMake stops on it when generating.
  CANON then links the shared `libhighs` itself, with the include directories of the package, and leaves the CUDA
  libraries that `libhighs` depends on to the loader, as the Make setup does; the table says so.  A static `libhighs`
  with GPU support needs the CUDA toolkit visible to CMake (`CUDAToolkit_ROOT`).
* **SLSQP, SNOPT, HSL**: a static Fortran library needs the Fortran runtime, found from the `gfortran` of the `PATH`
  (`-DCANON_FORTRAN_RUNTIME=...` overrides it).
* **Torch** is not on `AUTO`: it lengthens the build a lot, and it must be on exactly when `pymcpp` is built with
  `ENABLE_TORCH=ON` -- with `MC__USE_TORCH` the neural-network classes of MC++ hold Torch members, so the two modules
  must agree on it.  The configuration warns when the `pymcpp` it finds does not match.
* **AMPL and GAMS executables** are needed at run time only.  The one found at configuration time is compiled in
  (`CANON_AMPL_EXECUTABLE`, `CANON_GAMS_SYSDIR`; empty: the one of the `PATH` at run time), and the environment
  variables `AMPL_EXE` and `GAMS_EXE` override it at run time.  The GAMS reader also compiles four C files of the GAMS
  distribution (`gmomcc.c`, `gevmcc.c`, `optcc.c`, `palmcc.c`, from `CANON_GAMS_API_DIR`, by default
  `<GAMS_HOME>/apifiles/C/api`).

## Other options

| option | default | effect |
|---|---|---|
| `MC_INTERVAL_LIBRARY` | `BOOST` | interval backend, as MC++: BOOST, PROFIL (`PROFIL_HOME`), FILIB (`FILIB_HOME`), NONVERIFIED |
| `CANON_WITH_SOBOL` | ON | Sobol' sequences of Boost.Random in the multistart searches (`CANON__USE_SOBOL`) |
| `CANON_WITH_HSL` | OFF | HSL MC13/MC21/MC33 (`CRONOS__WITH_HSL`, licensed) for the block decompositions of `ffblock.hpp`; otherwise SuiteSparse BTF. `HSL_ROOT` is searched first |
| `CANON_ARMA_WRAPPER` | OFF | link Armadillo's runtime wrapper library instead of using Armadillo header-only with BLAS/LAPACK linked directly |
| `ENABLE_PYTHON` | ON | the `canon` module |
| `CANON_STUBS` | ON | generate and install `canon.pyi` (needs `pybind11-stubgen` and `pymcpp` importable; `PYMCPP_DIR` points at the directory holding `pymcpp` if it is not on the Python path) |
| `CANON_LTO` | OFF | link-time optimization of the module (a long link that takes much memory) |
| `CANON_BUILD_EXECUTABLE` | ON | the command-line solver, `build/bin/canon` (target `canon_exe`) |
| `ENABLE_EXAMPLES` | OFF | build the check drivers of `test/` and register them with CTest |
| `CANON_DRIVERS` | | more drivers of `test/` to build, e.g. `"MINLCP/ann_peaks;MINLGO/main"` |
| `CANON_SLSQP_VENDORED` | OFF | build SLSQP from `extern/slsqp` even when `SLSQP_HOME` holds a library |
| `CANON_CHECK_IPOPT_LINMETH` | | linear solver of Ipopt in the checks (`MA27`, `MA57`, ..., `MUMPS`), to run them with one in particular; empty: the default of `mc::NLPSLV_IPOPT`, the first available of MA57, MA27 and MUMPS |
| `CUSTOM_PYTHON_PATH` | | Python executable or virtual-environment root, as MC++ |

Required libraries, found as CRONOS finds them: Boost (headers and Program_options), Armadillo with BLAS and
LAPACK, Eigen, SuiteSparse BTF (`SUITESPARSE_ROOT`).  Of CRONOS, CANON uses the header `ffblock.hpp` alone: SUNDIALS,
SuperLU, KLU, UMFPACK and SPQR are not needed.

## Python

* `canon` uses `pymcpp`'s types (FFVar, FFGraph, ...) across the module boundary: **both modules must be built with
  the same pybind11 release** (v3.0.4 today, not v3.1.0) and the same compiler; rebuild both after a pybind11 or
  header change.  pybind11 is taken from `extern/pybind11` if present, else from `MCPP_ROOT/extern/pybind11` -- the
  one a `pymcpp` built from that tree uses -- else from an installed package, else fetched.
* `import canon` imports `pymcpp` (or `pymc`, the name in earlier builds), and refuses a `pymcpp` of another
  major.minor than the MC++ tree it was compiled against.
* `canon.__version__`, and `canon.build_info()`: the solvers and readers compiled in, the interval library, the
  MC++ and CRONOS releases compiled against.
* Installed into `${CMAKE_INSTALL_PREFIX}/lib` by default; for wheel builds with scikit-build-core, pass
  `-DCANON_INSTALL_DIR=.` and install only the `python_modules` component.

## Python checks: `make check`

```
cmake --build build --target check        # or: make -C build check
```
builds the `canon` module if needed, then runs pybind11-stubgen on it, which must report no error (a signature
holding the C++ name of a type, or a default value that is not a Python expression), then the check scripts of
`src/interface` in turn, stopping at the first failure: `check_READER.py`, `check_MIPSLV.py`, `check_NLPSLV.py`, `check_FFNLPSLV.py`, `check_MINLPSLV.py` and `check_SQUAD.py` once (they
go through the solvers compiled in), then `check_SELIM.py`, `check_SRED.py`, `check_MINLPREF.py`, `check_MINLPBND.py`,
`check_MINLGO.py` and `check_MINLCP.py` once **for each MIP solver compiled in**.  A script that exits with code 77
(nothing to test in this build) is reported as skipped.  The scripts take the modules from the directories of
`CANON_PYPATH`, which the target sets to the build directory followed by `PYMCPP_DIR`: they come ahead of the
directory of the script itself, where the modules of the Make setup sit, and each script prints the `canon` and
`pymcpp` files it runs.  By hand: `CANON_PYPATH=build:../mcpp/build python src/interface/check_NLPSLV.py`.  With `-DCANON_CHECK_IPOPT_LINMETH=MA27`, say, the checks that run
local searches with Ipopt are given that linear solver (`check_NLPSLV.py`, `check_FFNLPSLV.py`, `check_MINLPSLV.py`,
`check_MINLGO.py`, and the C++ drivers of the same names); without it they use the default.

## Tests

```
cmake -S <canonroot> -B build -DENABLE_EXAMPLES=ON ...
cmake --build build -j 4
ctest --test-dir build -LE slow --output-on-failure          # the quick set
ctest --test-dir build -L HIGHS --output-on-failure          # one MIP solver (labels: GUROBI, CPLEX, HIGHS)
ctest --test-dir build -L MINLCP --output-on-failure         # one directory
ctest --test-dir build -R check_MINLGO --output-on-failure   # one driver, every solver
```
The check drivers are those of the Make setup (`check_X` from `test/<DIR>/check_X.cpp`).  `check_MIPSLV`,
`check_NLPSLV`, `check_FFNLPSLV`, `check_MINLPSLV`, `check_SQUAD`, `check_SBBSLV` and `check_SBPSLV` are registered
once; `check_SAFEBND`, `check_SELIM`, `check_SRED`, `check_MINLPBND`, `check_MINLGO` and `check_MINLCP` once for each MIP
solver compiled in, as `check_X.<SOLVER>`; `test_roots.nl` reads `test/MINLCP/roots.nl` through the reader of AMPL
files.  Exit code 77 is reported as skipped.  A driver runs in `build/test/<DIR>`, where it leaves its output
files.  The two longest drivers, `check_MINLGO` and `check_MINLCP`, are labelled `slow` (`CANON_SLOW_TESTS`) with a
timeout of `CANON_SLOW_TEST_TIMEOUT` (1800 s); the others time out after `CANON_TEST_TIMEOUT` (300 s).

The other drivers of `test/` are examples, most of which need a particular solver, GAMS or Torch: they are built on
request with `-DCANON_DRIVERS="<DIR>/<name>;..."` (target `<DIR>_<name>`, executable `build/test/<DIR>/<name>`), and
are not registered with CTest.

## Using CANON from another CMake project

```
add_subdirectory(<canonroot> canon)
target_link_libraries(mydriver PRIVATE canon::headers)
```
`canon::headers` carries the include directories of CANON, MC++ and CRONOS, the definitions of the solvers compiled
in, and their libraries.
