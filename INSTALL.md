# Installing CANON

## What CANON is

CANON is a header-only C++ library for the local and global optimisation of nonlinear and mixed-integer nonlinear
programs, and for the enclosure of their feasible sets by complete search.  It lives in the `mc::` namespace and is
built on [MC++](https://github.com/omega-icl/mcpp), whose directed acyclic graphs (DAGs) of factorable functions
provide the model representation, the automatic differentiation and the relaxations.

* **`MIPSLV`** and **`NLPSLV`** select a MIP solver (Gurobi, CPLEX, HiGHS) and a local NLP solver (Ipopt, SNOPT,
  SLSQP, the optimizers of PyTorch) at run time, among those compiled in.
* **`MINLPSLV`** finds local solutions of MINLPs, by outer approximation or branch-and-bound.
* **`NLPSENS`** and **`FFNLPSLV`** give the sensitivities of a local solution, and embed it in an MC++ DAG.
* **`MINLPREF`** and **`MINLPBND`** reformulate a model (with `SQUAD`, `SELIM`, `SRED`) and bound its global solution
  value rigorously.
* **`MINLGO`** solves to global optimality (strategies `NCVX`, `PWREF`, `FSBB`, `RSBB`); **`MINLCP`** encloses the set
  of points satisfying the constraints by branch-and-prune.
* **`ModelReader`** reads AMPL (`.nl`, `.mod`) and GAMS (`.gms`) models.

A Python module, `canon`, exposes all of this on top of PyMC++, MC++'s Python library (module `pymcpp`); the
command-line solver `canon` runs `MINLGO` on a model file.

For Python, the module is installed from PyPI (next section).  From source, CANON is built with **CMake** (sections 1
to 5, described in full in `BUILD_CMAKE.md`), which finds the solvers by itself and runs the checks.

## Installing from PyPI (Python)

```
pip install canon-mcpp            # imports as canon; installs pymcpp of the same release line
```

The wheels (Linux x86_64, macOS arm64, Windows x86_64; CPython 3.10 and later) carry HiGHS, Ipopt with MUMPS, SLSQP
and the AMPL MP library: nothing else is needed to solve a model built in code.  They are built
with every other component that does not need to be linked, and use it when it is found at run time:

| component | how to add it | licence | found from (first match) |
|---|---|---|---|
| Gurobi 12 or later | `pip install gurobipy`, or a Gurobi installation | the user's own (academic, WLS, server); the licence of gurobipy from pip is refused outside gurobipy | `CANON_GUROBI_LIBRARY`, `GUROBI_HOME`, the package gurobipy, the library search path |
| CPLEX 20.1 or later | `pip install cplex` (Community Edition, 1000 variables and constraints), or a CPLEX Optimization Studio | the Community Edition needs none; the Studio its own | `CANON_CPLEX_LIBRARY`, `CPLEX_HOME`, `CPLEX_STUDIO_DIR<release>`, the package cplex, the library search path |
| GAMS (`.gms` files) | `pip install gamspy` (its package gamspy_base holds a GAMS system), or a GAMS installation | the GAMS demo licence of gamspy_base limits the model size; a GAMS licence lifts it (`~/.local/share/GAMS/gamslice.txt` under Linux, written from an access code by `gamsgetkey <code> -o <file>` of gamspy_base; or that of a GAMS installation), a GAMSPy licence does not: GAMS accepts it only in the runs that GAMSPy starts | `GAMS_EXE`, the package gamspy_base, the `PATH` |
| AMPL (`.mod` files) | `pip install amplpy` then `python -m amplpy.modules install base`, or an AMPL installation | a licence other than the Community Edition: the Community Edition (free; Colab has a default one) refuses the command `write`, by which AMPL hands CANON the model as a `.nl` file | `AMPL_EXE`, the package ampl_module_base, the `PATH` |

The packages are looked for when `canon` is imported, and whether Gurobi and CPLEX can be used is decided the first time
it is asked: install them before `import canon`, or restart the Python session.  The default MIP solver is the first
that can be used among Gurobi, CPLEX and HiGHS, the Community Edition of CPLEX coming after HiGHS.  What was found:

```python
import canon
info = canon.build_info()
print(info["gurobi"], info["cplex"])     # library, release, usable, message (and community, for CPLEX)
print(info["gams"], info["ampl"])        # executable, where it was found, found
print(canon.MIPSLV.unavailable_reason(canon.MIPSLV.GUROBI))
```

**Gurobi on Google Colab.**  A named-user academic licence cannot be used on Colab, a Web License Service (WLS)
licence can.  Keep the content of its `gurobi.lic` in one of the notebook's secrets, `GUROBI_LICENSE` here, and write
its three entries (WLSACCESSID, WLSSECRET, LICENSEID) to a licence file before `import canon` -- as the notebook
`notebook/Colab_installation_check.ipynb` does:

```python
import os, pathlib, re
from google.colab import userdata
text = userdata.get("GUROBI_LICENSE")    # the content of gurobi.lic
entries = re.findall(r"(WLSACCESSID|WLSSECRET|LICENSEID)=([0-9a-fA-F-]+)", text)
lic = pathlib.Path("/content/gurobi.lic")
lic.write_text("".join("%s=%s\n" % entry for entry in entries))
os.environ["GRB_LICENSE_FILE"] = str(lic)
import canon
```

**Not in the wheels**: SNOPT, HSL (Ipopt loads an HSL library at run time where `CANON_HSLLIB` or the option `HSLLIB`
names one) -- a source build adds them.  `NLPSLV_TORCH` does not need LibTorch: CANON carries the optimizers of
PyTorch it uses (`extern/torch`).

## Requirements

| dependency | version | role |
|---|---|---|
| C++ compiler | C++20 | developed and tested with GCC |
| CMake | >= 3.18 | |
| MC++ | v5 source tree | headers read from `<MC++>/src/mc` |
| CRONOS | source tree holding `src/ffblock.hpp` | that header alone, for the block decompositions |
| Boost | | intervals (with MC++'s default interval backend), program options (the command-line solver), Sobol' sequences |
| BLAS / LAPACK, Armadillo | | dense linear algebra |
| Eigen | >= 3.3 | |
| SuiteSparse BTF | | block triangular forms (`ffblock.hpp`); HSL MC13/MC21/MC33 instead with `CANON_WITH_HSL=ON` |
| a MIP solver | Gurobi (12 or later, at run time), CPLEX (20.1 or later, at run time) or HiGHS | at least one; Gurobi and CPLEX are loaded at run time, not linked |
| an NLP solver | Ipopt (>= 3.13), SNOPT or SLSQP | at least one; SLSQP is built from `extern/slsqp` with a Fortran compiler |
| AMPL MP | optional | `.nl` files; with the AMPL executable, `.mod` files |
| GAMS | optional | `.gms` files |
| LibTorch | optional (`CANON_WITH_TORCH=ON`) | the check `check_TORCH_OPTIM` and the C++ drivers that use the Torch parts of MC++; not the `canon` module, and not `NLPSLV_TORCH` |
| Python | 3.10+ (development headers) | for the `canon` module |
| pybind11 | **>= 3.0.3, not 3.1.0** (3.0.4 recommended) | Python bindings |
| pybind11-stubgen | optional | generates the `canon.pyi` type stub, and checks it in `make check` |
| Doxygen | optional | the API documentation, and its check in `make check` |

## 1. Build MC++ and `pymcpp` first

The `canon` module passes MC++ objects (`FFVar`, `FFGraph`, ...) to and from `pymcpp`.  pybind11 shares types between
two modules only when both were built against the same internals, so:

* build `pymcpp` with **the same pybind11 release** (3.0.4) as `canon`;
* build both from **the same MC++ headers**, and rebuild both after any MC++ header change.  A mismatch typically
  shows as `free(): invalid pointer` or a segmentation fault as soon as the two modules exchange objects;
* `pymcpp` may be built with or without Torch (`ENABLE_TORCH`): the `canon` module does not link LibTorch, whatever
  `CANON_WITH_TORCH`.

`import canon` refuses a `pymcpp` of another major.minor release than the MC++ headers it was compiled against.

## 2. Configure

```
cmake -S <canon> -B build \
      -DMCPP_ROOT=<MC++ source tree> \
      -DCRONOS_ROOT=<CRONOS source tree> \
      -DPYMCPP_DIR=<directory holding the pymcpp module>
```

`MCPP_ROOT` and `CRONOS_ROOT` are also read from the environment; without them, the directories `mcpp` and `cronos`
next to CANON's are tried.  Each solver and model reader is an option `CANON_WITH_<NAME>`, `AUTO` by default (taken
when found), `ON` (required) or `OFF`, found from the variables `HIGHS_HOME`, `IPOPT_HOME`, `SNOPT_HOME`,
`AMPLMP_HOME`, `GAMS_HOME`, ... (as CMake or environment variables; see `BUILD_CMAKE.md`).  Gurobi needs nothing at
build time: its library (Gurobi 12 or later) is loaded at run time, from `CANON_GUROBI_LIBRARY`, `GUROBI_HOME`, the
package gurobipy or the library search path, and needs a licence of its own -- the licence that comes with gurobipy
from pip works only from gurobipy.  Nor does CPLEX: its library (CPLEX 20.1 or later) is loaded at run time, from
`CANON_CPLEX_LIBRARY`, the CPLEX Optimization Studio in `CPLEX_HOME`, the package cplex (the Community Edition,
limited to 1000 variables and constraints) or the library search path.  The configuration ends with a table of what the build holds, and why a component is left out.

| variable (cache or environment) | points at |
|---|---|
| `MCPP_ROOT` | the MC++ source tree |
| `CRONOS_ROOT` | the CRONOS source tree |
| `PYMCPP_DIR` | the directory holding `pymcpp`, if it is not on the Python path |
| `CUSTOM_PYTHON_PATH` | a Python executable or virtual environment, as for MC++ |
| `<SOLVER>_HOME` | a solver installed outside the standard places (table in `BUILD_CMAKE.md`) |

pybind11 is taken from `extern/pybind11` if present, else from MC++'s `extern/pybind11`, else from an installed
pybind11 package, else v3.0.4 is fetched from GitHub.  An unacceptable release is refused with the fix.

Main options (all listed in `BUILD_CMAKE.md`):

| option | default | |
|---|---|---|
| `CANON_WITH_GUROBI`, `_CPLEX`, `_HIGHS` | AUTO | MIP solvers |
| `CANON_WITH_IPOPT`, `_SNOPT`, `_SLSQP` | AUTO | NLP solvers |
| `CANON_WITH_TORCH` | OFF | LibTorch, for `check_TORCH_OPTIM` and the C++ drivers only (`NLPSLV_TORCH` is always built) |
| `CANON_WITH_MP`, `_AMPL`, `_GAMS` | AUTO | model readers |
| `CANON_WITH_HSL` | OFF | HSL MC13/MC21/MC33 for the block decompositions, instead of SuiteSparse BTF |
| `MC_INTERVAL_LIBRARY` | BOOST | as MC++ (BOOST, PROFIL, FILIB, NONVERIFIED) |
| `ENABLE_PYTHON` | ON | the `canon` module and its stub |
| `CANON_BUILD_EXECUTABLE` | ON | the command-line solver `canon` |
| `ENABLE_EXAMPLES` | OFF | the check drivers of `test/`, registered with CTest |

## 3. Build and check

```
cmake --build build -j 4
cmake --build build --target check
```

The binders are large template instantiations: each takes a few minutes and a few GB of memory, so keep `-j` well
below the number of cores on a laptop.  `check` verifies the sources -- the version written in each file, the licence
headers, the Doxygen pages (no warning, when Doxygen is installed), the documentation of the environment variables,
the type stub -- then runs the Python check scripts of `src/interface` against the freshly built module, those that
take a MIP solver once for each MIP solver compiled in, stopping at the first failure.

## 4. Test drivers (optional)

```
cmake -S <canon> -B build -DENABLE_EXAMPLES=ON ...
cmake --build build -j 4
ctest --test-dir build -LE slow --output-on-failure       # the quick set
ctest --test-dir build -L slow --output-on-failure        # check_MINLGO and check_MINLCP (minutes each)
ctest --test-dir build -L reader --output-on-failure      # the model readers
```

The check drivers `test/<DIR>/check_*.cpp` are registered once, or once for each MIP solver compiled in, with labels
by directory and by solver; the reader tests read the models of `test/Reader` in each format the build reads.

## 5. Install

```
cmake --install build --prefix <prefix>
```

installs the headers in `<prefix>/include`, the `canon` module and `canon.pyi` in `<prefix>/lib`
(`CANON_INSTALL_DIR`), the command-line solver in `<prefix>/bin`, and the notebooks with the model files they read in
`<prefix>/notebook`.  Use `canon` from Python with `<prefix>/lib` and `pymcpp`'s directory on the Python path:

```python
import pymcpp, canon
print( canon.build_info() )      # the solvers and readers compiled in
```

The tutorials in `notebook/` (`NLPSLV_tutorial`, `MINLGO_tutorial`, ...) are the best starting point.  The API
documentation: `cmake --build build --target doc`, then `build/doc/html/index.html`.

## Troubleshooting

| symptom | cause |
|---|---|
| `free(): invalid pointer` or a crash when `canon` and `pymcpp` exchange objects | the two modules were built from different MC++ headers or pybind11 releases: rebuild both from clean |
| `import canon` fails with `install pymcpp~=X.Y` | the `pymcpp` found is of another major.minor than the MC++ headers `canon` was compiled against |
| `No MIP solver found` or `No NLP solver found` at configuration | set the `<SOLVER>_HOME` of one (the table at the end of the configuration says why each was left out), or `-DCANON_REQUIRE_SOLVERS=OFF` for a build without |
| `extern/pybind11 is pybind11 3.1.0` | check out v3.0.4 there, or remove `extern/pybind11` |
| `MIPSLV::Exceptions` `UNAVAILABLE`, or strategy `NCVX` refused | the solver selected cannot be used -- `MIPSLV.unavailable_reason(solver)` tells why, and for Gurobi and CPLEX `canon.build_info()["gurobi"]` and `["cplex"]` the library found; `NCVX` needs Gurobi: select `PWREF`, `FSBB` or `RSBB` with another MIP solver |
| `make check` stops at `gen_environment.py --check` | the code reads an environment variable that `docs/doxygen/ENVIRONMENT.md` does not document: describe it in `tools/gen_environment.py`, then `cmake --build build --target gen-environment` |
| `make check` stops at `update_licence_header.py --check` | a new source file without the project's header: `python tools/update_licence_header.py` adds it |
| `PIP license can only be used from gurobipy interface` for GUROBI | the Gurobi library found is that of gurobipy, with the licence that pip installed: Gurobi needs a licence of your own (academic, WLS, licence server; `GRB_LICENSE_FILE`), with a Gurobi installation in `GUROBI_HOME` or the library of gurobipy |
| `Community Edition. Problem size limits exceeded` for CPLEX (error 1016) | the CPLEX library found is that of the Python package cplex, limited to 1000 variables and 1000 constraints: point `CPLEX_HOME` (or `CANON_CPLEX_LIBRARY`) at a CPLEX Optimization Studio, or select another MIP solver |
| a `.gms` file is not read: `GAMS did not write the model as an AMPL .nl file`, or `The model calls the GAMS function ...` | a GAMS model is read through an AMPL `.nl` file that GAMS writes, which does not cover every function of GAMS (`errorf`, `entropy`, `sigmoid`, `sign`, `signpower`, `log2`, `arctan2`): `canon.GAMSIO.options.ROUTE = canon.GAMSIO.API` (in C++, `mc::GAMSIO::options.ROUTE = mc::GAMSIO::API`) reads it through the GAMS libraries instead |
| ``version `GLIBCXX_3.4.26' not found`` when a `.gms` file is read with `GAMSIO.API` | the GAMS libraries need a more recent C++ runtime library (libstdc++) than the system one (RHEL 8 and its derivatives), which Python has loaded already: keep the default route (`GAMSIO.NL`), or start Python with `LD_PRELOAD=<GAMS system directory>/libstdc++.so.6` |
| Gurobi under WSL2 refuses its licence after a restart | the MAC address of WSL2 changes at each start, and a licence tied to the machine no longer matches it: give the network adapter a fixed address at each start, e.g. from `~/.bashrc` (`sudo ip link add bond0 type bond`, then `ip link set dev bond0 address <MAC>` while it is down, renamed `eth1` and up), or use a WLS licence |

## Licence

CANON is published under the Eclipse Public License 2.0, with the GNU General Public License, version 2 or later, as
a Secondary License (see [LICENSE](LICENSE)).  The solvers, model readers and libraries it can be built with keep
their own licences (see `BUILD_CMAKE.md`).
