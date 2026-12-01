# SLSQP, as CANON uses it

The sources that `mc::NLPSLV_SLSQP` (`src/nlpslv_slsqp.hpp`) needs, so that CANON can be built without a separate
installation of SLSQP.

## What is here

| file | origin |
|---|---|
| `src/slsqp_kinds.F90`, `src/slsqp_support.F90`, `src/bvls_module.f90`, `src/slsqp_core.f90` | [jacobwilliams/slsqp](https://github.com/jacobwilliams/slsqp), release 1.6.2 (commit `e28b14f`), **unchanged** |
| `src/slsqp_c.F90` | added for CANON: a C binding of the reverse-communication routine `slsqp` of `slsqp_core` |
| `LICENSE` | the licence of SLSQP (BSD 3-Clause; the original code of D. Kraft under the licence that follows it) |

The object-oriented interface of SLSQP (`slsqp_module.f90`) is left out: it keeps its work array private, so the
Lagrange multipliers cannot be read, and it drives the evaluations through Fortran procedure pointers.  The C binding
calls the routine underneath instead: the caller evaluates the functions and gradients when `mode` asks for them, and
reads the multipliers at the end.

```c
void* slsqp_c_create(int n, int m, int meq);   /* m constraints, equalities first */
void  slsqp_c_reset(void* h);                  /* before reusing a state for a new solve */
void  slsqp_c_destroy(void* h);
void  slsqp_c_iterate(void* h, double* x, const double* xl, const double* xu, double f,
                      const double* c, const double* g, const double* a,
                      double* acc, int* iter, int* mode,
                      double alphamin, double alphamax, double tolf, double toldf, double toldx,
                      int max_iter_ls, int nnls_mode, double infinite_bound);
void  slsqp_c_multipliers(void* h, double* y); /* m multipliers: grad f = sum_j y_j grad c_j */
```

Each state owns all the solver data, so separate states can be driven from separate threads -- provided the
compiler keeps the local arrays off static storage: `-frecursive` (or `-fopenmp`) with gfortran.

## How it is built

* **CMake**: nothing to do.  With a Fortran compiler at hand, `CANON_WITH_SLSQP` compiles these five files into a
  static library that is linked into CANON (with `-frecursive` under gfortran).  A library given with `SLSQP_HOME` is
  used instead when it holds the C binding; `-DCANON_SLSQP_VENDORED=ON` takes these sources regardless.
* **Make**: build a library once, and point `SLSQP_HOME` of `src/makeoptions.mk` at it:

```
cd extern/slsqp && mkdir -p lib
gfortran -O2 -fPIC -frecursive -c src/slsqp_kinds.F90 src/slsqp_support.F90 src/bvls_module.f90 src/slsqp_core.f90 src/slsqp_c.F90
ar rcs lib/libslsqp.a slsqp_kinds.o slsqp_support.o bvls_module.o slsqp_core.o slsqp_c.o && rm -f *.o *.mod
export SLSQP_HOME=$PWD
```

## Updating

Replace the four upstream files by those of a later release of SLSQP, and check that `slsqp_c.F90` still compiles
against `slsqp_core` (it uses `slsqp`, `slsqpb_data` and `linmin_data`); then run `check_NLPSLV`.
