<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/canon-logo-dark.svg">
    <img src="docs/images/canon-logo.svg" alt="CANON logo" width="300">
  </picture>
</p>

# CANON: Complete-Search Algorithms for Nonlinear Optimisation on Factorable-Function DAGs

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/omega-icl/canon/blob/5.x/notebook/Colab_installation_check.ipynb)

CANON is a header-only C++ library for the local and global optimisation of nonlinear and mixed-integer nonlinear
programs (NLP, MINLP), and for the enclosure of the feasible sets of such models by complete search.  It is written
in C++ for execution speed, with Python binders in the module `canon` through
[pybind11](https://pybind11.readthedocs.io/), and a command-line solver, `canon`, for models read from file.

CANON is built on [MC++](https://github.com/omega-icl/mcpp): models are declared on MC++'s directed acyclic graphs
(DAGs) of factorable functions, which provide the symbolic representation, the automatic differentiation, and the
bounds and relaxations -- interval, McCormick, polynomial models, polyhedral relaxations -- that the complete searches
rely on.  Any operation of an MC++ DAG can enter a model, external operations included: a neural network, or the
solution of a dynamic system by [CRONOS](https://github.com/omega-icl/cronos); and a local solution computed by CANON
can itself become an external operation of a DAG.

## Capabilities

* **Run-time choice of solvers** (`MIPSLV`, `NLPSLV`): one interface to the MIP solvers Gurobi, CPLEX and HiGHS, and
  to the local NLP solvers Ipopt, SNOPT, SLSQP and the optimizers of PyTorch (ported in `extern/torch`), selected at
  run time among those compiled in, with options common to all and the complete options of each.  `MIPSLV` can return safe bounds -- LP bounds recomputed
  from the duals in interval arithmetic, infeasibility certified by a Farkas ray -- so that a relaxation solved in
  floating-point arithmetic gives a valid bound.
* **Local optimisation** (`NLPSLV`, `MINLPSLV`): NLPs from a given point, from several points (multistart on Sobol'
  sequences) or over interval bounds; MINLPs by outer approximation (after DICOPT) or by branch-and-bound on the
  integer variables, with an NLP relaxation at each node.
* **Sensitivity of local solutions** (`NLPSENS`, `FFNLPSLV`): the first-order derivatives of a local solution -- point,
  optimal value, multipliers -- with respect to the parameters of the model, independent of the solver that found
  it; and the local solution of a parametric NLP as an external operation of an MC++ DAG, differentiated through
  these sensitivities, to compose a bilevel or sequential problem.
* **Reformulation** (`MINLPREF`, with `SQUAD`, `SELIM`, `SRED`): lifting of the nonlinear subexpressions, quadratic
  forms of sparse polynomials with the fewest auxiliary variables (`SQUAD`), elimination of variables through
  invertible equality constraints, chosen by a MIP or a greedy heuristic (`SELIM`) and optionally proven uniquely
  solvable over the variable ranges, and the reduction constraints implied by polynomial equalities (`SRED`).
* **Bounding** (`MINLPBND`): rigorous lower bounds on the global solution value from polyhedral relaxations of the
  DAG -- decomposition-relaxation-linearisation, sparse Chebyshev models, quadratic and polynomial cuts, piecewise
  refinement -- solved by the MIP solver, with constraint propagation and optimisation-based bound tightening.
* **Global optimisation** (`MINLGO`): four strategies on the same preprocessing and options -- `NCVX`, a single
  relaxation retaining the quadratic, nonlinear and disjunctive terms, solved to global optimality by Gurobi;
  `PWREF`, a hierarchy of piecewise-linear relaxations refined with breakpoints; `FSBB` and `RSBB`, spatial
  branch-and-bound in the full space (the default), or in the reduced space after elimination of variables.
* **Constraint propagation and feasibility analysis** (`MINLCP`): the set of points satisfying the constraints of a
  mixed-integer model, enclosed by branch-and-prune into boxes proven inner, boxes proven infeasible and discarded,
  and undecided boxes refined to a tolerance -- e.g. every solution of a system of nonlinear equations.
* **Model readers** (`ModelReader`): models read from AMPL `.nl` files through the AMPL MP library, `.mod` files
  through the AMPL executable, and GAMS `.gms` files through GAMS, onto an MC++ DAG.
* **Python** (`canon`): all of the above from Python, on top of PyMC++ (MC++'s Python library, module `pymcpp`),
  with a `.pyi` type stub for editors; `canon.build_info()` reports the solvers and readers a build holds.

The tutorials and applications in `notebook/` (Jupyter notebooks; see [notebook/README.md](notebook/README.md)):
`NLPSLV_tutorial`, `MINLPSLV_tutorial`, `MINLPBND_tutorial`, `MINLGO_tutorial`, `MINLGO_elimination_tutorial`,
`MINLCP_tutorial`, `MINLCP_integer_tutorial` and `Reader_tutorial` introduce one class each;
`Semibatch_optimization`, `Semibatch2_optimization` and `Batch_optimization` optimise dynamic systems simulated by
CRONOS; `NeuralNet_optimization`, `HDA_optimization`, `Robust_optimization`, `Peaks_ANN_analysis`,
`Roots_identification` and `Bifurcation_analysis` combine several classes on neural networks, a process flowsheet,
robust optimisation with nonlinear programs inside a nonlinear program, systems of equations and the bifurcations of
dynamic systems.  They are also rendered in the documentation (below).  `Colab_installation_check` installs
`canon-mcpp` from PyPI on Google Colab -- open it with the badge at the top -- and shows its use with Gurobi, CPLEX,
GAMS, AMPL and the HSL linear solvers of Ipopt.

## Configuration

CANON is configured through its options -- `MINLGO::Options`, `NLPSLV::Options`, ... -- nested as the classes are
(`options.MINLPBND.MIPSLV.SOLVER`, say), and available in Python as `options` on each object with their documentation.
The command-line solver reads the same options from an option file or as `--KEY VALUE`.  A few environment variables
remain -- where to find the AMPL and GAMS executables and the HSL library at run time -- and none is needed to solve
a model built in code; they are listed in [docs/doxygen/ENVIRONMENT.md](docs/doxygen/ENVIRONMENT.md).

## Installing from PyPI

```
pip install canon-mcpp                     # imports as `canon`; pymcpp is installed with it
```

The wheels carry HiGHS, Ipopt with MUMPS, SLSQP and the optimizers of PyTorch; Gurobi and CPLEX are loaded at run
time from the user's own installation or from their Python packages -- see
[INSTALL.md](INSTALL.md#installing-from-pypi-python).

## Setting up CANON

CANON depends on MC++ (v5) and the header `ffblock.hpp` of CRONOS, Boost, BLAS/LAPACK, Armadillo, Eigen and
SuiteSparse BTF; on at least one MIP solver (Gurobi, CPLEX or HiGHS) and one NLP solver (Ipopt, SNOPT or SLSQP); and on
Python with pybind11 for the `canon` module.  Gurobi and CPLEX are needed at run time only: CANON loads the library of
a Gurobi installation, or that of the Python package gurobipy, with the user's licence, and that of a CPLEX
Optimization Studio, or of the Python package cplex (the size-limited Community Edition).  Refer to [INSTALL.md](INSTALL.md) for the installation guide and to
[BUILD_CMAKE.md](BUILD_CMAKE.md) for the complete list of build options.

```
cmake -S . -B build -DMCPP_ROOT=<MC++ source tree> -DCRONOS_ROOT=<CRONOS source tree> \
      -DPYMCPP_DIR=<directory holding pymcpp>
cmake --build build -j 4
cmake --build build --target check        # the source checks and the Python check scripts
cmake --install build --prefix <prefix>
```

## Documentation

The documentation is on Read the Docs, in one site for the Python module and the C++ library:

* [canon-mcpp.readthedocs.io](https://canon-mcpp.readthedocs.io/en/latest/) -- the Python module `canon`: a
  quickstart, the tutorial notebooks and the API reference;
* [C++ reference](https://canon-mcpp.readthedocs.io/en/latest/cpp/index.html) -- the C++ library, generated with
  [Doxygen](https://www.doxygen.nl) from the headers.

The C++ reference can also be generated locally: `cmake --build build --target doc` in a CMake build directory
(pages in `build/doc/html`), or `cd docs/doxygen && doxygen CANON.dox` (pages in `docs/doxygen/html`); open
`index.html`.  Graphviz's `dot` draws the diagrams, which are left out without it.  The Python pages are built with
Sphinx: `pip install -r docs/requirements.txt && sphinx-build docs docs/_build`, with the `canon` module to document
on the Python path.

## Layout

```
src/                 the CANON headers (header-only library) and the command-line solver (minlgo.cpp)
src/interface/       the Python binders and the Python check scripts
test/                the C++ check drivers and examples, one directory per class (MIPSLV, NLPSLV, MINLPSLV, ...)
test/Reader          models in the three file formats, for the reader tests
notebook/            tutorials and applications (Jupyter notebooks)
docs/                the documentation: the Sphinx pages of the Python module (conf.py, *.rst) and, for Read the Docs,
                     requirements.txt
docs/doxygen/        the Doxygen configuration (CANON.dox), main page (CANON.txt), figures (fig/) and ENVIRONMENT.md
docs/images/         the logos
cmake/               the find modules of the solvers, and the helpers of the CMake build
tools/               the checks of the sources run by `make check` (versions, licence headers, environment variables)
tools/bench          a benchmark of MINLGO: strategies and options compared on models of MINLPLib (see its README.md)
extern/slsqp         SLSQP, built with CANON when no SLSQP library is given
```

## Contacts

* Repo owner: [Benoit C. Chachuat](https://profiles.imperial.ac.uk/b.chachuat)
* OMEGA Research Group, Imperial College London
* Authors and contributors: [AUTHORS](AUTHORS); changes from one version to the next: [CHANGES.md](CHANGES.md)

## Licence

CANON is published under the Eclipse Public License 2.0, with the GNU General Public License, version 2 or later, as
a Secondary License (see [LICENSE](LICENSE)).  The solvers, model readers and libraries CANON can be built with keep
their own licences, listed in [BUILD_CMAKE.md](BUILD_CMAKE.md#solvers-and-model-readers): some are commercial (SNOPT,
the AMPL and GAMS systems) or licensed (the HSL routines), and a binary that links one is subject to its terms too.
Gurobi and CPLEX are not linked: CANON loads the user's own Gurobi or CPLEX library at run time, which is used under
its licence.
