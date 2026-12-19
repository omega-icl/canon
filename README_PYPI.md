<p align="center">
  <img src="https://raw.githubusercontent.com/omega-icl/canon/5.x/docs/images/canon-logo-256.png" alt="CANON logo" width="256">
</p>

# CANON: Complete-Search Algorithms for Nonlinear Optimisation on Factorable-Function DAGs

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/omega-icl/canon/blob/5.x/notebook/Colab_installation_check.ipynb)

`canon-mcpp` is the Python distribution of [CANON](https://github.com/omega-icl/canon), and imports as `canon`.  It
solves nonlinear and mixed-integer nonlinear programs (NLP, MINLP) locally and globally, and encloses the feasible set
of a model by complete search -- e.g. every solution of a system of nonlinear equations.

Models are declared on the factorable-function graphs of [pymcpp](https://pypi.org/project/pymcpp/), MC++'s Python
library, which supplies the symbolic representation, the automatic differentiation, and the bounds and relaxations --
interval, McCormick, polynomial models, polyhedral relaxations -- that the global searches rely on.  They can also be
read from AMPL (`.nl`, `.mod`) and GAMS (`.gms`) files.

## Installation

```
pip install canon-mcpp
```

Wheels are built for Linux (x86_64), macOS (arm64) and Windows (x86_64), CPython 3.10 and later.  `pymcpp` is installed
with it; it must be of the same release line, which the dependency enforces.

The wheels carry the open-source solvers: **HiGHS** (MIP), **Ipopt** with MUMPS, **SLSQP** and the optimizers of
**PyTorch** -- SGD, Adam, AdamW, Adagrad, RMSprop, L-BFGS, ported to CANON for bound-constrained models -- (local NLP).
Nothing else is needed to solve a model built in code; PyTorch is not.

### Gurobi and CPLEX

CANON also calls **Gurobi** (12 or later) and **CPLEX** (20.1 or later), which it does not contain: their libraries are
loaded when the first model is built, from the user's own installation or from their Python packages, installed
alongside (before `import canon`):

```
pip install gurobipy          # or: pip install canon-mcpp[gurobi]
pip install cplex             # or: pip install canon-mcpp[cplex]
```

* **Gurobi needs a licence of its own** -- academic, Web License Service (WLS), licence server, or a full
  installation (`GUROBI_HOME`).  The size-limited licence that comes with `gurobipy` from pip works from gurobipy only:
  without another one, Gurobi is reported unavailable and HiGHS is used.  On Google Colab, a WLS licence can be kept
  in one of the notebook's secrets, `GUROBI_LICENSE` here, holding the content of its `gurobi.lic`, and written to a
  licence file before `import canon` -- as the notebook `Colab_installation_check` does:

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
* **The CPLEX of the package `cplex` is the Community Edition**, limited to 1000 variables and 1000 constraints; HiGHS
  stays the default MIP solver ahead of it.  A CPLEX Optimization Studio is used instead when `CPLEX_HOME` points to it.

`canon.MIPSLV.available(canon.MIPSLV.GUROBI)` tells whether a solver can be used, `canon.MIPSLV.unavailable_reason(...)`
why not, and `canon.build_info()["gurobi"]` and `["cplex"]` which library was found.  Whether a solver can be used is
decided once per process: restart the Python session after installing a package or a licence.

### GAMS and AMPL files

`.nl` files are read by the AMPL MP library, compiled in.  `.gms` and `.mod` files are compiled by GAMS and AMPL
themselves, called at run time: CANON looks for `gams` and `ampl` in the environment variables `GAMS_EXE` and
`AMPL_EXE`, then in the Python packages that carry them -- `gamspy_base` (installed with
[GAMSPy](https://pypi.org/project/gamspy/)) and `ampl_module_base` (installed by
[amplpy](https://pypi.org/project/amplpy/)'s `python -m amplpy.modules install base`) --, then in the `PATH`.  Their
own licences apply.  The `gams` of `gamspy_base` comes with the GAMS demo licence, which limits the size of the
models; a GAMSPy licence does not lift it, since CANON runs GAMS itself and GAMS accepts a GAMSPy licence only in the
runs that GAMSPy starts, but a GAMS licence does -- placed where GAMS looks for one before its system directory
(`~/.local/share/GAMS/gamslice.txt` under Linux; `gamsgetkey <access code> -o <file>`, a tool of `gamspy_base`, writes
it from an access code), or with a GAMS installation that `GAMS_EXE` names.  The notebook `Colab_installation_check`
installs one from a Colab secret.  AMPL's Community Edition, the licence that AMPL provides on Colab, refuses the
command `write`, by which AMPL hands CANON a `.mod` model as a `.nl` file: reading `.mod` files needs another
licence.
`canon.build_info()["gams"]` and `["ampl"]` tell which executable a read would call.  A `.gms` file is read through
an AMPL `.nl` file that GAMS writes, so that nothing of GAMS is loaded into Python;
`canon.GAMSIO.options.ROUTE = canon.GAMSIO.API` reads it through the GAMS libraries instead, which translate a few
more functions (`errorf`, `entropy`, `sigmoid`, `signpower`, `arctan2`).

## What it does

* **Run-time choice of solvers** (`MIPSLV`, `NLPSLV`): one interface to the MIP solvers and to the local NLP solvers,
  with options common to all and the complete options of each, and safe bounds from relaxations solved in
  floating-point arithmetic.
* **Local optimization** (`NLPSLV`, `MINLPSLV`): NLPs from one or several starting points; MINLPs by outer
  approximation or branch-and-bound on the integer variables.
* **Sensitivity of local solutions** (`FFNLPSLV`): a parametric NLP as an operation of a pymcpp graph, differentiated
  through the sensitivities of its solution.
* **Reformulation and bounding** (`MINLPREF`, `MINLPBND`, `SQUAD`, `SELIM`, `SRED`): lifting, quadratization,
  elimination of variables, reduction constraints; rigorous bounds from polyhedral relaxations, with constraint
  propagation and optimization-based bound tightening.
* **Global optimization** (`MINLGO`): piecewise-linear relaxation hierarchies, spatial branch-and-bound in the full or
  reduced space, or a single nonconvex relaxation solved by Gurobi.
* **Feasibility analysis** (`MINLCP`): branch-and-prune enclosure of the feasible set.
* **Model readers** (`ModelReader`): AMPL and GAMS files onto a pymcpp graph.

Every object's options carry their documentation, and a `.pyi` stub serves editors.

## An example

```python
import pymcpp, canon

DAG = pymcpp.FFGraph()
X = DAG.add_vars(4, "X")

GO = canon.MINLGO()
GO.set_dag(DAG)
GO.add_decision(X, 1, 5)
GO.set_objective(GO.MIN, X[0]*X[3]*(X[0]+X[1]+X[2]) + X[2])
GO.add_constraint(GO.GE, X[0]*X[1]*X[2]*X[3] - 25)
GO.add_constraint(GO.EQ, X[0]**2 + X[1]**2 + X[2]**2 + X[3]**2 - 40)

GO.options.CVATOL = GO.options.CVRTOL = 1e-4      # default strategy: spatial branch-and-bound (FSBB)
GO.setup()
GO.presolve()
GO.optimize()
print(GO.status.name, GO.incumbent.x, GO.incumbent_value, GO.best_bound)
```

## Tutorials

Jupyter notebooks in the repository's [notebook](https://github.com/omega-icl/canon/tree/5.x/notebook) folder,
also [rendered in the documentation](https://canon-mcpp.readthedocs.io/en/latest/tutorials.html):
`NLPSLV_tutorial`, `MINLPSLV_tutorial`, `MINLPBND_tutorial`, `MINLGO_tutorial`, `MINLGO_elimination_tutorial`,
`MINLCP_tutorial`, `MINLCP_integer_tutorial` and `Reader_tutorial` introduce one class each;
`Semibatch_optimization`, `Semibatch2_optimization` and `Batch_optimization` optimize dynamic systems simulated by
[CRONOS](https://pypi.org/project/cronos-mcpp/); the others combine several classes on neural networks, systems of
equations and the bifurcations of dynamic systems.  `Colab_installation_check` installs `canon-mcpp` on Google Colab --
open it with the badge at the top -- and shows its use with Gurobi, CPLEX, GAMS, AMPL and the HSL linear solvers of
Ipopt.

## Documentation and source

The documentation of the Python module is at [canon-mcpp.readthedocs.io](https://canon-mcpp.readthedocs.io/en/latest/).
CANON is also a header-only C++ library and a command-line solver, whose
[reference](https://canon-mcpp.readthedocs.io/en/latest/cpp/index.html) is published on the same site; the source, the
installation from source ([INSTALL.md](https://github.com/omega-icl/canon/blob/5.x/INSTALL.md)), the release notes
([CHANGES.md](https://github.com/omega-icl/canon/blob/5.x/CHANGES.md)) and the issue tracker are on
[GitHub](https://github.com/omega-icl/canon).

## Licence

Distributed under the Eclipse Public License 2.0, with GPL-2.0-or-later as a Secondary License.  The third-party
components the wheels contain are listed in THIRD_PARTY_NOTICES.txt; Gurobi, CPLEX, GAMS and AMPL are not among them,
and are used under their own licences.  CANON is developed by Benoit Chachuat and the OMEGA Research Group at Imperial
College London.
