CANON
=====

CANON solves nonlinear and mixed-integer nonlinear programs (NLP, MINLP) locally and globally, and encloses the
feasible set of a model by complete search -- e.g. every solution of a system of nonlinear equations. This is the
documentation of its Python module, ``canon``, distributed as ``canon-mcpp``.

Models are declared on the factorable-function graphs of `pymcpp <https://pymcpp.readthedocs.io>`_, the Python
library of `MC++ <https://github.com/omega-icl/mcpp>`_, which supplies the symbolic representation, the automatic
differentiation, and the bounds and relaxations -- interval, McCormick, polynomial models, polyhedral relaxations --
that the complete searches rely on. They can also be read from AMPL (``.nl``, ``.mod``) and GAMS (``.gms``) files.
It provides:

- **Run-time choice of solvers** (``MIPSLV``, ``NLPSLV``): one interface to the MIP solvers Gurobi, CPLEX and HiGHS,
  and to the local NLP solvers Ipopt, SNOPT, SLSQP and the optimizers of PyTorch, with options common to all and the
  complete options of each; safe bounds from relaxations solved in floating-point arithmetic.
- **Local optimisation** (``NLPSLV``, ``MINLPSLV``): NLPs from one or several starting points or over interval
  bounds; MINLPs by outer approximation or branch-and-bound on the integer variables.
- **Sensitivity of local solutions** (``FFNLPSLV``): a parametric NLP as an operation of a pymcpp graph,
  differentiated through the sensitivities of its solution.
- **Reformulation and bounding** (``MINLPREF``, ``MINLPBND``, ``SQuadOpt``, ``SElim``, ``SRed``): lifting,
  quadratization, elimination of variables, reduction constraints; rigorous bounds from polyhedral relaxations, with
  constraint propagation and optimisation-based bound tightening.
- **Global optimisation** (``MINLGO``): spatial branch-and-bound in the full or reduced space, piecewise-linear
  relaxation hierarchies, or a single nonconvex relaxation solved by Gurobi.
- **Feasibility analysis** (``MINLCP``): branch-and-prune enclosure of the feasible set of a model.
- **Model readers** (``ModelReader``): AMPL and GAMS files onto a pymcpp graph.

Every object's options carry their documentation, and ``canon.build_info()`` tells which solvers and readers a
build holds.

Installation
------------

.. code-block:: bash

   pip install canon-mcpp

Wheels are built for Linux (x86_64), macOS (arm64) and Windows (x86_64), CPython 3.10 and later. ``pymcpp`` is
installed with it, of the same release line, which the dependency enforces. The wheels carry the open-source solvers
-- HiGHS, Ipopt with MUMPS, SLSQP (not yet on Windows) and the optimizers of PyTorch -- and the AMPL MP library.
Gurobi and CPLEX are loaded at run time, from the user's own installation or from their Python packages, under their
own licences; the readers of GAMS and AMPL model files call the ``gams`` and ``ampl`` executables. The `PyPI page
<https://pypi.org/project/canon-mcpp/>`_ details these, and `INSTALL.md
<https://github.com/omega-icl/canon/blob/5.x/INSTALL.md>`_ the build from source.

Source and release notes
------------------------

CANON is also a header-only C++ library and a command-line solver, whose reference is published with these pages:
see :doc:`cpp`. The source, the release notes (`CHANGES.md
<https://github.com/omega-icl/canon/blob/5.x/CHANGES.md>`_) and the issue tracker are on `GitHub
<https://github.com/omega-icl/canon>`_.

Contents
--------

.. toctree::
   :maxdepth: 1

   quickstart
   tutorials
   api
   cpp
