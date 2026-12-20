# Changes

## Unreleased

### Fixes

* **HSL_MA97 that cannot be loaded no longer crashes the program.**  With an Ipopt that loads the HSL routines at
  run time (3.14 or later, as in the wheels), `LINMETH = MA97` and `linear_solver_available(MA97)` crashed the
  program when the library named by `HSLLIB` or `CANON_HSLLIB` -- or Ipopt's default `libhsl` -- could not be opened
  or did not hold HSL_MA97: Ipopt calls `ma97_finalise` in the destructor of its MA97 interface whether it could
  load it or not (to 3.14.20 at least).  `NLPSLV_IPOPT` now looks the routines up in the library first, with Ipopt's
  own loader, and treats MA97 as the other HSL solvers: not available, and a solve that returns `Invalid_Option`
  with an empty solution.
* **HSL_MA77 reported as unavailable**: `linear_solver_available(MA77)` returned false for a library that holds
  HSL_MA77 (Coin-HSL 2024.05.15): it tested each solver on a problem in one variable, whose 1x1 linear system MA77
  rejects (error -32 of `MA77_input_reals`), while it solves larger ones.  The test problem now has two variables.
* **`MIPSLV.unavailable_reason`** returned "not compiled in" for a solver that can be used; it is now empty for
  those.
* **No Ipopt banner**: every Ipopt solve sets Ipopt's option `sb`, so that the banner of Ipopt no longer appears
  between the lines of CANON's output, whatever the display level.

### Notebooks and documentation

* **`Colab_installation_check`** (new, with an "Open in Colab" badge in the READMEs): installs `canon-mcpp` from
  PyPI on Google Colab and shows its use with Gurobi and CPLEX, with GAMS and AMPL models, and with the HSL linear
  solvers of Ipopt.  The Gurobi WLS licence comes from one Colab secret, `GUROBI_LICENSE`, holding the content of
  `gurobi.lic` -- as README_PYPI.md and INSTALL.md now show too --, and a GAMS licence, optionally, from the access
  code in the secret `GAMS_ACCESS_CODE`, installed if GAMS accepts it.
* **GAMS licence**: the documentation said that a free GAMSPy licence lifts the limits of the GAMS demo licence.  It
  does not: CANON runs GAMS itself, with the licence that GAMS finds, and GAMS accepts a GAMSPy licence only in the
  runs that GAMSPy starts.  A GAMS licence lifts them.
* **AMPL licence**: the documentation gave AMPL's Community Edition as enough to read `.mod` files.  It refuses
  the command `write` ("AMPL CE does not allow write commands except during trials"), by which AMPL hands CANON the
  model as a `.nl` file: another licence is needed.  The notebook takes its UUID from the Colab secret
  `AMPL_LICENSE_UUID`.
* The PyPI description has the title of the README.

## 5.0.0 (2026-12-18)

The first release of CANON 5, after 4.1 (2025): built on MC++ 5 (`pymcpp`) and the header `ffblock.hpp` of CRONOS,
with a version line of its own, not in step with theirs.  MIP and NLP solvers selected at run time -- Gurobi and
CPLEX loaded at run time, HiGHS, Ipopt, SNOPT, SLSQP and the optimizers of PyTorch --; global optimisation in the
full or reduced space, with reliability, strong and violation branching; complete search of feasible sets
(`MINLCP`); readers of AMPL and GAMS files; the Python module on PyPI (`canon-mcpp`) for Linux, macOS and Windows; a
CMake build; the documentation of the Python module and of the C++ library on one site, and a logo.  Most classes
were rewritten or added: code written against 4.1 should read the results that change first.

### Results that change from 4.1

The bounds listed as invalid were wrong in 4.1, and are fixed; work that relied on them should be run again.  The
others change because a default changed, or because a relaxation is now tighter or holds more; the option that
restores the former behaviour is given where there is one.  The entries further down give the details.

* **Bounds that were invalid in 4.1**, now fixed: the elimination read the uniqueness flag of the wrong block (a
  non-unique inverse could be eliminated); lifted variables were evaluated on a subgraph that missed the earlier
  lifts; the lift could drop a constraint; an empty integer domain was not detected in constraint propagation; SCQ
  used the basis of SQUAD; DRLQ could attach the quadratic forms to the wrong functions; the refined cuts never
  reached the MIP (`nref > 0`).
* **Invalid bounds of the polynomial relaxations**, fixed: DRLQ with the quadratic forms in the Chebyshev basis
  (`POLY.SQUAD.BASIS = CHEB`) read their monomials as powers of the variables (-1.5625 for a minimum of -2); SCDRL
  and SCQ in the monomial basis lost the remainder of the Chebyshev models (-2.507 for the minimum -2.8125 of
  `x^2 - x^4` on [-1,1.5] at order 3); and the multilinear terms of the Chebyshev models in four variables or more
  had envelopes that were not valid (fixed in MC++ 5.2).  The defaults -- DRL, and the quadratisation in the DAG of
  `REFORM` 2 and 4 -- were not affected.
* **Default strategy of `MINLGO`: `FSBB`** (it was `NCVX`, which needs Gurobi): a solver constructed without a
  strategy, `options.reset()` without an argument, and an option file without the key `STRATEGY` -- one of 4.1
  included -- now run a spatial branch-and-bound.  `options.reset(NCVX)`, or `STRATEGY = NCVX` in the file, restores
  the former behaviour.
* **FSBB branches on the violation of the nonlinear operations** (`BCHVAR = VIOL`, `BCHVIOLINT = FIRST`), not on the
  widest variable relative to its root range: other branching variables, node counts and times, and the same bounds
  and optima within the tolerances.  `BCHVAR = RGREL` restores the previous search.
* **`REFORM = 0` rewrites the model without auxiliary variables**, and the model as it is read is `REFORM = -1`:
  with the default `REFORM = 0` of `FSBB` and `RSBB` in `MINLGO`, and of `MINLCP`, the polynomial subexpressions are
  written back in their monomials, with their factors kept, so that a monomial written in several places of the
  model is one operation of the relaxation -- other bounds, node counts, box counts and times.  `REFORM = -1`
  restores the previous model; an option file or a code that sets `REFORM = 0` now asks for the rewriting.
* **Reduction constraints of order 1 are appended by default** by the presolve of `MINLGO` with `FSBB` and `PWREF`
  (`REDCUTS = 1`): on a model with polynomial equality constraints whose products by the variables combine without a
  new monomial, the relaxations hold these constraints too -- tighter bounds, other node counts.  `REDCUTS = 0`
  restores the previous model.
* **`PWREF`**: the local searches start from up to 10 solutions of each relaxation (`MINLPBND.MIPPOOLSIZE = 1` for
  the point of the relaxation alone); the refined relaxations add the cuts at the breakpoints to the others and only
  tighten (`MINLPBND.SANDWICHBKPT = 0` for the former cuts); the refinement reaches the monomials of DRLQ and SCQ,
  which got no breakpoint.
* **Bounds of `MINLPBND` are safe by default** (`SAFELP`): an LP bound may come out slightly lower than the LP
  optimum, and an LP not proven infeasible is undecided (`INFORUNBND`) instead of infeasible; `MINLGO` and `MINLCP`
  inherit this.  `MIPSLV.SAFEBND = NOSAFE` restores the previous behaviour.
* **`NCVX` on a continuous model with Gurobi 14**: the bound is Gurobi's, not the value of its best point (see
  "Solvers"); with integer variables in polynomials, the auxiliary variables that stand for them are integer
  (`MINLPBND.AUXINT = 0` for the former model).
* **Models read from a `.nl` file are built in another form** (`mc::AMPLIO::options.FORM = QUAD`, see "Model
  readers"): the same functions, whose relaxations and bounds differ from those of 4.1, which built the expressions
  as the file has them (`FORM = ASIS`).  So are the functions of a GAMS model that hold constant factors in their
  products.
* **SCDRL relaxes the products of its monomials as chains of bilinear terms** (`SCPOLY.PRODUCT = BILINEAR`), whose
  partial products the monomials share and the refinement gives breakpoints: the same or a higher bound with fewer
  cuts on the relaxations compared.  `SCPOLY.PRODUCT = MULTILINEAR` gives the former cuts.  `MINLPBND::relax_eval`
  fixes the point with DRLQ, SCDRL and SCQ too: it returned the bound over the box.
* **`MINLGO::optimize` with FSBB** returns a `MINLGO::STATUS` (it returned the status of `SBBSLV`) and recovers the
  incumbent and the bound of the search; a presolve that proves the incumbent optimal reports `SUCCESSFUL` (it
  reported `INFEASIBLE`).
* **`NLPSLV`**: with `warm`, a solve restarts from the previous solution, which takes precedence over the initial
  point stored with the model.  A solve of Ipopt stopped before the model is evaluated returns the values of the
  model at its point: they were zeros, which `MINLGO` could take for the value of an incumbent.
* **`MINLPSLV`**: a variable absent from the master MIP takes the value 0 projected on its bounds, rounded if
  integer; it was set to 0, possibly outside its bounds.  The MIPs of `SQuad`, `SElim` and `SRed` have their cuts in
  another order, so a degenerate one may return another of its optimal solutions.
* **Option names**, without aliases for the former ones: `INVBNDGS`, `INVKEEPLIN` and
  `SElimEnv::Options::MIPDISPLEVEL` are `ELIMGSBND`, `ELIMLINPREF` and `MIPSLV.DISPLEVEL`; `MINLGO::Options::METHOD`
  is `STRATEGY_TYPE`; the Gurobi options of `MINLPBND`, `MINLGO`, `SQuad`, `SElim`, `SRed` are under
  `MIPSLV.GUROBI`; and those of the polynomial relaxations are in two sets:

  | former name | now |
  |---|---|
  | `SQUAD` | `POLY.SQUAD` |
  | `QUADOPTIM` | `POLY.SQUADOPTIM` |
  | `DCQUADCUTS` (`bool`) | `POLY.DCCUTS` (0, 1, 2) for DRLQ; `SCPOLY.DCCUTS` for SCQ |
  | `DCQUADTOL`, `DCQUADMAXRATIO` | `POLY.DCTOL`, `POLY.DCMAXRATIO` for DRLQ; `SCPOLY.DCTOL`, `SCPOLY.DCMAXRATIO` for SCQ |
  | `PSDQUADCUTS` | `POLY.PSDCUTS` for the quadratisation and DRLQ; `SCPOLY.PSDCUTS` for SCQ |
  | `SCQUAD` | `SCPOLY.SQUAD`; its `BASIS` is that of SCQ, `SCPOLY.BASIS` that of SCDRL |
  | `MONSCALE` | `SCPOLY.SCALE` |

  In the option file of `MINLGO`, section `[MINLPBND]`: `MONORDER`, `MONOPTIM`, `REDQUADCUTS`, `PSDQUADCUTS`,
  `DCQUADCUTS`, `DCQUADTOL` and `DCQUADMAXRATIO` are `POLYORDER`, `POLYOPTIM`, `POLYREDUC`, `POLYPSDCUTS`,
  `POLYDCCUTS`, `POLYDCTOL` and `POLYDCMAXRATIO`, with `SCPOLY...` keys for the Chebyshev models.  A file with a
  former key is refused with an error that names it (`test/MINLGO/canon.opt` has the new ones).

### Solvers selected at run time: MIPSLV, NLPSLV

* **`mc::MIPSLV<T>`** (`mipslv.hpp`, new): one interface to Gurobi, CPLEX (new) and HiGHS (new), selected at run
  time with `options.SOLVER` among those compiled in.  Options in two layers: the fields common to all solvers, and
  the complete options of each as `options.GUROBI`, `.CPLEX`, `.HIGHS`.  A solver that cannot be used is refused
  with `Exceptions::UNAVAILABLE`, with the reason, before anything is solved.
* **Gurobi and CPLEX loaded at run time** (`grbapi.hpp`, `cpxapi.hpp`): the interfaces are written on the C
  libraries of Gurobi (12 or later) and CPLEX (20.1 or later), loaded when the first model is built -- from
  `CANON_GUROBI_LIBRARY`, `GUROBI_HOME`, `CANON_CPLEX_LIBRARY`, `CPLEX_HOME` or `CPLEX_STUDIO_DIR<release>`, the
  Python packages gurobipy and cplex, or the library search path.  Nothing of either is needed to build CANON, and
  one build works with Gurobi 12, 13 and 14.  `MIPSLV::available` is true when the library is found and usable: a
  licence for Gurobi (the one that comes with gurobipy from pip is refused outside gurobipy), a small LP solved for
  CPLEX, whose Community Edition (`canon.build_info()["cplex"]["community"]`) comes after HiGHS in the choice of the
  default solver.  Errors of the libraries are `mc::GRBException` and `mc::CPXException`.
* **The bound of Gurobi on a continuous model that it solves by branch and bound**: Gurobi 14 no longer counts a
  continuous model with non-convex quadratic terms as a MIP, and the bound returned was the objective value of its
  best point.  `NCVX` on `orth_d3m6` reported 0.7071 after 300 s where Gurobi's bound was 0.157.  The bound is now
  `ObjBound` whenever Gurobi gives one.
* **Safe bounds** (`MIPSLV::Options::SAFEBND`): `SAFELP` recomputes the bound of an LP from the row duals in
  interval arithmetic and certifies an infeasible LP by a Farkas ray (status `INFORUNBND` where it cannot); the
  bound of a MIP or QCP is backed off (`SAFEBKOFF`).  `SAFEALL` returns proven bounds only.  Default: `NOSAFE` in
  `MIPSLV`, `SAFELP` in `MINLPBND`.
* **Cuts that a solver cannot hold as given** (`MIPSLV::set_cuts`): a cut with a coefficient or right-hand side that
  is not finite, or beyond `CUTCOEFMAX` (1e15) and `CUTRHSMAX` (1e20), is left out of the model, which stays a
  relaxation, and counted (`dropped()`) -- Gurobi took the McCormick cuts of a variable without bound and reported
  the relaxation infeasible (`chenery`).  A coefficient under the threshold of the solver among large ones, which
  the solver would discard, is moved into the bounds of the row with the range of its variable
  (`BASE_OPT::move_small_terms`): `MINLCP` with HiGHS discarded a box that held a bifurcation point.  A variable
  whose range is NaN still refuses the image (`refused()`).
* **Special ordered sets left out of the continuous relaxation**: with `CONTRELAX`, or the safe bounds `SAFEALL`,
  the SOS constraints of a polyhedral image (the edges of an `FFKAN` encoded with `SOS2`, say) are left out as the
  integrality of the variables is.  They were kept, so that the bound tightening of `MINLPBND` solved one MIP per
  bound with Gurobi or CPLEX, and HiGHS refused the image.
* **Solutions beside the best one** (`MIPSLV::Options::POOLSIZE`, `solution_count()`, `get_variable( X, k )`;
  `val_variable( X, k )` in Python): up to `POOLSIZE` feasible solutions of a solve, the best one first -- the
  solution pools of Gurobi and CPLEX, the improving solutions of HiGHS.  1 by default.
* **`mc::NLPSLV`** (`nlpslv.hpp`, new): one interface to Ipopt, SNOPT, SLSQP (new, from `extern/slsqp`) and the
  optimizers of PyTorch (`NLPSLV_TORCH`, new, bound constraints only), selected at run time in the same way; a
  single solve, a multistart on Sobol' sequences, or a solve over interval bounds; an initial point stored with the
  model (`set_varini`).  Ipopt's linear solver is chosen at run time among MA57, MA27 and MUMPS (`LINMETH = AUTO`),
  the HSL library loaded from `options.IPOPT.HSLLIB` or `CANON_HSLLIB`.
* **`NLPSLV_TORCH` without LibTorch** (`extern/torch/torch_optim.hpp`): the six optimizers it uses (SGD, Adam,
  AdamW, Adagrad, RMSprop, L-BFGS) are ported from the C++ frontend of PyTorch 2.15.0 (BSD-3-Clause), so that it is
  always compiled in, the wheels included, and the `canon` module no longer links LibTorch: it works with a `pymcpp`
  built with or without Torch.  Their iterates agree with LibTorch's to rounding (`check_TORCH_OPTIM.cpp`, with
  `CANON_WITH_TORCH=ON`).
* **`NLPSLV_IPOPT`, redundant equality constraints**: Ipopt refuses a problem with more equality constraints than
  free variables, which redundant linear equalities make -- every local search of `MINLGO` failed at once on
  `wastewater05m2` of MINLPLib (140 equalities in 134 variables).  The linear equalities that depend on the others
  are then given to Ipopt as ranges of half-width `FEASTOL/2`.
* **Evaluations of the model that fail inside an NLP solver are reported** (`NLPSLV::evaluation_errors`, new;
  `evaluation_errors` in Python, and a line of display after a solve with `DISPLEVEL > 0`): the callbacks of SNOPT,
  IPOPT, SLSQP and `NLPSLV_TORCH` caught every exception of the evaluation of the model and only told the solver
  that the point was undefined, so that an operation of the DAG without an evaluation in the arithmetic of
  `GRADMETH`, a failed integration or a function outside its domain ended the solve with `EXIT 60` of SNOPT or an
  aborted IPOPT and no word of the cause.  The number of such evaluations in the last solve and the message of the
  first are kept: `FFODESLV` of CRONOS 5.3.1, which has no evaluation in `BADType<double>`, is named with
  `GRADMETH = BAD`.  The messages of the exceptions that are not derived from `std::exception` are read for the
  classes registered with `NLPEVALERR::add_translator`: `NLPMAP::Exceptions`, which the operation `FFNLPSLV` throws
  where its NLP has no solution, with the status of its solver, and `NLPSLV::Exceptions`.  The evaluation of the
  functions at the point that SNOPT or SLSQP returns is recorded likewise where it throws -- a solver stopped at
  its starting point, where the model is undefined --, and the solution is then empty, with the status of the
  solver, as when IPOPT stops without a point.

### Local optimisation and sensitivity: MINLPSLV, NLPSENS, FFNLPSLV

* **`mc::MINLPSLV<T>`**, formerly `MINLPSLV<T,NLP,MIP>`: the NLP and MIP solvers are those of `NLPSLV` and `MIPSLV`,
  selected in `options.NLPSLV.SOLVER` and `options.MIPSLV.SOLVER`; outer approximation (`SEARCHALG = OA`, HiGHS
  possible as master MIP solver) or branch-and-bound on the integer variables (`BB`, with `SBBTHREADS` workers).
* **`mc::NLPSENS`** (`nlpsens.hpp`, new): first-order sensitivities of a local solution -- point, optimal value,
  multipliers -- with respect to the parameters, after Andersson and Rawlings (2018), independent of the solver.
* **`mc::FFNLPSLV`** (`ffnlpslv.hpp`, new): the local solution of a parametric NLP as an external operation of an
  MC++ DAG, with its tangent and adjoint through `NLPSENS`.

### Reformulation and bounding: MINLPREF, MINLPBND, SQUAD, SELIM, SRED, AEBND

* **`mc::MINLPREF<T>`** and **`mc::MINLPBND<T>`**: the MIP solver is that of `MIPSLV`, so a build with HiGHS alone
  compiles; the options of a particular solver moved to `options.MIPSLV.GUROBI.*` (and `.CPLEX.*`, `.HIGHS.*`).
  Relaxation methods DRL, DRLQ, SCDRL and SCQ, combinable; quadratic and polynomial cuts; refinement of the
  relaxation with breakpoints (`nref > 0`); constraint propagation and optimisation-based bound tightening;
  elimination of variables through invertible equality constraints, the reduced model held in one `mc::FFDAGEXT`
  operation.
* **Elimination of variables**: uniqueness of the inverse over the variable ranges is proven by interval
  Gauss-Seidel on request (`ELIMGSBND`), where the expression of an eliminated variable must also be defined over
  the ranges; the variables that are linear in the whole model are preferred (`ELIMLINPREF`); and no variable is
  eliminated where a variable of the reduced functions has no bound or a range wider than `ELIMMAXDIAM` (1e10), with
  which the cuts of the operation lose their constants to rounding.  The constraint of an elimination is found by
  its type and index in the DAG: by the index alone, a constraint that is a variable (`x = 0`) and one that is an
  expression could be taken for one another (`orth_d3m6` with RSBB).
* **Levels of reformulation** (`MINLPBND::reformulate_model`, `REFORM` of `MINLGO` and `MINLCP`): -1, the model as
  it is read; 0, the polynomial subexpressions written back in their monomials with their factors kept, without
  auxiliary variable nor constraint, so that a monomial written in several places is one node of the DAG; 1 to 4,
  the lifting into auxiliary variables, with the factors kept (1, 2) or expanded (3, 4) and the quadratisation (2,
  4).  `SLIFT.NOAUXIL` makes levels 1 to 4 write the subexpressions back without auxiliary variables too; level 0 is
  level 1 with it.  Level 0 was the model as read.
* **The flattened functions are the ones relaxed** (`flatten_linear_functions`, `flatten_quadratic_functions`,
  `flatten_polynomial_functions` with `add2dag`; levels 1 and 3): the flattening replaced the functions by their
  expansion in monomials, but left the expression trees that the bound propagation and the relaxations go through as
  they were, unless a later step generated them anew (the quadratisation of levels 2 and 4, the elimination,
  reduction constraints appended).  Results at levels 1 and 3 change.  With parameters, only the functions that are
  polynomials in the parameters too are flattened: `pow(p,2.5)*x` was flattened to `p^2*x`.
* **Integer auxiliary variables** (`MINLPREF::Options::AUXINT`, new; key `MINLPBND.AUXINT`): the auxiliary variables
  of the lifting, of the quadratisation and of the reduction constraints are integer when they stand for a
  polynomial with integer coefficients in integer variables, so that a MIP solver may linearise their products
  exactly, as Gurobi does for binary variables.  On by default in `MINLGO` with `NCVX`, which solves
  `autocorr_bern20-15` of MINLPLib faster with it and loses no model of the benchmark; off elsewhere.
  `MINLPREF::variable_types` gives the types of the variables of the reformulated model.  An auxiliary variable in a
  parameter is continuous.
* **Refinement with breakpoints** (`MINLPBND::refine_polrelax`, strategy `PWREF`): the monomials of DRLQ and SCQ and
  the variables they are in take breakpoints with `BKPTVARS = ALLVARS` (default); they took none, and the bound of
  these methods did not move.  The cuts at the breakpoints are added to those of the outer approximation of a
  univariate term (MC++ 5.2, `SANDWICH_ADDBKPT`), so that a refinement only tightens: its bound could go down.  A
  variable left out of the relaxation, its cuts not being finite, gets no breakpoint: the query of its value stopped
  the search.
* **`mc::SQuadOpt`**, **`mc::SElimEnv`**, **`mc::SRed`** (`squadopt.hpp`, `selim.hpp`, `sred.hpp`): the MIPs they
  solve go through `MIPSLV`, each in the time left and within its own `MIPSLV.TIMELIMIT` (600 s), returning its best
  selection at that limit.  `mc::SQuad`, the decomposition of sparse polynomials into quadratic forms, is in MC++
  5.2 again; CANON keeps the minimisation of the number of auxiliary variables by MIP in `SQuadOpt`, derived from
  it, which needs Gurobi (bilinear constraints).  The options are a member of each object, no longer static.
* **`mc::SRed`, the search for reduction constraints**: products and divisions of the constraints by monomials in
  one graph, eliminated on sparse rows with integer-coded monomials (it was a dense matrix: 3.9 GB for two copies of
  `wastewater05m2`, `std::bad_alloc` at order 2; now 3 s in 180 MB).  A search at order k runs the orders 1 to k in
  turn, on all the products that can take part wherever the rows stay sparse (`ALLMAX`, `FILLMAX`), within `PRODMAX`
  (5000000) products and `TIMELIMIT` (600 s), and returns what it has completed.  **Invalid reduction constraints at
  order 2 are fixed**: rounding errors were taken for pivots on `kriging_peaks-full010`, and the relaxation with the
  14 constraints returned was infeasible over the box of a feasible model; a combination is now retained only if its
  new monomials cancel to rounding errors and it stands out of the span of the others.  Order 1 on 52 models of
  MINLPLib: the same 199 reduction constraints and bounds as before.
* **The basis of the sparse polynomials** (MC++ 5.2, where an `mc::SPoly` carries its own basis): `SQuad`,
  `SElimEnv`, `SRed` and `MINLPREF` neither read nor write the default basis `mc::SPoly::options.BASIS`, a static
  shared by every environment and thread.  Their results no longer depend on it: with the Chebyshev basis as the
  default, 26 checks of `check_MINLPBND` failed.
* **Relaxations of polynomials shared with MC++** (`mc::SPolyBnd`, MC++ 5.2): the cuts of `MINLPBND` for the
  polynomial part of the Chebyshev models (SCDRL, SCQ) and for the quadratic forms (DRLQ), and the variables of
  their monomials in the polyhedral image, are made by `mc::SPolyBnd`.  The monomials of a Chebyshev model are no
  longer expressions inserted in the DAG at every relaxation: each is one variable, with an identity from a
  relaxation to the next.  On 446 relaxations compared, the bounds are equal, 432 to the last bit.
* **The options of the polynomial relaxations are in two sets**, with the names of `mc::FFSPoly::Options` in MC++:
  `MINLPREF::Options::POLY` for the polynomial functions of the model -- their quadratisation and the cuts of DRLQ
  -- and `MINLPBND::Options::SCPOLY` for the Chebyshev models -- SCDRL and SCQ --, which shared their options
  before.  New with them: `DCCUTS = 2`, the cuts of the products and those of the decomposition into squares
  together; `SCPOLY.BASIS`, the basis of the monomials of SCDRL, apart from that of the quadratic forms of SCQ;
  `SCPOLY.PRODUCT`.
* **`mc::AEBND`** and **`mc::BASE_AE`** (`aebnd.hpp`, `base_ae.hpp`): bounds on the solutions of parametric
  algebraic equations, used by the elimination; on Armadillo with `MC__USE_ARMADILLO`.

### Global optimisation and complete search: MINLGO, MINLCP

* **`mc::MINLGO<T>`**, formerly `MINLGO<T,NLP,MIP>`: on `MINLPSLV<T>`, `MINLPBND<T>` and the run-time solvers;
  `options.set_mip_solver(...)` sets the MIP solver everywhere.  Four strategies (`Options::STRATEGY_TYPE`, formerly
  `METHOD`): `NCVX` (single relaxation solved to global optimality, Gurobi only), `PWREF` (piecewise-linear
  relaxations refined with breakpoints), `FSBB` (spatial branch-and-bound in the full space, with `mc::SBBSLV`; the
  default, which any MIP solver serves) and `RSBB` (new: in the reduced space, after elimination of variables).  New
  accessors `get_incumbent_value()`, `get_best_bound()`, `variable_bounds()`, and the counters `iterations()` and
  `nodes()` of the last search.
* **Command-line solver `canon`** (`minlgo.cpp`): strategy and solvers from the option file or the command line
  (`--STRATEGY FSBB --MIPSOLVER HIGHS`), every key of the option file as `--KEY VALUE`.
* **`mc::MINLCP<T>`** (`minlcp.hpp`, new, with `mc::SBPSLV`): enclosure of the points satisfying the constraints of
  a mixed-integer model by branch-and-prune, into inner, discarded and open boxes -- in the full space (`FSBP`) or
  the reduced space (`RSBP`); inclusion tests in interval or sparse Chebyshev arithmetic, contraction by `MINLPBND`.
  The parts of a box removed by a contraction or by strong branching are the slabs of the integer values removed,
  kept as outer boxes with `OUTERBOXES`: they held the end values left in the box, so that an outer box could hold
  feasible points.
* **The model rewritten without auxiliary variables by default with `FSBB`, `RSBB` and in `MINLCP`** (`REFORM = 0`).
  On 52 models of MINLPLib (Gurobi, 300 s), against the model as it is read (`REFORM = -1`): `FSBB` solves 46 for 45
  (`multiplants_mtg1a`), in the same time to 3 %, with fewer nodes on `nous1`, `chenery` and `ex7_3_4`;
  `autocorr_bern25-06` is 28 % slower and the bound of `ann_peaks_exp`, not solved by either, looser.  `RSBB` solves
  38 with both.  `NCVX` and `PWREF` keep the lifting with quadratisation (`REFORM = 2`).  `MINLCP` has the same
  default, so that the option means the same in both, at a cost: the rewriting takes more boxes on the equilibrium
  and bifurcation models of its notebooks (424 for 413, 261 for 185, with HiGHS), where `REFORM = -1` gives the
  former search.
* **Reduction constraints in the presolve** (`REDCUTS` of `MINLGO` and `MINLCP`): `REDCUTS = k` searches and appends
  the reduction constraints of order `|k|`, with divisions if `k < 0`, on the model as the reformulation leaves it;
  the display says what the search found.  The order was only set when the key was read from an option file, and a
  negative value searched nothing.  Order 1 is the default with `FSBB` and `PWREF`: on the 52 models, `FSBB` solves
  two more (`nous1`, `wastepaper3`) with the same node counts on the others and 1.5 s more presolve in all.  The
  default stays 0 with `NCVX`, with `RSBB`, where the search follows the elimination and finds none, and in
  `MINLCP`.
* **Branching variable from the violation of the nonlinear operations** (`BCHVAR = VIOL`, `BCHVIOLRTOL`,
  `BCHVIOLSPLIT`, new; `MINLPBND::violation_scores`), as in BARON, Couenne and SCIP: the violation |w - f(y)| of
  each operation at the point of the relaxation is shared among the model variables behind its operands, and the
  widest of the variables whose score is within `BCHVIOLRTOL` of the best is branched on.  External operations are
  scored result by result.  An integer variable in no nonlinear operation scores nothing; `BCHVIOLINT` says what is
  done with it: `FIRST` (default) keeps it among the candidates, `PROBE` and `PROBEALL` score it by propagating both
  halves of its range, `ZERO` leaves it out.  `VIOL` with `FIRST` is the default of FSBB: on the 52 models, against
  the widest variable (`RGREL`), the same 44 solved in 0.80 of the time (shifted geometric mean), none slower beyond
  the noise.  RSBB keeps `RGREL`.
* **Integer variables branched on** (`BCHINT`, new): FSBB and RSBB branched on every variable, while the relaxation
  of a node is a MIP that enforces integrality.  With `TIED` (default), an integer variable in no nonlinear
  operation is left to the MIP solver unless a constraint ties it to a variable in one; `ALL` branches on every
  integer variable (as before), `NLIN` on those in a nonlinear operation.
* **Strong and reliability branching in `MINLGO`** (`STGBCHDEPTH`, `STGBCHVMAX`, `STGBCHDRMAX`, `STGBCHRTOL`,
  `STGBCHATOL`; `BCHRELIAB`, `BCHLOOKAHEAD`, `BCHSCORE`; new, off by default).  Strong branching was in `SBBSLV` but
  out of reach from `MINLGO`.  With `BCHRELIAB > 0`, the variable is selected at every node from pseudocosts, after
  Achterberg, Koch and Martin (2005): the candidates with fewer than `BCHRELIAB` observations are bounded by strong
  branching first.  In `SBBSLV` and `SBPSLV`, the children bounded start from the bounds of their parent, a fatal or
  failed child no longer stops the search on an assertion, tied variables are left to the range criterion, and the
  children of the variable selected inherit their bounds.
* **`NCVX` and `PWREF`**: `MAXITER = 0` is no limit with `PWREF` and is taken as 1 with `NCVX` (with either, it
  ended the search before any relaxation was solved).  At the time limit, the point that the MIP solver stopped with
  is taken as incumbent when it is feasible and better.  A model with an external operation (`FFDAGEXT`, `FFANN`,
  `FFKAN`, ...) gets no warning: the bound of these strategies may stall on it, which the documentation says ("What
  about external operations in the model?").
* **`PWREF`, local searches from other points of a relaxation**: from the other feasible solutions that the MIP
  solver kept, up to `MINLPBND.MIPSLV.POOLSIZE` in all (10 by default with `PWREF`), each with its integer variables
  fixed at their rounded values; and, with `PWRMSLOC` (off by default), from random starting points as well.  On the
  52 models, the searches from 10 solutions find the optimum of `ex6_1_1`, `multiplants_mtg1a` and `nvs23`, where
  the point of the relaxation alone ends with a worse one, for 10 s more local search in all.
* **`PWREF`, relaxations that the MIP solver gets wrong**: a relaxation reported infeasible before any incumbent is
  found, or with a bound beyond the incumbent value by more than the tolerances, is solved again with proven bounds
  (`SAFEALL`) before the model is declared infeasible or the incumbent optimal.  HiGHS 1.16 reported both on badly
  scaled relaxations (`wastewater05m2`, `ex6_1_1`).
* **Linear and mixed-integer linear models in `MINLGO`**: every such model ended the presolve with an exception of
  `NLPSLV` ("call setup() first"), with every strategy; the NLP solver is now set up for them too.
* **Node display of `SBBSLV`** (FSBB, RSBB, `MINLPSLV`): with several threads, `STACK` counts the nodes being
  processed by the other threads too, and a last row (`END`) gives the nodes processed, those left open and the best
  bound.

### Model readers

* **`mc::ModelReader`** (`reader.hpp`): AMPL `.nl` files through the AMPL MP library (`amplio.hpp`,
  `CANON__WITH_MP`; the former reader on the AMPL solver library is withdrawn); `.mod` files through the AMPL
  executable, at run time; GAMS `.gms` files through GAMS (`gamsio.hpp`).  A reader object can read several models
  in turn.
* **Executables of GAMS and AMPL found at run time**: after `GAMS_EXE` / `AMPL_EXE` and the value compiled in, in
  the Python packages that carry them -- `gamspy_base` (GAMSPy) and `ampl_module_base` (amplpy) -- and then in the
  `PATH`; `canon.build_info()["gams"]` and `["ampl"]` tell which.  The GAMS C API files (MIT licence) are in
  `extern/gams-api`: the reader of GAMS files is compiled without a GAMS installation.
* **GAMS models read through a `.nl` file** (`mc::GAMSIO::options.ROUTE`): with `NL`, the default where the AMPL MP
  library is compiled in, as in the wheels, the solver CONVERT of GAMS writes the model as a `.nl` file, which the
  reader of `.nl` files reads -- nothing of GAMS is loaded into the program.  `API` reads the model instance through
  the GAMS libraries, which need a recent libstdc++ (not that of RHEL 8).  The two routes give the same variables,
  objective and constraints (`test/Reader/compare_gams_routes.py`).  CONVERT does not write `errorf`, `entropy`,
  `sigmoid`, `sign`, `signpower` and `log2`, nor `arctan2` and `centropy` as such: the route `NL` refuses a model
  that calls them, with a message; the route `API` reads the first six.
* **Form of the expressions of a `.nl` file** (`mc::AMPLIO::options.FORM`).  The relaxations are built on the DAG,
  and so depend on how a function is written.  With `QUAD`, the default, the constant factors of a product are
  gathered in one coefficient, so that `3*x*y` and `x*(5*y)` share the operation `x*y`, and a quadratic function is
  built from its monomials, its products of sums expanded -- the form in which the GAMS libraries hand it over.  A
  GAMS model read through a `.nl` file had looser root bounds than by the route `API` on 8 of 52 models of MINLPLib.
  `QUADSQ` keeps the square of a sum; `ASIS` builds the expressions as the file has them, as until now.  The route
  `API` gathers the constant factors of its functions that are not quadratic too.
* **Reader of GAMS files, corrections**: a failed call of GAMS reports the return code with its meaning and the
  error lines of the log of GAMS; no file is left where GAMS runs; a variable keeps its name where an equation is
  that variable alone.  Route `API`: `errorf` is the distribution function of the standard normal variable (it was
  read as `erf`); `poly` in an equation that is not quadratic no longer fails; a model without objective (`CNS`) is
  read without one; a model with complementarity conditions is refused.
* **Special ordered sets refused**: a `.nl` file that declares them (suffix `sosno`) is refused: the sets were left
  out without a word.

### Python and notebooks

* **Binders for every class above** (14 binders): `canon.MIPSLV`, `NLPSLV`, `FFNLPSLV`, `MINLPSLV`, `SQuadOpt`,
  `SElim`, `SRed`, `MINLPREF`, `MINLPBND`, `MINLGO`, `MINLCP`, `ModelReader`, with their options and documentation,
  and a `canon.pyi` type stub.  `canon.__version__`; `canon.build_info()` reports the solvers and readers compiled
  in, the interval library, and the MC++ and CRONOS releases compiled against.
* **The release of `pymcpp` checked at import**: `import canon` imports `pymcpp` (or `pymc`, its former name) and
  refuses one of another major.minor than the MC++ headers it was compiled against.
* **The display of a search reaches a notebook as it runs**: the solves of `MINLGO`, `MINLPSLV`, `NLPSLV` and
  `MINLPBND` release the GIL of Python while they run, as those of `MINLCP` and `MIPSLV` did.
* **Notebooks** in `notebook/`: eight tutorials, one per class, and nine applications (dynamic optimisation with
  CRONOS, neural networks, a process flowsheet optimised through its network surrogates, a robust optimisation
  problem whose worst cases are nonlinear programs embedded in the upper-level one with `FFNLPSLV`, systems of
  equations, bifurcations of dynamic systems), replacing the version-4 notebooks of `src/interface`.
* **Documentation on Read the Docs** (`docs/`,
  [canon-mcpp.readthedocs.io](https://canon-mcpp.readthedocs.io/en/latest/)), as for MC++ and CRONOS: one site for
  the Python module -- a quickstart, the notebooks with their stored outputs, the API reference generated from the
  docstrings -- and for the C++ library, whose Doxygen pages are published at `cpp/`.  `doc/` is merged into
  `docs/`.  `INSTALL.md` describes the installation from PyPI and the CMake build.
* **Logo** (`docs/images/canon-logo.svg` and variants): in the README, on the PyPI page, in the header of the
  Doxygen pages and on Read the Docs.

### Build, tests and tools

* **CMake build** (`CMakeLists.txt`, `cmake/`, `BUILD_CMAKE.md`), after those of MC++ and CRONOS: the interface
  target `canon::headers`, the module and its stub, the executable; each solver and reader an option
  `CANON_WITH_<NAME>` (`AUTO`, `ON`, `OFF`), with a summary table; install components `headers`, `python_modules`,
  `executables`, `notebooks`.  The Make setup still works.
* **`make check`**: the versions of CANON and the pins of the MC++, CRONOS and pybind11 releases agree across files
  (`tools/ci/check_version.py`; the MC++ and CRONOS trees of a local build may be later patch releases of the lines
  pinned); every source file carries the licence header; the Doxygen pages have no warning; every environment
  variable read by the code is documented (`docs/doxygen/ENVIRONMENT.md`); the type stub parses as Python; then the
  twelve Python check scripts, once per MIP solver compiled in where they take one.  **CTest** (`ENABLE_EXAMPLES`)
  runs the C++ check drivers of `test/` and the reader tests.
* **Benchmark of `MINLGO`** (`tools/bench`, with its `README.md`): the strategies and their options compared on
  models of MINLPLib with the Python module.  `select_models.py` draws the instances with their best known bounds;
  `configs.toml` holds the configurations (the four strategies, then variants that change one option against a
  baseline); `bench.py` runs each model and configuration in its own process; `report.py` checks the bounds and
  incumbents against the reference values before it compares times.  Not part of the build or of the checks.
* **Licence**: EPL-2.0 with GPL-2.0-or-later as a Secondary License (`LICENSE`, `LICENSES/`), stated with an SPDX
  line in every source file.
* **Python wheels** (`pyproject.toml`, `tools/ci/`, `.github/workflows/wheels.yml`, `README_PYPI.md`,
  `THIRD_PARTY_NOTICES.txt`): the distribution `canon-mcpp` (module `canon`) for Linux, macOS and Windows, with
  HiGHS, Ipopt with MUMPS, SLSQP, the optimizers of PyTorch and the AMPL MP library; Gurobi and CPLEX loaded at run
  time; the readers of GAMS and AMPL files.  Each wheel is checked by the Python check scripts against the installed
  module, with the Community Edition of CPLEX and the GAMS system of GAMSPy, and its bundled libraries against the
  notices.  The wheels link no GPL component and no solver that needs a licence.
* **Windows wheels**: Ipopt 3.14.20, the sequential MUMPS 5.8.2 and OpenBLAS 0.3.34 are the builds of conda-forge,
  each named with its SHA-256 (the release binaries of the Ipopt project hold Intel MKL); SLSQP is compiled with a
  MinGW gfortran into a library of its own, `slsqp.dll`.  MUMPS orders without METIS; Pardiso of Intel MKL is in no
  wheel; the HSL solvers are loaded at run time as elsewhere.  GAMS is given its paths as `key="value"`: every read
  of a `.gms` file failed on Windows.
* **Windows and Clang builds**: `windows.h` is included with `NOMINMAX`; the time limits of the NLP solvers and the
  timings of `AEBND` read `mc::wallclock()`, not the POSIX clocks; the type of the member `MINLPPRE` in the options
  of `MINLGO` and `MINLCP` is written `mc::MINLPBND<T>::Options`, which Clang requires; warnings of Clang and MSVC
  removed.
* **Built against MC++ 5.2.2** (`MCPP_REF`, `pymcpp~=5.2.2`) and the `ffblock.hpp` of CRONOS 5.3.1 (`CRONOS_REF`),
  both on PyPI: the elimination with `ELIMGSBND` relies on the Boost intervals of MC++ 5.2.1 and later, which refuse
  a range outside the domain of a function; the dense networks of type `"ANN"` (`HDA_optimization`) are read by MC++
  5.2.2 and later.
* **Removed**: the version-4 drivers that used CRONOS 4 or MC++ 4 (`test/DOSEQSLV`, `test/CAMbD`), the exports of
  the version-4 notebooks, the ASL headers of the former `.nl` reader, the system-wide guide to the Make setup.

### Known gaps

* **Gurobi needed**: the strategy `NCVX` of `MINLGO`, and `SQuadOpt::optimize`; with HiGHS or CPLEX alone, use
  `PWREF`, `FSBB` or `RSBB`.
* **Releases of Gurobi and CPLEX tested**: Gurobi 12 is supported but not tested at run time; 13 and 14 are, under
  Linux only.  CPLEX is tested with CPLEX Optimization Studio 22.1.2 under Linux, and with the Community Edition of
  CPLEX 22.2 in the checks of the wheels on the three systems, on models within its limits.
* **`NLPSLV_TORCH`** handles bound constraints only.
* **Builds not tested**: the interval libraries PROFIL and FILIB++, and `CANON_WITH_HSL`.  The CMake build from
  source is tested under Linux with GCC; the wheels are built with GCC (Linux), Apple Clang (macOS) and ClangCL
  (Windows).
* **The Chebyshev models in the monomial basis without scaling are refused**: `SCPOLY.BASIS = MONOM` with SCDRL, or
  `SCPOLY.SQUAD.BASIS = MONOM` with SCQ, and `SCPOLY.SCALE` off (`Exceptions::OPTION`; in Python, `RuntimeError`).
  MC++ 5.2.1 returns a wrong polynomial when it converts a model in several variables to the model variables, which
  MC++ 5.2.2 corrects.  With the monomial basis, set `SCPOLY.SCALE` (`MINLPBND.SCPOLYSCALE = 1` in an option file).
* **`mc::SPoly<>::options` is static in MC++** (the default basis, `REMZERO` and the display options): one copy for
  the whole program, shared by every thread.  CANON does not write it, and its results do not depend on the default
  basis; a program that changes these options while CANON runs on another thread is not safe.
* **Reader of GAMS files**: the route `NL` depends on what the solver CONVERT of GAMS writes, and is tested with
  GAMS 54.7 and 55.1 (package gamspy_base) under Linux.  The route `API` does not translate `centropy` and `edist`,
  and does not work on Windows, where the GAMS libraries do not load the control file of the model.
  `test/AMPLIO/check_amplio.sh`, which compares the reader with the AMPL solver library, is run by hand.
