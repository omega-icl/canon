# Changes

## 5.0.0 (unreleased)

The first release of CANON 5, after 4.1 (2025): built on MC++ 5 (`pymcpp`) and the header `ffblock.hpp` of CRONOS,
with a version line of its own, not in step with theirs.  MIP and NLP solvers selected at run time -- Gurobi and
CPLEX loaded at run time, HiGHS, Ipopt, SNOPT, SLSQP and the optimizers of PyTorch --; global optimisation in the full
or reduced space, with reliability, strong and violation branching; complete search of feasible sets (`MINLCP`);
readers of AMPL and GAMS files; the Python module on PyPI (`canon-mcpp`) for Linux, macOS and Windows; a CMake build;
the documentation of the Python module and of the C++ library on one site, and a logo.  Most classes were rewritten
or added: code written against 4.1 should read the results that change first.

### Results that change from 4.1

The bounds listed as invalid were wrong in 4.1, and are fixed; work that relied on them should be run again.  The
others change because a default changed, or because a relaxation is now tighter or holds more; the option that
restores the former behaviour is given where there is one.  The entries further down give the details.

* **FSBB branches on the violation of the nonlinear operations** (`BCHVAR = VIOL`, `BCHVIOLINT = FIRST`), not on
  the widest variable relative to its root range: other branching variables, node counts and times, and the same
  bounds and optima within the tolerances.  `BCHVAR = RGREL` restores the previous search.  With strong or
  reliability branching (`STGBCHDEPTH`, `BCHRELIAB`), the candidates are now those that the violation scores keep.
* **`REFORM = 0` rewrites the model without auxiliary variables**, and the model as it is read is `REFORM = -1`:
  with the default `REFORM = 0` of `FSBB` and `RSBB` in `MINLGO`, the polynomial subexpressions are written back in
  their monomials, with their factors kept, so that a monomial written in several places of the model is one
  operation of the relaxation -- other bounds, node counts and times.  `REFORM = -1` restores the previous model; an
  option file or a code that sets `REFORM = 0` now asks for the rewriting, in `MINLGO` and in `MINLCP`, whose
  default is `REFORM = -1`: the same search as before.
* **`PWREF` runs its local searches from up to 10 solutions of each relaxation** (`MINLPBND.MIPSLV.POOLSIZE = 10`
  with `PWREF`): other incumbents, hence other breakpoints and iterations.  `MINLPBND.MIPPOOLSIZE = 1` in the option
  file restores the search from the point of the relaxation alone.
* **Reduction constraints of order 1 are appended by default** by the presolve of `MINLGO` with `FSBB` and `PWREF`
  (`REDCUTS = 1`): on a model with polynomial equality constraints whose products by the variables combine without a
  new monomial, the relaxations hold these constraints too -- tighter bounds, other node counts, and the lines
  `# SEARCHING REDUCTION CONSTRAINTS` and `# k REDUCTION CONSTRAINTS` in the display.  `REDCUTS = 0` restores the
  previous model.
* **Bounds of `MINLPBND`** are safe by default (`SAFELP`): an LP bound may come out slightly lower than the LP
  optimum, and an LP not proven infeasible is undecided (`INFORUNBND`) instead of infeasible; `MINLGO` and `MINLCP`
  inherit this.  `MIPSLV.SAFEBND = NOSAFE` restores the previous behaviour.
* **Bounds that were invalid in 4.1**, now fixed: the elimination read the uniqueness flag of the wrong block (a
  non-unique inverse could be eliminated); lifted variables were evaluated on a subgraph that missed the earlier
  lifts; the lift could drop a constraint; an empty integer domain was not detected in constraint propagation; SCQ
  used the basis of SQUAD; DRLQ could attach the quadratic forms to the wrong functions; the refined cuts never
  reached the MIP (`nref > 0`).
* **The refinement with breakpoints reaches DRLQ and SCQ** (`MINLPBND::refine_polrelax`, strategy `PWREF` of
  `MINLGO`): it took the variables whose cuts come from an operation of the DAG, and the cuts of the quadratic forms
  are appended without one, so that these two methods got no breakpoint and their bound did not move.  The monomials
  of the polynomial relaxations and the variables they are in are now selected with `BKPTVARS = ALLVARS` (default).
  On `x^2*y^2 - x^2 - y^2 + (x^4+y^4)/2` over [-1.5,2]x[-2,1.5], of minimum -1/2, five refinements took DRLQ from
  -1 to -0.54 and SCQ from -6.19 to -0.86, where both stayed; SCDRL goes from -5.53 to -4.14 as before.  With the
  other settings of `BKPTVARS`, DRLQ gets breakpoints on the model variables that its monomials are in; SCDRL and
  SCQ get none, their monomials being in the scaled variables of the Chebyshev models.  The default route of `PWREF`
  (quadratisation in the DAG, DRL) is unchanged.
* **The refined relaxations have more cuts, and only tighten** (MC++ 5.2, `PolImg::Options::SANDWICH_ADDBKPT`, on
  by default; key `MINLPBND.SANDWICHBKPT` of the option file of `MINLGO`): the outer approximation of the convex
  side of a univariate term had at most `SANDWICH_MAXCUT` cuts, among which those at the breakpoints took the
  place of others; the relaxation was valid but a refinement could lower its bound.  DRLQ on
  `x^2*y^2 - x^2 - y^2 + (x^4+y^4)/2` went from -0.9375 to -1.0078 at its second refinement.  The cuts at the
  breakpoints are now added, and the relaxation only tightens over a given box, for a few more cuts (252 for 240
  after six refinements there).  This changes the bounds of every refinement -- `refine_polrelax`, `nref`, the
  strategy `PWREF` of `MINLGO`; set the option off for the former cuts.
* **The relaxation at a point fixes the point with DRLQ, SCDRL and SCQ** (`MINLPBND::relax_eval`): it fixed the
  model variables whose cuts come from an operation of the DAG, and left free those that only take part in the
  cuts of the polynomial relaxations -- with these methods on their own it returned the bound of the relaxation over
  the box.  On HS071 (`check_MINLPBND`, minimum 17.014) the value at the minimiser was 4 with SCDRL and SCQ, the
  bound over the box, and is now 9.92 and 10.92.  The checks of the relaxation at a known minimiser passed with the
  value over the box, which is lower; they still pass with the point fixed.
* **Multilinear terms of the Chebyshev models in four or more variables** (SCDRL and SCQ in the Chebyshev basis,
  at a model order of four or more): their envelopes are those of the product operation of MC++'s polyhedral image,
  whose cuts were not valid for an even number of factors from four on, and incomplete from five on (fixed in MC++
  5.2).  The minimum of `-x0*x1*x2*x3` on [-1,1]^4 with `x0+x1+x2+x3 >= 3.6` is -1, and SCDRL at order 4 returned
  -0.896 (`check_MINLPBND`, "Multilinear terms of the Chebyshev models").
* **DRLQ with the quadratic forms in the Chebyshev basis** (`POLY.SQUAD.BASIS = CHEB`; the default is the monomial
  basis): `MINLPBND` read the monomials of the forms as powers of the model variables whatever their basis, giving
  the variable of `T_k(x)` the range of `x^k`; its bounds were not valid -- -1.5625 on a model whose minimum is -2
  (QLIN in `check_MINLPBND`).  The monomials are now taken in the basis that the forms were computed in, which the
  forms keep if the option changes afterwards.  The quadratisation inserted in the model and relaxed with DRL
  (`REFORM` 2 and 4 of `MINLGO`) was valid in either basis.
* **SCDRL and SCQ in the monomial basis** (`SCPOLY.BASIS = MONOM` for SCDRL, `SCPOLY.SQUAD.BASIS = MONOM` for SCQ;
  both are in the Chebyshev basis by default): the polynomial converted to the monomial basis lost the remainder of
  the Chebyshev model and kept only the bound of the terms that the conversion leaves out, so that the cuts were not
  valid wherever a model has a remainder -- -2.507 for the minimum -2.8125 of `x^2 - x^4` on [-1,1.5] at order 3,
  and a relaxation that cut off the optimum of `lip` (MINLPLib).  The remainder is now kept (`check_MINLPBND`,
  "Remainder of the Chebyshev models in the monomial basis"), and the bounds in the monomial basis come out at
  those of the Chebyshev basis on these models.  A polynomial of degree no higher than the order of the models has
  no remainder and was not affected.
* **Models read from a `.nl` file** are built in another form (`mc::AMPLIO::options.FORM = QUAD`, see "Model
  readers"): the same functions, whose relaxations and bounds differ from those of 4.1, which built the expressions
  as the file has them (`FORM = ASIS`).  So are the functions of a GAMS model that are not quadratic and hold
  constant factors in their products, whichever the route.
* **SCDRL relaxes the products of its monomials as chains** (`MINLPBND::Options::SCPOLY.PRODUCT`, `BILINEAR` by
  default): a monomial of the Chebyshev basis in three variables or more was one multilinear term, with its envelopes;
  it is a chain of bilinear terms whose partial products the monomials share.  Of the 446 relaxations compared (8
  problems, 6 combinations of methods, 14 settings), 20 change: the bound is the same in 17 and higher in 3 (HS071
  with DRL and SCDRL at order 4: 12.58 to 12.77), with fewer cuts in all of them (2209 for 3017).  The partial products
  take breakpoints in a refinement, which a multilinear term does not: SCDRL at order 4 on HS071 reaches 16.72 after
  four refinements, against 13.60 (f* = 17.01).  `SCPOLY.PRODUCT = MULTILINEAR`, or `SCPOLYPRODUCT = 1` in the option
  file, gives the former cuts.
* **Default strategy of `MINLGO`: `FSBB`** (it was `NCVX`, which needs Gurobi): a solver constructed without a
  strategy, `Options()`, `options.reset()` without an argument in Python, and an option file without the key
  `STRATEGY` -- one of 4.1 included, read by the command-line solver -- now run a spatial branch-and-bound.
  `options.reset(NCVX)`, or `STRATEGY = NCVX` in the file, restores the former behaviour.
* **`MINLGO::optimize` with FSBB** returns a `MINLGO::STATUS` (it returned the status of `SBBSLV`) and recovers the
  incumbent and the bound of the search; a presolve that proves the incumbent optimal reports `SUCCESSFUL` (it
  reported `INFEASIBLE`).
* **`NLPSLV` warm start**: with `warm`, a solve restarts from the previous solution, which now takes precedence over
  the initial point stored with the model (a model read from file never restarted from it); Ipopt is given that point
  too.
* **`NLPSLV_IPOPT`, a solve stopped before Ipopt has evaluated the model** (a time limit reached at the starting
  point): the objective and constraint values left with the point are those of the model there; they were the zeros
  that Ipopt passes -- seen with Ipopt 3.11 -- so that a feasible starting point came with the value 0.  `MINLGO`,
  which gives each local search of a node the time that remains, could take that value for an incumbent's and end
  `SUCCESSFUL` on it.  The values of a run that does not end at a solution are now evaluated at the point returned.
* **`MINLPSLV`**: a variable absent from the master MIP (in no cut with a nonzero coefficient) takes the value 0
  projected on its bounds, rounded if integer; it was set to 0, possibly outside its bounds.
* **MIPs of `SQuad`, `SElim`, `SRed`**: their cuts are in another order, so a degenerate MIP may return another of its
  optimal solutions (same objective).
* **Option names**: `INVBNDGS`, `INVKEEPLIN` and `SElimEnv::Options::MIPDISPLEVEL` no longer exist (`ELIMGSBND`,
  `ELIMLINPREF`, `MIPSLV.DISPLEVEL`); `MINLGO::Options::METHOD` is `STRATEGY_TYPE`; the Gurobi options of
  `MINLPBND`, `MINLGO`, `SQuad`, `SElim`, `SRed` are under `MIPSLV.GUROBI`.
* **Options of the polynomial relaxations**, without aliases for the former names:

  | former name | now |
  |---|---|
  | `SQUAD` | `POLY.SQUAD` |
  | `QUADOPTIM` | `POLY.SQUADOPTIM` |
  | `DCQUADCUTS` (`bool`) | `POLY.DCCUTS` (0, 1, 2) for DRLQ; `SCPOLY.DCCUTS` for SCQ |
  | `DCQUADTOL`, `DCQUADMAXRATIO` | `POLY.DCTOL`, `POLY.DCMAXRATIO` for DRLQ; `SCPOLY.DCTOL`, `SCPOLY.DCMAXRATIO` for SCQ |
  | `PSDQUADCUTS` | `POLY.PSDCUTS` for the quadratisation and DRLQ; `SCPOLY.PSDCUTS` for SCQ |
  | `SCQUAD` | `SCPOLY.SQUAD`; its `BASIS` is that of SCQ, `SCPOLY.BASIS` that of SCDRL |
  | `MONSCALE` | `SCPOLY.SCALE` |

  Keys of the option file of `MINLGO`, section `[MINLPBND]`: `MONORDER`, `MONOPTIM`, `REDQUADCUTS`, `PSDQUADCUTS` are
  `POLYORDER`, `POLYOPTIM`, `POLYREDUC`, `POLYPSDCUTS`; `DCQUADCUTS`, `DCQUADTOL`, `DCQUADMAXRATIO` are `POLYDCCUTS`,
  `POLYDCTOL`, `POLYDCMAXRATIO`; new: `SCPOLYBASIS`, `SCPOLYSCALE`, `SCPOLYPRODUCT`, `SCPOLYQUADBASIS`, `SCPOLYORDER`,
  `SCPOLYREDUC`, `SCPOLYPSDCUTS`, `SCPOLYDCCUTS`, `SCPOLYDCTOL`, `SCPOLYDCMAXRATIO`.  A file with a former key is
  refused with an error that names it (`test/MINLGO/canon.opt` has the new ones).  `POLYORDER` and `POLYOPTIM` set
  the bounder of the search alone: `MONORDER` and `MONOPTIM` were also copied to the bounder of the presolve, which
  does not quadratise.

### Solvers selected at run time: MIPSLV, NLPSLV

* **`mc::MIPSLV<T>`** (`mipslv.hpp`, new): one interface to Gurobi (`MIPSLV_GUROBI`), CPLEX (`MIPSLV_CPLEX`, new) and
  HiGHS (`MIPSLV_HIGHS`, new), selected at run time with `options.SOLVER` among those compiled in
  (`CANON__USE_GUROBI`, `CANON__USE_CPLEX`, `CANON__USE_HIGHS`).  Options in two layers: the fields common to all
  solvers, copied to the solver selected; the complete options of each solver, as `options.GUROBI`, `.CPLEX`,
  `.HIGHS`.  A solver that cannot be used is refused with `Exceptions::UNAVAILABLE`, with the reason
  (`unavailable_reason`), before anything is solved.
* **Gurobi loaded at run time** (`mipslv_gurobi.hpp`, `grbapi.hpp`): `MIPSLV_GUROBI` is written on the C API of
  Gurobi (it was on the C++ API, linked at build time), whose library -- Gurobi 12 or later -- is loaded when the
  first model is built: from `CANON_GUROBI_LIBRARY`, `GUROBI_HOME`, the Python package gurobipy (whose wheels carry
  the library) or the library search path.  Nothing of Gurobi is needed to build CANON, `CANON_WITH_GUROBI` is on
  unless set off, and one build works with Gurobi 12, 13 and 14: the nonlinear constraints are passed with the calls
  of the release loaded (`GRBaddgenconstrNL` in 12 and 13, `GRBaddnlconstr` from 14; `tanh` as a logistic function in
  12).  `MIPSLV::available(GUROBI)` is true when the library is found and starts an environment, i.e. finds a
  licence; the licence that comes with gurobipy from pip is refused outside gurobipy itself.  Errors of the library
  are `mc::GRBException` (message and error code, as the C++ API's `GRBException`).
* **The bound of Gurobi on a continuous model that it solves by branch and bound** (`MIPSLV_GUROBI`, non-convex
  quadratic constraints or objective): Gurobi 14 no longer counts such a model as a MIP (attribute `IsMIP`, which
  Gurobi 13 sets), and the bound returned was then the objective value of its best point -- not a bound short of
  optimality.  `NCVX` on `orth_d3m6` reported 0.7071051 after 300 s, the value of Gurobi's point less the back-off of
  `SAFELP`, where Gurobi's bound was 0.157 (gap 78 %).  The bound is now `ObjBound` whenever Gurobi gives one, and the
  objective value otherwise.  With Gurobi 14, the bounds of `NCVX` on continuous models were overstated by up to the
  gap of the relaxation: its MIP gap (`MIPRELGAP`, `MIPABSGAP`) when solved, its whole gap at a time limit.
* **CPLEX loaded at run time** (`mipslv_cplex.hpp`, `cpxapi.hpp`): `MIPSLV_CPLEX` is written on the C callable library
  of CPLEX (it was on Concert Technology, linked at build time), whose library -- CPLEX 20.1 or later -- is loaded
  when the first model is built: from `CANON_CPLEX_LIBRARY`, `CPLEX_HOME` or `CPLEX_STUDIO_DIR<release>`, the Python
  package cplex (whose wheels carry the library of the Community Edition, limited to 1000 variables and 1000
  constraints) or the library search path.  Nothing of CPLEX is needed to build CANON, and `CANON_WITH_CPLEX` is on
  unless set off.  `MIPSLV::available(CPLEX)` is true when the library is found and solves a small LP;
  `mc::cpx::community()` (`canon.build_info()["cplex"]["community"]`) tells the Community Edition, which comes after
  HiGHS in the choice of the default MIP solver.  Errors of the library are `mc::CPXException` (message and error
  code).  A MIP stopped by its time limit is `TIMELIMIT`, with or without a feasible point, as with Gurobi; `LOGFILE`
  receives the output of CPLEX in place of the screen.
* **Safe bounds** (`MIPSLV::Options::SAFEBND`): `SAFELP` recomputes the bound of an LP from the row duals in interval
  arithmetic and certifies an infeasible LP by a Farkas ray (status `INFORUNBND` where it cannot); the bound of a MIP
  or QCP is backed off (`SAFEBKOFF`).  `SAFEALL` returns proven bounds only.  Default: `NOSAFE` in `MIPSLV`, `SAFELP`
  in `MINLPBND`.
* **Cuts that are not finite** (`MIPSLV::set_cuts`): a cut with a coefficient or right-hand side that is NaN or
  infinite -- the tangent of `x^0.6` or `x*log(x)` at `x = 0` in MC++ 5.2 -- is left out of the model, which stays a
  relaxation, and counted (`dropped()`); a variable whose range is NaN still refuses the image (`refused()`), with
  status `OTHER`.  So is a cut with a coefficient of magnitude 1e15 or more, or a right-hand side of 1e20 or more
  (options `MIPSLV::Options::CUTCOEFMAX`, `CUTRHSMAX`; infinity to keep every finite value): the McCormick cuts of a
  product with a variable that has no bound, whose range ends at 1e30.  The defaults are the limits of HiGHS, which
  leaves such rows out by itself; GUROBI took them and reported the relaxation infeasible, so that `chenery`
  (MINLPLib) had no bound at any node with FSBB and RSBB.
* **Special ordered sets left out of the continuous relaxation** (`MIPSLV_GUROBI`, `MIPSLV_CPLEX`, `MIPSLV_HIGHS`): with
  `CONTRELAX`, or the safe bounds `SAFEALL`, the SOS constraints of a polyhedral image (`PolImg` with
  `BREAKPOINT_TYPE = SOS2`, e.g. the edges of an `FFKAN` encoded with `SOS2`) are left out as the integrality of the
  variables is, and the relaxation is an LP.  They were kept: the bound tightening of `MINLPBND` (`OBBTCONT`, the
  default), meant to solve LPs, solved one MIP per bound with GUROBI or CPLEX -- the presolve of `MINLGO` on a KAN
  surrogate of the HDA process (7 inputs, two hidden layers of 10, `SOS2`) did not finish, where `BIN` took seconds
  -- and HiGHS refused the image.  A bound under `SAFEALL` is proven for such a model too.
* **Small coefficients among large ones** (`MIPSLV_HIGHS`, `MIPSLV_GUROBI`, `BASE_OPT::move_small_terms`, new): a
  solver discards a matrix coefficient under its threshold wherever it is -- at or under `small_matrix_value` (1e-9)
  in HiGHS, under 1e-13 in GUROBI -- so that a cut whose terms span many orders of magnitude -- the McCormick
  relaxation of an `FFDet` determinant over a narrow box, with coefficients from 1e-10 to 40 -- no longer held as
  passed, and `MINLCP` with HiGHS discarded a box that held a bifurcation point of a 6-state model (the row that HiGHS
  held excluded the point by 3e-8).  Such a term is now moved into the bounds of the row with the range of its
  variable, rounded outward; with GUROBI, after the terms of a same variable are summed, and an equality becomes two
  inequalities.  The rows whose coefficients are all small are scaled by a power of two as before.
* **`mc::NLPSLV`** (`nlpslv.hpp`, new): one interface to Ipopt (`NLPSLV_IPOPT`), SNOPT (`NLPSLV_SNOPT`), SLSQP
  (`NLPSLV_SLSQP`, new, from `extern/slsqp`) and the optimizers of PyTorch (`NLPSLV_TORCH`, new, bound constraints
  only), selected at run time in the same way; a single solve, a multistart on Sobol' sequences, or a solve over
  interval bounds; an initial point stored with the model (`set_varini`).  Ipopt's linear solver is chosen at run time
  among MA57, MA27 and MUMPS (`LINMETH = AUTO`), the HSL library loaded from `options.IPOPT.HSLLIB` or
  `CANON_HSLLIB`.  SNOPT's "Scale option" is set with `options.SNOPT.SCALING` (0, 1 or 2; negative for SNOPT's
  default).
* **`NLPSLV_TORCH` without LibTorch** (`extern/torch/torch_optim.hpp`): the six optimizers it uses (SGD, Adam, AdamW,
  Adagrad, RMSprop, L-BFGS with or without the strong-Wolfe line search) are ported from the C++ frontend of PyTorch
  2.15.0 (BSD-3-Clause), on one vector of doubles, so that `NLPSLV_TORCH` is always compiled in, the wheels
  included.  Their iterates agree with LibTorch's to rounding (`test/NLPSLV/check_TORCH_OPTIM.cpp`, run when
  `CANON_WITH_TORCH=ON`).  The `canon` module no longer links LibTorch, whatever `CANON_WITH_TORCH`, which now
  serves `check_TORCH_OPTIM` and the C++ drivers only: `canon` works with a `pymcpp` built with or without Torch.
  `TORCH.LBFGS_LSRCH = ""` (no line search) works, where LibTorch refused it.

* **`NLPSLV_IPOPT`, redundant equality constraints**: Ipopt refuses a problem with more equality constraints than
  free variables ("too few degrees of freedom"), which redundant linear equalities make -- `wastewater05m2` of
  MINLPLib has 140 equalities in 134 variables, and every local search of `MINLGO` failed on it at once.  Where the
  equalities outnumber the free variables, the linear ones are reduced by Gaussian elimination over the free
  variables, and those that depend on the others are given to Ipopt as ranges of half-width `FEASTOL/2`, which it
  treats as inequalities.  Where the independent linear equalities and the nonlinear ones still outnumber the free
  variables, nothing is changed and the problem is refused as before.
* **`MIPSLV`, solutions beside the best one** (`options.POOLSIZE`, `solution_count()`, `get_variable( X, k )`;
  `solution_count` and `val_variable( X, k )` in Python): up to `POOLSIZE` feasible solutions of a solve, the best
  one first -- the solution pool of GUROBI (`PoolSolutions` raised to `POOLSIZE` above its default 10) and of CPLEX,
  after the incumbent, and the improving solutions of the branch and bound of HIGHS, the latest first (option
  `mip_improving_solution_save`).  `POOLSIZE = 1` by default: the best solution only, as before.

### Local optimisation and sensitivity: MINLPSLV, NLPSENS, FFNLPSLV

* **`mc::MINLPSLV<T>`**, formerly `MINLPSLV<T,NLP,MIP>`: the NLP and MIP solvers are those of `NLPSLV` and `MIPSLV`,
  selected in `options.NLPSLV.SOLVER` and `options.MIPSLV.SOLVER`; outer approximation (`SEARCHALG = OA`, HiGHS
  possible as master MIP solver) or branch-and-bound on the integer variables (`BB`, with `SBBTHREADS` workers).
* **`mc::NLPSENS`** (`nlpsens.hpp`, new): first-order sensitivities of a local solution -- point, optimal value,
  multipliers -- with respect to the parameters, after Andersson and Rawlings (2018), independent of the solver.
* **`mc::FFNLPSLV`** (`ffnlpslv.hpp`, new): the local solution of a parametric NLP as an external operation of an
  MC++ DAG, with its tangent and adjoint through `NLPSENS`.

### Reformulation and bounding: MINLPREF, MINLPBND, SQUAD, SELIM, SRED, AEBND

* **`mc::MINLPREF<T>`** and **`mc::MINLPBND<T>`**: the MIP solver is that of `MIPSLV` (`options.MIPSLV.SOLVER`), so
  a build with HiGHS alone compiles; the options of a particular solver moved to `options.MIPSLV.GUROBI.*` (and
  `.CPLEX.*`, `.HIGHS.*`).  Relaxation methods DRL, DRLQ, SCDRL and SCQ, combinable; quadratic and polynomial cuts;
  refinement of the relaxation with breakpoints (`nref > 0`); constraint propagation and optimisation-based bound
  tightening; elimination of variables through invertible equality constraints, with uniqueness over the variable
  ranges proven by interval Gauss-Seidel on request (`ELIMGSBND`) and the variables that are linear in the whole
  model preferred (`ELIMLINPREF`); the reduced model held in one `mc::FFDAGEXT` operation.  With `ELIMGSBND`, the
  expression of an eliminated variable must also be defined over the variable ranges: the inverse of a square, say,
  is the square root of an expression that can be negative in the box, which the interval arithmetic refuses
  (`mc::Interval`; the Boost intervals from MC++ 5.2.1) and which could not be relaxed.  No variable is eliminated
  where a variable of the functions held by that operation has no bound, or a range wider than `ELIMMAXDIAM` (1e10):
  the operation is relaxed by cuts at the mid-point of the ranges, whose constants are lost to rounding with such a
  range -- including for a variable in a linear term, which needs no bound in the full space.
  The constraint through which a variable is eliminated is found by its type and index in the DAG: it was found by the
  index alone, so that a constraint that is a variable of the model (`x = 0`) and a constraint that is an expression
  with the same index were taken for one another.  The variable was then paired with the other constraint, on which
  the uniqueness test and the substitution were made -- or the search stopped with `Missing independent variable
  during subgraph evaluation` (`orth_d3m6` with RSBB, read through a `.nl` file).
* **`mc::SQuadOpt`**, **`mc::SElimEnv`**, **`mc::SRed`** (`squadopt.hpp`, `selim.hpp`, `sred.hpp`, in CANON): the
  MIPs they solve go through `MIPSLV` (`options.MIPSLV`, replacing the `LP*`/`MIP*` fields).  `SQuadOpt` needs Gurobi
  (its MIP has bilinear constraints; another solver is refused with `Exceptions::MIPQUAD`); `SElim` and `SRed` take
  any.  `SRed` searches products and divisions of the constraints by monomials in one graph, with the redundant
  products removed first.  In `MINLPREF`, each of these MIPs runs in the time left and within its own
  `MIPSLV.TIMELIMIT` (600 s), and returns its best selection at that limit.
* **`mc::SRed`: sparse elimination, limits of a search, and a stricter test of what it returns.**  The products
  selected were eliminated in a dense matrix, products by monomials, although a product holds a few monomials
  only: 0.2 GB for `wastewater05m2` of MINLPLib at order 1, 3.9 GB and 12 s for two copies of it in one model,
  20 GB for three, and at order 2 `std::bad_alloc` (614 GB asked) -- for no reduction constraint in any of them.
  The elimination now works on sparse rows, with pivots chosen to keep them sparse (the new monomials by
  increasing number of products that hold them; the product with the fewest monomials among those whose coefficient
  is within a factor 10 of the largest): 0.05 s for four copies, and 3 s in 180 MB for the matrix of order 2,
  295062 products by 259940 new monomials.
  - **Invalid reduction constraints at order 2.**  With the pivot on the largest coefficient, the matrix filled in
    (30 times its nonzeros on `kriging_peaks-full010`, order 2) and rounding errors were taken for pivots: 7028
    found for a matrix of rank 6936 (singular values: a gap from 6.6e-6 to 3.5e-15 there).  14 reduction constraints
    were returned that are combinations of the constraints plus rounding errors of 1e-7, and the relaxation with
    them was infeasible over the box of a feasible model -- in `MINLGO` the root node was fathomed and the
    incumbent reported as optimal.  The new pivots find the rank, and no reduction constraint of order 2 on that
    model.  Whatever the pivots, a combination is now retained only if its new monomials cancel to rounding errors
    (within `RKRTOL`/1000 of the sum of the magnitudes of its multipliers; it was 100 `RKRTOL` of its largest
    coefficient) and if it stands out of the span of the constraints and of those retained by the square root of
    `RKRTOL` (it was 100 `RKRTOL`).  At order 1 on 52 models of MINLPLib the reduction constraints cancel to 2e-16
    and stand out by 1e-2 or more; the invalid ones cancelled to 1e-11 and stood out by 1e-7.
  - **Enumeration of the products.**  Each product of a constraint with a multiplier had its monomials built as
    maps and held in sets of pointers: 30 s and over 2.3 GB for the 4.35 million products of
    `kriging_peaks-full030` at order 2.  The monomials are now lists of integers, the new ones numbered through a
    hash table, and the products and their new monomials held in arrays, on which the selection works: for the
    search as a whole, 81 s and 2.3 GB to 5 s and 0.4 GB on that model, 71 s to 2.5 s on `kriging_peaks-red020`
    (3.8 million products, the same 38 reduction constraints), 14 s to 3 s on `wastewater05m2`.  The products, their
    order and the selection are the same: same reduction constraints and bounds on 52 models at order 1 and on 13
    searches at order 2 or with divisions, and the same output of `check_SRED.cpp`, line for line.
  - **Limits** (options `PRODMAX`, 5000000, and `TIMELIMIT`, 600 s; properties `order` and `interrupted`).  The
    number of products is the number of constraints times the number of monomials of degree 1 up to the order: if
    it exceeds `PRODMAX`, the search is made at the highest order at which it does not, and not at all if it does at
    order 1.  A search past its time limit -- in `MINLPREF`, the time left -- is stopped, and returns the reduction
    constraints of the orders it has completed: there was no test of the time, and `kriging_peaks-full030` at order
    2 ran past the limit of the presolve.  `MINLPREF` displays both.
  - Order 1 on 52 models of MINLPLib (`REFORM = 1`, `REDCUTS = 1`): the same 199 reduction constraints on 10
    models, and the same relaxation bounds on all, to the last digit.  The reduction constraints of a large
    elimination may be other combinations of the same products, with the same span.
  - **Orders in turn.**  A search at order k is made as the searches at orders 1 to k in turn, each with the
    reduction constraints of the lower orders among the polynomials already known: it returns those of order k-1
    and what the multipliers of degree k add.  A search at order 2 alone could return less than order 1: its
    candidates are combinations of many more products, in which the new part can be too small to be told from
    rounding errors.  On `kriging_peaks-red030`, order 2 returned 58 reduction constraints of which 57 were
    independent (smallest singular value 4e-11), inside the span of the 58 of order 1, and a relaxation bound of
    -83.74 for -82.45 at order 1; it now returns the 58 of order 1 and the bound of order 1.
  - **Exhaustive search wherever the elimination stays sparse** (`ALLMAX` 500000, was 2000; new `FILLMAX`, 3).
    The limit on the products passed to the elimination was that of the dense matrix.  All the products that can
    take part in a reduction constraint are now eliminated up to 500000 of them, and the elimination is given up
    for the selection (by matching, or by MIP) if its rows fill in beyond `FILLMAX` times their coefficients -- as
    on `wastewater05m2` at order 2.  `wastepaper3` at order 2: 12 reduction constraints, as at order 1, where the
    selection found 6.  Of 17 searches at order 2 or with divisions, 15 return the same number of reduction
    constraints and the same bound as before; `wastepaper3` returns more and `kriging_peaks-red030` a tighter bound.
    `primary` at order 2 takes 2.4 s for 1.5 s, `wastewater05m2` 4.8 s for 3.2 s.  Order 1 on 52 models: the same
    reduction constraints and bounds.
  - **Polynomials without a variable** -- constraints that the substitution of fixed variables has left as
    constants -- stopped the search on an assertion in the table of its multipliers (`_get_binom`: no variable, no
    monomial of degree 1), also before the changes above: `orth_d3m6` with `RSBB` and `REDCUTS = 1`, after the
    elimination.  Such a search now returns no reduction constraint.
* **`mc::SQuad` is in MC++ again** (`squad.hpp` of MC++ 5.2): the decomposition of sparse polynomials into quadratic
  forms -- `process`, `tighten`, `check`, the parameters, the reduction constraints -- needs no solver and serves
  the relaxations of polynomials there (`mc::FFSPoly`).  CANON keeps the minimisation of the number of auxiliary
  variables by MIP in **`mc::SQuadOpt<KEY,COMP>`** (`squadopt.hpp`, replacing CANON's `squad.hpp`), derived from
  `mc::SQuad`: `optimize`, `mip_failed`, `release_mip`, and options that extend those of `mc::SQuad` with
  `MIPFIXEDBASIS`, `MIPSYMCUTS` and `MIPSLV`.  The options are a member of each object, no longer static, and one
  object for both classes: `mc::SQuad::options` refers to those of the `SQuadOpt` it belongs to.  `optimize` throws
  `mc::SQuadOpt::Exceptions` (`MIPERR`, `MIPQUAD`); the inherited members throw `mc::SQuad::Exceptions`.  `MINLPREF`
  and `MINLPBND` use `SQuadOpt`, with its options in `POLY.SQUAD` and `SCPOLY.SQUAD` (below).  The quadratic forms are
  unchanged: the checks of `SQuad`, now run on `SQuadOpt`, and those of `MINLPBND` print what they printed.
* **The basis of the sparse polynomials** (with MC++ 5.2, where an `mc::SPoly` carries its own basis): `SQuad`,
  `SElimEnv`, `SRed` and `MINLPREF` neither read nor write the default basis `mc::SPoly::options.BASIS`, a static
  shared by every environment and thread.  `SQuad` wrote it before each operation; `SElimEnv` and `MINLPREF` set it
  to the monomial basis -- `MINLPREF` that of the polynomials in indexed variables, not that of the polynomials in DAG
  variables it expands the model in.  `SQuad::process` and `check` take a sparse polynomial in its own basis when none
  is given (`BASIS` negative, the default; `None` in Python) -- it was `options.BASIS` --, a polynomial of another type
  (`SCVar`) in `options.BASIS` as before; the quadratic forms are in the basis of the environment.  The polynomials
  of `SElimEnv` and `MINLPREF` and the reduction constraints of `SRed` are in the monomial basis whatever the default
  is: with the Chebyshev basis as the default, `check_MINLPBND` failed 26 of its 752 checks (eliminations and
  reformulations read in the wrong basis) and now prints what it prints with the monomial default.
* **Relaxations of polynomials shared with MC++** (with MC++ 5.2, `mc::SPolyBnd`): the cuts of `MINLPBND` for the
  polynomial part of the Chebyshev models and for the quadratic forms of `SQuad` are those of
  `mc::SPolyBnd` -- `monomial` for the expression of a monomial in the DAG (a chain of bilinear terms, or a
  multilinear term), `add_monomial_cuts` for SCDRL, `add_quadratic_cuts` for SCQ and DRLQ, with the products as
  quadratic terms or auxiliary variables, the decomposition by eigenvalues (`DCCUTS`, `DCTOL`, `DCMAXRATIO`), the
  reduction equalities and the PSD cuts.  `MINLPBND` keeps the quadratisation, the functions and their parameter
  monomials, the scaled variables and the options.
  `SQuad::separate` and `SQuad::factorize` call `mc::SPolyBnd` with Armadillo.  The cuts of SCQ and DRLQ are
  unchanged to the last bit; SCDRL writes one equality, as SCQ did, where the remainder of a model is zero, in
  place of two inequalities.
* **The monomials of the polynomial relaxations are made by `mc::SPolyBnd` too** (`add_monomial_variables`, MC++
  5.2): for DRLQ, SCDRL and SCQ, `MINLPBND` gives it the monomials -- of the quadratic forms, or of the Chebyshev
  models -- and the variables they are in, and gets the variables of the monomials in the polyhedral image, with the
  cuts of their basis functions and products for SCDRL.  The monomials of a Chebyshev model are no longer expressions
  inserted in the DAG of the model at every relaxation: each is one free variable of the DAG, made once for a
  relaxation method, which gives it an identity from a relaxation to the next.  One case keeps its expressions: the
  monomials of SCDRL in the model variables themselves (monomial basis, `SCPOLY.SCALE` off), which are one with the
  factors of the model that DRL relaxes -- the two methods together are tighter than either for it (-9.13 against
  -11.44 and -10.81 on a product of four variables); this setting is refused in 5.0.0, see "Known gaps".  `MINLPBND`
  loses its own monomial code (`_set_mon_SQ`,
  `_set_mon_SCDRL`, `_set_mon_DRL`, `_add_mon_DRL`, `_bnd_mon`, `_bnd_cheb`; 150 lines).  On 446 relaxations (8
  problems, 6 combinations of methods, 14 settings) the cuts are the same up to the identity of the variables, and
  the bounds equal: 432 to the last bit, the others to 2e-11.
* **The options of the polynomial relaxations are in two sets**, with the names of `mc::FFSPoly::Options` in MC++:
  `MINLPREF::Options::POLY` for the polynomial functions of the model -- their quadratisation and the cuts of DRLQ --
  and `MINLPBND::Options::SCPOLY` for the polynomial parts of the Chebyshev models -- SCDRL and SCQ.  Both hold
  `SQUAD` (the options of `SQuadOpt`), `DCCUTS`, `DCTOL`, `DCMAXRATIO` and `PSDCUTS`; `POLY` adds `SQUADOPTIM`, and
  `SCPOLY` adds `BASIS`, `SCALE` and `PRODUCT`.  They replace `SQUAD`, `QUADOPTIM`, `SCQUAD`, `MONSCALE` and the four
  options `DCQUADCUTS`, `DCQUADTOL`, `DCQUADMAXRATIO`, `PSDQUADCUTS`, which DRLQ and SCQ shared: the two methods are
  now set apart.  New with them: `DCCUTS = 2`, the cuts of the products of two monomials and those of the
  decomposition into squares together (0: products, as before; 1: decomposition, the former `DCQUADCUTS`);
  `SCPOLY.BASIS`, the basis of the monomials of SCDRL, apart from `SCPOLY.SQUAD.BASIS`, that of the quadratic forms of
  SCQ (one option, `SCQUAD.BASIS`, set both); `SCPOLY.PRODUCT`, chains of bilinear terms or multilinear terms for the
  products of SCDRL.  In Python: `MINLPREF.OptionsPOLY`, `MINLPBND.OptionsSCPOLY`, both `MINLPREF.OptionsPOLYREL`.
  With the options mapped one to one, the cuts of the 446 relaxations above are the same to the last character.
* **The flattened functions are the ones relaxed** (`flatten_linear_functions`, `flatten_quadratic_functions` and
  `flatten_polynomial_functions` of `MINLPREF` with `add2dag`; levels 1 and 3 of `MINLPBND::reformulate_model`, that
  is, `REFORM = 1` and `3` in `MINLGO` and `MINLCP`): the flattening replaced the functions of the model by their
  expansion in monomials, and left the expression trees of the functions -- which the bound propagation and the
  relaxations go through -- as they were at the last update of the bounds, and the classes of the functions and of
  the variables as they were before.  After a lifting, which updates the bounds, the model relaxed was therefore the
  lifted one without the flattening, unless a later step generated the trees anew: the quadratisation (levels 2 and
  4, which do not change), the elimination of variables, or reduction constraints appended (the 10 models of the
  bench where `REDCUTS = 1` finds some at level 1).  On [0,1]^2, `sqr(x-y)` flattened after an update of the bounds
  kept the bound 0 of the square, where its expansion has -0.5, and `(x+y)*(x-y) - sqr(x) + sqr(y) + x`, which is
  `x`, kept the bound -0.75 and its quadratic class.  The trees and the classes now follow the flattening.
  **Results at `REFORM = 1` and `3` change**, those of the flattening of linear functions included; no strategy has
  these levels by default.  FSBB with HiGHS, nodes before and after: `mhw4d` 19 and 21, `chenery` 37 and 35,
  `kall_diffcircles_5b` 323 and 391, `ex6_1_1` 2845 and 3469 at level 1; `chenery` 101 and 125 at level 3; the same
  counts on `alkyl`, `nous1`, `nvs19`, `st_e32`, `st_e35`, `tuncphd_29` at both levels.
* **Reformulation without auxiliary variables** (`MINLPBND.SLIFT.NOAUXIL` with `REFORM` 1 to 4; `mc::SLiftEnv` of
  MC++ then writes the polynomial subexpressions back in their monomials, without auxiliary variable nor lifting
  constraint, so that a monomial written in several places of the model is one node of the DAG): the quadratic and
  polynomial functions are no longer flattened after it.  The factors that the lifting keeps at levels 1 and 2
  (`KEEPFACT`) would be expanded by the flattening, which stops at auxiliary variables and finds none here -- with
  the entry above, `sqr(x-y)` would get the bound -0.5 at level 1.  Level 1 with `NOAUXIL` is then the model as it
  is written in a single form, and level 3 the model expanded: `(x+y)*(x-y) - sqr(x) + sqr(y) + x` on [0,1]^2 has
  the bound -0.75 at level 1 and 0 at level 3, with two variables in both.  On `tuncphd_29`, where a reduction
  constraint is appended and the flattening was relaxed before, level 1 with `NOAUXIL` goes from 7 nodes, the
  expanded model, to 159, about the 155 of the model as read; level 3 with `NOAUXIL` has the 7 nodes.
* **Level 0 of the reformulation is that rewriting, and level -1 the model as it is read**
  (`MINLPBND::reformulate_model`, `REFORM` of `MINLGO` and `MINLCP`): level 0, which did nothing, is level 1 without
  auxiliary variables whatever `SLIFT.NOAUXIL` holds -- the option is set for the call and left as it was --, and a
  negative level does nothing.  Levels 1 to 4 are unchanged.
* **The refinement with breakpoints skips the variables left out of the relaxation** (`MINLPBND::refine_polrelax`,
  strategy `PWREF` of `MINLGO`): a variable of the polyhedral image whose cuts all have a coefficient or a
  right-hand side that is not finite -- a product of variables with ranges of 1e28 and more, say -- is in no cut of
  the MIP, and the query of its value at the point of the relaxation stopped the search with
  `MIPSLV::Exceptions::VARIABLE` (the interfaces of Gurobi, CPLEX and HiGHS refuse it alike).  It gets no breakpoint
  at that point now.  Seen with `PWREF` on `ex7_3_4` of MINLPLib on the model as it is read and at `REFORM` 1 and 3,
  at the first refinement; not with the default `REFORM = 2`.
* **Integer auxiliary variables** (`MINLPREF::Options::AUXINT`, new, off by default, on in `MINLGO` with `NCVX`; key
  `MINLPBND.AUXINT` of the option file of `MINLGO`): the auxiliary variables of the lifting, of the quadratisation
  and of the monomials linearised from the reduction constraints are integer when they stand for a polynomial with
  integer coefficients in integer variables -- a product of binary or integer variables, say --, so that a MIP
  solver may linearise their products exactly, as Gurobi does for the products of binary variables.  On the 27
  mixed-integer models of the benchmark (Gurobi, 300 s), `NCVX` solves one more with it (`autocorr_bern20-15`, in
  222 s) and loses none, so it is the default of `NCVX`; `PWREF` loses one and is slower on four, so it stays off
  there.  A polynomial in another class (a real power, a division) is left continuous.  With HiGHS, `PWREF` on
  `autocorr_bern20-15` and `autocorr_bern25-06` has bounds -37210 and -1675 after 60 s, for -40009 and -2263
  without, and solves `autocorr_bern35-04` in 34 s for 48 s, as `FSBB` with `REFORM = 2` does; the bounds of
  `nvs07`, `nvs08`, `nvs19`, `prob02`, `st_e32`, `st_e35`, `genpooling_lee1`, `tln7` and `st_e38` are the same.
  `MINLPREF::variable_types` (Python `variable_types`, new) gives the types of the variables of the reformulated
  model.
* **Flattening with parameters: only the functions that are polynomials in the parameters too** (`MINLPREF`,
  `flatten_linear_functions`, `flatten_quadratic_functions`, `flatten_polynomial_functions`, and the search for
  reduction constraints, which expands the functions the same way): the classes of the functions take the
  parameters for constants, and a function that is not polynomial in them was to be refused by the sparse
  polynomials of its expansion.  Those of MC++ 5.2.1 and earlier take the real power of a polynomial for its power by
  the integer part of the exponent, without an exception: `pow(p,0.3)*x` was flattened to `x`, `pow(p,2.5)*x` to
  `p^2*x`.  The class of each function is now taken with the parameters as variables, and a function above the
  polynomials is left as it is.  A model without parameters is not affected: the classes of its functions exclude
  these powers.  MC++ refuses them too from its next release.
* **`mc::AEBND`** and **`mc::BASE_AE`** (`aebnd.hpp`, `base_ae.hpp`): bounds on the solutions of parametric algebraic
  equations, used by the elimination; on Armadillo with `MC__USE_ARMADILLO`.

### Global optimisation and complete search: MINLGO, MINLCP

* **`mc::MINLGO<T>`**, formerly `MINLGO<T,NLP,MIP>`: on `MINLPSLV<T>`, `MINLPBND<T>` and the run-time solvers;
  `options.set_mip_solver(...)` sets the MIP solver everywhere.  Four strategies (`Options::STRATEGY_TYPE`, formerly
  `METHOD`): `NCVX` (single relaxation solved to global optimality, Gurobi only), `PWREF` (piecewise-linear
  relaxations refined with breakpoints), `FSBB` (spatial branch-and-bound in the full space, with `mc::SBBSLV`) and
  `RSBB` (new: in the reduced space, after elimination of variables).  The default strategy is `FSBB`, which any MIP
  solver serves.  New accessors `get_incumbent_value()`,
  `get_best_bound()`, `variable_bounds()`, and the counters of the last search: `iterations()` (relaxations solved
  by `NCVX` and `PWREF`) and `nodes()` (nodes explored by `FSBB` and `RSBB`), `MINLGO.iterations` and `MINLGO.nodes`
  in Python.
* **Command-line solver `canon`** (`minlgo.cpp`): strategy and solvers from the option file or the command line
  (`--STRATEGY FSBB --MIPSOLVER HIGHS`), every key of the option file as `--KEY VALUE`; new keys `STRATEGY`,
  `MIPSOLVER`, `MINLPSLV.NLPSOLVER`, the safe bounds and the relaxation methods.
* **`mc::MINLCP<T>`** (`minlcp.hpp`, new, with `mc::SBPSLV`): enclosure of the points satisfying the constraints of a
  mixed-integer model by branch-and-prune, into inner, discarded and open boxes -- in the full space (`FSBP`) or the
  reduced space (`RSBP`); inclusion tests in interval or sparse Chebyshev arithmetic, contraction by `MINLPBND`.
* **Reduction constraints in the presolve** (`REDCUTS` of `MINLGO` and `MINLCP`, `MINLPBND::reformulate_model`):
  `REDCUTS = k` searches and appends the reduction constraints of order `|k|`, with divisions if `k < 0`, and sets
  `MINLPBND.SRED.ORDER` and `MINLPBND.SRED.NODIV` for it.  The order was only set when the key was read from an option
  file -- `REDCUTS = 2` set in the code ran order 1 --, and a negative value searched nothing.  The display says what
  the search found (`# 3 REDUCTION CONSTRAINTS, 2 MONOMIALS LINEARIZED`, or `# NONE DETECTED`).
  - **Order 1 by default with `FSBB` and `PWREF`** (`REDCUTS = 1`).  On 52 models of MINLPLib (300 s, GUROBI), `FSBB`
    solves 44 instead of 42 -- `nous1` and `wastepaper3`, and `nous2` at the root --, with the same node counts on
    every other model solved and 1.5 s more presolve in total; `PWREF` (HiGHS, 60 s, 8 models) solves `nous2` in 3 s
    instead of 8 s and raises the bound of `nous1` from 0.74 to 1.34 and that of `wastepaper3` from 0.003 to 0.017,
    the others being the same.  The default stays 0 with `NCVX`, where they were not measured, with `RSBB`, where
    the search follows the elimination of variables and finds none in the reduced model, and in `MINLCP`.
  - The search follows the reformulation: on the lifted model where `REFORM > 0`, on the model rewritten without
    auxiliary variables where `REFORM = 0`, and on the polynomial functions of the model as it is read where
    `REFORM = -1`, without lifting anything.
  - A model without equality constraints displays `# NONE DETECTED` alone: it also displayed
    `# NO SEARCH: MORE PRODUCTS AT ORDER 1 THAN SRED.PRODMAX`, for a search that had nothing to multiply.
  - In `tools/bench/configs.toml`: the search without them (`FSBB-redcuts0`, `FSBB-reform1-redcuts0`,
    `FSBB-reform3-redcuts0`, `PWREF-redcuts0`) and with them for `NCVX` (`NCVX-redcuts`); the monomials they imply
    replaced by variables (`MINLPBND.REDELIM`), order 2 and divisions, against the default.  `FSBB-redcuts`,
    `FSBB-redcuts-reform0`, `FSBB-redcuts-reform3`, `FSBB-viol-redcuts` and `PWREF-redcuts` are gone: they are now
    `FSBB-reform1`, `FSBB`, `FSBB-reform3`, `FSBB-reform1` (with `BCHVAR = VIOL`, the default) and `PWREF`.
* **Limit on the relaxations of `NCVX` and `PWREF`** (`MINLGO::Options::MAXITER`): 0 is no limit with `PWREF`, as it
  is for the nodes of `FSBB` and `RSBB`, and is taken as 1 with `NCVX`, whose search is its single relaxation.  With
  either, 0 ended the search before any relaxation was solved: no bound, and with `NCVX` the MIP solver was never
  called.  A search with `PWREF` and no limit ends converged, at the time limit, or when no interval is left to divide.
* **No warning for an `mc::FFDAGEXT` operation in the model**: `MINLGO::optimize` displayed one when it started
  `NCVX` or `PWREF` on such a model, whose relaxation these strategies may not refine.  The other external operations
  (`FFANN`, `FFKAN`, ...) are as opaque to the solver and had none: the risk is documented instead (`minlgo.hpp`,
  "What about external operations in the model?") -- the bound of `NCVX` and `PWREF` may stall, the search then ends
  with a valid bound and an open gap, and `PWREF` with `MAXITER = 0` only at the time limit.
* **Reliability branching in `SBBSLV` and `MINLGO`** (`MINLGO::Options::BCHRELIAB`, `BCHLOOKAHEAD`, `BCHSCORE`, new;
  `SBBSLV::Options::PSEUDOCOST_RELIABILITY`, `STRONG_BRANCHING_LOOKAHEAD`, `STRONG_BRANCHING_SCORE`,
  `SBBSLV::pseudocost`, `SBBSLV::Stats::pscost_obs`, new), after Achterberg, Koch and Martin (2005) and as in SCIP
  and Couenne.  With `BCHRELIAB > 0` (FSBB, RSBB), the variable a node is split on is selected at every node, in
  place of strong branching to the depth `STGBCHDEPTH`: the pseudocosts of a variable are the mean gains of the
  bounds of its left and right children over that of their parent, per unit of width removed relative to the root
  range, observed on every child relaxed and on every child bounded by strong branching; the score of a candidate is
  predicted from its pseudocosts, and the candidates with fewer than `BCHRELIAB` observations in either direction
  are bounded by strong branching first -- by decreasing violation score with `BCHVAR = VIOL`, then by decreasing
  predicted score --, at most `STGBCHVMAX` of them, until `BCHLOOKAHEAD` (4) in a row do not improve the best score.
  `BCHSCORE = PRODUCT` scores a variable by the product of the gains of its children, each at least 1e-6, in place of
  their weighted sum (`WEIGHTED`, 5/6 for the smaller and 1/6 for the larger, the score of strong branching so far).
  Off by default.  The probing of a candidate in strong branching is shared by both (`SBBSLV::_probe_variable`).
* **Integer variables branched on in `MINLGO`** (`MINLGO::Options::BCHINT`, new; `MINLPREF::linear_variables`,
  `MINLPREF::untied_linear_variables`, new).  FSBB and RSBB branched on every variable, integer ones included, while
  the relaxation of a node is a MIP that enforces their integrality.  With `BCHINT = TIED` (the default), an integer
  variable in no nonlinear operation is left to the MIP solver unless a constraint ties it to a variable in a
  nonlinear operation -- e.g. a binary that switches such a variable on or off in a big-M constraint, whose splitting
  propagates to the bounds over which the nonlinear operations are relaxed; `ALL` branches on every integer variable
  (as before), `NLIN` only on those in a nonlinear operation.  Every integer variable is branched on where the
  relaxations relax the integer variables (`CONTRELAX`, or safe bounds `SAFEALL`).
* **Outer boxes of `SBPSLV` with integer variables** (`SBPSLV::_integer`, new hook, overridden by `MINLCP`): the parts
  of a box removed by a contraction or by strong branching are now the slabs of the integer values removed, as the
  presolve of `MINLCP` already did; they held the end values left in the box, so that, with `MINLCP::Options::
  OUTERBOXES`, an outer box could hold feasible points (a binary contracted to 1 left an outer slab with b in
  [0,1]).  Inner, open and unresolved boxes were not affected.
* **`NCVX` and `PWREF` at the time limit** (`MINLGO`): the point of the relaxation that the MIP solver stopped with is
  taken as incumbent when it is feasible and better, as after a relaxation solved; the search ended at once and
  lost it.  `PWREF` with HiGHS in 30 s now ends with the optima of `autocorr_bern20-15` (-5960) and
  `autocorr_bern25-06` (-960), which the MIP solver had found, where the local searches gave -5872 and -928.
* **Branching variable from the violation of the nonlinear operations in `MINLGO`** (`MINLGO::Options::BCHVAR`,
  `BCHVIOLRTOL`, `BCHVIOLSPLIT`, new; `MINLPBND::violation_scores`, new).  With `BCHVAR = VIOL` (FSBB, RSBB), the
  variable a node is split on is selected from the violation |w - f(y)| of each nonlinear operation w = f(y) of the
  relaxation at its point, as in BARON, Couenne and SCIP: the violation is shared among the model variables that the
  operands depend on (through the expressions of the lifted and eliminated variables), in proportion to their
  widths relative to the root (`WIDTH`, default) or in equal parts (`UNIFORM`); the variables whose score is within
  `BCHVIOLRTOL` (0.1) of the best one are kept, and the widest of them relative to the root is branched on.  It is
  the default of FSBB (see the last item); RSBB keeps `RGREL`, the widest variable relative to the root, until it is
  measured.  With strong branching, its candidates are the
  variables kept, and `STGBCHVMAX` (`SBBSLV::Options::STRONG_BRANCHING_MAXSIZE`) takes those of best score first.
  The operations relaxed through the DAG are scored (relaxation method DRL; DRLQ for the functions without quadratic
  form); not yet the monomials of DRLQ, SCDRL and SCQ.
  - **External operations are scored, result by result.**  They were left out, so that with RSBB, whose elimination
    holds the nonlinear functions of the reduced model in one `mc::FFDAGEXT` operation, `VIOL` had no score and
    branched as `RGREL` (`st_e35`: the same bound and nodes with both).  The operation is now evaluated at the values
    of its operands in the relaxation, and the violation |w_j - F_j(y)| of each result is shared among the model
    variables behind the operands that F_j depends on nonlinearly -- from one evaluation of the operation in
    `mc::FFDep`; behind all those it depends on if none is, and all the operands if the operation has no such
    evaluation.  This holds for any relaxation of the operation; what it holds inside is not scored, its auxiliary
    variables with the relaxation AUX included.  RSBB with `VIOL` against `RGREL` (HiGHS, 40 s, 19 models of
    MINLPLib): `kall_diffcircles_5b` solved in 28 s where neither rule did, bound of `kall_diffcircles_6` 1.56 ->
    4.09 and of `launch` 1831 -> 1942; lower on `genpooling_lee1` (-11351 -> -11516) and `st_e35` (34945 -> 29574),
    which have binary variables in no nonlinear operation; no difference in the others.  `RSBB-viol` in
    `tools/bench/configs.toml`.
  - **Integer variables in the selection by violation** (`MINLGO::Options::BCHVIOLINT`, key `BCHVIOLINT`, new;
    `MINLPBND::probing_scores`, new).  A binary that only switches other variables through linear constraints
    (`x <= 1620 b`) is in no violated operation: it scores 0 and is not branched on while an operation is violated,
    although fixing it narrows the variables that are -- `st_e35` took 6719 nodes with `VIOL` for 63 with `RGREL`.
    `BCHVIOLINT` selects what is done with the integer variables that can be branched on (`BCHINT`): `ZERO`, as
    before; `FIRST` (the default), those in no nonlinear operation have no score and stay candidates, so that the
    widest variable relative to its root range is branched on among them and the variables of best score; `PROBE`,
    they are scored by probing: both halves of the range are propagated through the constraints (no relaxation is
    solved), and the score is the share of the violation scores that the narrowing of the other variables removes,
    averaged over the two halves, against half its own score for a variable that is not probed; `PROBEALL`, every
    integer variable is scored so.  FSBB with `VIOL`, HiGHS, 60 s, on 11 models of MINLPLib with integer variables
    (nodes): `st_e35` not solved -> 41 (`FIRST`), 73 (`PROBE`); `nous1` 221 -> 121, 85; `genpooling_lee1` not solved
    -> 187, 301; `wastepaper3` solved with `PROBEALL` only; `st_e32` 45 with all but `PROBEALL` (77); bound of
    `multiplants_mtg1a` at 60 s 498 -> 899 with `FIRST`, 516 with `PROBE` (a maximisation: 93 binaries, which `FIRST`
    branches on first); `nvs19`, `eniplac`, `tln7`, `nous2`, `st_e40` the same.  With RSBB too: bound of `st_e35`
    29574 -> 43426 and of `genpooling_lee1` -11516 -> -10550 with `PROBE` (40 s).  `FSBB-viol-zero`,
    `FSBB-viol-probe` and `FSBB-viol-probeall` in `tools/bench/configs.toml`, on the models with integer variables.
  - **`VIOL` with `FIRST` is the default of FSBB** (`MINLGO::Options::reset`).  On 52 models of MINLPLib (Gurobi,
    300 s, campaign of 15 Dec), against `RGREL`: 44 solved by both, shifted geometric mean time 0.80, faster on 10
    and slower on none beyond the noise; 370 s for 653 s on the 44.  `st_e35` 63 -> 27 nodes, `genpooling_lee1`
    1367 -> 223, `nous1` 3409 -> 97, `kall_diffcircles_6` 1551 -> 45, `kriging_peaks-full010` 563 -> 103; gaps of
    the models not solved: `multiplants_mtg1a` 1.21 -> 0.18, `eniplac` 0.0040 -> 0.0019; bound of `tln7` 8.1 -> 11.1
    (optimum 15).  Looser: `wastewater05m2`, bound 147.5 -> 104.7 at 300 s (continuous; as with `VIOL` alone).
    `VIOL` without `FIRST` was 0.92 and lost on `st_e35` (6719 nodes) and `wastepaper3`.  `PROBE` and `PROBEALL`
    were 0.82 and 0.80.  RSBB keeps `RGREL`.  In `tools/bench/configs.toml`, `FSBB` is this default and
    `FSBB-rgrel` the former one; `FSBB-viol`, `FSBB-viol-first`, `FSBB-viol-reform1`, `FSBB-viol-stgbch3-vmax4` and
    `FSBB-viol-reliab` are gone, being `FSBB`, `FSBB-reform1`, `FSBB-stgbch3-vmax4` and `FSBB-reliab` now;
    `FSBB-viol-reliab-dr0` is `FSBB-reliab-dr0`, and the other variants of `VIOL` compare with `FSBB`.
* **Strong branching in `SBBSLV` and `SBPSLV`, and in `MINLGO`** (`MINLGO::Options::STGBCHDEPTH`, `STGBCHVMAX`,
  `STGBCHDRMAX`, `STGBCHRTOL`, `STGBCHATOL`, new; `MINLGO::probes`; `SBBSLV::Options::STRONG_BRANCHING_MAXSIZE`,
  `STRONG_BRANCHING_RELTOL`, `STRONG_BRANCHING_ABSTOL`, `SBBSLV::Stats::node_probe`, new).  Strong branching was in
  `SBBSLV` but out of reach from `MINLGO`; it is now selected with `STGBCHDEPTH`, off by default.  In `SBBSLV`: a
  child bounded for strong branching starts from the bounds of its parent (the bounds reduced for the left child of a
  variable were kept for its right child and, in part, for the next variables); a fatal child ends the search with
  status `FATAL`, and children that all fail leave the choice to the range criterion (both read a variable out of
  range, or stopped on an assertion); the variables whose scores are tied are left to the range criterion, not to
  the lowest index; the children of the variable selected inherit their bounds from strong branching and are not
  created when infeasible or dominated, and a point of a child that improves the incumbent is kept; the candidates
  can be limited to the widest variables.  Branching on scores (`SCORE_BRANCHING_USE`): the limit
  `SCORE_BRANCHING_MAXSIZE` keeps that many variables (it kept one fewer, none with a limit of 1, and the search
  aborted), negative scores are compared with their best one (all the variables were removed, and the search
  aborted), and the scores apply to the variables that can still be split (a node was left unresolved when its best
  variable could not be split).  In `SBPSLV`, hence `MINLCP`: the parts of a box removed by strong branching are
  kept as outer boxes with `STORE_OUTER` / `OUTERBOXES` (the boxes no longer partitioned the domain); a variable
  that strong branching leaves with a single value is not branched on; tied variables are left to the range
  criterion; and a box is flagged `converged` below the tolerance only, the interruption of strong branching being a
  flag of its own (`SBPSLVNode::nostrongbranch`).  The unused `SBBSLV::_branch_node` is removed.
* **Linear and mixed-integer linear models in `MINLGO`**: `MINLPSLV::setup` sets up the NLP solver for a model
  without nonlinear function too, where it is compiled in and can take the model.  It did so for a model with
  nonlinear functions only -- a linear one is solved with the MIP solver alone --, while `MINLPSLV::is_feasible` and
  `MINLGO` test points and run their local searches with the NLP solver: every linear or mixed-integer linear model,
  given as it is or through an `mc::FFDAGEXT` operation, ended `MINLGO::presolve` with `mc::NLPSLV::Exceptions`
  ("call setup() first"), with every strategy.

* **`PWREF`, local searches from other points of a relaxation**: after each relaxation, the local search also starts
  from the other feasible solutions of the relaxation that the MIP solver kept, up to `MINLPBND.MIPSLV.POOLSIZE` in
  all (key `MINLPBND.MIPPOOLSIZE`; 10 by default with `PWREF`), each with its integer variables fixed at their
  rounded values; and, with the new option `PWRMSLOC`, from random starting points as well, within
  the same integer values (`MINLPSLV.MSLOC` searches in all, as in the presolve): from the point of the relaxation
  if positive, from each solution of the relaxation if negative (up to `MSLOC` x `POOLSIZE` searches); 0, none, by
  default.
  On 52 models of MINLPLib (Gurobi, 300 s), the searches from 10 solutions find the optimum of `ex6_1_1`,
  `multiplants_mtg1a` and `nvs23`, where the search from the point of the relaxation ends with a worse point, for
  10 s more local search in all; `ann_peaks_exp` and `ex7_3_4` are solved with them and not without, and `mhw4d`
  takes 10 s for 3 s.  `PWRMSLOC = 1` finds the optimum of `ex6_1_1` only, and is slower on small models.
* **The default reformulation of `FSBB` and `RSBB` rewrites the model without auxiliary variables** (`REFORM = 0`,
  above).  On 52 models of MINLPLib (Gurobi, 300 s), against the model as it is read: `FSBB` solves 46 for 45 --
  `multiplants_mtg1a`, in 270 s --, with the same shifted geometric mean time to 3 %; fewer nodes on `nous1` (97 to
  59), `chenery` (45 to 31) and `ex7_3_4` (59 to 43); `autocorr_bern25-06` takes 28 s for 22 s at the root, and the
  bound of `ann_peaks_exp`, not solved by either, is looser (-17.1 for -15.5; optimum -6.56).  `RSBB` solves 38 with
  both, `ex7_3_4` in 155 nodes for 379.  `MINLCP` keeps the model as it is read (`REFORM = -1` by default): on the
  equilibrium and bifurcation models of its notebooks, with HiGHS, the rewriting takes more boxes (424 for 413 on
  the equilibria of the first model, 261 for 185 on the bifurcation points of the second); a model with a network
  (`FFANN`, `FFKAN`) whose functions are linear in its outputs has the same search at both levels.  In
  `tools/bench/configs.toml`, `FSBB-asread`, `RSBB-asread` and `FSBB-scdrl3-asread` are the model as it is read, and
  `PWREF-pool1` the search from the point of the relaxation alone; `FSBB-reform1-noaux`, `RSBB-reform1-noaux`,
  `FSBB-scdrl3-reform1-noaux` and `PWREF-pool10` are gone, being the defaults now, and `PWREF-reform1-noaux` is
  `PWREF-reform0`.
* **`PWREF`, relaxations that the MIP solver gets wrong**: a relaxation reported infeasible before any incumbent is
  found is solved again with `MIPSLV.SAFEBND = SAFEALL` (integer variables relaxed, bound or infeasibility proven)
  before the model is declared infeasible; and a relaxation bound beyond the incumbent value by more than `CVATOL`
  and `CVRTOL` -- refuted by the incumbent, which the relaxations hold -- is checked likewise before the incumbent is
  declared optimal.  HiGHS 1.16 reported both on badly scaled relaxations (coefficients and bounds from 1e-7 to
  6e5): `wastewater05m2` ended INFEASIBLE, and `ex6_1_1` SUCCESSFUL with a bound of -0.000484, above the optimum
  -0.0201983.
* **Node display of `SBBSLV`, hence of `MINLGO` (FSBB, RSBB) and `MINLPSLV`**: with several threads, `STACK` counts
  the nodes being processed by the other threads, as it counts the node of the row, and so does `MAXIMUM NODES IN
  STACK`.  It counted those left in the stack only: a node taken by a thread left it, and its children entered it
  only when the thread was done, so that `INDEX - STACK` was 14 throughout the first branchings with 8 threads, as
  if nodes were lost.  A last row (`END`) gives the number of nodes processed, the nodes left open -- none unless
  the search stopped at a limit -- and the best bound: the rows are displayed at most every `SBBDISPFREQ` seconds,
  and the last ones were not, so that the stack seemed not to empty at the end.

### Model readers

* **`mc::ModelReader`** (`reader.hpp`): AMPL `.nl` files through the AMPL MP library (`amplio.hpp`, `CANON__WITH_MP`;
  the former reader on the AMPL solver library is withdrawn); `.mod` files through the AMPL executable, at run time
  (`CANON__WITH_AMPL`, `AMPL_EXE`), its presolve off unless `options.PRESOLVE`; GAMS `.gms` files through GAMS
  (`gamsio.hpp`, `CANON__WITH_GAMS`, `GAMS_EXE`).  A reader object can read several models in turn.
* **Executables of GAMS and AMPL found at run time**: after `GAMS_EXE` / `AMPL_EXE` and the value compiled in, in the
  Python packages that carry them -- `gamspy_base` (GAMSPy) and `ampl_module_base` (amplpy), which the module `canon`
  looks for when imported -- and then in the `PATH`; `canon.build_info()["gams"]` and `["ampl"]` tell which.  The GAMS
  libraries are loaded from the directory of the `gams` executable.  The GAMS C API files (MIT licence) are in
  `extern/gams-api`, taken when no GAMS installation is found: the reader of GAMS files is compiled without one.
* **Why GAMS failed, in the message of the reader** (`gamsio.hpp`): GAMS writes its log to `gams.log` in the scratch
  directory of the read (also to the screen with `verb > 1`, where it went alone), and a failed call reports the
  return code with its meaning and the error lines of that log, then the log and the listing to check.  The message
  named the listing alone, which GAMS does not write when it stops before compiling the model -- on a licensing
  error (return code 7), say --, and the log, which says why, was not written (`lo=0`).
* **GAMS models read through a `.nl` file** (`gamsio.hpp`; `mc::GAMSIO::options.ROUTE`, in Python
  `canon.GAMSIO.options.ROUTE`): the model that GAMS compiles is read by one of two routes.  `NL`, the default where
  the AMPL MP library is compiled in, as in the wheels: the solver CONVERT of GAMS writes the model as an AMPL `.nl`
  file, with the names of its variables and equations, which the reader of `.nl` files reads -- nothing of GAMS is
  loaded into the program.  `API`, the default without AMPL MP and the only route until now: the model instance of
  GAMS is read through the GAMS libraries.  Those of GAMS 54 and 55 need a libstdc++ with `GLIBCXX_3.4.26`, which the
  system one of RHEL 8 and its derivatives does not have, nor the manylinux_2_28 container in which the Linux wheels
  are tested, where the reader failed: the route `API` now says so, how to load the libstdc++ of GAMS first
  (`LD_PRELOAD`), and names the other route.  The two routes give the same variables (names, bounds, types, initial
  levels), objective and constraints -- an inequality being held as an expression that is at least zero with `NL`,
  and the constraints possibly in another order -- on the models of `test/Reader` and for the functions that both
  translate; `test/Reader/compare_gams_routes.py` compares them on `.gms` files.  CONVERT does not write `errorf`,
  `entropy`, `sigmoid`, `sign` and `signpower` in a `.nl` file, and writes `log2` as a file that cannot be parsed:
  the read fails with a message that says so, and the route `API` reads these.  It writes `arctan2` and `centropy` as
  other expressions (GAMS 54.7 and 55.1): the route `NL` refuses a model that calls them.
* **Form of the expressions of a `.nl` file** (`mc::AMPLIO::options.FORM`, in Python `canon.AMPLIO.options.FORM`;
  also for the file that GAMS writes, route `NL`).  The relaxations are built on the DAG, and so depend on how a
  function is written.  With `QUAD`, the default: the constant factors of a product, a quotient or an opposite are
  gathered in one coefficient, so that `3*x*y` and `x*(5*y)` share the operation `x*y` instead of holding one
  product each; and an objective or a constraint that is a quadratic polynomial is built from its monomials --
  `c*x`, `c*sqr(x)`, `c*(x*y)` --, its products of sums expanded.  This is the form in which the GAMS libraries hand
  over a quadratic function (route `API`): a GAMS model read through a `.nl` file had looser root bounds than by the
  route `API` on 8 of 52 models of MINLPLib -- `nvs23` 22 times further from the optimum; `nous2`, solved in 13
  nodes by the route `API`, not solved in 700 -- and the reduction constraints (`REDCUTS`) had little effect on it.
  The two routes now build the same relaxations of a quadratic function.  `QUADSQ` keeps the square of a sum in a
  quadratic function, a convex term whose expansion holds products of two variables (tighter on some models, looser
  on others); `ASIS` builds the expressions as the file has them, as until now.
* **Route `API`: the same form for the functions that are not quadratic**, which it builds from the instructions
  of GAMS: their constant factors are gathered too, so that `3*x*y*z + x*(5*y)*w` holds the one product `x*y` -- it
  held two, `x*3` times `y` and `y*5` times `x`.  On 52 models of MINLPLib the root bound is tighter on 5 and the
  same on 47: `alkyl` 0.098 to 0.084 from the optimum, relative to it, `st_e32` 3.58 to 3.48, and a finite root
  bound within 30 s where there was none on `ann_peaks_exp`, `autocorr_bern35-04` (solved at the root) and
  `ex7_3_4`.  With `FORM = ASIS` these functions are built as GAMS has them, as until now.
* **Special ordered sets refused:** a `.nl` file that declares them (suffix `sosno`) is refused: the sets were left
  out without a word, and the model read was another model.
* **Route `API` of the reader of GAMS files, four corrections.**  The function `errorf` is read as the distribution
  function of the standard normal variable, as GAMS defines it: it was read as the error function `erf`.  The value
  of `poly` was left out of an equation that is not quadratic: `log10(x) + poly(x,1,2,3)` failed with `Operation
  between variables linked to different DAGs`, and a polynomial of degree 3 or more on its own stopped the program.
  A model without objective (`CNS`) is read without one: it was given the constant objective 0, to maximize.  A
  model with complementarity conditions (`MCP`, `MPEC`) is refused, as by the route `NL`: it was read as its
  equations alone.
* **No files left where GAMS runs:** the reader of GAMS files no longer leaves `gams.gms` and `dict.txt` there: recent
  GAMS releases read the options of CONVERT from `convert.opt` (not `convertd.opt`), and the files go to the scratch
  directory.
* **Names of GAMS variables kept:** a variable keeps its name where an equation is that variable alone
  (`e2.. x3 =E= 0;`): it was given the name of the equation.

### Python and notebooks

* **Binders for every class above** (14 binders): `canon.MIPSLV`, `NLPSLV`, `FFNLPSLV`, `MINLPSLV`, `SQuadOpt`, `SElim`,
  `SRed`, `MINLPREF`, `MINLPBND`, `MINLGO`, `MINLCP`, `ModelReader`, with their options and documentation, and a
  `canon.pyi` type stub.  `canon.__version__`; `canon.build_info()` reports the solvers and readers compiled in, the
  interval library, and the MC++ and CRONOS releases compiled against.
* **The release of `pymcpp` checked at import:** `import canon` imports `pymcpp` (or `pymc`, its former name) and
  refuses one of another major.minor than the MC++ headers it was compiled against.
* **The display of a search reaches a notebook as it runs:** `MINLGO.presolve`, `MINLGO.optimize`, `MINLPSLV.solve`,
  `NLPSLV.solve` and `MINLPBND.relax_model` release the GIL of Python while they run, as `MINLCP.presolve`,
  `MINLCP.solve` and `MIPSLV.solve` did.  In Jupyter, the display of the C++ code reached the notebook only when the
  call returned: the thread of the kernel that forwards it waited for the GIL.  Python functions in the model
  (`pymcpp.FFCustom`) take the GIL back when they are called.
* **Notebooks** in `notebook/`: eight tutorials, one per class, and eight applications (dynamic optimisation with
  CRONOS, neural networks, a process flowsheet optimised through its network surrogates -- `HDA_optimization` --,
  systems of equations, bifurcations of dynamic systems), replacing the version-4 notebooks of `src/interface`.
* **Documentation on Read the Docs** (`docs/`, `.readthedocs.yaml`,
  [canon-mcpp.readthedocs.io](https://canon-mcpp.readthedocs.io/en/latest/)), as for MC++ and CRONOS: one site for
  the Python module -- a quickstart, the notebooks of `notebook/` with their stored outputs, the API reference
  generated from the docstrings of the released module, linked to those of PyMC++ and CRONOS -- and for the C++
  library, whose Doxygen pages the Sphinx build generates and publishes at `cpp/`.  One documentation directory:
  `doc/` is merged into `docs/` -- the Doxygen configuration, main page, figures and `ENVIRONMENT.md` in
  `docs/doxygen/`, the logos in `docs/images/`.  The classes of the module, their options and statistics have a
  docstring.  The `canon-mcpp` pin of `docs/requirements.txt` is a sixth place of CANON's version
  (`tools/ci/check_version.py`); `cmake --build build --target doc` prints where the pages are and leaves the diagrams
  out without Graphviz's `dot`.  `INSTALL.md` describes the installation from PyPI and the CMake build only: the
  system-wide guide to the Make setup is gone (the makefiles stay, as in CRONOS).
* **Logo** (`docs/images/canon-logo.svg`, and `-dark.svg`, `-55.svg` whose colours follow the colour scheme,
  `-256.png`): in the README, on the PyPI page, in the header of the Doxygen pages and on Read the Docs.

### Build, tests and tools

* **CMake build** (`CMakeLists.txt`, `cmake/`, `BUILD_CMAKE.md`), after those of MC++ and CRONOS: the interface target
  `canon::headers`, the module and its stub, the executable; each solver and reader an option `CANON_WITH_<NAME>`
  (`AUTO`, `ON`, `OFF`) found from the variables of the Make setup, with a summary table; install components
  `headers`, `python_modules`, `executables`, `notebooks`.  The Make setup still works.
* **`make check`**: CANON's version agrees across files (`tools/ci/check_version.py`), and so do the pins of the
  MC++, CRONOS and pybind11 releases; the MC++ and CRONOS trees of a local build may be later patch releases of the
  lines pinned (an MC++ tree at 5.2.2 builds and checks while the wheels pin 5.2.1); every source file carries the
  licence header (`tools/update_licence_header.py`); the Doxygen pages have no warning; every environment variable
  read by the code is documented (`tools/gen_environment.py`, `docs/doxygen/ENVIRONMENT.md`); the type stub is
  generated without an error and parses as Python; then the twelve Python check scripts, those that take a MIP solver
  once per MIP solver compiled in.
* **CTest** (`ENABLE_EXAMPLES`): the C++ check drivers of `test/`, per MIP solver where they take one, the reader
  tests of `test/Reader` and `test/AMPLIO`; labels by directory and solver, `slow` for the two longest.
* **Benchmark of `MINLGO`** (`tools/bench`, with its `README.md`): the strategies and their options --
  reformulations, relaxation methods, cuts, bound tightening -- compared on a set of models with the Python module.
  `select_models.py` draws instances of MINLPLib by class and size, with their best known bounds; `configs.toml`
  holds the configurations (the four strategies, then variants that change one option against a baseline);
  `bench.py` runs each model and configuration in its own process with a time limit, into `results.csv`;
  `report.py` checks the bounds and incumbents against the reference values and against one another before it
  compares times, gaps and bounds.  Not part of the build or of the checks.
* **Licence**: EPL-2.0 with GPL-2.0-or-later as a Secondary License (`LICENSE`, `LICENSES/`), stated with an SPDX line
  in every source file.  `README.md`, `INSTALL.md` and the Doxygen main page rewritten; `docs/doxygen/CANON.dox`
  documents every header.
* **Python wheels** (`pyproject.toml`, `tools/ci/build_deps.sh`, `.github/workflows/wheels.yml`, `README_PYPI.md`,
  `THIRD_PARTY_NOTICES.txt`): the distribution `canon-mcpp` (module `canon`), with HiGHS, Ipopt with MUMPS, SLSQP,
  the optimizers of PyTorch (`extern/torch`) and the AMPL MP library; Gurobi and CPLEX loaded at run time; the
  readers of GAMS and AMPL files.  Each wheel is checked by the Python check scripts against the installed module
  (`tools/ci/run_checks.py`), with the Community Edition of CPLEX and the GAMS system of GAMSPy, and its bundled
  libraries against the notices (`tools/ci/check_notices.py`).  `INSTALL.md` describes the installation from PyPI,
  Gurobi on Google Colab, and the packages that bring Gurobi, CPLEX, GAMS and AMPL.  The binders are compiled two
  at a time on Linux and macOS (the largest take about 4 GB each); the Windows wheels have Boost.Random, for the
  Sobol' sequences of the multistart, and the macOS and Windows wheels bundle Boost.Container, on which
  Boost.Program_options depends in the recent Boost releases of Homebrew and vcpkg.  On Linux, the libraries built
  for the wheels are registered with the dynamic loader (`ldconfig`), so that the module finds `libcoinmumps` through
  Ipopt when it is imported for its stub.  On Windows, the AMPL MP library is compiled with the DLL runtime (`/MD`)
  of the module, not the static runtime (`/MT`) its build sets by default, which the link refused; the flags are
  passed as `-MD ...`, since Git Bash rewrites an argument that starts with a slash as a path.  On Windows too, the
  DLLs of the dependencies (HiGHS, Ipopt, SuiteSparse, OpenBLAS; `CANON_RUNTIME_DLL_DIRS` for more) are copied next
  to the module in the build directory, as in CRONOS: Python does not look for them in the `PATH`, and the module
  could not be imported for its stub.
* **GAMS and the wheel checks on Windows**: GAMS reads its command line itself and takes a path with spaces as the
  quoted value of its key (`SCRDIR="..."`), not as a quoted argument (`"SCRDIR=..."`), which is how the paths of the
  scratch directory reached it through `cmd.exe`: every read of a `.gms` file failed on Windows (GAMS return code 6,
  `Option keyword expected`).  The paths are now passed as `key="value"` on every system (`extcall::keyvalue`).
  `check_READER.py` writes its stand-in for the AMPL executable as a batch file on Windows.
* **Route `API` of the reader of GAMS files on Windows**: the GAMS libraries do not load the control file that GAMS
  wrote (`Failed to load control file`), for a reason not yet known; the route `NL`, the default in the wheels, reads
  the same files.  The message now tells whether GAMS left the control file in its scratch directory and what else
  is there, and names the other route; `check_READER.py` reports the route `API` as not tested on Windows in that
  case, instead of failed (see Known gaps).
* **Ipopt, MUMPS and OpenBLAS of the Windows wheels are conda-forge's builds** (`tools/ci/build_deps.sh`,
  `tools/ci/unpack_conda.py`, `.github/workflows/wheels.yml`, `THIRD_PARTY_NOTICES.txt`, `tools/ci/check_notices.py`):
  the build of the Windows wheels has no Fortran compiler for MUMPS, and the release binaries of the Ipopt project,
  taken at first, are built with the Intel compilers -- Intel MKL compiled in, four Intel run-time libraries to load:
  proprietary libraries, and about 45 of the 63 MB of a wheel.  The wheels now take the packages of conda-forge's
  channel `win-64`, each named with its SHA-256 and unpacked by `unpack_conda.py`, without conda: Ipopt 3.14.20 (built
  with Microsoft Visual C++), the sequential MUMPS 5.8.2 built with LLVM Flang, and OpenBLAS 0.3.34 with LAPACK, which
  the module links too in place of the prebuilt OpenBLAS 0.3.28, so that a wheel holds one OpenBLAS.  Ipopt and MUMPS
  call `libblas.dll` and `liblapack.dll`, which hold no code and pass every call on to `openblas.dll` by that name:
  `delvewheel` is told to bundle `openblas.dll` and to leave it its name.  The notices follow -- no Intel library any
  more, the run-time library of LLVM Flang added -- and every library a wheel bundles is open source again, but the
  Microsoft Visual C++ runtime on Windows; the statements that the wheels hold "no commercial component"
  (`pyproject.toml`, the notices, `canon.build_info()["license_note"]`) say: no GPL component and no solver that
  needs a licence.  For a user of the Windows wheels: MUMPS orders without METIS and runs on OpenBLAS, as in the
  Linux and macOS wheels; Pardiso of Intel MKL (`LINMETH = PARDISOMKL`) is in no wheel; the HSL solvers are loaded
  at run time as elsewhere (`HSLLIB`, `CANON_HSLLIB`).  The Linux and macOS wheels are unchanged.
* **SLSQP in the Windows wheels** (`tools/ci/build_deps.sh`, `tools/ci/check_slsqp_dll.c`,
  `.github/workflows/wheels.yml`, `tools/ci/run_checks.py`, `THIRD_PARTY_NOTICES.txt`, `tools/ci/check_notices.py`):
  the module is built by ClangCL under Visual Studio, which compiles no Fortran, so the Windows wheels had no SLSQP.
  `build_deps.sh` now compiles the five files of `extern/slsqp` with a MinGW gfortran (`-frecursive`, as elsewhere)
  into a library of its own, `slsqp.dll`, which exports the five functions of the C binding and has the run-time
  libraries of gfortran linked in, so that it loads system libraries only; CANON's CMake takes it from `SLSQP_HOME`
  as any SLSQP library with the C binding -- no change to the build of the module.  The library is run before it is
  installed (`check_slsqp_dll.c`: problem 71 of Hock and Schittkowski, then 200 solves on each of 8 threads), and the
  wheel checks expect SLSQP on every system.  Notices: the run-time libraries of GCC and of MinGW-w64 that
  `slsqp.dll` holds.
* **Windows builds**: the run-time loaders of Gurobi and CPLEX (`grbapi.hpp`, `cpxapi.hpp`) include `windows.h`
  with `NOMINMAX`, which CMake also defines for every target on Windows -- the `min` and `max` macros of `windows.h`
  broke `std::numeric_limits<T>::max()` in `mipslv.hpp` and the headers of HiGHS included after them; with MSVC and
  ClangCL, `_CRT_SECURE_NO_WARNINGS` (`std::getenv` is standard) and no warnings for the GAMS API sources (as `-w`
  elsewhere).  A `switch` on a boolean in `base_nlp.hpp` becomes an `if`.  The time limits of the NLP solvers and the
  timings of `AEBND` read `mc::wallclock()` (`base_opt.hpp`, `std::chrono::steady_clock`) instead of the clocks of
  MC++'s `mctime.hpp`, which reads the POSIX clocks (`sys/resource.h` was not found); the timings of `AEBND` are now
  wall-clock times, displayed as `TIME (SEC)`.  `MINLGO` converts the extension of its GAMS export file with
  `.string()`: a `std::filesystem::path` holds wide characters on Windows.
* **Clang builds** (macOS wheels; also ClangCL on Windows): in the options of `MINLGO` and `MINLCP`, the member
  `MINLPPRE` named its type `MINLPBND<T>::Options` after the member `MINLPBND`, which hides the class template inside
  the class: GCC took the template, Clang refuses it (the name changes meaning within the class); the type is now
  `mc::MINLPBND<T>::Options`.  Warnings of Clang removed: `switch` on a boolean (`sbbslv.hpp`, `minlgo.hpp`),
  `sprintf` (deprecated in the macOS SDK; `snprintf` in `gamsio.hpp`), variables set but not used (`selim.hpp`,
  `minlpbnd.hpp`), the static member `MINLPREF::stats` used without a definition, `override` missing on
  `MINLGO::subproblems`.
* **Built against MC++ 5.2.1** (`MCPP_REF`, `pymcpp~=5.2.1`) and the `ffblock.hpp` of CRONOS 5.3.1 (`CRONOS_REF`;
  the header is that of 5.3.0, the release that brought it), both on PyPI: the elimination with `ELIMGSBND` above
  relies on the Boost intervals of MC++ 5.2.1, which refuse a range outside the domain of a function where those of
  5.2.0 took the part of the range within it.
* **Removed:** the version-4 drivers that used CRONOS 4 or MC++ 4 (`test/DOSEQSLV`, `test/CAMbD`), the exports of the
  version-4 notebooks, the ASL headers of the former `.nl` reader.

### Known gaps

* **Gurobi needed:** the strategy `NCVX` of `MINLGO`, and `SQuadOpt::optimize`; with HiGHS or CPLEX alone, use
  `PWREF`, `FSBB` or `RSBB`.
* **Releases of Gurobi and CPLEX tested:** Gurobi 12 is supported but not tested at run time (only its expression tree
  for `tanh`); 13 and 14 are, also through the library of gurobipy with a licence of the user's own, under Linux
  only.  CPLEX is tested with CPLEX Optimization Studio 22.1.2 under Linux, and with the Community Edition of CPLEX
  22.2 (package cplex) in the checks of the wheels on the three systems, on models within its limits.
* **`NLPSLV_TORCH`** handles bound constraints only.
* **Builds not tested:** the interval libraries PROFIL and FILIB++, and `CANON_WITH_HSL`.  The CMake build from source
  is tested under Linux with GCC; the wheels are built with GCC (Linux), Apple Clang (macOS) and ClangCL (Windows).
* **The Chebyshev models in the monomial basis without scaling are refused**: `SCPOLY.BASIS = MONOM` with the method
  SCDRL, or `SCPOLY.SQUAD.BASIS = MONOM` with SCQ, and `SCPOLY.SCALE` off (`MINLPBND::refused_options`).  MC++ 5.2.1
  returns a wrong polynomial when it converts a model in several variables to the model variables (from the order 2
  in a variable other than the first; an assertion in a build with assertions), and the cuts were built on it;
  MC++ 5.2.2 corrects it.  A relaxation of `MINLPBND` with this setting throws `MINLPREF::Exceptions::OPTION`;
  `MINLGO` and `MINLCP` refuse it at the presolve and at the search, in `options.MINLPBND` and `options.MINLPPRE`
  (`Exceptions::OPTION`; in Python, `RuntimeError`), since a search would record each node as failed and go on.
  `SCPOLY.SCALE` is off by default in `MINLGO`: with the monomial basis, set it (`MINLPBND.SCPOLYSCALE = 1` in an
  option file).  Lost with it until CANON is built against MC++ 5.2.2: the monomials of SCDRL in the model variables,
  shared with the factors that DRL relaxes.
* **`mc::SPoly<>::options` is static in MC++** (the default basis `BASIS`, `REMZERO` and the display options): one
  copy for the whole program, shared by every thread -- on Linux, by the Python modules `pymcpp` and `canon` too
  (`FFPoly.options`, `SPoly.options`).  CANON does not write it, and its results do not depend on the default basis,
  its polynomials carrying their own (*The basis of the sparse polynomials*, above): its environments in different
  bases are safe on several threads.  A program that changes these options while CANON runs on another thread is
  not, and `REMZERO` applies to every environment.
* **`test/AMPLIO/check_amplio.sh`**, which compares the reader with the AMPL solver library, is run by hand (it
  needs ASL).
* **Reader of GAMS files:** the route `NL` depends on what the solver CONVERT of GAMS writes: it is tested with GAMS
  54.7 and 55.1 (package gamspy_base) under Linux, not with a GAMS that reads the options of CONVERT from
  `convertd.opt`.  The route `API` does not translate `centropy` and `edist`, and does not work on Windows, where
  the GAMS libraries do not load the control file of the model (GAMS 55.1 of gamspy_base, in the wheel checks).
