// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

/*!
\page page_MINLGO Global Mixed-Integer Nonlinear Optimization using MC++
\author Benoit Chachuat <tt>(b.chachuat@imperial.ac.uk)</tt>
\version 5
\date 2026

Consider a mixed-integer nonlinear optimization problem (MINLP) in the form:
\f{align*}
\mathcal{P}:\quad & \min_{x_1,\ldots,x_n}\ f(x_1,\ldots,x_n)\\
& {\rm s.t.}\ \ g_j(x_1,\ldots,x_n)\ \leq,=,\geq\ 0,\ \ j=1,\ldots,m\\
& \qquad x_i^L\leq x_i\leq x_i^U,\ \ i=1,\ldots,n\\
& \qquad x_i \in \mathbb{Z},\ \ i\in I
\f}
where \f$f, g_1, \ldots, g_m\f$ are factorable, potentially nonlinear, real-valued functions; and \f$x_i, i=1\ldots n\f$ are either continuous (\f$i\notin I\f$) or binary/integer (\f$i\in I\f$) decision variables. The class mc::MINLGO solves seeks a certificate of global optimality for such problems using complete-search algorithms. One approach involves reformulating the MINLP into an equivalent problem for which existing global optimization technology can be used, such as mixed-integer quadratically constrained quadratic programming (MIQCQP) which is available in the commercial solver <A href="http://www.gurobi.com/">Gurobi</A>. Another approach entails the construction of a converging hierarchy of MIP or MIQCQP relaxations via the introduction of binary variables to approximate (some of) the nonconvexities. The combination of both approaches is also possible, for instance via the reformulation of polynomial or rational subexpressions as quadratic forms and piecewise-linear approximation of transcendental terms such as exp, log, sin, etc. The required reformulations and relaxations for the nonlinear / nonconvex participating functions are generated using various arithmetics in <A href="https://projects.coin-or.org/MCpp">MC++</A>.

\section sec_MINLGO_setup How do I setup my optimization model?

Consider the following NLP model:
\f{align*}
  \max_{\bf p}\ & p_1\,p_4\,(p_1+p_2+p_3)+p_3 \\
  \text{s.t.} \ & p_1\,p_2\,p_3\,p_4 \geq 25 \\
  & p_1^2+p_2^2+p_3^2+p_4^2 = 40 \\
  & 1 \leq p_1,p_2,p_3,p_4 \leq 5\,.
\f}

Start by instantiating an mc::MINLGO class object, which is defined in the header file <tt>minlgo.hpp</tt>:

\code
  mc::MINLGO MINLP;
\endcode

Next, set the variables and objective/constraint functions after creating a DAG of the model: 

\code
  mc::FFGraph DAG;
  const unsigned NP = 4; mc::FFVar P[NP];
  for( unsigned i=0; i<NP; i++ ) P[i].set( &DAG );

  MINLP.set_dag( &DAG );  // DAG
  MINLP.set_var( NP, P, 1, 5, 0 ); // decision variables
  MINLP.set_obj( mc::BASE_NLP::MIN, (P[0]*P[3])*(P[0]+P[1]+P[2])+P[2] ); // objective
  MINLP.add_ctr( mc::BASE_NLP::GE,  (P[0]*P[3])*P[1]*P[2]-25 );          // constraints
  MINLP.add_ctr( mc::BASE_NLP::EQ,  sqr(P[0])+sqr(P[1])+sqr(P[2])+sqr(P[3])-40 );
\endcode

Finally, set up the NLP model, presolve the model, then solve it using:

\code
  MINLP.options.MINLPBND.MIPSLV.DISPLEVEL   = 0;
  MINLP.setup();
  MINLP.presolve();
  MINLP.optimize();
  MINLP.stats.display();
\endcode

The options can be modified through the public member mc::MINLGO::options. The return values of mc::MINLGO::presolve and mc::MINLGO::optimize are per the enumeration mc::MINLGO::STATUS, also returned by mc::MINLGO::get_status. A computational breakdown may be obtained from the internal class <a>mc::MINLGO::Stats</a> or displayed using the method <a>mc::MINLGO::Stats::display</a>; the statistics are those of one solve, and mc::MINLGO::Options::TIMELIMIT is counted from them: mc::MINLGO::setup starts them anew, keeping the time of mc::MINLGO::read if a model was just read, and mc::MINLGO::presolve starts a new solve, keeping the time of the setup. The incumbent solution may be retrieved as an instance of <a>mc::SOLUTION_OPT</a> using the method <a>mc::MINLGO::get_incumbent</a>, its value with mc::MINLGO::get_incumbent_value and the best bound on the global optimum with mc::MINLGO::get_best_bound. In this instance, the following result is displayed:

\verbatim
#              |  VARIABLES      FUNCTIONS
# -------------+---------------------------
#  LINEAR      |         0              0
#  QUADRATIC   |         0              1
#  POLYNOMIAL  |         4              2
#  GENERAL     |         0              0

# PERFORMING LOCAL SEARCH

#  TERMINATION AFTER 0 ITERATION: 0.165 SEC
#  INCUMBENT VALUE:  1.701402e+01
#  INCUMBENT POINT:  1.000000e+00  4.743000e+00  3.821150e+00  1.379408e+00

# PERFORMING DOMAIN CONTRACTION

# PERFORMING GLOBAL SEARCH

#   INDEX    STACK     PRIMAL          DUAL      PARENT        LBD           UBD           ACTION  WALLTIME
        1        1  1.701402e+01 -1.000000e+30        0  1.544442e+01  1.701402e+01       BRANCH1     0.01s
        9        0  1.701402e+01  1.701157e+01        0                                       END     0.05s

#  NORMAL TERMINATION: 0.048 SEC
#  INCUMBENT VALUE:  1.701402e+01
#  INCUMBENT POINT:  1.000000e+00  4.743000e+00  3.821150e+00  1.379408e+00
#  INCUMBENT FOUND AT NODE: 0
#  TOTAL NUMBER OF NODES:   9
#  MAXIMUM NODES IN STACK:  5


# WALL-CLOCK TIMES
# SETUP:              0.00 SEC
# PREPROCESSOR:       0.17 SEC
# LOCAL SOLVER:       0.03 SEC
# MIP SOLVER:         0.02 SEC
# TOTAL:              0.22 SEC
\endverbatim

With FSBB and RSBB, the global search displays a row per node processed, at most one per mc::MINLGO::Options::SBBDISPFREQ seconds besides the first node and the improvements of the incumbent: INDEX counts the nodes dispatched, STACK the nodes open when this one was dispatched -- itself and, with mc::MINLGO::Options::SBBTHREADS above 1, those being processed by the other threads included --, PRIMAL is the incumbent value and DUAL the bound of the node. The last row (END) gives the number of nodes processed, the nodes left open -- none unless the search stopped at a limit -- and the best bound.

\section sec_MINLGO_strategy Which global search strategies are available?

The strategy is selected with mc::MINLGO::Options::STRATEGY. The default values of the other options depend on it, so that the options are best reset to those of a strategy first, then modified:

\code
  MINLP.options.reset( mc::MINLGO<>::Options::FSBB );
  MINLP.options.CVRTOL = 1e-4;
\endcode

<TABLE border="1">
<TR><TH><b>Strategy</b> <TH><b>Description</b>
<TR><TD><tt>NCVX</tt> <TD>Reformulation of the polynomial subexpressions as quadratic forms, with integer auxiliary variables where they stand for polynomials in integer variables (<tt>MINLPBND.AUXINT</tt>, on by default with NCVX only), then a single relaxation that retains the quadratic, nonlinear and disjunctive terms and is solved to global optimality by the MIP solver (mc::MINLGO::Options::MAXITER is 1 by default, and 0 is taken as 1). Only GUROBI solves such relaxations: mc::MINLGO::optimize throws mc::MINLGO::Exceptions::SOLVER with another MIP solver, before anything is solved
<TR><TD><tt>PWREF</tt> <TD>Hierarchy of piecewise-linear relaxations, refined with breakpoints and interleaved with local searches and bound tightening, for at most mc::MINLGO::Options::MAXITER iterations (0: no limit)
<TR><TD><tt>FSBB</tt> (default) <TD>Spatial branch-and-bound in the full space of the variables, with mc::SBBSLV, on mc::MINLGO::Options::SBBTHREADS threads
<TR><TD><tt>RSBB</tt> <TD>Spatial branch-and-bound after elimination of variables through invertible equality constraints, branching on the remaining variables only
</TABLE>

The presolve reformulates the model by the level in mc::MINLGO::Options::REFORM. NCVX and PWREF lift the polynomial subexpressions into auxiliary variables and write them as quadratic forms (level 2). FSBB and RSBB rewrite the model without auxiliary variables (level 0): the polynomial subexpressions are written back in their monomials, with their factors kept, so that a monomial written in several places of the model is one node of the DAG -- one auxiliary variable of the relaxation; <tt>REFORM = -1</tt> leaves the model as it is read.

With PWREF and FSBB, the presolve also searches for the reduction constraints of order 1 -- the linear combinations of the products of the polynomial equality constraints by the variables that add no new monomial to the model, see mc::SRed -- and appends them to the model (mc::MINLGO::Options::REDCUTS, 1 by default with these two strategies and 0 with NCVX and RSBB). The search follows the reformulation (mc::MINLGO::Options::REFORM).

\section sec_MINLGO_solver Which solvers are used?

The local NLP solver and the MIP solvers are selected at run time, among those compiled in (see mc::NLPSLV and mc::MIPSLV), by default the first ones compiled in:
- mc::MINLGO::Options::MINLPSLV holds the options of the local search (mc::MINLPSLV): its NLP solver in <tt>MINLPSLV.NLPSLV.SOLVER</tt> and the MIP solver of its master problems in <tt>MINLPSLV.MIPSLV.SOLVER</tt>;
- mc::MINLGO::Options::MINLPBND and mc::MINLGO::Options::MINLPPRE hold the options of the relaxations (mc::MINLPBND) during the global search and during presolve: their MIP solvers in <tt>MINLPBND.MIPSLV.SOLVER</tt> and <tt>MINLPPRE.MIPSLV.SOLVER</tt>.

mc::MINLGO::Options::set_mip_solver selects one MIP solver in all these places, and in the reformulations; mc::MINLGO::Options::set_nlp_solver selects the NLP solver of the local search, the one place where an NLP solver is used. The options of a MIP solver are its common options (<tt>MIPSLV.MIPRELGAP</tt>, <tt>MIPSLV.DISPLEVEL</tt>, ...) and the options of each solver (<tt>MIPSLV.GUROBI</tt>, <tt>MIPSLV.CPLEX</tt>, <tt>MIPSLV.HIGHS</tt>). A solver that is not compiled in is refused by the class that uses it (mc::NLPSLV::Exceptions at setup, mc::MIPSLV::Exceptions at the first solve).

The relaxations are solved with the safe bounds of mc::MINLPBND by default (<tt>MIPSLV.SAFEBND = SAFELP</tt>, see mc::MIPSLV): the bounds of the LP relaxations are proven, and their infeasibility is checked; that of a MIP relaxation is the word of the MIP solver.

During presolve, a subproblem that holds the incumbent value -- as a cut, or through the variable bounds tightened with it -- and is found infeasible proves that no point improves on the incumbent: presolve then terminates with status SUCCESSFUL and the best bound equal to the incumbent value, and mc::MINLGO::optimize returns at once. This is checked first: if the relaxation of the model in its declared box, without the incumbent value, is infeasible too, the relaxation is invalid and the status is FAILED.

In the iterations of PWREF, a relaxation holds the incumbent in exact arithmetic, the box and the cut on the objective being derived from its value, so that a relaxation found infeasible, or with a bound beyond the incumbent value by more than the convergence tolerances (mc::MINLGO::Options::CVATOL and mc::MINLGO::Options::CVRTOL), is checked before the incumbent is declared optimal:
- found infeasible with the cut (mc::MINLGO::Options::CUTINC), it is solved again without it, and its bound applies;
- still infeasible, or with a bound beyond the incumbent value, it is solved again with <tt>MIPSLV.SAFEBND = SAFEALL</tt>, i.e. with its integer variables relaxed, and its bound or infeasibility proven. Proven infeasible, no point improves on the incumbent (up to its feasibility tolerance): status SUCCESSFUL, unless the relaxation of the model in its declared box is infeasible too, in which case it is invalid (status FAILED). Feasible, its proven bound applies. Undecided, the MIP solver has failed on this relaxation: the previous bound is kept, the relaxation is refined by bisection, the iteration is flagged <tt>f</tt> in the display, and the search ends with status FAILED after more than three such iterations in a row.

Without an incumbent, a relaxation found infeasible is likewise solved again with <tt>MIPSLV.SAFEBND = SAFEALL</tt>: proven infeasible, the model is infeasible (status INFEASIBLE); feasible, its proven bound applies and the search goes on; undecided, the relaxation is refined by bisection as above. Some MIP solvers (HiGHS especially) report relaxations with coefficients and bounds over many orders of magnitude infeasible, or with a bound too high, where they are not.

\section sec_MINLGO_pwref How does PWREF proceed?

After presolve (local search, bound tightening), each iteration:
-# solves the piecewise-linear relaxation with mc::MINLPBND, to gaps <tt>MINLPBND.MIPSLV.MIPRELGAP</tt> and <tt>MIPABSGAP</tt> of at most a tenth of mc::MINLGO::Options::CVRTOL and mc::MINLGO::Options::CVATOL; the best bound over the iterations is kept;
-# takes the point of the relaxation as incumbent if it is better, and feasible in the model within mc::MINLGO::Options::FEASTOL, integrality included;
-# runs the local search from that point, with the integer variables fixed at their rounded values, and from each other feasible solution of the relaxation that the MIP solver kept, up to <tt>MINLPBND.MIPSLV.POOLSIZE</tt> solutions in all (mc::MIPSLV::Options::POOLSIZE; 10 by default with PWREF, and 1 -- the point of the relaxation only -- with the other strategies, which do not read them), with its integer variables fixed likewise. With mc::MINLGO::Options::PWRMSLOC, searches also start from random points, within the same integer values and a bounded box: <tt>MINLPSLV.MSLOC</tt> searches in all from the point of the relaxation if positive, and from each solution of the relaxation if negative (up to <tt>MSLOC</tt> times <tt>POOLSIZE</tt> searches); A local solution is feasible if it satisfies the bounds and constraints within mc::MINLGO::Options::FEASTOL, or else within <tt>MINLPSLV.NLPSLV.FEASREL</tt> relative to the size of the terms (mc::NLPSLV::is_feasible_scaled), which accepts the solutions that the NLP solver pushes slightly out of the bounds;
-# stops if the gap between the incumbent value and the best bound is within mc::MINLGO::Options::CVATOL or mc::MINLGO::Options::CVRTOL (status SUCCESSFUL), or after mc::MINLGO::Options::MAXITER iterations if not 0, or at mc::MINLGO::Options::TIMELIMIT (status INTERRUPTED);
-# refines the relaxation with mc::MINLPBND::refine_polrelax: breakpoints at the point of the relaxation, also at a distance of the width of its active interval divided by <tt>MINLPBND.BKPTDELTA</tt> on either side if nonzero, and at the incumbent with mc::MINLGO::Options::BKPTINC (at the first refinement and whenever the incumbent changes), for the variables selected by <tt>MINLPBND.BKPTVARS</tt>. If nothing new is added, the widest interval of each variable is bisected; the search ends with status INTERRUPTED when no interval is left to divide. With the polynomial relaxations of <tt>MINLPBND.RELAXMETH</tt> (DRLQ, SCDRL, SCQ), the monomials are among the variables given breakpoints when <tt>MINLPBND.BKPTVARS</tt> selects all of them (default); those of SCDRL and SCQ are in the scaled variables of the Chebyshev models, which the other settings of <tt>MINLPBND.BKPTVARS</tt> leave out, and the remainder of a model narrows with the variable bounds only, not with breakpoints. The outer approximation of the convex side of a univariate term has at most <tt>MINLPBND.SANDWICHMAX</tt> cuts over its range, and the cuts at the breakpoints are added to them (<tt>MINLPBND.SANDWICHBKPT = 1</tt>, default; mc::PolImg::Options::SANDWICH_ADDBKPT), so that the relaxation only tightens from a refinement to the next over a given box. With <tt>MINLPBND.SANDWICHBKPT = 0</tt> the cuts at the breakpoints count in that number and take the place of others, which saves a few cuts for each term, and a refinement need not raise the bound;
-# tightens the variable bounds with the incumbent value, on the continuous relaxation (<tt>MINLPBND.OBBTCONT = 1</tt>, default) or on the relaxation with its partitions (<tt>MINLPBND.OBBTCONT = 0</tt>). The latter takes fewer iterations on small models, but the bounds it gives rest on the bounds reported by the MIP solver, which are not proven (see mc::MIPSLV::Options::SAFEBND).

\section sec_MINLGO_extern What about external operations in the model?

An external operation in the model -- mc::FFDAGEXT, mc::FFANN, mc::FFKAN and the other operations derived from mc::FFEXTERN -- is relaxed by the methods in its options (mc::FFEXTERN_OPTIONS::RELAX). The relaxation is valid with all of them, so that the best bound always is; whether the gap closes depends on the method and on the strategy:
- every method but AUX (interval bounds, McCormick relaxations, spectral bounds, Chebyshev models, superposition models) depends on the ranges of the operands only. Such a relaxation narrows as the variable bounds tighten -- by branching with FSBB and RSBB -- but neither the breakpoints of PWREF nor the MIP solver of NCVX refine it;
- AUX expands the expression tree of the operation in the relaxation, with the options of the latter. It is exact where the tree is piecewise linear and its terms are retained for the MIP solver, e.g. a network of ReLUs with <tt>MAXF</tt> in <tt>MINLPBND.POLIMG.ALLOW_DISJ</tt>: NCVX then solves the model as a single MIP, as it does with the quadratic and nonlinear terms that it retains. The breakpoints of PWREF do not reach the terms of the tree, whose relaxation is made anew from the ranges of the operands: PWREF only narrows it by tightening the variable bounds.

<b>The bound may therefore stall with NCVX and PWREF</b>: the search ends with the incumbent, a valid bound, and a gap that is not closed (status INTERRUPTED). NCVX solves a single relaxation, and PWREF can then only narrow the gap by tightening the variable bounds between its refinements; where that no longer improves the bound, it solves the same relaxation again until mc::MINLGO::Options::MAXITER relaxations -- until mc::MINLGO::Options::TIMELIMIT with <tt>MAXITER = 0</tt>, which is no limit. Nothing is displayed about it: an external operation is opaque to the solver, which cannot tell whether a strategy refines its relaxation. This holds in particular after the elimination of variables in presolve (mc::MINLGO::Options::REDUCE), which holds the functions of the reduced model in one mc::FFDAGEXT operation, relaxed as set in <tt>MINLPBND.OPELIM</tt> (McCormick relaxations by default). For a model with external operations, FSBB and RSBB are the strategies whose gap closes with every relaxation method, and NCVX with AUX where the MIP solver takes the terms of the expression tree.

\section sec_MINLGO_sbb How do FSBB and RSBB proceed?

Both run a spatial branch-and-bound with mc::SBBSLV after presolve, RSBB after the elimination of variables through invertible equality constraints (mc::MINLGO::Options::REDUCE), branching on the remaining variables only. The elimination holds the nonlinear functions of the reduced model in one mc::FFDAGEXT operation, whose relaxation depends on the ranges of its operands only and tightens as the boxes shrink. mc::MINLGO::Options::REDUCE can be set with FSBB too; with NCVX and PWREF, see \ref sec_MINLGO_extern. RSBB eliminates a variable only if the interval Gauss-Seidel method proves its inverted constraint uniquely solvable over the variable ranges (<tt>MINLPBND.ELIMGSBND</tt>): an inverse through a divider that can vanish, such as <tt>p = (3A+B)/(Px+Py)</tt> with <tt>Px, Py >= 0</tt>, would lose the points where the divider is zero, and its relaxation would fail in every box that holds them. Among the selections of as many variables, it prefers the variables that are linear in the whole model and their elimination through linear constraints (<tt>MINLPBND.ELIMLINPREF</tt>): such substitutions leave the nonlinear terms as they are, whereas a variable that enters a bilinear term, or one eliminated through a nonlinear constraint, can weaken the relaxations enough for the search not to converge. No variable is eliminated where a variable of the functions held by the operation has a range wider than <tt>MINLPBND.ELIMMAXDIAM</tt>, or no bound: the operation is relaxed from the ranges of its variables, by cuts at their mid-point with McCormick relaxations, and their constants are lost to rounding with such a range -- including for a variable in a linear term, which needs no bound in the full space. The search then proceeds in the full space, as FSBB does. In each node:
-# the variable bounds are tightened with the incumbent value, and the relaxation is solved with mc::MINLPBND, the cut on the objective included. The relaxation of a model with integer variables is a MIP, whose infeasibility the safe bounds do not prove: it is solved again with <tt>MIPSLV.SAFEBND = SAFEALL</tt> (integer variables relaxed, infeasibility proven), and a node is fathomed as infeasible only if the infeasibility is proven. A relaxation that fails keeps the bound of the parent node;
-# the point of the relaxation is taken as incumbent if it is better, and feasible in the model within mc::MINLGO::Options::FEASTOL, integrality included;
-# the local search runs from that point in the node box, with the integer variables fixed at their rounded values;
-# a node whose bound is within mc::MINLGO::Options::CVATOL or mc::MINLGO::Options::CVRTOL of the incumbent value is fathomed, also among the open nodes when the incumbent improves; otherwise it is split on the variable that mc::MINLGO::Options::BCHVAR selects -- from the violation of the nonlinear operations with FSBB, the widest variable relative to the root range with RSBB, see below. A continuous variable narrower than mc::MINLGO::Options::SBBMINDIAM times its root range, or an integer variable with a single value left, is not split; a node with no variable left to split is left unresolved. The relaxation of a node is a MIP, which enforces the integrality of the integer variables: those in no nonlinear operation of the model -- on which every function depends at most linearly, after the reformulations and eliminations -- need not be split for the search to converge. Splitting them may still tighten the relaxation, through the constraints that tie them to variables in nonlinear operations -- e.g. a binary that switches a continuous variable on or off in a big-M constraint: fixing it propagates to the bounds of that variable, over which the nonlinear operations are relaxed --, and ease the MIP relaxations of the children. mc::MINLGO::Options::BCHINT selects the integer variables split: all of them (<tt>ALL</tt>); all but those in no nonlinear operation that no constraint ties to a variable in a nonlinear operation (<tt>TIED</tt>, the default); or only those in a nonlinear operation (<tt>NLIN</tt>). All are split all the same where the relaxations relax the integer variables (<tt>MINLPBND.MIPSLV.CONTRELAX</tt>, or the safe bounds <tt>MINLPBND.MIPSLV.SAFEBND = SAFEALL</tt>). The integer variables in a nonlinear operation are split as the continuous ones.

With mc::MINLGO::Options::BCHVAR = VIOL -- the default of FSBB; RSBB branches on the widest variable relative to the root range (RGREL) by default --, the variable a node is split on is selected from the violation of the nonlinear operations at the point of its relaxation (mc::MINLPBND::violation_scores): the violation |w - f(y)| of an operation w = f(y), at the values of w and of its operands in the relaxation, is shared among the model variables that the operands depend on, in proportion to their widths relative to the root range (mc::MINLGO::Options::BCHVIOLSPLIT = WIDTH) or in equal parts (UNIFORM); the variables whose score is within mc::MINLGO::Options::BCHVIOLRTOL of the best one, relative to it, are kept, and the widest of them relative to the root range is branched on. A node whose relaxation shows no violation, or that has no relaxation point, is split on its widest variable. An integer variable that only enters linear constraints -- a binary that switches a flow -- is in no violated operation, and is not branched on while an operation is violated, although splitting it may narrow the variables that are: mc::MINLGO::Options::BCHVIOLINT leaves such variables without score, so that they stay candidates (FIRST, the default), or scores them by propagating both halves of their range through the constraints and measuring the share of the violation scores that the narrowing of the other variables removes (PROBE, and PROBEALL for every integer variable; see mc::MINLPBND::probing_scores). The operations relaxed through the DAG are scored -- those of the relaxation method DRL (the default), and of DRLQ for the functions without quadratic form --, not the monomials of DRLQ, SCDRL and SCQ. An external operation is scored result by result, at the values of its operands -- the operation that holds the reduced model with RSBB, so that VIOL selects among the remaining variables there too --, the violation of a result being shared among the variables behind the operands it depends on nonlinearly; what the operation holds inside is not scored.

With mc::MINLGO::Options::STGBCHDEPTH > 0, the variable a node is split on is selected by strong branching at the depths below that value: the two children of each candidate variable are bounded, with mc::MINLGO::Options::STGBCHDRMAX rounds of bound tightening at most, and the variable with the best score is selected, where the score of a variable is the weighted sum of the bounds of its children (5/6 for the weaker bound, 1/6 for the stronger one). The variables whose scores are within mc::MINLGO::Options::STGBCHRTOL and mc::MINLGO::Options::STGBCHATOL of the best one are left to the range criterion. The candidates are the variables that can be split, or the mc::MINLGO::Options::STGBCHVMAX widest ones relative to the root range. The children of the variable selected inherit their bounds from strong branching, and are not created when found infeasible or dominated by the incumbent; a point of a child that improves the incumbent is kept. The children bounded are not counted as nodes (mc::MINLGO::probes). Strong branching costs two relaxations per candidate variable: it pays off where the choice of the variable matters more than that, typically in the first levels of the tree and on few candidates.

With mc::MINLGO::Options::BCHRELIAB > 0, the variable a node is split on is selected by reliability branching at every node, in place of strong branching to a fixed depth: the pseudocosts of a variable are the mean gains of the bounds of its left and right children over that of their parent, per unit of width removed relative to the root range, observed on every child relaxed and every child bounded by strong branching; the score of a candidate is predicted from its pseudocosts and the widths its children would remove, and the candidates with fewer than mc::MINLGO::Options::BCHRELIAB observations in either direction are bounded by strong branching first -- by decreasing violation score with mc::MINLGO::Options::BCHVAR = VIOL, then by decreasing predicted score --, at most mc::MINLGO::Options::STGBCHVMAX of them, until mc::MINLGO::Options::BCHLOOKAHEAD of them in a row do not improve the best score. The variables whose scores are within mc::MINLGO::Options::STGBCHRTOL and mc::MINLGO::Options::STGBCHATOL of the best one are left to the range criterion. Strong branching stops as the pseudocosts become reliable, at a cost of a few relaxations in the first levels of the tree. With mc::MINLGO::Options::BCHSCORE = PRODUCT, the score of a variable is the product of the gains of its children, each at least 1e-6, in place of their weighted sum.

The best bound reported is the weakest among the open nodes, the nodes fathomed within the tolerances, the unresolved nodes and the incumbent value. The status is SUCCESSFUL (or INFEASIBLE without incumbent) when no node is left, INTERRUPTED with nodes left open or unresolved, or at mc::MINLGO::Options::TIMELIMIT or after mc::MINLGO::Options::MAXITER nodes if not 0, and FAILED if the processing of a node aborted. With IPOPT before version 3.14 and its linear solver MUMPS, which cannot run in several threads, the search runs on one thread whatever mc::MINLGO::Options::SBBTHREADS.

\section sec_MINLGO_optfile How are the options read from a file?

mc::MINLGO::Options::read loads an option file with one <tt>KEY = VALUE</tt> per line, where the keys of the local search and of the relaxations stand in sections <tt>[MINLPSLV]</tt> and <tt>[MINLPBND]</tt> (or are written <tt>MINLPBND.KEY</tt>); mc::MINLGO::Options::user_options lists the keys, as does the executable <tt>canon --help</tt>. It returns false, with a message, for a file that cannot be read or holds an unknown key or an invalid value.
- <tt>STRATEGY</tt> (NCVX, PWREF, FSBB, RSBB) resets all the options to the defaults of that strategy before the other keys are applied, wherever it stands in the file.
- <tt>MIPSOLVER</tt> (GUROBI, CPLEX, HIGHS) selects the MIP solver in all places; <tt>MINLPBND.MIPSOLVER</tt>, <tt>MINLPBND.PREMIPSOLVER</tt> and <tt>MINLPSLV.MIPSOLVER</tt> select it for the relaxations, the presolve and the local search. <tt>NLPSOLVER</tt> (SNOPT, IPOPT, SLSQP, TORCH) selects the NLP solver in all places likewise, and <tt>MINLPSLV.NLPSOLVER</tt> selects it for the local search, the one place where an NLP solver is used.
- The keys of a MIP solver come with three prefixes, <tt>MINLPBND.MIP</tt>, <tt>MINLPBND.PREMIP</tt> and <tt>MINLPSLV.MIP</tt>. Those that set an option of a particular solver (<tt>PRESOLVE</tt>, <tt>WARMSTART</tt>, <tt>FOCUS</tt>, <tt>NUMERIC</tt>, <tt>OBBT</tt>, <tt>HEURISTICS</tt>, <tt>QCPEQFACTOR</tt>, <tt>SCALE</tt>, <tt>FUNCNONLINEAR</tt>, <tt>FUNCMAXVAL</tt>, <tt>PWLRELGAP</tt>) are passed on to every solver compiled in that has the option, and ignored by the others, so that one file serves whichever solver is selected.
- Options parsed from another source with mc::MINLGO::Options::user_options, e.g. a command line, may be passed to mc::MINLGO::Options::read, or set on their own with mc::MINLGO::Options::set: they take precedence over the file.
*/

//TODO: 
//- Detect the class of problems to determine the need for refinements/iterations

#ifndef CANON__MINLGO_HPP
#define CANON__MINLGO_HPP

#include <filesystem>
#include <algorithm>
#include <mutex>
#include <boost/program_options.hpp> 
namespace opt = boost::program_options; 

#include "interval.hpp"
#include "reader.hpp"

#include "minlpslv.hpp"
#include "minlpbnd.hpp"
#include "sbbslv.hpp"

namespace mc
{

//! @brief C++ class for global optimization of MINLP using complete search
////////////////////////////////////////////////////////////////////////
//! mc::MINLGO is a C++ class for global optimization of NLP and
//! MINLP using complete search. Relaxations for the nonlinear or
//! nonconvex participating terms are generated using MC++. Further
//! details can be found at: \ref page_MINLGO
////////////////////////////////////////////////////////////////////////
template< typename T=Interval >
class MINLGO
: protected virtual  ModelReader,
  protected          SBBSLV<T>,
  public virtual     BASE_NLP
{
public:

  //! @brief Local NLP solver, selected at run time through options.MINLPSLV.NLPSLV.SOLVER
  typedef mc::NLPSLV    NLP;
  //! @brief MIP solver, selected at run time through options.MINLPBND.MIPSLV.SOLVER (relaxations), options.MINLPPRE.MIPSLV.SOLVER (presolve) and options.MINLPSLV.MIPSLV.SOLVER (local search)
  typedef mc::MIPSLV<T> MIP;

protected:

  using BASE_NLP::_dag; // Make sure _dag is from BASE_NLP, not ModelReader
  using BASE_NLP::_var;
  using BASE_NLP::_vartyp;
  using BASE_NLP::_varlb;
  using BASE_NLP::_varlm;
  using BASE_NLP::_varub;
  using BASE_NLP::_varum;
  using BASE_NLP::_par;
  using BASE_NLP::_obj;
  using BASE_NLP::_ctr;
  using BASE_NLP::_nco;

public:

  using BASE_NLP::set;
  using BASE_NLP::dag;
  using BASE_NLP::set_dag;
  
  using BASE_NLP::par;
  using BASE_NLP::set_par;
  using BASE_NLP::add_par;
  using BASE_NLP::reset_par;
  
  using BASE_NLP::var;
  using BASE_NLP::vartyp;
  using BASE_NLP::varlb;
  using BASE_NLP::varub;
  using BASE_NLP::set_var;
  using BASE_NLP::add_var;
  using BASE_NLP::reset_var;
  using BASE_NLP::update_vartyp;

  using BASE_NLP::set_obj;
  using BASE_NLP::add_ctr;

  //! @brief NLP solution status
  enum STATUS{
     SUCCESSFUL=0,      //!< MINLP global solution found within tolerances
     INFEASIBLE,        //!< MINLP is infeasible
     UNBOUNDED,         //!< MINLP has unbounded variables participating
     INTERRUPTED,       //!< MINLP algorithm was interrupted prior to convergence
     FAILED,            //!< MINLP algorithm encountered numerical difficulties
     ABORTED            //!< MINLP algorithm aborted after critical error
  };

  //! @brief MINLGO options
  class Options
  {
   public:
    //! @brief Global search strategies
    enum STRATEGY_TYPE{
      NCVX=0,	//!< Single relaxation retaining quadratic, nonlinear and disjunctive terms, solved to global optimality by the MIP solver (GUROBI only)
      PWREF,	//!< Hierarchy of piecewise-linear relaxations refined with breakpoints
      FSBB,	//!< Full-space spatial branch-and-bound
      RSBB	//!< Reduced-space spatial branch-and-bound, after elimination of variables
    };

    //! @brief Integer variables branched on in the branch-and-bound strategies
    enum BCHINT_TYPE{
      ALL=0,	//!< Every integer variable
      TIED,	//!< The integer variables in a nonlinear operation, or in a constraint with a variable in a nonlinear operation
      NLIN	//!< The integer variables in a nonlinear operation only
    };

    //! @brief Selection of the branching variable in the branch-and-bound strategies
    enum BCHVAR_TYPE{
      RGREL=0,	//!< Widest variable relative to its root range
      RGABS,	//!< Widest variable
      VIOL	//!< Variables of largest violation score, then widest relative to its root range among them
    };

    //! @brief Split of the violation of an operation among its variables with BCHVAR = VIOL
    enum BCHSPLIT_TYPE{
      UNIFORM=0,	//!< In equal parts
      WIDTH	//!< In proportion to the widths relative to the root ranges
    };

    //! @brief Integer variables in the selection by violation (BCHVAR = VIOL), among those branched on (BCHINT)
    enum BCHVIOLINT_TYPE{
      ZERO=0,	//!< As the other variables: an integer variable in no violated operation scores 0, and is not branched on while an operation is violated
      FIRST,	//!< The integer variables in no nonlinear operation have no score: they stay candidates beside the variables of best score, and the widest of all relative to its root range is branched on -- an integer variable that is not fixed, as a rule
      PROBE,	//!< The integer variables in no nonlinear operation are scored by probing: both halves of the range are propagated through the constraints, and the score is the share of the violation scores that the narrowing of the other variables removes
      PROBEALL	//!< Every integer variable is scored by probing
    };

    //! @brief Score of a branching variable in strong and reliability branching, from the bound gains of its two children
    enum BCHSCORE_TYPE{
      WEIGHTED=0,	//!< Weighted sum of the gains, 5/6 for the smaller and 1/6 for the larger
      PRODUCT	//!< Product of the gains, each at least 1e-6
    };

    //! @brief Constructor, with the default options of global search strategy <a>STRATEGY</a>
    Options
      ( int const STRATEGY = FSBB );

    //! @brief Copy constructor
    Options
      ( Options const& other );

    //! @brief Assignment operator
    Options& operator=
      ( Options const& other );

    //! @brief Reset to the default options of global search strategy <a>STRATEGY</a>
    void reset
      ( int const STRATEGY );

    //! @brief Global search strategy (STRATEGY_TYPE) -- the default values of the other options depend on it: set them after a reset to another strategy
    int         STRATEGY;
    //! @brief Export GAMS model after preprocessing
    std::string GAMSEXPORT;
    //! @brief Level of preprocessing
    int         PRESOLVE;
    //! @brief Level of reformulation. -1: none, the model as it is read; 0: the polynomial subexpressions written back in their monomials, with their factors kept and without auxiliary variables, so that a monomial written in several places of the model is one node of the DAG -- the model as it is written, in a single form; 1: lifting of the polynomial subexpressions into auxiliary variables, preserving the factorization, then flattening of the polynomial functions into monomials; 2: as 1, with quadratization; 3: as 1, without preserving the factorization and with lifting of the divisions; 4: as 3, with quadratization. With MINLPBND.SLIFT.NOAUXIL, the lifting of levels 1 to 4 adds no auxiliary variable either: the subexpressions are written back in their monomials, with the factors kept (1, 2) or expanded (3, 4), and the functions are not flattened; level 0 is level 1 with it (see mc::MINLPBND::reformulate_model). Default: 2 for NCVX and PWREF, 0 for FSBB and RSBB
    int         REFORM;
    //! @brief Level of search-space reduction. 0: none; 1 or 2: bound propagation followed by the elimination of variables through invertible equality constraints. The reduced model is held in an mc::FFDAGEXT operation, whose relaxation branching narrows (FSBB, RSBB) but NCVX and PWREF do not refine: with these, the bound may stall and the gap not close (see \ref sec_MINLGO_extern)
    int         REDUCE;
    //! @brief Reduction constraints. 0: none; k > 0: search and append the reduction constraints of order k (products of the polynomial equality constraints by monomials of degree up to k, see mc::SRed); k < 0: of order |k|, with divisions by monomials too. The search follows the reformulation of level REFORM: it is on the lifted model where REFORM > 0, on the model rewritten without auxiliary variables where REFORM = 0, and on the polynomial functions of the model as it is read where REFORM = -1. It is limited in size and time by mc::SRed::Options::PRODMAX and mc::SRed::Options::TIMELIMIT in MINLPBND.SRED. Sets MINLPBND.SRED.ORDER and MINLPBND.SRED.NODIV for the search, also when set in the code. Default: 1 for PWREF and FSBB; 0 for NCVX and for RSBB, where the search follows the elimination of variables and finds none in the reduced model as a rule
    int         REDCUTS;
    //! @brief Correct the incumbent for feasibility using multipliers
    bool        CORRINC;
    //! @brief Initialize relaxed problem at incumbent point
    bool        INIINC;
    //! @brief Add a cut at incumbent value in relaxed problem
    bool        CUTINC;
    //! @brief Add a break-point at incumbent in relaxed problem
    bool        BKPTINC;
    //! @brief With PWREF, local searches from random starting points as well, within a bounded box, as in the presolve: none (0), MINLPSLV.MSLOC in all from the point of the relaxation (>0), or from each solution of the relaxation searched from (<0) [Default: 0]
    int         PWRMSLOC;
    //! @brief Feasibility tolerance 
    double      FEASTOL;
    //! @brief Convergence absolute tolerance
    double      CVATOL;
    //! @brief Convergence relative tolerance
    double      CVRTOL;
    //! @brief Maximum number of relaxations solved with the strategies NCVX and PWREF, or of nodes with FSBB and RSBB. 0: no limit -- with NCVX, whose search is its single relaxation, 0 is taken as 1. With PWREF and no limit, a search whose bound stalls runs until TIMELIMIT (see \ref sec_MINLGO_extern). Default: 1 for NCVX, 10 for PWREF, 0 for FSBB and RSBB
    unsigned    MAXITER;
    //! @brief Maximum run time of a solve (seconds): reading and setup, then presolve and search
    double      TIMELIMIT;
    //! @brief Overall display level
    int         DISPLEVEL;
    //! @brief Maximum run time for preprocessing (seconds)
    double      PRETIMELIMIT;
    //! @brief Number of asynchronous worker threads in SBBSLV
    unsigned    SBBTHREADS;
    //! @brief Use lazy pruning when SBBSLV runs in parallel
    bool        SBBLAZYPRUNE;
    //! @brief Wall-clock interval (seconds) between SBBSLV one-line displays; <=0 means every iteration
    double      SBBDISPFREQ;
    //! @brief Width of a continuous variable, relative to its range at the root, below which SBBSLV no longer branches on it; a node with no variable left to branch on is left unresolved, and the search ends with status INTERRUPTED
    double      SBBMINDIAM;
    //! @brief Depth below which SBBSLV selects the branching variable by strong branching: both children of every candidate variable are bounded, and the variable of best score is branched on; 0 for no strong branching
    unsigned    STGBCHDEPTH;
    //! @brief Maximal number of candidate variables in strong branching: those of widest range relative to the root; 0 for every branching variable
    unsigned    STGBCHVMAX;
    //! @brief Maximum rounds of optimization-based bound tightening in the children bounded for strong branching (at most MINLPBND.OBBTMAX)
    unsigned    STGBCHDRMAX;
    //! @brief Relative tolerance on the scores of strong branching: the variables whose score is within max(STGBCHATOL, STGBCHRTOL x |best score|) of the best one are left to the widest relative range
    double      STGBCHRTOL;
    //! @brief Absolute tolerance on the scores of strong branching, see STGBCHRTOL
    double      STGBCHATOL;
    //! @brief Reliability branching: the branching variable is selected at every node from the pseudocosts of the candidates -- the mean bound gains of their children per unit of relative width removed --, the candidates with fewer than this number of observations in either direction being bounded by strong branching first; 0 for no reliability branching, STGBCHDEPTH then applying
    unsigned    BCHRELIAB;
    //! @brief Number of candidates in a row bounded by strong branching in reliability branching without improving the best score, after which strong branching stops at a node; 0 for no limit
    unsigned    BCHLOOKAHEAD;
    //! @brief Score of a branching variable in strong and reliability branching (BCHSCORE_TYPE)
    int         BCHSCORE;
    //! @brief Integer variables branched on (BCHINT_TYPE): the others are left to the MIP relaxation of a node, which enforces their integrality
    int         BCHINT;
    //! @brief Selection of the branching variable (BCHVAR_TYPE). Default: VIOL for FSBB, RGREL for RSBB
    int         BCHVAR;
    //! @brief Relative tolerance of the selection by violation: the variables whose score is within this fraction of the best one are kept
    double      BCHVIOLRTOL;
    //! @brief Split of the violation of an operation among its variables (BCHSPLIT_TYPE)
    int         BCHVIOLSPLIT;
    //! @brief Integer variables in the selection by violation (BCHVIOLINT_TYPE): scored as the others, left without score, or scored by probing (mc::MINLPBND::probing_scores) -- two constraint propagations per integer variable probed at every node. Default: FIRST
    int         BCHVIOLINT;

    //! @brief MINLP local solver options, incl. the NLP solver in MINLPSLV.NLPSLV.SOLVER and the MIP solver of its master problems in MINLPSLV.MIPSLV.SOLVER
    typename MINLPSLV<T>::Options  MINLPSLV;
    //! @brief MINLP global bounder options, incl. the MIP solver in MINLPBND.MIPSLV.SOLVER
    typename MINLPBND<T>::Options  MINLPBND;
    //! @brief MINLP global bounder options for presolve, incl. the MIP solver in MINLPPRE.MIPSLV.SOLVER
    // mc:: qualified: the member MINLPBND above hides the class template within this class
    typename mc::MINLPBND<T>::Options  MINLPPRE;

    //! @brief Select MIP solver <a>slv</a> in every place a MIP solver is used: the bounder, the presolve bounder, the local solver, and their reformulations
    void set_mip_solver
      ( typename MIP::SOLVER_TYPE const slv );

    //! @brief Select NLP solver <a>slv</a> in every place an NLP solver is used: the local solver
    void set_nlp_solver
      ( typename NLP::SOLVER_TYPE const slv );

    //! @brief Load option file <a>optionfilename</a>, and open the log file in <a>logfile</a> if the file gives one. See <a>read</a> below
    bool read
      ( std::string const& optionfilename, std::ofstream& logfile,
        std::ostream& out=std::cout, opt::variables_map* over=nullptr );
    //! @brief Load option file <a>optionfilename</a>, then the options in <a>over</a> if any (e.g. those of a command line, which take precedence). A key STRATEGY, in <a>over</a> or else in the file, resets all the options to the defaults of that strategy before the other keys are applied. Returns false, with a message in <a>out</a>, if the file cannot be read or holds an unknown key or an invalid value
    bool read
      ( std::string const& optionfilename, std::ostream& out=std::cout,
        opt::variables_map* over=nullptr );
    //! @brief Set the options in <a>map</a> (e.g. those of a command line). A key STRATEGY resets all the options to the defaults of that strategy before the other keys are applied. The map, like <a>over</a> in read, must have been parsed with user_options() of these very options: the keys hold the addresses of the options they set
    bool set
      ( opt::variables_map& map, std::ostream& out=std::cout );
    //! @brief User options: the keys of the option file
    opt::options_description const& user_options
      () const
      { return _USROPT; }
    //! @brief Name of the log file given by the key LOGFILE, empty if none
    std::string const& logfile
      () const
      { return _LOGFILENAME; }
    //! @brief Display
    void display
      ( std::ostream& out=std::cout ) const;

    //! @brief Name of global search strategy <a>STRATEGY</a>
    static std::string name
      ( int const STRATEGY )
      {
        switch( STRATEGY ){
          case NCVX:  return "NCVX";
          case PWREF: return "PWREF";
          case FSBB:  return "FSBB";
          case RSBB:  return "RSBB";
          default:    return "UNKNOWN";
        }
      }

   private:
    //! @brief Values of the option-file keys of a MIP solver that are passed on to the options of each solver compiled in
    struct MIPKeys
    {
      std::string SOLVER;
      int         SAFEBND       = 0;
      int         PRESOLVE      = 0;
      int         WARMSTART     = 0;
      int         OBBT          = 0;
      int         FUNCNONLINEAR = 0;
      double      FUNCMAXVAL    = 0.;
      double      PWLRELGAP     = 0.;
      double      HEURISTICS    = 0.;
      bool        QCPEQFACTOR   = false;
      int         SCALE         = 0;
      int         FOCUS         = 0;
      int         NUMERIC       = 0;
    };

    //! @brief Option description from file
    opt::options_description _USROPT;
    //! @brief Log file
    std::string _LOGFILENAME;
    //! @brief Values of keys that are not options themselves
    std::string _STRATEGY;
    std::string _MIPSOLVER;
    std::string _NLPSOLVER;
    std::string _NLPSOLVERSLV;
    std::string _RELAXMETH;
    std::string _BCHINT;
    std::string _BCHVAR;
    std::string _BCHVIOLSPLIT;
    std::string _BCHVIOLINT;
    std::string _BCHSCORE;
    unsigned    _MINLPBND_ALLOW_NLIN = 0;
    bool        _MINLPBND_ALLOW_DISJ = false;
    unsigned    _MINLPBND_POLYOPTIM  = 0;
    int         _MINLPBND_SCPOLYPRODUCT = 0;
    MIPKeys     _KEYPRE, _KEYBND, _KEYSLV;

    //! @brief Declare the keys of the option file
    void _add_keys
      ();
    //! @brief Declare the keys of a MIP solver, with prefix <a>pre</a>
    void _add_mip_keys
      ( std::string const& pre, std::string const& where, typename MIP::Options& MIPOPT, MIPKeys& KEYS );
    //! @brief Strategy given by key STRATEGY in <a>map</a>: -1 if the key is absent, -2 if its value is invalid
    int _get_strategy
      ( opt::variables_map const& map, std::ostream& out ) const;
    //! @brief Set the options that derive from the keys in <a>map</a>, after their values are stored
    bool _set_keys
      ( opt::variables_map const& map, std::ostream& out );
    //! @brief Set the solver-specific options of a MIP solver from the keys with prefix <a>pre</a> in <a>map</a>
    bool _set_mip_keys
      ( std::string const& pre, opt::variables_map const& map, typename MIP::Options& MIPOPT,
        MIPKeys const& KEYS, std::ostream& out );
    //! @brief MIP solver with name <a>name</a> (in any case), false if unknown
    static bool _get_mip_solver
      ( std::string const& name, typename MIP::SOLVER_TYPE& slv );
    //! @brief NLP solver with name <a>name</a> (in any case), false if unknown
    static bool _get_nlp_solver
      ( std::string const& name, typename NLP::SOLVER_TYPE& slv );
    //! @brief Upper-case copy
    static std::string _upper
      ( std::string s )
      { for( auto& c : s ) c = std::toupper( (unsigned char)c ); return s; }
  } options;

  //! @brief Class managing exceptions for MINLGO
  class Exceptions
  {
  public:
    //! @brief Enumeration type for MINLGO exception handling
    enum TYPE{
      SETUP,		//!< Incomplete setup before a solve
      PARAM,	        //!< Undefined parameter values
      STRATEGY,		//!< Invalid global search strategy
      SOLVER,		//!< MIP solver that cannot solve the relaxations of the global search strategy
      OPTION,		//!< Setting of the options that is refused
      INTERN=-33	//!< Internal error
    };
    //! @brief Constructor for error <a>ierr</a>, with an optional message
    Exceptions( TYPE ierr, std::string const& msg="" ) : _ierr( ierr ), _msg( msg ){}
    //! @brief Inline function returning the error flag
    int ierr() const { return _ierr; }
    //! @brief Inline function returning the error description
    std::string what() const {
      std::string w;
      switch( _ierr ){
      case SETUP:    w = "MINLGO::Exceptions  Incomplete setup before a solve"; break;
      case PARAM:    w = "MINLGO::Exceptions  Undefined parameter values"; break;
      case STRATEGY: w = "MINLGO::Exceptions  Invalid global search strategy"; break;
      case SOLVER:   w = "MINLGO::Exceptions  MIP solver unable to solve the relaxations of the global search strategy"; break;
      case OPTION:   w = "MINLGO::Exceptions  Setting of the options that is refused"; break;
      case INTERN:
      default:       w = "MINLGO::Exceptions  Internal error"; break;
      }
      return _msg.empty()? w: w + ": " + _msg;
    }
  private:
    TYPE _ierr;
    std::string _msg;
  };

  //! @brief Structure holding solve statistics
  struct Stats{
    //! @brief Reset statistics
    void reset()
      { walltime_all = walltime_setup = walltime_preproc = walltime_slvloc = walltime_slvrel =
        std::chrono::microseconds(0);
        threads = 1; }
    //! @brief Reset the statistics of the solve, keeping the time of the setup
    void reset_solve()
      { auto const tsetup = walltime_setup;
        reset();
        walltime_all = walltime_setup = tsetup; }
    //! @brief Display statistics
    void display
      ( std::ostream&os=std::cout )
      { // The times of the solvers are summed over the threads of the search
        std::string const thr = threads > 1? " SUMMED OVER " + std::to_string( threads ) + " THREADS": "";
        os << std::fixed << std::setprecision(2) << std::right
           << std::endl
           << "# WALL-CLOCK TIMES" << std::endl
           << "# SETUP:        " << std::setw(10) << to_time( walltime_setup )   << " SEC" << std::endl
           << "# PREPROCESSOR: " << std::setw(10) << to_time( walltime_preproc ) << " SEC" << std::endl
           << "# LOCAL SOLVER: " << std::setw(10) << to_time( walltime_slvloc )  << " SEC" << thr << std::endl
           << "# MIP SOLVER:   " << std::setw(10) << to_time( walltime_slvrel )  << " SEC" << thr << std::endl
           << "# TOTAL:        " << std::setw(10) << to_time( walltime_all )     << " SEC" << std::endl
           << std::endl; }
    //! @brief Total wall-clock time (in microseconds)
    std::chrono::microseconds walltime_all;
    //! @brief Cumulated wall-clock time used for problem setup (in microseconds)
    std::chrono::microseconds walltime_setup;
    //! @brief Cumulated wall-clock time used by preprocessing (in microseconds)
    std::chrono::microseconds walltime_preproc;
    //! @brief Cumulated time used by local solver (in microseconds, summed over the threads)
    std::chrono::microseconds walltime_slvloc;
    //! @brief Cumulated time used by relaxed solver (in microseconds, summed over the threads)
    std::chrono::microseconds walltime_slvrel;
    //! @brief Largest number of threads used by a search, over which the times of the solvers are summed
    unsigned threads = 1;
    //! @brief Get current time point
    std::chrono::time_point<std::chrono::system_clock> start
      () const
      { return std::chrono::system_clock::now(); }
    //! @brief Get current time lapse with respect to start time point
    std::chrono::microseconds walltime
      ( std::chrono::time_point<std::chrono::system_clock> const& start ) const
      { return std::chrono::duration_cast<std::chrono::microseconds>( std::chrono::system_clock::now() - start ); }    
    //! @brief Convert microsecond ticks to time
    double to_time
      ( std::chrono::microseconds t ) const
      { return t.count() * 1e-6; }
  } stats;

protected:

  //! @brief Current status
  STATUS                         _status;

  //! @brief Current iteration
  unsigned                       _iter;

  //! @brief Rounds of domain reduction
  unsigned                       _nred;

  //! @brief Flag for a model read from a file and not set up yet: setup keeps the time of the reading
  bool                           _isread;

  //! @brief Flag for setup function
  bool                           _issetup;

  //! @brief Flag for presolve function
  bool                           _ispresolved;

  //! @brief Flag for an incumbent proven globally optimal during presolve
  bool                           _isopt;

  //! @brief Flag for MIP problem
  bool                           _ismip;

  //! @brief Flag for boundedness
  bool                           _isbnd;

  //! @brief objective scaling coefficient (1: min; -1: max)
  double                         _objscal;

  //! @brief Current relaxation value
  double                         _Zrel;

  //! @brief Current incumbent value
  double                         _Zinc;

  //! @brief Current incumbent correction
  double                         _Zcor;

  //! @brief Variable values at current relaxation
  std::vector<double>            _Xrel;

  //! @brief Structure holding incumbent information
  SOLUTION_OPT                   _incumbent;

  //! @brief Variable bounds
  std::vector<T>                 _Xbnd;
  
  //! @brief Decision variable bounds with integer fixing
  std::vector<T>                 _Xbndi;

  //! @brief size of parameters in MINLP model
  size_t                         _nP;
  
  //! @brief Parameters in MINLP model
  std::vector<FFVar>             _Pvar;

  //! @brief Parameter values
  std::vector<double>            _Pval;

  //! @brief Eliminated variables in reduced-space strategy
  std::set<unsigned>             _varsel;

  //! @brief Local solver for factorable MINLP
  MINLPSLV<T>            _MINLPSLV;

  //! @brief Global bounder for factorable NLP
  MINLPBND<T>                _MINLPBND;

  //! @brief Presolve bounder for factorable NLP
  MINLPBND<T>                _MINLPPRE;

  //! @brief Structure holding NLP intermediate solution
  SOLUTION_OPT                   _solution;

  //! @brief maximum number of values displayed in a row
  static const unsigned int      _LDISP = 4;

  //! @brief reserved space for integer variable display
  static const unsigned int      _IPREC = 9;

  //! @brief reserved space for double variable display
  static const unsigned int      _DPREC = 6;

  //! @brief stringstream for displaying results
  std::ostringstream             _odisp;

  //! @brief Time point to enable TIMELIMIT option
  std::chrono::time_point<std::chrono::system_clock> _tstart;

  //! @brief Per-worker thread-local context for SBBSLV callbacks
  //!        Deep-copies the already configured local and relaxed solvers so
  //!        each worker owns a fully separate, thread-safe solver stack.
  struct WorkerContext
  : public SBBSLV<T>::WorkerContextBase
  {
    MINLGO*                owner;
    MINLPSLV<T>    minlpslv;
    MINLPBND<T>        minlpbnd;
    std::vector<T>         Xbndi;
    SOLUTION_OPT           solution;
    double                 Zcor;
    unsigned               nred;

    explicit WorkerContext
      ( MINLGO& owner_ )
      : owner( &owner_ ),
        minlpslv( owner_._MINLPSLV ),
        minlpbnd( owner_._MINLPBND ),
        Xbndi( owner_._var.size() ), Zcor( 0. ), nred( 0 )
    {
      solution.reset();
      owner->_sanitize_worker_local_solver( minlpslv );
      owner->_sanitize_worker_bounder( minlpbnd );
      minlpbnd.init_polrelax();  // prime polyhedral env: deep_copy_from resets it to empty
      owner->_register_worker_context( this );
    }

    virtual ~WorkerContext()
    {
      if( owner ) owner->_unregister_worker_context( this );
    }
  };

  //! @brief Mutex for shared wall-time accounting
  mutable std::mutex              _stats_mtx;

  //! @brief Mutex for registering active worker contexts
  mutable std::mutex              _workerctx_mtx;

  //! @brief Registry of active worker contexts, used for interruption
  std::vector<WorkerContext*>     _workerctx_live;

  //! @brief Create one worker context per SBBSLV worker thread
  virtual std::unique_ptr<typename SBBSLV<T>::WorkerContextBase> make_worker_context
    ()
    override;

  //! @brief Register active worker context
  void _register_worker_context
    ( WorkerContext* wctx );

  //! @brief Unregister active worker context
  void _unregister_worker_context
    ( WorkerContext* wctx );

  //! @brief Sanitise duplicated local MINLP solver for a worker context
  void _sanitize_worker_local_solver
    ( MINLPSLV<T>& minlpslv );

  //! @brief Sanitise duplicated relaxed bounder for a worker context
  void _sanitize_worker_bounder
    ( MINLPBND<T>& minlpbnd );

  //! @brief Thread-safe accumulation of local-solver wall time
  void _add_walltime_slvloc
    ( std::chrono::microseconds const& dt );

  //! @brief Thread-safe accumulation of relaxed-solver wall time
  void _add_walltime_slvrel
    ( std::chrono::microseconds const& dt );

  //! @brief Set SBBSLV solver options
  void _set_options_sbbslv
    ();

  //! @brief Solve optimization model using piecewise relaxation hierarchy
  int _optimize_pwr
    ( std::ostream& os );

  //! @brief Solve optimization model using spatial branch-and-bound
  int _optimize_sbb
    ( std::ostream& os );

  //! @brief Refuse the settings that the bounders refuse (MINLPBND::refused_options), in options.MINLPPRE and options.MINLPBND, before anything is solved: a node whose relaxation throws is recorded as failed, and the search would go on without a word
  void _check_options
    ()
    const
    {
      for( auto const& [name,opt] : { std::make_pair( "MINLPPRE", &options.MINLPPRE ), std::make_pair( "MINLPBND", &options.MINLPBND ) } )
        if( std::string const why = MINLPBND<T>::refused_options( *opt ); !why.empty() )
          throw Exceptions( Exceptions::OPTION, std::string( "options." ) + name + ": " + why );
    }

  //! @brief Record status and wall time on leaving presolve
  int _presolved
    ( STATUS const status, bool const done=true );

  //! @brief Leave presolve after a subproblem is found infeasible: the model is infeasible
  //!        without an incumbent; with one, whose value was used to tighten the bounds, no
  //!        better point exists and the incumbent is globally optimal -- unless the relaxation
  //!        of the model is itself infeasible (see _relaxation_consistent), which is a failure
  int _presolved_infeasible
    ( std::ostream& os, bool const done=true );

  //! @brief Whether the relaxation of the model, in its declared box and without the incumbent
  //!        value, is not proven infeasible. A relaxation found infeasible after the incumbent
  //!        value tightened the bounds proves the incumbent optimal only if the relaxation is
  //!        valid; one that excludes every point of the declared box, the incumbent included,
  //!        is not (e.g. wrong constraint propagation or cuts, or round-off)
  bool _relaxation_consistent
    ( std::ostream& os );

  //! @brief Feasibility correction of the incumbent value from the multipliers (options.CORRINC),
  //!        kept only if it makes the value worse: a point within the tolerances is not taken as
  //!        better than its objective value
  double _correction
    ( double const zcor )
    const
    { return _objscal * zcor > 0.? zcor: 0.; }

    //! @brief Test whether a variable vector is integer feasible
  bool _is_integer_feasible
    ( double const* Xval, double const& feastol )
    const;

  //! @brief Initialize display
  void _display_init
    ( std::ostream& os=std::cout );
    
  //! @brief Final display
  void _display_final
    ( std::chrono::microseconds const& walltime,
      std::ostream& os=std::cout );
    
  //! @brief Add double to display
  void _display_add
    ( const double dval );

  //! @brief Add unsigned int to display
  void _display_add
    ( const unsigned ival );

  //! @brief Add string to display
  void _display_add
    ( const std::string &sval );

  //! @brief Add wall-time to display
  void _display_time
    ();

  //! @brief Display current buffer stream and reset it
  void _display_flush
    ( std::ostream& os );

  //! @brief Finalize optimization display and status
  int _finalize
    ( STATUS const status, std::ostream& os );

  //! @brief Test feasibility
  bool _relaxation_point
    ( double const* Xval, double const* Pval, double& f, WorkerContext* wctx, std::ostream& os );

  bool _test_feasible
    ( double const* Xini, double const* Pval, WorkerContext* wctx, std::ostream& os );

  //! @brief Solve local NLP subproblem
  bool _solve_local
    ( double const* Xini, T const* Xbnd, double const* Pval, bool const mstart, WorkerContext* wctx, std::ostream& os );

  //! @brief Bound reduction subproblem
  int _reduce_bounds
    ( T* Xbnd, double const* Pval, double const* Zinc, bool const reset, bool const reinit, WorkerContext* wctx, std::ostream& os );

  //! @brief Solve relaxed MIP subproblem   
  int _solve_relax
    ( T const* Xbnd, double const* Pval, double const* Zinc, double const* pinc, bool const reinit, WorkerContext* wctx, std::ostream& os );
    //( std::ostream& os );
      
  //! @brief Export relaxed MIP subproblem   
  bool _export_relax
    ( T const* Xbnd, double const* Pval, double const* Zinc, double const* pinc, std::ostream& os );
      
  //! @brief Convergence test for piecewise-linear relaxation approach 
  bool _converged
    ()
    const;
    
  //! @brief Largest number of relaxations of the strategies NCVX and PWREF: options.MAXITER, where
  //!        0 is no limit with PWREF and is taken as 1 with NCVX, whose search is its single
  //!        relaxation
  unsigned _maxiter
    ()
    const
    { return options.STRATEGY == Options::NCVX && !options.MAXITER? 1: options.MAXITER; }

  //! @brief Termination test for piecewise-linear relaxation approach 
  bool _interrupted
    ()
    const;

  //! @brief User-function to subproblems in SBB
  typename SBBSLV<T>::STATUS subproblems
    ( typename SBBSLV<T>::TASK const task, SBBNode<T>* node,
      std::vector<double>& p, double& f, double const& INC,
      typename SBBSLV<T>::WorkerContextBase* wctx, std::ostream& os )
    override;

public:

  //! @brief Constructor
  MINLGO()
    : _status      ( ABORTED ),
      _iter        ( 0 ),
      _nred        ( 0 ),
      _isread      ( false ),
      _issetup     ( false ),
      _ispresolved ( false ),
      _isopt       ( false ),
      _ismip       ( false ),
      _isbnd       ( false ),
      _objscal     ( 1. ),
      _Zrel        ( -BASE_OPT::INF ),
      _Zinc        (  BASE_OPT::INF ),
      _Zcor        ( 0. ),
      _nP          ( 0 )
    { stats.reset(); }

  //! @brief Destructor
  virtual ~MINLGO()
    {}

  //! @brief Status after the last call to presolve or optimize (ABORTED before any)
  STATUS get_status
    ()
    const
    { return _status; }

  //! @brief Load optimization model from GAMS file
  bool read
    ( std::string const& filename, bool const init=false, int const disp=0 );

  //! @brief Setup DAG for cost and constraint evaluation
  void setup
    ();

  //! @brief Preprocess optimization model - return value is false if model is provably infeasible
  int presolve
    (  T* Xbnd=nullptr, double const* Xini=nullptr, double const* Pval=nullptr,
       std::ostream& os=std::cout );

  //! @brief Export relaxed optimization model to GAMS after preprocessing
  bool GAMSexport
    ( bool const relax=false, std::ostream& os=std::cout );

  //! @brief Solve optimization model to global optimality after preprocessing
  int optimize
    ( std::ostream& os=std::cout );

  //! @brief Get incumbent info (no point x without an incumbent)
  SOLUTION_OPT const& get_incumbent
    () 
    const
    { return _incumbent; }

  //! @brief Get incumbent value, including the feasibility correction with options.CORRINC -- BASE_OPT::INF in a minimization or -BASE_OPT::INF in a maximization without an incumbent
  double get_incumbent_value
    () 
    const
    { return _Zinc; }

  //! @brief Get best bound on the global optimum: a lower bound in a minimization, an upper bound in a maximization
  double get_best_bound
    () 
    const
    { return _Zrel; }

  //! @brief Get the number of nodes left unresolved by the last branch-and-bound search (FSBB, RSBB): not fathomed, with no variable left to branch on (see Options::SBBMINDIAM)
  unsigned unresolved_nodes
    ()
    const
    { return SBBSLV<T>::unresolved_nodes(); }

  //! @brief Get the number of relaxations solved by the last search with strategy NCVX or PWREF: the first one and its refinements; 0 with the branch-and-bound strategies, and where the presolve settles the model
  unsigned iterations
    ()
    const
    { return _iter; }

  //! @brief Get the number of nodes explored by the last search with strategy FSBB or RSBB; 0 with the other strategies, and where the presolve settles the model
  unsigned nodes
    ()
    const
    { return SBBSLV<T>::stats.node_tot; }

  //! @brief Get the number of child nodes bounded for strong branching by the last search with strategy FSBB or RSBB (see Options::STGBCHDEPTH); they are not counted in nodes
  unsigned probes
    ()
    const
    { return SBBSLV<T>::stats.node_probe; }

  //! @brief Get the bounds of the variables after presolve, as tightened with the incumbent value if any: they enclose the points that improve on the incumbent, not all the feasible points
  std::vector<T> const& variable_bounds
    () 
    const
    { return _Xbnd; }

  //! @brief Interrupt solve process
  void interrupt
    ()
    { _MINLPSLV.master_solver().terminate();
      _MINLPPRE.relax_solver()->terminate();
      _MINLPBND.relax_solver()->terminate();
      std::lock_guard<std::mutex> lk( _workerctx_mtx );
      for( auto* wctx : _workerctx_live ){
        if( !wctx ) continue;
        wctx->minlpslv.master_solver().terminate();
        wctx->minlpbnd.relax_solver()->terminate();
      } }

  //! @brief Find variable of the model by name
  FFVar* find_var
    ( std::string const& name )
    const
    { return _dag->find_var( name ); }

private:
  //! @brief Private methods to block default compiler methods
  MINLGO
    ( MINLGO<T> const& ) =delete;
  MINLGO<T>& operator=
    ( MINLGO<T> const& ) =delete;
};

template <typename T>
inline bool
MINLGO<T>::read
( std::string const& filename, bool const init, int const verb )
{
  // The statistics start anew with the model read: the time of the reading is kept by setup
  stats.reset();
  _isread = true;
  _tstart = stats.start();

  bool flag = this->ModelReader::read( filename, init, verb );

  stats.walltime_setup += stats.walltime( _tstart );
  stats.walltime_all   += stats.walltime( _tstart );
  return flag;
}

template <typename T>
inline void
MINLGO<T>::setup
()
{
  // The statistics start anew, unless a model was just read: they are those of one solve, and
  // options.TIMELIMIT is counted from here, not from the earlier solves of this object
  if( !_isread ) stats.reset();
  _isread = false;
  _tstart = stats.start();
  _issetup = false;
  
  // full set of parameters
  _Pvar = _par;
  _nP = _Pvar.size();

  // mixed-integer problem?
  _ismip = false;
  for( auto const& typ : _vartyp ){
    if( !typ ) continue;
    _ismip = true;
    break;
  }

  assert( !std::get<0>(_obj).empty() );
  switch( std::get<0>(_obj)[0] ){
    case BASE_OPT::MIN: _objscal =  1e0; break;
    case BASE_OPT::MAX: _objscal = -1e0; break;
  }

#ifdef CANON__MINLGO_SETUP_DEBUG
  std::cout << "MINLPBND set-up" << std::endl;
#endif
  _MINLPBND.options = options.MINLPBND;
  _MINLPBND.set( *this );
  _MINLPBND.setup();
  _Xbnd.clear();
  _Xbndi.clear();

#ifdef CANON__MINLGO_SETUP_DEBUG
  std::cout << "MINLPPRE set-up" << std::endl;
#endif
  _MINLPPRE.options = options.MINLPPRE;
  _MINLPPRE.set( *this );
  std::ostream onul( nullptr ); // the model summary is displayed once, by the main bounder
  _MINLPPRE.setup( onul );
  _Xbnd.clear();
  _Xbndi.clear();
  
#ifdef CANON__MINLGO_SETUP_DEBUG
  std::cout << "MINLPSLV set-up" << std::endl;
#endif
  _MINLPSLV.options = options.MINLPSLV;
  _MINLPSLV.set( *this );
  _MINLPSLV.setup();
  _incumbent.reset();

  _issetup = true;

  stats.walltime_setup += stats.walltime( _tstart );
  stats.walltime_all   += stats.walltime( _tstart );
}

template <typename T>
inline bool
MINLGO<T>::_is_integer_feasible
( double const* Xval, double const& feastol )
const
{
  // Check integer feasibility
  for( unsigned i=0; i<_var.size(); i++ ){
    if( !_vartyp[i] ) continue;
    if( std::fabs( Xval[i] - std::round(Xval[i]) ) > feastol )
      return false;
  }
  return true;
}

template <typename T>
inline int
MINLGO<T>::presolve
(  T* Xbnd, double const* Xini, double const* Pval, std::ostream& os )
{
  if( !_issetup ) throw Exceptions( Exceptions::SETUP );
  _check_options();
  _ispresolved = false;
  _isopt = false;

  // A solve starts here: the statistics keep the time of the setup only, and no relaxation or
  // node of a search is counted yet
  stats.reset_solve();
  _tstart = stats.start();
  _iter = 0;
  SBBSLV<T>::stats.reset();
  if( options.PRETIMELIMIT > options.TIMELIMIT ) options.PRETIMELIMIT = options.TIMELIMIT; 

  // Reset incumbent
  _incumbent.reset();
  _Zcor =  0.;
  _Zinc =  _objscal * BASE_OPT::INF;
  _Zrel = -_objscal * BASE_OPT::INF;
  _Xrel.resize( _var.size() );
 
  // Update parameter values
  if( !_Pvar.empty() && !Pval ) throw Exceptions( Exceptions::PARAM );
  if( Pval ) _Pval.assign( Pval, Pval+_nP );
#ifdef CANON__MINLGO_DEBUG
  for( size_t i=0; !_Pvar.empty() && P0 && i<_nP; i++ )
    std::cout << "  Pval[" << i << "] = " << Pval[i] << std::endl;
#endif

  // User-supplied initial point
  if( Xini )
    _varini.assign( Xini, Xini+_var.size() );
#ifdef CANON__MINLGO_PREPROCESS_DEBUG
  std::cout << std::scientific << std::setprecision(4);
  std::cout << "Initial point\n@";
  for( auto const& Xi : _varini ) std::cout << " " << Xi;
  std::cout << std::endl;
  { int dum; std::cout << "PAUSED --"; std::cin >> dum; } 
#endif

  // User-supplied variable bounds
  bool resetbnd = true;
  if( Xbnd )
    _Xbnd.assign( Xbnd, Xbnd+_var.size() );
  else
    _Xbnd.assign( _var.size(), T( -BASE_OPT::INF, BASE_OPT::INF ) );

  // Check feasibility of user-supplied point
  if( _varini.size() == _var.size()
   && _MINLPSLV.is_feasible( options.CORRINC? 0.: options.FEASTOL, _varini.data(), _Pval.data() ) ){
    _incumbent = _MINLPSLV.local_solver().solution();
    _Zinc = _MINLPSLV.local_solver().solution().f[0];
  }

  // Simple bound propagation if presolve is turned off
  if( options.PRESOLVE <= 0 ){
    // Set presolve bounder options
    //_MINLPPRE.options = options.MINLPPRE;
    _MINLPPRE.options.TIMELIMIT = options.PRETIMELIMIT - stats.to_time( stats.walltime_all + stats.walltime( _tstart ) );

    // Apply domain contraction for both linear and nonlinear constraints
    if( !_MINLPPRE.propagate_bounds( _Xbnd.data(), _Pval.data(), !_incumbent.x.empty()? &_Zinc: nullptr, resetbnd ) )
      return _presolved_infeasible( os, false );
    _Xbnd = _MINLPPRE.variable_bounds();
    for( unsigned i=0; Xbnd && i<_var.size(); i++ )
      Xbnd[i] = _Xbnd[i];

#ifdef CANON__MINLGO_PREPROCESS_DEBUG
    std::cout << "Reduced bounds:" << std::endl;
    for( auto const& Xi : _Xbnd ) std::cout << " " << Xi;
    std::cout << std::endl;
    { int dum; std::cout << "PAUSED --"; std::cin >> dum; } 
#endif

    // Check boundedness of general variables
    _isbnd = _MINLPPRE.bounded_domain( BASE_OPT::INF/10, FFDep::N );
    return _presolved( _isbnd? STATUS::SUCCESSFUL: STATUS::UNBOUNDED );
  }

  // Apply MINLP feasibility pump
  _MINLPSLV.options = options.MINLPSLV;
  _MINLPSLV.options.TIMELIMIT = options.PRETIMELIMIT - stats.to_time( stats.walltime_all + stats.walltime( _tstart ) );
  if( options.DISPLEVEL )
    os << "# PERFORMING LOCAL SEARCH" << std::endl;
  _MINLPSLV.optimize( _varini.data(), _Xbnd.data(), _Pval.data(), _MINLPSLV.nearest, os );
  if( _MINLPSLV.is_feasible( options.FEASTOL ) ){
    _Zcor = options.CORRINC? _correction( _MINLPSLV.cost_correction() ): 0.;
    if( _objscal*(_MINLPSLV.get_incumbent().f[0]+_Zcor) < _objscal*_Zinc ){
      _incumbent = _MINLPSLV.get_incumbent();
      _Zinc = _MINLPSLV.get_incumbent().f[0] + _Zcor;
    }
  }

#ifdef CANON__MINLGO_PREPROCESS_DEBUG
  if( _incumbent.x.empty() )
    std::cout << "Incumbent found: -" << std::endl;
  else{
    std::cout << std::scientific << std::setprecision(4);
    std::cout << "Incumbent found: " << _Zinc << std::endl
              << "@";
    for( auto const& Xi : _incumbent.x ) std::cout << " " << Xi;
    std::cout << _incumbent << std::endl;
  }
  { int dum; std::cout << "PAUSED --"; std::cin >> dum; } 
#endif
  
  // Apply domain contraction for both linear and nonlinear constraints
  //_MINLPPRE.options = options.MINLPPRE;
  _MINLPPRE.options.TIMELIMIT = options.PRETIMELIMIT - stats.to_time( stats.walltime_all + stats.walltime( _tstart ) );
  if( options.DISPLEVEL )
    os << "\n# PERFORMING DOMAIN CONTRACTION" << std::endl;
  switch( _MINLPPRE.reduce_bounds( _nred, _Xbnd.data(), _Pval.data(), !_incumbent.x.empty()? &_Zinc: nullptr, resetbnd, true ) ){
    case MIP::STATUS::INFEASIBLE:
      return _presolved_infeasible( os );
    default:
      break;
  }
  _Xbnd = _MINLPPRE.variable_bounds();
  for( unsigned i=0; Xbnd && i<_var.size(); i++ )
    Xbnd[i] = _Xbnd[i];

#ifdef CANON__MINLGO_PREPROCESS_DEBUG
  std::cout << "Reduced bounds:" << std::endl;
  for( auto const& Xi : _Xbnd ) std::cout << " " << Xi;
  std::cout << std::endl;
  { int dum; std::cout << "PAUSED --"; std::cin >> dum; } 
#endif

  // Compute relaxation -- COULD EXIT HERE, BENEFIT OF EXTRA FEASIBILITY PUMP?!?
  if( options.PRESOLVE > 1 ){
    _MINLPPRE.options.TIMELIMIT = options.PRETIMELIMIT - stats.to_time( stats.walltime_all + stats.walltime( _tstart ) );
    // A relaxation whose status is undecided (INFORUNBND: neither a bound nor a proof of
    // infeasibility, e.g. an LP that could not be proven infeasible with safe bounds) gives
    // no information: the presolve goes on without it
    bool hasrel = false;
    switch( _MINLPPRE.relax_model( nullptr, _Pval.data(), nullptr, nullptr, 0, false, false, "", os ) ){ // reset cuts but not variables or bounds
      case MIP::STATUS::OPTIMAL:
      case MIP::STATUS::SUBOPTIMAL:
        _Zrel = _MINLPPRE.relax_solver()->get_objective_bound();
        for( unsigned i=0; i<_var.size(); i++ )
          _Xrel[i] = _MINLPPRE.relax_solver()->get_variable( _var[i] );
        hasrel = true;
        break;
      case MIP::STATUS::INFORUNBND:
        break;
      case MIP::STATUS::INFEASIBLE:
        return _presolved_infeasible( os );
      case MIP::STATUS::UNBOUNDED:
        return _presolved( STATUS::UNBOUNDED );
      case MIP::STATUS::TIMELIMIT:
        return _presolved( STATUS::INTERRUPTED );
      case MIP::STATUS::OTHER:
      default:
        return _presolved( STATUS::FAILED );
    }

    if( hasrel ){
#ifdef CANON__MINLGO_PREPROCESS_DEBUG
      std::cout << std::scientific << std::setprecision(4);
      std::cout << "Relaxation bound: " << _Zrel << std::endl
                << "@";
      for( unsigned i=0; i<_var.size(); i++ ) std::cout << " " << _Xrel[i];
      std::cout << std::endl;
      { int dum; std::cout << "PAUSED --"; std::cin >> dum; } 
#endif

      // Apply MINLP feasibility pump from relaxation optimum and using tightened bounds
      if( _varini.empty() )
        _varini.resize( _var.size() );
      for( unsigned i=0; i<_var.size(); i++ )
        _varini[i] = _Xrel[i];
      _MINLPSLV.options.TIMELIMIT = options.PRETIMELIMIT - stats.to_time( stats.walltime_all + stats.walltime( _tstart ) );
      _MINLPSLV.optimize( _varini.data(), _Xbnd.data(), _Pval.data(), _MINLPSLV.nearest, os );
      if( _MINLPSLV.is_feasible( options.FEASTOL ) ){
        _Zcor = options.CORRINC? _correction( _MINLPSLV.cost_correction() ): 0.;
        if( _objscal*(_MINLPSLV.get_incumbent().f[0]+_Zcor) < _objscal*_Zinc ){
          _incumbent = _MINLPSLV.get_incumbent();
          _Zinc = _MINLPSLV.get_incumbent().f[0] + _Zcor;
        }
      }

#ifdef CANON__MINLGO_PREPROCESS_DEBUG
      if( _incumbent.x.empty() )
        std::cout << "Incumbent found: -" << std::endl;
      else{
        std::cout << std::scientific << std::setprecision(4);
        std::cout << "Incumbent found: " << _Zinc << std::endl
                  << "@";
        for( auto const& Xi : _incumbent.x ) std::cout << " " << Xi;
        std::cout << std::endl;
      }
      { int dum; std::cout << "PAUSED --"; std::cin >> dum; } 
#endif
    }
  }
  
  // Check boundedness of general variables
  _isbnd = _MINLPPRE.bounded_domain( BASE_OPT::INF/10, FFDep::N );


  // Apply bounder manipulations
  _MINLPBND.options = options.MINLPBND;
  if( options.DISPLEVEL > 1 )
    _MINLPBND.options.POLY.SQUAD.MIPSLV.DISPLEVEL =
    _MINLPBND.options.SELIM.MIPSLV.DISPLEVEL = 
    _MINLPBND.options.SRED.MIPSLV.DISPLEVEL  = 1;

  // Apply bound propagation and elimination
  _MINLPBND.options.TIMELIMIT = options.PRETIMELIMIT - stats.to_time( stats.walltime_all + stats.walltime( _tstart ) );
  if( options.REDUCE >= 1 && options.REDUCE <= 2 ){
    if( !_MINLPBND.reduce_model( options.REDUCE, _Xbnd.data(), _Pval.data(), os ) )
      return _presolved_infeasible( os, false );
    for( unsigned i=0; Xbnd && i<_var.size(); i++ )
      Xbnd[i] = _Xbnd[i];
    resetbnd = false;
  }

  // Apply lifting & quadratization & flattening, then search for redundant constraints
  _MINLPBND.options.TIMELIMIT = options.PRETIMELIMIT - stats.to_time( stats.walltime_all + stats.walltime( _tstart ) );
  _MINLPBND.reformulate_model( options.REFORM, options.REDCUTS, os );

  return _presolved( _isbnd? STATUS::SUCCESSFUL: STATUS::UNBOUNDED );
}

template <typename T>
inline int
MINLGO<T>::_presolved
( STATUS const status, bool const done )
{
  stats.walltime_preproc += stats.walltime( _tstart );
  stats.walltime_all     += stats.walltime( _tstart );
  if( done ) _ispresolved = true;
  _status = status;
  return _status;
}

template <typename T>
inline int
MINLGO<T>::_presolved_infeasible
( std::ostream& os, bool const done )
{
  if( _incumbent.x.empty() ){
    _Zrel = _objscal * BASE_OPT::INF;
    return _presolved( STATUS::INFEASIBLE, done );
  }
  if( !_relaxation_consistent( os ) )
    return _presolved( STATUS::FAILED );
  _isopt = true;
  _Zrel  = _Zinc;
  return _presolved( STATUS::SUCCESSFUL );
}

template <typename T>
inline bool
MINLGO<T>::_relaxation_consistent
( std::ostream& os )
{
  if( _incumbent.x.empty() ) return true;

  // Relaxation of the presolve bounder in the declared box, without the incumbent value; the
  // polyhedral image is rebuilt, which is only done before leaving
  int flag = MIP::OTHER;
  try{
    double const tleft = options.TIMELIMIT - stats.to_time( stats.walltime_all + stats.walltime( _tstart ) );
    _MINLPPRE.options.TIMELIMIT = std::max( tleft, std::min( 10., options.TIMELIMIT ) );
    flag = _MINLPPRE.relax_model( nullptr, _Pval.data(), nullptr, nullptr, 0, true, true, "", os );
  }
  catch(...){
    return true; // undecided
  }
  if( flag != MIP::INFEASIBLE ) return true;
  if( options.DISPLEVEL )
    os << "# WARNING: THE RELAXATION OF THE MODEL IS INFEASIBLE WHILE THE INCUMBENT IS FEASIBLE: INVALID RELAXATION" << std::endl;
  return false;
}

template <typename T>
inline bool
MINLGO<T>::GAMSexport
( bool const relax, std::ostream& os )
{
  if( !_issetup || !_ispresolved ) throw Exceptions( Exceptions::SETUP );
  //if( !_isbnd ) return _finalize( STATUS::UNBOUNDED, os );

  // Check GAMS export filename
  std::string extfile = std::filesystem::path(options.GAMSEXPORT).extension().string();
  if( extfile != ".gms" ) return false;

  // Export relaxed preprocessed model
  if( relax ){
    if( options.DISPLEVEL )
      os << "# EXPORTING RELAXED PREPROCESSED MODEL TO GAMS" << std::endl;
    _MINLPBND.options = options.MINLPBND;
    //return _export_relax( os );
    return _export_relax( _Xbnd.data(), _Pval.data(), options.CUTINC && !_incumbent.x.empty()? &_Zinc: nullptr,
                          options.INIINC && !_incumbent.x.empty()? _incumbent.x.data(): nullptr, os );
  }

  // Export preprocessed model
  if( options.DISPLEVEL )
    os << "# EXPORTING PREPROCESSED MODEL TO GAMS" << std::endl;
  return _MINLPBND.export_model( options.GAMSEXPORT, options.INIINC && !_incumbent.x.empty()? _incumbent.x.data(): nullptr, os );
}

template <typename T>
inline int
MINLGO<T>::optimize
( std::ostream& os )
{
  if( !_issetup || !_ispresolved ) throw Exceptions( Exceptions::SETUP );
  //if( !_isbnd ) return _finalize( STATUS::UNBOUNDED, os );

  // Strategy checked first, also when presolve has already proven the incumbent optimal
  if( options.STRATEGY < Options::NCVX || options.STRATEGY > Options::RSBB )
    throw Exceptions( Exceptions::STRATEGY );
  _check_options();

  // The relaxations of strategy NCVX retain quadratic, nonlinear and disjunctive terms, which
  // only GUROBI solves: refused with another MIP solver before anything is solved
  if( options.STRATEGY == Options::NCVX && options.MINLPBND.MIPSLV.SOLVER != MIP::GUROBI )
    throw Exceptions( Exceptions::SOLVER, "strategy NCVX needs GUROBI in options.MINLPBND.MIPSLV.SOLVER, not "
                      + MIP::name( options.MINLPBND.MIPSLV.SOLVER ) + " -- select strategy PWREF, FSBB or RSBB with this solver" );

  if( options.DISPLEVEL )
    os << "\n# PERFORMING GLOBAL SEARCH" << std::endl;

  // Initialize solve: no relaxation solved, no node explored yet
  _tstart = stats.start();
  _iter = 0;
  _nred = 0;
  SBBSLV<T>::stats.reset();

  // NEED TO PASS PRESOLVE BOUNDS / TO GLOBAL SOLVER?
  
  // Set bounder options
  _MINLPBND.options = options.MINLPBND;
  if( options.DISPLEVEL > 1 )
    _MINLPBND.options.MIPSLV.DISPLEVEL = 1;

  // The relaxations are solved to gaps below a tenth of the convergence tolerances: with NCVX and
  // PWREF, the point of a relaxation stopped at its gap may not be cut off by refinement; with
  // FSBB and RSBB, a node whose bound is short of the MIP optimum by the gap may never be
  // fathomed. Either way the search would stall
  _MINLPBND.options.MIPSLV.MIPRELGAP = std::min( _MINLPBND.options.MIPSLV.MIPRELGAP, 0.1 * options.CVRTOL );
  _MINLPBND.options.MIPSLV.MIPABSGAP = std::min( _MINLPBND.options.MIPSLV.MIPABSGAP, 0.1 * options.CVATOL );

  // Incumbent proven globally optimal during presolve
  if( _isopt ){
    _display_init( os );
    _display_add( _iter );
    _display_add( std::string( "P*" ) );
    _display_add( _Zinc );
    _display_add( _Zrel );
    _display_time();
    _display_flush( os );
    return _finalize( STATUS::SUCCESSFUL, os );
  }

  // Search strategy
  int flag = 0;
  switch( options.STRATEGY ){
    case Options::NCVX:
    case Options::PWREF:
      // No refinement of the relaxation of an external operation is assumed: the bound may stall
      // with these strategies (see the documentation), and nothing is displayed about it
      flag = _optimize_pwr( os );
      break;

    case Options::FSBB:
    case Options::RSBB:
      flag = _optimize_sbb( os );
      break;

    default:
      throw Exceptions( Exceptions::STRATEGY );
  }
  
  return flag;
}

template <typename T>
inline int
MINLGO<T>::_optimize_sbb
( std::ostream& os )
{
  _set_options_sbbslv();        // setting SBBSLV solver options
  stats.threads = std::max( { stats.threads, SBBSLV<T>::options.MAX_THREADS, 1u } );
  _Xbndi.resize( _var.size() ); // storing bounds for local NLP solver
  _MINLPBND.update_parameters( _Pval.data() ); // the bounder may not have seen the parameter values yet
  _MINLPBND.init_polrelax();    // reinitialising polyhedral relaxation for relaxed MIP solver
  // Variables not branched on: the eliminated ones, and with BCHINT the integer ones in no nonlinear
  // operation that no constraint ties to a variable in a nonlinear operation (TIED) or all those in no
  // nonlinear operation (NLIN), whose integrality the MIP relaxation enforces -- not where the
  // relaxations relax the integer variables too (CONTRELAX, or safe bounds SAFEALL)
  _varsel.clear();
  for( auto const& [ndx,var] : _MINLPBND.eliminated_variables() )
    _varsel.insert( ndx );
  if( options.BCHINT != Options::ALL && !_MINLPBND.options.MIPSLV.CONTRELAX && _MINLPBND.options.MIPSLV.SAFEBND != MIP::SAFEALL )
    for( unsigned const i : options.BCHINT == Options::NLIN? _MINLPBND.linear_variables(): _MINLPBND.untied_linear_variables() )
      if( i < _var.size() && _vartyp[i] ) _varsel.insert( i );
  int const flag = SBBSLV<T>::solve( std::get<0>(_obj)[0], _var.size(), _Xbnd.data(),
                                     !_incumbent.x.empty()? _incumbent.x.data(): nullptr,
                                     !_incumbent.x.empty()? &_Zinc: nullptr,
                                     _vartyp.data(), _varsel, os );
  stats.walltime_all += stats.walltime( _tstart );

  // Recover the incumbent from SBBSLV: its value holds the feasibility correction if any
  auto inc = SBBSLV<T>::get_incumbent_copy();
  if( !inc.second.empty() ){
    _incumbent.x = std::move( inc.second );
    _Zinc = inc.first;
    _incumbent.f.assign( { _Zinc } );
  }

  // Best bound: the weakest among the open nodes, the nodes fathomed within the tolerances, the
  // unresolved nodes, and the incumbent value
  _Zrel = SBBSLV<T>::get_best_bound();
  if( _incumbent.x.empty() && !std::isfinite( _Zrel ) )
    _Zrel = _objscal * BASE_OPT::INF;

  // Map SBBSLV status to MINLGO status: a search with open or unresolved nodes is interrupted, one
  // in which a node aborted has failed
  switch( flag ){
    case SBBSLV<T>::NORMAL:     _status = _incumbent.x.empty()? STATUS::INFEASIBLE: STATUS::SUCCESSFUL; break;
    case SBBSLV<T>::INFEASIBLE: _status = STATUS::INFEASIBLE;  break;
    case SBBSLV<T>::FAILURE:    _status = STATUS::INTERRUPTED; break;
    case SBBSLV<T>::FATAL:
    default:                    _status = STATUS::FAILED;      break;
  }
  return _status;
}

template <typename T>
inline typename SBBSLV<T>::STATUS
MINLGO<T>::subproblems
( typename SBBSLV<T>::TASK const task, SBBNode<T>* node,
  std::vector<double>& p, double& f, double const& INC,
  typename SBBSLV<T>::WorkerContextBase* wctx, std::ostream& os )
{
  // In serial mode (MAX_THREADS=1) wctx is nullptr and this object is used directly.
  // In parallel mode wctx points to the per-thread WorkerContext.
  typename SBBSLV<T>::STATUS status = SBBSLV<T>::FATAL;
  WorkerContext* wctxloc = static_cast<WorkerContext*>( wctx );
  std::vector<T>& Xbndi  = wctxloc? wctxloc->Xbndi:    _Xbndi;
  SOLUTION_OPT&  solution = wctxloc? wctxloc->solution: _solution;
  double&        Zcor     = wctxloc? wctxloc->Zcor:     _Zcor;
  auto&          minlpbnd = wctxloc? wctxloc->minlpbnd: _MINLPBND;

  // Upper-bound (local NLP) task: MIN→UPPERBD, MAX→LOWERBD
  if( (task == SBBSLV<T>::UPPERBD && _objscal > 0.)
   || (task == SBBSLV<T>::LOWERBD && _objscal < 0.) ){

    // Fix integer variable bounds to the rounded relaxed solution, keep continuous bounds
    for( unsigned i=0; i<_var.size(); i++ ){
      if( _vartyp[i] ) Xbndi[i] = std::round( p[i] );
      else             Xbndi[i] = node->P(i);
    }
    try{
      if( _solve_local( p.data(), Xbndi.data(), _Pval.data(), false, wctxloc, os ) ){
        f = solution.f[0] + Zcor;
        p = solution.x;
#ifdef CANON__MINLGO_DEBUG_SBB
        std::cout << "Local solution: " << f << std::endl;
#endif
        status = SBBSLV<T>::NORMAL;
      }
      else
        status = SBBSLV<T>::FAILURE;
    }
    catch(...){
      status = SBBSLV<T>::FAILURE;
    }
  }

  // Lower-bound (relaxed MIP) task: MIN→LOWERBD, MAX→UPPERBD
  else if( (task == SBBSLV<T>::LOWERBD && _objscal > 0.)
        || (task == SBBSLV<T>::UPPERBD && _objscal < 0.) ){
    try{
#ifdef CANON__MINLGO_DEBUG_SBB
      std::cout << "Initial box: " << std::endl;
      for( auto const& Pi : node->P() ) std::cout << " " << Pi;
      std::cout << std::endl;
#endif
      // Bound reduction (not testing for infeasibility: LP round-off may cause false infeasibility),
      // with fewer rounds of bound tightening in a child bounded for strong branching
      unsigned const OBBTMAX = minlpbnd.options.OBBTMAX;
      if( node->strongbranch() && options.STGBCHDRMAX < OBBTMAX )
        minlpbnd.options.OBBTMAX = options.STGBCHDRMAX;
      try{ _reduce_bounds( node->P().data(), _Pval.data(), &INC, true, false, wctxloc, os ); }
      catch(...){ minlpbnd.options.OBBTMAX = OBBTMAX; throw; }
      minlpbnd.options.OBBTMAX = OBBTMAX;
#ifdef CANON__MINLGO_DEBUG_SBB
      auto& nred = wctxloc? wctxloc->nred: _nred;
      std::cout << "Reduced box (" << nred << "):" << std::endl;
      for( auto const& Pi : node->P() ) std::cout << " " << Pi;
      std::cout << std::endl;
#endif

      // Solve relaxed MIP subproblem. The infeasibility of an LP relaxation is proven with the safe
      // bounds, that of a MIP relaxation is not: the latter is solved again with SAFEALL, under
      // which its integer variables are relaxed and its infeasibility proven; a feasible LP
      // relaxation then gives a proven bound, an undecided one (INFORUNBND) a failed node
      int flag = _solve_relax( node->P().data(), _Pval.data(), &INC, p.data(), false, wctxloc, os );
      if( flag == MIP::INFEASIBLE && minlpbnd.options.MIPSLV.SAFEBND != MIP::SAFEALL
       && std::any_of( _vartyp.begin(), _vartyp.end(), []( unsigned const t ){ return t > 0; } ) ){
        auto const SAFEBND = minlpbnd.options.MIPSLV.SAFEBND;
        minlpbnd.options.MIPSLV.SAFEBND = MIP::SAFEALL;
        try{ flag = _solve_relax( node->P().data(), _Pval.data(), &INC, p.data(), false, wctxloc, os ); }
        catch(...){ flag = MIP::OTHER; }
        minlpbnd.options.MIPSLV.SAFEBND = SAFEBND;
      }
      switch( flag ){
        case MIP::OPTIMAL:
        case MIP::SUBOPTIMAL:
          f = minlpbnd.relax_solver()->get_objective_bound();
          for( unsigned i=0; i<_var.size(); i++ )
            p[i] = minlpbnd.relax_solver()->get_variable( _var[i] );
          // Violation scores of the variables, for their selection by SBBSLV -- not for a child
          // bounded for strong branching -- the variables in no violated operation scoring 0. An
          // integer variable that only switches others through linear constraints is in none: with
          // BCHVIOLINT, those that can be branched on are scored by probing (PROBE: those in no
          // nonlinear operation; PROBEALL: all), or left without score (FIRST), in which case SBBSLV
          // keeps them beside the variables of best score
          node->scores().clear();
          if( options.BCHVAR == Options::VIOL && !node->strongbranch()
           && minlpbnd.violation_scores( node->scores(), SBBSLV<T>::_P_root.data(), options.BCHVIOLSPLIT == Options::WIDTH ) ){
            std::set<unsigned> intsel;
            if( options.BCHVIOLINT != Options::ZERO ){
              std::set<unsigned> const& Xlin = minlpbnd.linear_variables();
              for( unsigned i=0; i<_var.size(); i++ )
                if( _vartyp[i] && !_varsel.count( i ) && ( options.BCHVIOLINT == Options::PROBEALL || Xlin.count( i ) ) )
                  intsel.insert( i );
            }
            if( options.BCHVIOLINT == Options::PROBE || options.BCHVIOLINT == Options::PROBEALL ){
              auto tCP = stats.start();
              minlpbnd.probing_scores( node->scores(), intsel, node->P().data(), _Pval.data(), &INC );
              _add_walltime_slvrel( stats.walltime( tCP ) );
            }
            for( unsigned i=0; i<_var.size(); i++ )
              if( options.BCHVIOLINT != Options::FIRST || !intsel.count( i ) ) node->scores().emplace( i, 0. );
          }
#ifdef CANON__MINLGO_DEBUG_SBB
          std::cout << "Relaxed bound: " << f << std::endl;
#endif
          status = SBBSLV<T>::NORMAL;
          break;
        case MIP::INFEASIBLE:
          f = _objscal * BASE_OPT::INF;
          status = SBBSLV<T>::INFEASIBLE;
          break;
        case MIP::TIMELIMIT:
        case MIP::UNBOUNDED:
        default:
          status = SBBSLV<T>::FAILURE;
          break;
      }
    }
    catch(...){
      status = SBBSLV<T>::FAILURE;
    }
  }

  // Feasibility test task: the point of the relaxation, with its objective value in f, which
  // SBBSLV compares with the incumbent
  else if( task == SBBSLV<T>::FEASTEST ){
    double fp = 0.;
    if( _relaxation_point( p.data(), _Pval.empty()? nullptr: _Pval.data(), fp, wctxloc, os ) ){
      f = fp;
      status = SBBSLV<T>::NORMAL;
    }
    else
      status = SBBSLV<T>::INFEASIBLE;
  }

  // Preprocessing / postprocessing: no-op here (constraint propagation is in MINLPBND)
  else if( task == SBBSLV<T>::PREPROC
        || task == SBBSLV<T>::POSTPROC )
    status = SBBSLV<T>::NORMAL;

  else
    status = SBBSLV<T>::FATAL;

  return status;
}

template <typename T>
inline int
MINLGO<T>::_optimize_pwr
( std::ostream& os )
{
  // Display presolve results
  _display_init( os );
  _display_add( _iter );
  std::ostringstream oflag;
  oflag << "P";
  if( !_incumbent.x.empty() ) oflag << "*";
  _display_add( oflag.str() );
  _display_add( _Zinc );
  _display_add( _Zrel );
  _display_time();
  _display_flush( os );

  // Iterative relaxation solution and refinement
  _Xbndi.resize( _var.size() ); // storing bounds for local NLP solver
  bool locfeas = false, updinc = false;
  unsigned nrelfail = 0; // consecutive relaxations reported infeasible despite the incumbent
  bool timeout = false;  // the relaxation stopped at the time limit
  for( ++_iter; ; ++_iter ){

    // Set-up and solve MIP relaxation; the best bound is kept, every relaxation bounding the
    // points of the current box, which holds those better than the incumbent
    double const Zprev = _Zrel;
    auto keep_best = [&](){ if( _objscal*Zprev > _objscal*_Zrel ) _Zrel = Zprev; };
    bool const cutinc = options.CUTINC && !_incumbent.x.empty();
    int flag = _solve_relax( _Xbnd.data(), _Pval.data(), cutinc? &_Zinc: nullptr,
                             options.INIINC && !_incumbent.x.empty()? _incumbent.x.data(): nullptr,
                             _iter>1? false: true, nullptr, os );
    // With an incumbent, the relaxation admits it -- the box and the cut on the objective were
    // derived from its value -- so an infeasible relaxation comes either from round-off near
    // convergence or from a failure of the MIP solver: solved again without the cut, the
    // relaxation gives the bound in the first case
    if( flag == MIP::INFEASIBLE && cutinc )
      flag = _solve_relax( _Xbnd.data(), _Pval.data(), nullptr,
                           options.INIINC? _incumbent.x.data(): nullptr, false, nullptr, os );
    // Still infeasible, with or without an incumbent: verified with the safe bounds SAFEALL, under
    // which the relaxation is solved with its integer variables relaxed and its infeasibility
    // proven; it otherwise gives a proven bound and a point, or is undecided (INFORUNBND) if the
    // MIP solver failed. A bound beyond the incumbent value by more than the convergence
    // tolerances is refuted by the incumbent, which the relaxation holds: it is verified likewise
    auto beyond_incumbent = [&](){
      return !_incumbent.x.empty() && _objscal*_Zrel > _objscal*_Zinc
          && std::fabs( _Zinc - _Zrel ) > options.CVATOL
          && std::fabs( _Zinc - _Zrel ) > 0.5 * options.CVRTOL * std::fabs( _Zinc + _Zrel );
    };
    bool verified = false;
    if( ( flag == MIP::INFEASIBLE
       || ( ( flag == MIP::OPTIMAL || flag == MIP::SUBOPTIMAL ) && beyond_incumbent() ) )
     && _MINLPBND.options.MIPSLV.SAFEBND != MIP::SAFEALL ){
      auto const SAFEBND = _MINLPBND.options.MIPSLV.SAFEBND;
      _MINLPBND.options.MIPSLV.SAFEBND = MIP::SAFEALL;
      flag = _solve_relax( _Xbnd.data(), _Pval.data(), nullptr,
                           options.INIINC && !_incumbent.x.empty()? _incumbent.x.data(): nullptr,
                           false, nullptr, os );
      _MINLPBND.options.MIPSLV.SAFEBND = SAFEBND;
      verified = true;
    }
    bool relfail = false;
    switch( flag ){
      case MIP::OPTIMAL:
      case MIP::SUBOPTIMAL:
        keep_best();
        break;
      case MIP::INFEASIBLE:
        // Without an incumbent the model is infeasible (proven)
        if( _incumbent.x.empty() ){
          _Zrel = _objscal * BASE_OPT::INF;
          return _finalize( STATUS::INFEASIBLE, os );
        }
        // With one, whose value tightened the bounds, no better point exists (infeasibility
        // proven, up to the feasibility tolerance of the incumbent) -- unless the relaxation of
        // the model in its declared box is also infeasible, then invalid
        if( !_relaxation_consistent( os ) )
          return _finalize( STATUS::FAILED, os );
        _Zrel = _Zinc;
        return _finalize( STATUS::SUCCESSFUL, os );
      case MIP::INFORUNBND:
        // The MIP solver reported the relaxation infeasible, or a bound beyond the incumbent, and
        // the solve of its LP relaxation does not settle it: the previous bound is kept and the
        // relaxation refined by bisection, up to three times in a row
        if( !verified ){
          _Zrel = Zprev;
          if( options.DISPLEVEL )
            os << "# WARNING: THE MIP SOLVER FAILS ON THE RELAXATION (INFEASIBLE OR UNBOUNDED)" << std::endl;
          return _finalize( STATUS::FAILED, os );
        }
        _Zrel = Zprev;
        if( ++nrelfail > 3 ){
          if( options.DISPLEVEL )
            os << "# WARNING: THE MIP SOLVER FAILS ON THE RELAXATION" << std::endl;
          return _finalize( STATUS::FAILED, os );
        }
        relfail = true;
        break;
      case MIP::UNBOUNDED:
        return _finalize( STATUS::UNBOUNDED, os );
      case MIP::TIMELIMIT:
        // the bound of the MIP solver at the time limit, and its best point, tested below as a
        // candidate incumbent
        keep_best();
        timeout = true;
        break;
      default:
        // any other status, e.g. a numerical failure of the MIP solver: the previous bound is kept
        _Zrel = Zprev;
        if( options.DISPLEVEL )
          os << "# WARNING: THE MIP SOLVER FAILS ON THE RELAXATION (UNDEFINED STATUS)" << std::endl;
        return _finalize( STATUS::FAILED, os );
    }
    if( !relfail ) nrelfail = 0;
/*
    // Retrieve MIP solution - use bound on objective, not incumbent!
    _Zrel = _MINLPBND.relax_solver()->get_objective_bound();
    for( unsigned i=0; i<_var.size(); i++ )
      _Xrel[i] = _MINLPBND.relax_solver()->get_variable( _var[i] );
#ifdef CANON__MINLGO_DEBUG
    std::cout << "_Zrel = " << _Zrel << std::endl;
    for( unsigned i=0; i<_var.size(); i++ )
      std::cout << "_Xrel[" << i << "] = " << _Xrel[i] << std::endl;
#endif
*/
    // The point of the relaxation, if feasible in the model, is a candidate incumbent; tested
    // with the absolute tolerance only, the relaxation being exact up to that of the MIP solver
    updinc = false;
    double Zrelpt = 0.;
    if( !relfail
     && _MINLPBND.relax_solver()->has_solution()
     && _relaxation_point( _Xrel.data(), _Pval.empty()? nullptr: _Pval.data(), Zrelpt, nullptr, os ) ){
      if( _objscal*Zrelpt < _objscal*_Zinc ){
        updinc = true;
        _Zinc  = Zrelpt;
        _incumbent.reset();
        _incumbent.stat = NLP::SUCCESSFUL;
        _incumbent.x    = _Xrel;
        _incumbent.f.assign( 1, Zrelpt );
        _incumbent.p    = _Pval;
      }
    }

    // At the time limit, no time is left for the local search: the search ends with the point of
    // the relaxation as incumbent if it is better -- which the MIP solver may have found where the
    // local searches did not -- and with the bound of the relaxation
    if( timeout )
      return _finalize( _converged()? STATUS::SUCCESSFUL: STATUS::INTERRUPTED, os );

    // Solve local NLP model (integer variable bounds fixed to relaxed solution if MIP)
    for( unsigned i=0; i<_var.size(); i++ ){
      if( _vartyp[i] ) _Xbndi[i] = std::round( _Xrel[i] );
      else             _Xbndi[i] = _Xbnd[i];
    }
    locfeas = relfail? false: _solve_local( _Xrel.data(), _Xbndi.data(), _Pval.data(), options.PWRMSLOC != 0,
                                            nullptr, os );

    // Update incumbent
    if( locfeas && _objscal*_Zinc > _objscal*(_solution.f[0]+_Zcor) ){
      updinc = true;
      _Zinc = _solution.f[0] + _Zcor;
      _incumbent = _solution;
    }

    // Local searches from the other solutions of the relaxation that the MIP solver kept
    // (MINLPBND.MIPSLV.POOLSIZE), with their integer variables fixed likewise, and from random
    // starting points too with PWRMSLOC < 0; a point equal to the point of the relaxation, or to
    // one searched from already, is passed over
    size_t const npool = relfail? 0: _MINLPBND.relax_solver()->solution_count();
    std::vector<std::vector<double>> Xdone( 1, _Xrel );
    std::vector<double> Xpool( _var.size() );
    for( size_t k=1; k<npool; ++k ){
      for( unsigned i=0; i<_var.size(); i++ )
        Xpool[i] = _MINLPBND.relax_solver()->get_variable( _var[i], k );
      if( std::find( Xdone.begin(), Xdone.end(), Xpool ) != Xdone.end() ) continue;
      Xdone.push_back( Xpool );
      for( unsigned i=0; i<_var.size(); i++ ){
        if( _vartyp[i] ) _Xbndi[i] = std::round( Xpool[i] );
        else             _Xbndi[i] = _Xbnd[i];
      }
      if( !_solve_local( Xpool.data(), _Xbndi.data(), _Pval.data(), options.PWRMSLOC < 0, nullptr, os ) ) continue;
      locfeas = true;
      if( _objscal*_Zinc > _objscal*(_solution.f[0]+_Zcor) ){
        updinc = true;
        _Zinc = _solution.f[0] + _Zcor;
        _incumbent = _solution;
      }
    }

    // Intermediate display
    _display_add( _iter );
    std::ostringstream oflag;
    if( _nred )    oflag << "R" << _nred;
    if( updinc )   oflag << "*";
    if( relfail )  oflag << "f";
    else if( !locfeas ) oflag << "i";
    _display_add( oflag.str() );
    _display_add( _Zinc );
    _display_add( _Zrel );
    _display_time();
    _display_flush( os );

    // Termination tests
    if( _converged() )
      break;
    if( _interrupted() )
      return _finalize( STATUS::INTERRUPTED, os );

    // Refine relaxation via additional breakpoints
    // with BKPTINC, a breakpoint at the incumbent at the first refinement and whenever it changes;
    // the search ends if no interval is left to divide
    if( !_MINLPBND.refine_polrelax( options.BKPTINC && ( updinc || _iter == 1 ) && !_incumbent.x.empty()?
                                    _incumbent.x.data(): nullptr ) )
      return _finalize( STATUS::INTERRUPTED, os );

    // Apply domain contraction
    // Do NOT test for infeasibility here, because contraction problem may
    // become infeasible due to round-off in LP solver
    // (its time is added to that of the MIP solver in _reduce_bounds)
    _reduce_bounds( _Xbnd.data(), _Pval.data(), !_incumbent.x.empty()? &_Zinc: nullptr, false, false, nullptr, os );
#ifdef CANON__MINLGO_DEBUG
    std::cout << "Reduced bounds: x" << _nred << std::endl;
    for( auto const& Xi : _Xbnd ) std::cout << " " << Xi;
    std::cout << std::endl;
    { int dum; std::cout << "PAUSED --"; std::cin >> dum; } 
#endif
  }

  // The loop is left on convergence
  return _finalize( _converged()? STATUS::SUCCESSFUL: STATUS::INTERRUPTED, os );
}

//! @brief Whether the point <a>Xval</a> of a relaxation is feasible in the model, integrality
//!        included, within the absolute tolerance options.FEASTOL only -- the relaxation is exact up
//!        to the tolerances of the MIP solver, and the relative test (MINLPSLV.NLPSLV.FEASREL) would
//!        accept points better than the optimum -- and its objective value in <a>f</a>
template <typename T>
inline bool
MINLGO<T>::_relaxation_point
( double const* Xval, double const* Pval, double& f, WorkerContext* wctx, std::ostream& os )
{
  if( !_is_integer_feasible( Xval, options.FEASTOL ) ) return false;
  auto& minlpslv = wctx? wctx->minlpslv: _MINLPSLV;
  auto& NLPOPT = minlpslv.local_solver().options;
  double const FEASREL = NLPOPT.FEASREL;
  NLPOPT.FEASREL = 0.;
  bool feas = false;
  try{ feas = _test_feasible( Xval, Pval, wctx, os ); }
  catch(...){ feas = false; }
  NLPOPT.FEASREL = FEASREL;
  if( !feas ) return false;
  try{ f = minlpslv.local_solver().cost_value( Xval, Pval ); }
  catch(...){ return false; }
  return std::isfinite( f );
}

template <typename T>
inline bool
MINLGO<T>::_test_feasible
( double const* Xini, double const* Pval, WorkerContext* wctx, std::ostream& os )
{
  auto tNLP = stats.start();
  auto& minlpslv = wctx? wctx->minlpslv: _MINLPSLV;
  auto& NLPSLV = minlpslv.local_solver();
  NLPSLV.restore_model();
  bool flag = NLPSLV.is_feasible( options.FEASTOL, Xini, Pval );
  _add_walltime_slvloc( stats.walltime( tNLP ) );
  return flag;
}

template <typename T>
inline bool
MINLGO<T>::_solve_local
( double const* Xini, T const* Xbnd, double const* Pval, bool const mstart, WorkerContext* wctx, std::ostream& os )
{
  auto tNLP = stats.start();
  auto& minlpslv = wctx? wctx->minlpslv: _MINLPSLV;
  auto& NLPSLV = minlpslv.local_solver();
  auto& solution = wctx? wctx->solution: _solution;
  double& Zcor = wctx? wctx->Zcor: _Zcor;

  NLPSLV.restore_model();

  // Local solve from provided initial point
  solution.reset();
  NLPSLV.options.TIMELIMIT = options.TIMELIMIT - stats.to_time( stats.walltime_all + stats.walltime( _tstart ) );
  if( NLPSLV.options.TIMELIMIT > 0 ){
    NLPSLV.solve( Xini, Xbnd, Pval );
    if( NLPSLV.is_feasible( options.FEASTOL ) )
      solution = NLPSLV.solution();
  }

  // Extra local solves from random starting points
  NLPSLV.options.TIMELIMIT = options.TIMELIMIT - stats.to_time( stats.walltime_all + stats.walltime( _tstart ) );
  bool dombnd = true;
  for( unsigned i=0; dombnd && i<_var.size(); i++ ){
    if( Op<T>::diam(Xbnd[i]) < BASE_OPT::INF/10 ) continue;
    dombnd = false;
  }
  if( mstart && dombnd && options.MINLPSLV.MSLOC > 1 && NLPSLV.options.TIMELIMIT > 0 ){
    NLPSLV.solve( options.MINLPSLV.MSLOC-1, Xbnd, Pval );
    if( NLPSLV.is_feasible( options.FEASTOL )
     && (solution.x.empty() || _objscal*NLPSLV.solution().f[0] < _objscal*solution.f[0]) )
      solution = NLPSLV.solution();
  }

  // Compute correction
  Zcor = 0.;
  if( !solution.x.empty() && options.CORRINC )
    Zcor = _correction( NLPSLV.cost_correction() );

  _add_walltime_slvloc( stats.walltime( tNLP ) );
  return !solution.x.empty();
}

template <typename T>
inline bool
MINLGO<T>::_export_relax
( T const* Xbnd, double const* Pval, double const* Zinc, double const* pinc, std::ostream& os )
{
  // Check GAMS export filename
  std::string extfile = std::filesystem::path(options.GAMSEXPORT).extension().string();
  if( extfile != ".gms" ) return false;

  // Call master MIP problem - do NOT reset bounds, otherwise reinitializing lifted variable bounds
  int flag = _MINLPBND.relax_model( Xbnd, Pval, Zinc, pinc, 0, false, _iter>1? false: true, options.GAMSEXPORT, os );
  //int flag = _MINLPBND.relax_model( _Xbnd.data(), _Pval.data(), options.CUTINC && !_incumbent.x.empty()? &_Zinc: nullptr,
  //                                  options.INIINC? _incumbent.x.data(): nullptr, 0, false, _iter>1? false: true,
  //                                  options.GAMSEXPORT, os );

  return( flag==MIP::OTHER? true: false );
}

template <typename T>
inline int
MINLGO<T>::_solve_relax
( T const* Xbnd, double const* Pval, double const* Zinc, double const* pinc, bool const reinit, WorkerContext* wctx, std::ostream& os )
{
  auto& minlpbnd = wctx? wctx->minlpbnd: _MINLPBND;

  // Update time limit
  minlpbnd.options.TIMELIMIT = options.TIMELIMIT - stats.to_time( stats.walltime_all + stats.walltime( _tstart ) );
  if( minlpbnd.options.TIMELIMIT <= 0 )
    return MIP::TIMELIMIT;

  // Solve master MIP problem - do NOT reset bounds, otherwise reinitializing lifted variable bounds
  auto tMIP = stats.start();
  int flag = minlpbnd.relax_model( Xbnd, Pval, Zinc, pinc, 0, false, reinit, "", os );
  _add_walltime_slvrel( stats.walltime( tMIP ) );

  // Bound of the relaxation, and its solution point if any (none at a time limit without incumbent)
  if( !wctx && ( flag == MIP::OPTIMAL
              || flag == MIP::SUBOPTIMAL
              || flag == MIP::TIMELIMIT ) ){
    _Zrel = minlpbnd.relax_solver()->get_objective_bound();
    for( unsigned i=0; minlpbnd.relax_solver()->has_solution() && i<_var.size(); i++ )
      _Xrel[i] = minlpbnd.relax_solver()->get_variable( _var[i] );
#ifdef CANON__MINLGO_DEBUG
    std::cout << "_Zrel = " << _Zrel << std::endl;
    for( unsigned i=0; i<_var.size(); i++ )
      std::cout << "_Xrel[" << i << "] = " << _Xrel[i] << std::endl;
#endif
  }

  return flag;
}

template <typename T>
inline int
MINLGO<T>::_reduce_bounds
( T* Xbnd, double const* Pval, double const* Zinc, bool const reset, bool const reinit, WorkerContext* wctx, std::ostream& os )
{
  auto& minlpbnd = wctx? wctx->minlpbnd: _MINLPBND;
  unsigned& nred = wctx? wctx->nred: _nred;

  // Update time limit
  minlpbnd.options.TIMELIMIT = options.TIMELIMIT - stats.to_time( stats.walltime_all + stats.walltime( _tstart ) );
  if( minlpbnd.options.TIMELIMIT <= 0 )
    return MIP::TIMELIMIT;

  // Solve master MIP problem - do NOT reset bounds, otherwise reinitializing lifted variable bounds
  auto tMIP = stats.start();
  int flag = minlpbnd.reduce_bounds( nred, Xbnd, Pval, Zinc, reset, reinit );
  _add_walltime_slvrel( stats.walltime( tMIP ) );

  return flag;
}

template <typename T>
inline bool
MINLGO<T>::_converged
()
const
{
  if( _incumbent.x.empty() )
    return false;
  if( _objscal*_Zrel >= _objscal*_Zinc
   || std::fabs( _Zinc - _Zrel ) <= options.CVATOL 
   || std::fabs( _Zinc - _Zrel ) <= 0.5 * options.CVRTOL * std::fabs( _Zinc + _Zrel ) )
    return true;
  return false;
}

template <typename T>
inline bool
MINLGO<T>::_interrupted
()
const
{
  if( stats.to_time( stats.walltime_all + stats.walltime( _tstart ) ) > options.TIMELIMIT
   || ( _maxiter() && _iter >= _maxiter() ) )
//   || ( _iter && _MINLPBND.problem_class() <= FFDep::Q ) )
    return true;
  return false;
}

template <typename T>
inline int
MINLGO<T>::_finalize
( STATUS const status, std::ostream& os )
{
  _status = status;
  stats.walltime_all += stats.walltime( _tstart );
  _display_final( stats.walltime_all, os );
  return _status;
}

template <typename T>
inline void
MINLGO<T>::_display_init
( std::ostream& os )
{
  _odisp.str("");
  if( options.DISPLEVEL < 1 ) return;
  _odisp << std::endl
         << "#  " << std::right
  	 << std::setw(_IPREC) << "ITERATION "
  	 << std::setw(_DPREC+8) << "INCUMBENT"
  	 << std::setw(_DPREC+8) << "BEST BOUND"
  	 << std::setw(8) << "TIME";
  _display_flush( os ); 
}

template <typename T>
inline void
MINLGO<T>::_display_final
( std::chrono::microseconds const& walltime,
  std::ostream& os )
{
  if( options.DISPLEVEL < 1 ) return;
  _odisp << std::endl << "#  TERMINATION AFTER " << (_iter?_iter-1:0) << " REFINEMENTS: "
         << std::fixed << std::setprecision(3) << walltime.count()*1e-6 << " SEC"
         << std::endl;

  // No feasible solution found
  if( _incumbent.x.empty() )
    _odisp << "#  NO FEASIBLE SOLUTION FOUND" << std::endl;

  // Feasible solution found
  else{
    // Incumbent
    _odisp << "#  INCUMBENT VALUE:" << std::scientific
           << std::setprecision(_DPREC) << std::setw(_DPREC+8) << _Zinc
           << std::endl;
    _odisp << "#  INCUMBENT POINT:";
    unsigned i(0);
    for( auto const& Xi : _incumbent.x ){
      if( i++ == _LDISP ){
        _odisp << std::endl << std::left << std::setw(19) << "#";
        i = 1;
      }
      _odisp << std::right << std::setw(_DPREC+8) << Xi;
    }
    _odisp << std::endl;
    _odisp << "#  OPTIMALITY GAP:   " << std::scientific << std::setprecision(2)
           << std::fabs( _Zinc - _Zrel ) << " (ABS)" << std::endl
           << "                     "
           << 2. * std::fabs( _Zinc - _Zrel )
                 / std::fabs( _Zinc + _Zrel ) << " (REL)"  << std::endl;
  }

  _display_flush( os );
}

template <typename T>
inline void
MINLGO<T>::_display_add
( const double dval )
{
  if( options.DISPLEVEL < 1 ) return;
  _odisp << std::right << std::scientific << std::setprecision(_DPREC)
         << std::setw(_DPREC+8) << dval;
}

template <typename T>
inline void
MINLGO<T>::_display_add
( const unsigned ival )
{
  if( options.DISPLEVEL < 1 ) return;
  _odisp << std::right << std::setw(_IPREC) << ival;
}

template <typename T>
inline void
MINLGO<T>::_display_add
( const std::string &sval )
{
  if( options.DISPLEVEL < 1 ) return;
  _odisp << std::right << std::setw(4) << sval;
}

template <typename T>
inline void
MINLGO<T>::_display_time
()
{
  if( options.DISPLEVEL < 1 ) return;
  _odisp << std::right << std::fixed << std::setprecision(0) << std::setw(7) 
         << stats.to_time( stats.walltime_all + stats.walltime( _tstart ) ) << "s";
}

template <typename T>
inline void
MINLGO<T>::_display_flush
( std::ostream &os )
{
  if( _odisp.str() == "" ) return;
  os << _odisp.str() << std::endl;
  _odisp.str("");
  return;
}

template <typename T>
inline std::unique_ptr<typename SBBSLV<T>::WorkerContextBase>
MINLGO<T>::make_worker_context
()
{
  return std::unique_ptr<typename SBBSLV<T>::WorkerContextBase>( new WorkerContext( *this ) );
}

template <typename T>
inline void
MINLGO<T>::_register_worker_context
( WorkerContext* wctx )
{
  std::lock_guard<std::mutex> lk( _workerctx_mtx );
  _workerctx_live.push_back( wctx );
}

template <typename T>
inline void
MINLGO<T>::_unregister_worker_context
( WorkerContext* wctx )
{
  std::lock_guard<std::mutex> lk( _workerctx_mtx );
  auto it = std::find( _workerctx_live.begin(), _workerctx_live.end(), wctx );
  if( it != _workerctx_live.end() ) _workerctx_live.erase( it );
}

template <typename T>
inline void
MINLGO<T>::_add_walltime_slvloc
( std::chrono::microseconds const& dt )
{
  std::lock_guard<std::mutex> lk( _stats_mtx );
  stats.walltime_slvloc += dt;
}

template <typename T>
inline void
MINLGO<T>::_add_walltime_slvrel
( std::chrono::microseconds const& dt )
{
  std::lock_guard<std::mutex> lk( _stats_mtx );
  stats.walltime_slvrel += dt;
}

template <typename T>
inline void
MINLGO<T>::_sanitize_worker_local_solver
( MINLPSLV<T>& minlpslv )
{
  // The worker copy is assumed to be a deep-copy of the already configured
  // master local solver.  Only enforce thread-local runtime settings here.
  minlpslv.options.DISPLEVEL        = 0;
  minlpslv.options.NLPSLV.DISPLEVEL = 0;
  minlpslv.options.NLPSLV.MAXTHREAD = 1;
  minlpslv.options.MIPSLV.DISPLEVEL = 0;
  minlpslv.options.MIPSLV.THREADS   = 1;
  minlpslv.options.SBBTHREADS       = 1;  // prevent worker from spawning its own sub-threads
}

template <typename T>
inline void
MINLGO<T>::_sanitize_worker_bounder
( MINLPBND<T>& minlpbnd )
{
  // The worker copy is assumed to be a deep-copy of the already configured
  // master relaxed bounder.  Only enforce thread-local runtime settings here.
  minlpbnd.options.DISPLEVEL        = 0;
  minlpbnd.options.MIPSLV.DISPLEVEL = 0;
  minlpbnd.options.MIPSLV.THREADS   = 1;
}

template <typename T>
inline void
MINLGO<T>::_set_options_sbbslv
()
{
  SBBSLV<T>::options.STOPPING_ABSTOL     = options.CVATOL;
  SBBSLV<T>::options.STOPPING_RELTOL     = options.CVRTOL;
  SBBSLV<T>::options.DISPLAY_LEVEL       = options.DISPLEVEL?2:0;
  SBBSLV<T>::options.DISPLAY_INTERVAL    = options.SBBDISPFREQ;
  SBBSLV<T>::options.MAX_NODES           = options.MAXITER;
  SBBSLV<T>::options.MAX_WALLTIME        = options.TIMELIMIT - stats.to_time( stats.walltime_all + stats.walltime( _tstart ) );
  SBBSLV<T>::options.MAX_THREADS         = options.SBBTHREADS;
  SBBSLV<T>::options.PARALLEL_LAZY_PRUNE = options.SBBLAZYPRUNE;
  SBBSLV<T>::options.BRANCHING_MIN_RELDIAM = options.SBBMINDIAM;
  SBBSLV<T>::options.STRONG_BRANCHING_MAXDEPTH = options.STGBCHDEPTH;
  SBBSLV<T>::options.STRONG_BRANCHING_MAXSIZE  = options.STGBCHVMAX;
  SBBSLV<T>::options.STRONG_BRANCHING_RELTOL   = options.STGBCHRTOL;
  SBBSLV<T>::options.STRONG_BRANCHING_ABSTOL   = options.STGBCHATOL;
  SBBSLV<T>::options.PSEUDOCOST_RELIABILITY     = options.BCHRELIAB;
  SBBSLV<T>::options.STRONG_BRANCHING_LOOKAHEAD = options.BCHLOOKAHEAD;
  SBBSLV<T>::options.STRONG_BRANCHING_SCORE     = ( options.BCHSCORE == Options::PRODUCT? SBBSLV<T>::Options::PRODUCT:
                                                                                         SBBSLV<T>::Options::WEIGHTED );
  SBBSLV<T>::options.BRANCHING_VARIABLE_CRITERION = ( options.BCHVAR == Options::RGABS? SBBSLV<T>::Options::RGABS:
                                                                                           SBBSLV<T>::Options::RGREL );
  SBBSLV<T>::options.SCORE_BRANCHING_USE     = ( options.BCHVAR == Options::VIOL );
  SBBSLV<T>::options.SCORE_BRANCHING_RELTOL  = options.BCHVIOLRTOL;
  SBBSLV<T>::options.SCORE_BRANCHING_ABSTOL  = 0.;
  SBBSLV<T>::options.SCORE_BRANCHING_MAXSIZE = 0;

  // Ipopt older than 3.14 cannot run MUMPS in several threads: one thread then
#ifdef CANON__USE_IPOPT
 #if !defined(IPOPT_VERSION_MAJOR) || !defined(IPOPT_VERSION_MINOR) || IPOPT_VERSION_MAJOR < 3 || ( IPOPT_VERSION_MAJOR == 3 && IPOPT_VERSION_MINOR < 14 )
  if( SBBSLV<T>::options.MAX_THREADS > 1
   && options.MINLPSLV.NLPSLV.SOLVER == NLP::IPOPT
   && NLPSLV_IPOPT::linear_solver( options.MINLPSLV.NLPSLV.IPOPT ) == NLPSLV_IPOPT::Options::MUMPS ){
    SBBSLV<T>::options.MAX_THREADS = 1;
    if( options.DISPLEVEL )
      std::cout << "# WARNING: SBBTHREADS SET TO 1 -- IPOPT BEFORE 3.14 CANNOT RUN MUMPS IN SEVERAL THREADS" << std::endl;
  }
 #endif
#endif
}

template <typename T>
inline
MINLGO<T>::Options::Options
( int const STRATEGY )
: _USROPT( "User-defined solver options" )
{
  _add_keys();
  reset( STRATEGY );
}

template <typename T>
inline
MINLGO<T>::Options::Options
( Options const& other )
: _USROPT( "User-defined solver options" )
{
  // The keys hold the addresses of the options they set: declared anew, not copied
  _add_keys();
  *this = other;
}

template <typename T>
inline void
MINLGO<T>::Options::reset
( int const STRATEGY_ )
{

  STRATEGY       = STRATEGY_;
  GAMSEXPORT     = "";
  PRESOLVE       = 1;
  CORRINC        = 1;
  INIINC         = 1;
  CUTINC         = 0;
  BKPTINC        = 0;
  PWRMSLOC       = 0;
  FEASTOL        = 1e-5;
  CVATOL         = 1e-5;
  CVRTOL         = 1e-3;
  TIMELIMIT      = 72e2;
  DISPLEVEL      = 1;
  PRETIMELIMIT   = 72e2;
  SBBTHREADS     = 1;
  SBBLAZYPRUNE   = 1;
  SBBDISPFREQ    = 5.;
  SBBMINDIAM     = 1e-8;
  STGBCHDEPTH    = 0;
  STGBCHVMAX     = 0;
  STGBCHDRMAX    = 1;
  STGBCHRTOL     = 1e-6;
  STGBCHATOL     = 1e-9;
  BCHRELIAB      = 0;
  BCHLOOKAHEAD   = 4;
  BCHSCORE       = WEIGHTED;
  BCHINT         = TIED;
  BCHVAR         = RGREL;
  BCHVIOLRTOL    = 1e-1;
  BCHVIOLSPLIT   = WIDTH;
  BCHVIOLINT     = FIRST;

  switch( STRATEGY ){
    default:
    case NCVX:
      REDUCE         = 0;
      REFORM         = 2;
      REDCUTS        = 0;
      MAXITER        = 1;
      break;
    case PWREF:
      REDUCE         = 0;
      REFORM         = 2;
      REDCUTS        = 1;
      MAXITER        = 10;
      BKPTINC        = 1;
      break;
    case FSBB:
      REDUCE         = 0;
      REFORM         = 0;
      REDCUTS        = 1;
      MAXITER        = 0;
      BCHVAR         = VIOL;
      break;
    case RSBB:
      REDUCE         = 2;
      REFORM         = 0;
      REDCUTS        = 0;
      MAXITER        = 0;
      break;
  }

  // Local solver: the common options of the NLP and MIP solvers, then those of each MIP solver
  MINLPSLV.reset();
  MINLPSLV.SBBTHREADS             = 1;  // local solver always runs serially
  MINLPSLV.MAXITER                = 10;
  MINLPSLV.CPMAX                  = 10;
  MINLPSLV.CPTHRES                = 0e0;
  MINLPSLV.MSLOC                  = 16;
  MINLPSLV.DISPLEVEL              = 1;
  MINLPSLV.NLPSLV.FEASTOL         = 1e-7;
  MINLPSLV.NLPSLV.FEASREL         = 1e-7;
  MINLPSLV.NLPSLV.OPTIMTOL        = 1e-5;
  MINLPSLV.NLPSLV.MAXITER         = 200;
  MINLPSLV.NLPSLV.DISPLEVEL       = 0;
  MINLPSLV.NLPSLV.MAXTHREAD       = 0;
  MINLPSLV.MIPSLV.MIPRELGAP       = 1e-3;
  MINLPSLV.MIPSLV.MIPABSGAP       = 1e-5;
  MINLPSLV.MIPSLV.DISPLEVEL       = 0;
  MINLPSLV.MIPSLV.OUTPUTFILE      = "";
  MINLPSLV.MIPSLV.THREADS         = 0;
#ifdef CANON__USE_GUROBI
  MINLPSLV.MIPSLV.GUROBI.PRESOLVE     = -1;
  MINLPSLV.MIPSLV.GUROBI.NUMERICFOCUS = 0;
  MINLPSLV.MIPSLV.GUROBI.MIPFOCUS     = 0;
  MINLPSLV.MIPSLV.GUROBI.LPWARMSTART  = 1;
  MINLPSLV.MIPSLV.GUROBI.HEURISTICS   = 5e-2;
  MINLPSLV.MIPSLV.GUROBI.QCPEQFACTOR  = 1;
  MINLPSLV.MIPSLV.GUROBI.SCALEFLAG    = -1;
#endif
#ifdef CANON__USE_CPLEX
  MINLPSLV.MIPSLV.CPLEX.PRESOLVE      = true;
  MINLPSLV.MIPSLV.CPLEX.NUMERICFOCUS  = false;
  MINLPSLV.MIPSLV.CPLEX.MIPFOCUS      = 0;
#endif

  // Bounders: the defaults of mc::MINLPBND for a complete search. Quadratic, nonlinear and
  // disjunctive terms are retained for the MIP solver with NCVX; variables are eliminated with RSBB
  bool const nonconvex = !( STRATEGY == PWREF || STRATEGY == FSBB || STRATEGY == RSBB );
  MINLPBND.reset_search( false, STRATEGY == RSBB, nonconvex );
  MINLPPRE.reset_search( true,  STRATEGY == RSBB );

  // Integer auxiliary variables for the polynomials in integer variables with NCVX, whose MIP solver
  // then linearises their products exactly (campaign Z, Gurobi: one more model solved, none lost)
  MINLPBND.AUXINT = ( STRATEGY == NCVX );

  // Local searches of PWREF from the solutions that the MIP solver keeps besides the best one
  // (campaign D, Gurobi: the optimum found on three more models, 10 s of local search over 52)
  MINLPBND.MIPSLV.POOLSIZE = ( STRATEGY == PWREF? 10: 1 );
}

template <typename T>
inline void
MINLGO<T>::Options::set_mip_solver
( typename MIP::SOLVER_TYPE const slv )
{
  typedef MIPSLV<Interval> MIPREF; // MIP solver of the reformulations (SElim, SQuadOpt, SRed)
  MINLPBND.MIPSLV.SOLVER = MINLPPRE.MIPSLV.SOLVER = MINLPSLV.MIPSLV.SOLVER = slv;
  for( auto* pOPT : { &MINLPBND, &MINLPPRE } )
    pOPT->SELIM.MIPSLV.SOLVER = pOPT->POLY.SQUAD.MIPSLV.SOLVER = pOPT->SCPOLY.SQUAD.MIPSLV.SOLVER
    = pOPT->SRED.MIPSLV.SOLVER = (MIPREF::SOLVER_TYPE)(int)slv;
}

template <typename T>
inline void
MINLGO<T>::Options::set_nlp_solver
( typename NLP::SOLVER_TYPE const slv )
{
  MINLPSLV.NLPSLV.SOLVER = slv;
}

template <typename T>
inline void
MINLGO<T>::Options::_add_mip_keys
( std::string const& pre, std::string const& where, typename MIP::Options& MIPOPT, MIPKeys& KEYS )
{
  auto key = [&]( char const* name ){ return pre + name; };
  auto txt = [&]( char const* what ){ return std::string( what ) + " " + where; };
  _USROPT.add_options()
    ( key("SOLVER").c_str(),        opt::value<std::string>(&KEYS.SOLVER),        txt("MIP solver (GUROBI, CPLEX, HIGHS)").c_str() )
    ( key("SAFEBND").c_str(),       opt::value<int>(&KEYS.SAFEBND),               txt("safe bounds (0: as reported by MIP solver; 1: proven LP bounds, backed-off MIP bounds; 2: proven bounds only)").c_str() )
    ( key("FEASTOL").c_str(),       opt::value<double>(&MIPOPT.FEASTOL),          txt("feasibility tolerance of MIP solver").c_str() )
    ( key("OPTIMTOL").c_str(),      opt::value<double>(&MIPOPT.OPTIMTOL),         txt("optimality tolerance of MIP solver").c_str() )
    ( key("RELGAP").c_str(),        opt::value<double>(&MIPOPT.MIPRELGAP),        txt("convergence relative tolerance of MIP solver").c_str() )
    ( key("ABSGAP").c_str(),        opt::value<double>(&MIPOPT.MIPABSGAP),        txt("convergence absolute tolerance of MIP solver").c_str() )
    ( key("DISPLEVEL").c_str(),     opt::value<int>(&MIPOPT.DISPLEVEL),           txt("display level of MIP solver").c_str() )
    ( key("OUTPUTFILE").c_str(),    opt::value<std::string>(&MIPOPT.OUTPUTFILE),  txt("output file for MIP model").c_str() )
    ( key("MAXTHREAD").c_str(),     opt::value<unsigned>(&MIPOPT.THREADS),        txt("number of threads used by MIP solver").c_str() )
    ( key("POOLSIZE").c_str(),      opt::value<unsigned>(&MIPOPT.POOLSIZE),       txt("number of solutions of a solve read from MIP solver, the best one first").c_str() )
    ( key("PRESOLVE").c_str(),      opt::value<int>(&KEYS.PRESOLVE),              txt("presolve level in MIP solver (GUROBI: -1 to 2; CPLEX, HIGHS: 0 or 1)").c_str() )
    ( key("WARMSTART").c_str(),     opt::value<int>(&KEYS.WARMSTART),             txt("use of warm start information for LP optimization").c_str() )
    ( key("FOCUS").c_str(),         opt::value<int>(&KEYS.FOCUS),                 txt("control strategy between finding feasible solutions and proving optimality (GUROBI, CPLEX)").c_str() )
    ( key("NUMERIC").c_str(),       opt::value<int>(&KEYS.NUMERIC),               txt("control of numerical issues by MIP solver (GUROBI: 0 to 3; CPLEX: 0 or 1)").c_str() )
    ( key("OBBT").c_str(),          opt::value<int>(&KEYS.OBBT),                  txt("OBBT level in MIP solver (GUROBI)").c_str() )
    ( key("HEURISTICS").c_str(),    opt::value<double>(&KEYS.HEURISTICS),         txt("fraction of time spent in MIP heuristics (GUROBI)").c_str() )
    ( key("QCPEQFACTOR").c_str(),   opt::value<bool>(&KEYS.QCPEQFACTOR),          txt("control of redundant constraints to describe a factored out quadratic term (GUROBI)").c_str() )
    ( key("SCALE").c_str(),         opt::value<int>(&KEYS.SCALE),                 txt("control of model scaling (GUROBI)").c_str() )
    ( key("FUNCNONLINEAR").c_str(), opt::value<int>(&KEYS.FUNCNONLINEAR),         txt("static or dynamic piecewise-linear approximation of nonlinear univariate terms (GUROBI)").c_str() )
    ( key("FUNCMAXVAL").c_str(),    opt::value<double>(&KEYS.FUNCMAXVAL),         txt("maximum allowed range in piecewise-linear approximation of nonlinear univariate terms (GUROBI)").c_str() )
    ( key("PWLRELGAP").c_str(),     opt::value<double>(&KEYS.PWLRELGAP),          txt("maximum relative error tolerance in piecewise-linear approximation of nonlinear univariate terms (GUROBI)").c_str() )
    ;
}

template <typename T>
inline void
MINLGO<T>::Options::_add_keys
()
{
  _USROPT.add_options()
    ( "STRATEGY",         opt::value<std::string>(&_STRATEGY),    "global search strategy (NCVX, PWREF, FSBB, RSBB): resets all options to the defaults of the strategy before the other keys are applied" )
    ( "MIPSOLVER",        opt::value<std::string>(&_MIPSOLVER),   "MIP solver (GUROBI, CPLEX, HIGHS) in all the places a MIP solver is used, unless set otherwise by MINLPBND.MIPSOLVER, MINLPBND.PREMIPSOLVER or MINLPSLV.MIPSOLVER" )
    ( "NLPSOLVER",        opt::value<std::string>(&_NLPSOLVER),   "NLP solver (SNOPT, IPOPT, SLSQP, TORCH) in all the places an NLP solver is used, unless set otherwise by MINLPSLV.NLPSOLVER" )
    ( "GAMSEXPORT",       opt::value<std::string>(&GAMSEXPORT),   "export GAMS model after preprocessing" )
    ( "PRESOLVE",         opt::value<int>(&PRESOLVE),             "level of preprocessing" )
    ( "REDUCE",           opt::value<int>(&REDUCE),               "level of reduced-space elimination (0: none; 1 or 2: bound propagation and elimination; with strategies NCVX and PWREF the gap of a model with eliminated variables may not close)" )
    ( "REFORM",           opt::value<int>(&REFORM),               "level of reformulation (-1: none; 0: rewritten without auxiliary variables; 1-4: lifting, with quadratisation at 2 and 4)" )
    ( "REDCUTS",          opt::value<int>(&REDCUTS),              "reduction constraints (0: none; k > 0: of order k; k < 0: of order |k|, with divisions)" )
    ( "CVATOL",           opt::value<double>(&CVATOL),            "convergence absolute tolerance" )
    ( "CVRTOL",           opt::value<double>(&CVRTOL),            "convergence relative tolerance" )
    ( "FEASTOL",          opt::value<double>(&FEASTOL),           "feasibility tolerance" )
    ( "CORRINC",          opt::value<bool>(&CORRINC),             "feasibility correction of incumbent using KKT multipliers" )
    ( "INIINC",           opt::value<bool>(&INIINC),              "initialize relaxation at current incumbent point" )
    ( "CUTINC",           opt::value<bool>(&CUTINC),              "add cut at current incumbent in relaxation" )
    ( "BKPTINC",          opt::value<bool>(&BKPTINC),             "add breakpoint at current incumbent in piecewise relaxation" )
    ( "PWRMSLOC",         opt::value<int>(&PWRMSLOC),             "PWREF: local searches from random starting points as well (0: none; >0: from the point of the relaxation; <0: from each solution of the relaxation searched from)" )
    ( "MAXITER",          opt::value<unsigned>(&MAXITER),         "maximal number of relaxations (NCVX, PWREF) or nodes (FSBB, RSBB); 0: no limit (taken as 1 with NCVX)" )
    ( "TIMELIMIT",        opt::value<double>(&TIMELIMIT),         "overall runtime limit" )
    ( "DISPLEVEL",        opt::value<int>(&DISPLEVEL),            "overall display level" )
    ( "PRETIMELIMIT",     opt::value<double>(&PRETIMELIMIT),      "runtime limit of preprocessing" )
    ( "SBBTHREADS",       opt::value<unsigned>(&SBBTHREADS),      "number of asynchronous worker threads in SBBSLV" )
    ( "SBBLAZYPRUNE",     opt::value<bool>(&SBBLAZYPRUNE),        "use lazy pruning in parallel SBBSLV" )
    ( "SBBDISPLAYINTERVAL", opt::value<double>(&SBBDISPFREQ),     "wall-clock interval for SBBSLV progress display" )
    ( "SBBMINDIAM",       opt::value<double>(&SBBMINDIAM),        "width of a continuous variable, relative to its range at the root, below which SBBSLV no longer branches on it" )
    ( "STGBCHDEPTH",      opt::value<unsigned>(&STGBCHDEPTH),     "depth below which SBBSLV selects the branching variable by strong branching, 0 for none" )
    ( "STGBCHVMAX",       opt::value<unsigned>(&STGBCHVMAX),      "maximal number of candidate variables in strong branching, 0 for all" )
    ( "STGBCHDRMAX",      opt::value<unsigned>(&STGBCHDRMAX),     "maximal rounds of bound tightening in the children bounded for strong branching" )
    ( "STGBCHRTOL",       opt::value<double>(&STGBCHRTOL),        "relative tolerance on the scores of strong branching" )
    ( "STGBCHATOL",       opt::value<double>(&STGBCHATOL),        "absolute tolerance on the scores of strong branching" )
    ( "BCHRELIAB",        opt::value<unsigned>(&BCHRELIAB),       "reliability of the pseudocosts in reliability branching, 0 for none" )
    ( "BCHLOOKAHEAD",     opt::value<unsigned>(&BCHLOOKAHEAD),    "candidates bounded in a row by reliability branching without improving the best score, 0 for no limit" )
    ( "BCHSCORE",         opt::value<std::string>(&_BCHSCORE),    "score of a branching variable in strong and reliability branching (WEIGHTED, PRODUCT)" )
    ( "BCHINT",           opt::value<std::string>(&_BCHINT),      "integer variables branched on in SBBSLV (ALL, TIED, NLIN)" )
    ( "BCHVAR",           opt::value<std::string>(&_BCHVAR),      "selection of the branching variable in SBBSLV (RGREL, RGABS, VIOL)" )
    ( "BCHVIOLRTOL",      opt::value<double>(&BCHVIOLRTOL),       "relative tolerance of the selection of the branching variable by violation" )
    ( "BCHVIOLSPLIT",     opt::value<std::string>(&_BCHVIOLSPLIT), "split of the violation of an operation among its variables (UNIFORM, WIDTH)" )
    ( "BCHVIOLINT",       opt::value<std::string>(&_BCHVIOLINT),  "integer variables in the selection by violation (ZERO, FIRST, PROBE, PROBEALL)" )
    ( "LOGFILE",          opt::value<std::string>(&_LOGFILENAME), "log file" )
//
    ( "MINLPBND.PREOBBTLIN",       opt::value<unsigned>(&MINLPPRE.OBBTLIN),              "optimization-based bounds tighteneting approach during presolve" )
    ( "MINLPBND.PREOBBTCONT",      opt::value<bool>(&MINLPPRE.OBBTCONT),                 "continuous relaxation for optimization-based bounds tighteneting during presolve" )
    ( "MINLPBND.PREOBBTMAX",       opt::value<unsigned>(&MINLPPRE.OBBTMAX),              "maximal number of optimization-based bounds tighteneting iterations during presolve" )
    ( "MINLPBND.PREOBBTTHRES",     opt::value<double>(&MINLPPRE.OBBTTHRES),              "threshold for optimization-based bounds tighteneting repeats during presolve" )
    ( "MINLPBND.PREOBBTBKOFF",     opt::value<double>(&MINLPPRE.OBBTBKOFF),              "backoff for optimization-based bounds tighteneting during presolve" )
    ( "MINLPBND.PREOBBTMIG",       opt::value<double>(&MINLPPRE.OBBTMIG),                "minimal variable range for optimization-based bounds tighteneting during presolve" )
//
    ( "MINLPBND.RELAXMETH",     opt::value<std::string>(&_RELAXMETH),                   "relaxation methods, separated by commas (DRL, DRLQ, SCDRL, SCQ)" )
    ( "MINLPBND.RETAINQUAD",    opt::value<bool>(&MINLPBND.POLIMG.ALLOW_QUAD),          "retain quadratic terms in MIP relaxation" )
    ( "MINLPBND.RETAINDISJ",    opt::value<bool>(&_MINLPBND_ALLOW_DISJ),                "retain disjunctive terms (abs,min,max) in MIP relaxation" )
    ( "MINLPBND.RETAINNLIN",    opt::value<unsigned>(&_MINLPBND_ALLOW_NLIN),            "retain nonlinear terms (sqrt,pow,exp,log,cos,sin,tan,tanh,...) in MIP relaxation" )
    ( "MINLPBND.BCHPRIM",       opt::value<unsigned>(&MINLPBND.BCHPRIM),                "Set higher branch priority to original variables" )
    ( "MINLPBND.OBBTLIN",       opt::value<unsigned>(&MINLPBND.OBBTLIN),                "optimization-based bounds tighteneting approach" )
    ( "MINLPBND.BKPTDELTA",     opt::value<double>(&MINLPBND.BKPTDELTA),                "breakpoints around the relaxation point at +/- width/BKPTDELTA of its interval (0: at the point only)" )
    ( "MINLPBND.BKPTVARS",      opt::value<int>(&MINLPBND.BKPTVARS),                    "variables given breakpoints (0: all image variables; 1: variables of the reformulated model; 2: original variables)" )
    ( "MINLPBND.OBBTCONT",      opt::value<bool>(&MINLPBND.OBBTCONT),                   "continuous relaxation for optimization-based bounds tighteneting" )
    ( "MINLPBND.OBBTMAX",       opt::value<unsigned>(&MINLPBND.OBBTMAX),                "maximal number of optimization-based bounds tighteneting iterations" )
    ( "MINLPBND.OBBTTHRES",     opt::value<double>(&MINLPBND.OBBTTHRES),                "threshold for optimization-based bounds tighteneting repeats" )
    ( "MINLPBND.OBBTBKOFF",     opt::value<double>(&MINLPBND.OBBTBKOFF),                "backoff for optimization-based bounds tighteneting" )
    ( "MINLPBND.OBBTMIG",       opt::value<double>(&MINLPBND.OBBTMIG),                  "minimal variable range for optimization-based bounds tighteneting" )
    ( "MINLPBND.CPMAX",         opt::value<unsigned>(&MINLPBND.CPMAX),                  "maximal number of constraint propagation iterations" )
    ( "MINLPBND.CPTHRES",       opt::value<double>(&MINLPBND.CPTHRES),                  "threshold for constraint propagation repeats" )
    ( "MINLPBND.NCOCUTS",       opt::value<bool>(&MINLPBND.NCOCUTS),                    "add cuts from the necessary conditions of optimality" )
    ( "MINLPBND.POLYORDER",     opt::value<int>(&MINLPBND.POLY.SQUAD.ORDER),            "polynomial functions: monomial processing order in the quadratisation" )
    ( "MINLPBND.POLYOPTIM",     opt::value<unsigned>(&_MINLPBND_POLYOPTIM),             "polynomial functions: monomial minimisation in the quadratisation (0: none; 1: within the basis of the greedy heuristic; 2: full)" )
    ( "MINLPBND.POLYREDUC",     opt::value<bool>(&MINLPBND.POLY.SQUAD.REDUC),           "polynomial functions: add redundant cuts within the quadratisation" )
    ( "MINLPBND.POLYPSDCUTS",   opt::value<unsigned>(&MINLPBND.POLY.PSDCUTS),           "polynomial functions: add PSD cuts within the quadratisation (0: none; 1: 2-by-2; 2: 3-by-3)" )
    ( "MINLPBND.POLYDCCUTS",    opt::value<unsigned>(&MINLPBND.POLY.DCCUTS),            "polynomial functions: cuts of the quadratic forms (0: products separately; 1: eigenvalue decomposition; 2: both)" )
    ( "MINLPBND.POLYDCTOL",     opt::value<double>(&MINLPBND.POLY.DCTOL),               "polynomial functions: relative tolerance below which an eigenvalue is neglected in the cuts from the eigenvalue decomposition" )
    ( "MINLPBND.POLYDCMAXRATIO", opt::value<double>(&MINLPBND.POLY.DCMAXRATIO),         "polynomial functions: maximal width of an eigen-term relative to its quadratic form for cuts from the eigenvalue decomposition" )
    ( "MINLPBND.SCPOLYBASIS",   opt::value<int>(&MINLPBND.SCPOLY.BASIS),                "Chebyshev models: basis of the monomials of SCDRL (0: monomial; 1: Chebyshev)" )
    ( "MINLPBND.SCPOLYSCALE",   opt::value<bool>(&MINLPBND.SCPOLY.SCALE),               "Chebyshev models: monomials of the monomial basis in the scaled variables (needed with that basis in this release)" )
    ( "MINLPBND.SCPOLYPRODUCT", opt::value<int>(&_MINLPBND_SCPOLYPRODUCT),              "Chebyshev models: products of three basis functions or more in SCDRL (0: chains of bilinear terms; 1: multilinear terms)" )
    ( "MINLPBND.SCPOLYQUADBASIS", opt::value<int>(&MINLPBND.SCPOLY.SQUAD.BASIS),        "Chebyshev models: basis of the quadratic forms of SCQ (0: monomial; 1: Chebyshev)" )
    ( "MINLPBND.SCPOLYORDER",   opt::value<int>(&MINLPBND.SCPOLY.SQUAD.ORDER),          "Chebyshev models: monomial processing order in the quadratisation" )
    ( "MINLPBND.SCPOLYREDUC",   opt::value<bool>(&MINLPBND.SCPOLY.SQUAD.REDUC),         "Chebyshev models: add redundant cuts within the quadratisation" )
    ( "MINLPBND.SCPOLYPSDCUTS", opt::value<unsigned>(&MINLPBND.SCPOLY.PSDCUTS),         "Chebyshev models: add PSD cuts within the quadratisation (0: none; 1: 2-by-2; 2: 3-by-3)" )
    ( "MINLPBND.SCPOLYDCCUTS",  opt::value<unsigned>(&MINLPBND.SCPOLY.DCCUTS),          "Chebyshev models: cuts of the quadratic forms (0: products separately; 1: eigenvalue decomposition; 2: both)" )
    ( "MINLPBND.SCPOLYDCTOL",   opt::value<double>(&MINLPBND.SCPOLY.DCTOL),             "Chebyshev models: relative tolerance below which an eigenvalue is neglected in the cuts from the eigenvalue decomposition" )
    ( "MINLPBND.SCPOLYDCMAXRATIO", opt::value<double>(&MINLPBND.SCPOLY.DCMAXRATIO),     "Chebyshev models: maximal width of an eigen-term relative to its quadratic form for cuts from the eigenvalue decomposition" )
    ( "MINLPBND.REDELIM",       opt::value<bool>(&MINLPBND.REDELIM),                    "linearize monomials exactly from the reduction constraints" )
    ( "MINLPBND.REDDIVCHK",     opt::value<bool>(&MINLPBND.REDDIVCHK),                  "exclude the variables whose range contains zero from the dividers in the reduction constraints" )
    ( "MINLPBND.AUXINT",        opt::value<bool>(&MINLPBND.AUXINT),                     "integer auxiliary variables of the reformulations where they stand for polynomials with integer coefficients in integer variables (on by default with NCVX)" )
    ( "MINLPBND.ELIMGSBND",     opt::value<bool>(&MINLPBND.ELIMGSBND),                  "bound the eliminated variables and check invertibility with interval Gauss-Seidel: eliminate only where the inverse is unique over the variable ranges" )
    ( "MINLPBND.ELIMLINPREF",   opt::value<bool>(&MINLPBND.ELIMLINPREF),                "prefer, among the eliminations of as many variables, the variables linear in the whole model and the linear constraints" )
    ( "MINLPBND.ELIMMAXDIAM",   opt::value<double>(&MINLPBND.ELIMMAXDIAM),              "widest range of a variable in the functions held by the reduced-space operation for an elimination to be made: none with a wider or unbounded range" )
    ( "MINLPBND.LINCTRSEP",     opt::value<bool>(&MINLPBND.LINCTRSEP),                  "separate linear constraints during relaxation" )
    ( "MINLPBND.AGGREGLQ",      opt::value<bool>(&MINLPBND.POLIMG.AGGREG_LQ),           "keep linear and quadratic expressions aggregated" )
    ( "MINLPBND.SANDWICHRTOL",  opt::value<double>(&MINLPBND.POLIMG.SANDWICH_RTOL),     "relative tolerance in outer-approximation of univariate terms" )
    ( "MINLPBND.SANDWICHMAX",   opt::value<unsigned>(&MINLPBND.POLIMG.SANDWICH_MAXCUT), "maximal number of cuts in outer-approximation of univariate terms" )
    ( "MINLPBND.SANDWICHBKPT",  opt::value<bool>(&MINLPBND.POLIMG.SANDWICH_ADDBKPT),    "add the cuts at breakpoints to those of the outer-approximation of univariate terms (default), instead of counting them in SANDWICHMAX" )
//
    ( "MINLPSLV.MAXITER",       opt::value<unsigned>(&MINLPSLV.MAXITER),              "maximal number of iterations by local MINLP solver" )
    ( "MINLPSLV.CPMAX",         opt::value<unsigned>(&MINLPSLV.CPMAX),                "maximum rounds of constraint propagation by local MINLP solver" )
    ( "MINLPSLV.CPTHRES",       opt::value<double>(&MINLPSLV.CPTHRES),                "threshold for constraint propagation repeats by local MINLP solver" )
    ( "MINLPSLV.MSLOC",         opt::value<unsigned>(&MINLPSLV.MSLOC),                "multistart local search repeats by local MINLP solver" )
    ( "MINLPSLV.DISPLEVEL",     opt::value<int>(&MINLPSLV.DISPLEVEL),                 "display level of local MINLP solver" )
    ( "MINLPSLV.NLPSOLVER",     opt::value<std::string>(&_NLPSOLVERSLV),              "local NLP solver (SNOPT, IPOPT, SLSQP, TORCH)" )
    ( "MINLPSLV.NLPFEASTOL",    opt::value<double>(&MINLPSLV.NLPSLV.FEASTOL),         "feasibility tolerance of local NLP solver" )
    ( "MINLPSLV.NLPFEASREL",    opt::value<double>(&MINLPSLV.NLPSLV.FEASREL),         "relative feasibility tolerance, scaled by the size of the terms, with which a local solution is also accepted" )
    ( "MINLPSLV.NLPOPTIMTOL",   opt::value<double>(&MINLPSLV.NLPSLV.OPTIMTOL),        "optimality tolerance of local NLP solver" )
    ( "MINLPSLV.NLPMAXITER",    opt::value<int>(&MINLPSLV.NLPSLV.MAXITER),            "maximal number of iterations of local NLP solver" )
    ( "MINLPSLV.NLPDISPLEVEL",  opt::value<int>(&MINLPSLV.NLPSLV.DISPLEVEL),          "display level of local NLP solver" )
    ( "MINLPSLV.NLPMAXTHREAD",  opt::value<unsigned>(&MINLPSLV.NLPSLV.MAXTHREAD),     "set number of threads used by local NLP solver" )
    ;

  // Keys of the three MIP solvers: the same keys with three prefixes
  _add_mip_keys( "MINLPBND.PREMIP", "during presolve",        MINLPPRE.MIPSLV, _KEYPRE );
  _add_mip_keys( "MINLPBND.MIP",    "in relaxations",         MINLPBND.MIPSLV, _KEYBND );
  _add_mip_keys( "MINLPSLV.MIP",    "in local MINLP solver",  MINLPSLV.MIPSLV, _KEYSLV );
}

template <typename T>
inline typename MINLGO<T>::Options&
MINLGO<T>::Options::operator=
( Options const& other )
{
  STRATEGY         = other.STRATEGY;
  GAMSEXPORT       = other.GAMSEXPORT;
  PRESOLVE         = other.PRESOLVE;
  REDUCE           = other.REDUCE;
  REFORM           = other.REFORM;
  REDCUTS          = other.REDCUTS;
  CORRINC          = other.CORRINC;
  INIINC           = other.INIINC;
  CUTINC           = other.CUTINC;
  BKPTINC          = other.BKPTINC;
  PWRMSLOC         = other.PWRMSLOC;
  FEASTOL          = other.FEASTOL;
  CVATOL           = other.CVATOL;
  CVRTOL           = other.CVRTOL;
  MAXITER          = other.MAXITER;
  TIMELIMIT        = other.TIMELIMIT;
  DISPLEVEL        = other.DISPLEVEL;
  PRETIMELIMIT     = other.PRETIMELIMIT;
  SBBTHREADS       = other.SBBTHREADS;
  SBBLAZYPRUNE     = other.SBBLAZYPRUNE;
  SBBDISPFREQ      = other.SBBDISPFREQ;
  SBBMINDIAM       = other.SBBMINDIAM;
  STGBCHDEPTH      = other.STGBCHDEPTH;
  STGBCHVMAX       = other.STGBCHVMAX;
  STGBCHDRMAX      = other.STGBCHDRMAX;
  STGBCHRTOL       = other.STGBCHRTOL;
  STGBCHATOL       = other.STGBCHATOL;
  BCHRELIAB        = other.BCHRELIAB;
  BCHLOOKAHEAD     = other.BCHLOOKAHEAD;
  BCHSCORE         = other.BCHSCORE;
  BCHINT           = other.BCHINT;
  BCHVAR           = other.BCHVAR;
  BCHVIOLRTOL      = other.BCHVIOLRTOL;
  BCHVIOLSPLIT     = other.BCHVIOLSPLIT;
  BCHVIOLINT       = other.BCHVIOLINT;
  MINLPSLV         = other.MINLPSLV;
  MINLPBND         = other.MINLPBND;
  MINLPPRE         = other.MINLPPRE;
  _LOGFILENAME     = other._LOGFILENAME;
  return *this;
}

template <typename T>
inline bool
MINLGO<T>::Options::_get_mip_solver
( std::string const& name, typename MIP::SOLVER_TYPE& slv )
{
  for( int s = MIP::GUROBI; s <= MIP::HIGHS; ++s ){
    if( _upper( name ) != MIP::name( (typename MIP::SOLVER_TYPE)s ) ) continue;
    slv = (typename MIP::SOLVER_TYPE)s;
    return true;
  }
  return false;
}

template <typename T>
inline bool
MINLGO<T>::Options::_get_nlp_solver
( std::string const& name, typename NLP::SOLVER_TYPE& slv )
{
  for( int s = NLP::SNOPT; s <= NLP::TORCH; ++s ){
    if( _upper( name ) != NLP::name( (typename NLP::SOLVER_TYPE)s ) ) continue;
    slv = (typename NLP::SOLVER_TYPE)s;
    return true;
  }
  return false;
}

template <typename T>
inline int
MINLGO<T>::Options::_get_strategy
( opt::variables_map const& map, std::ostream& os )
const
{
  if( !map.count( "STRATEGY" ) ) return -1;
  std::string const strategy = _upper( map["STRATEGY"].as<std::string>() );
  for( int s = NCVX; s <= RSBB; ++s )
    if( strategy == name( s ) ) return s;
  os << "# Error: unknown global search strategy " << strategy << std::endl;
  return -2;
}

template <typename T>
inline bool
MINLGO<T>::Options::read
( std::string const& optionfilename, std::ofstream& logfile, std::ostream& os,
  opt::variables_map* over )
{
  if( !read( optionfilename, os, over ) ) return false;

  if( !_LOGFILENAME.empty() ){
    if( logfile.is_open() ) logfile.close();
    logfile.open( _LOGFILENAME, std::ofstream::out | std::ofstream::app );
  }
  return true;
}

template <typename T>
inline bool
MINLGO<T>::Options::read
( std::string const& optionfilename, std::ostream& os, opt::variables_map* over )
{
  std::ifstream optionfile( optionfilename.c_str() );
  if( optionfile.fail() )
  {
    os << "# Error: cannot open option file " << optionfilename << std::endl;
    return false;
  }

  // A new map for every file: a map does not overwrite the values it already holds
  opt::variables_map map;
  try{
    opt::store( opt::parse_config_file<char>( optionfile, _USROPT ), map );

    // Strategy first, since it resets the other options -- from over, else from the file
    int strategy = over? _get_strategy( *over, os ): -1;
    if( strategy == -1 ) strategy = _get_strategy( map, os );
    if( strategy == -2 ) return false;
    if( strategy >=  0 ) reset( strategy );

    opt::notify( map );
    if( !_set_keys( map, os ) ) return false;
    if( !over ) return true;
    opt::notify( *over );
    return _set_keys( *over, os );
  }
  catch( opt::error const& e ){
    os << "# Error: " << e.what() << std::endl;
    return false;
  }
}

template <typename T>
inline bool
MINLGO<T>::Options::set
( opt::variables_map& map, std::ostream& os )
{
  try{
    int const strategy = _get_strategy( map, os );
    if( strategy == -2 ) return false;
    if( strategy >=  0 ) reset( strategy );
    opt::notify( map );
    return _set_keys( map, os );
  }
  catch( opt::error const& e ){
    os << "# Error: " << e.what() << std::endl;
    return false;
  }
}

template <typename T>
inline bool
MINLGO<T>::Options::_set_mip_keys
( std::string const& pre, opt::variables_map const& map, typename MIP::Options& MIPOPT,
  MIPKeys const& KEYS, std::ostream& os )
{
  auto has = [&]( char const* name ){ return map.count( pre + name ) > 0; };

  if( has("SOLVER") && !_get_mip_solver( KEYS.SOLVER, MIPOPT.SOLVER ) ){
    os << "# Error: unknown MIP solver " << KEYS.SOLVER << " for key " << pre << "SOLVER" << std::endl;
    return false;
  }
  if( has("SAFEBND") ){
    if( KEYS.SAFEBND < MIP::NOSAFE || KEYS.SAFEBND > MIP::SAFEALL ){
      os << "# Error: invalid value " << KEYS.SAFEBND << " for key " << pre << "SAFEBND" << std::endl;
      return false;
    }
    MIPOPT.SAFEBND = (typename MIP::SAFE_TYPE)KEYS.SAFEBND;
  }

  // Options of each solver compiled in: a key is ignored by a solver without the option
#ifdef CANON__USE_GUROBI
  if( has("PRESOLVE")      ) MIPOPT.GUROBI.PRESOLVE      = KEYS.PRESOLVE;
  if( has("WARMSTART")     ) MIPOPT.GUROBI.LPWARMSTART   = KEYS.WARMSTART;
  if( has("FOCUS")         ) MIPOPT.GUROBI.MIPFOCUS      = KEYS.FOCUS;
  if( has("NUMERIC")       ) MIPOPT.GUROBI.NUMERICFOCUS  = KEYS.NUMERIC;
  if( has("OBBT")          ) MIPOPT.GUROBI.OBBT          = KEYS.OBBT;
  if( has("HEURISTICS")    ) MIPOPT.GUROBI.HEURISTICS    = KEYS.HEURISTICS;
  if( has("QCPEQFACTOR")   ) MIPOPT.GUROBI.QCPEQFACTOR   = KEYS.QCPEQFACTOR;
  if( has("SCALE")         ) MIPOPT.GUROBI.SCALEFLAG     = KEYS.SCALE;
  if( has("FUNCNONLINEAR") ) MIPOPT.GUROBI.FUNCNONLINEAR = KEYS.FUNCNONLINEAR;
  if( has("FUNCMAXVAL")    ) MIPOPT.GUROBI.FUNCMAXVAL    = KEYS.FUNCMAXVAL;
  if( has("PWLRELGAP")     ) MIPOPT.GUROBI.PWLRELGAP     = KEYS.PWLRELGAP;
#endif
#ifdef CANON__USE_CPLEX
  if( has("PRESOLVE")      ) MIPOPT.CPLEX.PRESOLVE       = ( KEYS.PRESOLVE != 0 );
  if( has("WARMSTART")     ) MIPOPT.CPLEX.LPWARMSTART    = KEYS.WARMSTART;
  if( has("FOCUS")         ) MIPOPT.CPLEX.MIPFOCUS       = KEYS.FOCUS;
  if( has("NUMERIC")       ) MIPOPT.CPLEX.NUMERICFOCUS   = ( KEYS.NUMERIC != 0 );
#endif
#ifdef CANON__USE_HIGHS
  if( has("PRESOLVE")      ) MIPOPT.HIGHS.PRESOLVE       = ( KEYS.PRESOLVE != 0 );
  if( has("WARMSTART")     ) MIPOPT.HIGHS.LPWARMSTART    = ( KEYS.WARMSTART != 0 );
#endif
  return true;
}

template <typename T>
inline bool
MINLGO<T>::Options::_set_keys
( opt::variables_map const& map, std::ostream& os )
{
  // MIP solver in all places first, then in each place
  if( map.count( "MIPSOLVER" ) ){
    typename MIP::SOLVER_TYPE slv;
    if( !_get_mip_solver( _MIPSOLVER, slv ) ){
      os << "# Error: unknown MIP solver " << _MIPSOLVER << " for key MIPSOLVER" << std::endl;
      return false;
    }
    set_mip_solver( slv );
  }
  if( !_set_mip_keys( "MINLPBND.PREMIP", map, MINLPPRE.MIPSLV, _KEYPRE, os )
   || !_set_mip_keys( "MINLPBND.MIP",    map, MINLPBND.MIPSLV, _KEYBND, os )
   || !_set_mip_keys( "MINLPSLV.MIP",    map, MINLPSLV.MIPSLV, _KEYSLV, os ) )
    return false;

  // NLP solver in all places first, then in the local search
  if( map.count( "NLPSOLVER" ) ){
    typename NLP::SOLVER_TYPE slv;
    if( !_get_nlp_solver( _NLPSOLVER, slv ) ){
      os << "# Error: unknown NLP solver " << _NLPSOLVER << " for key NLPSOLVER" << std::endl;
      return false;
    }
    set_nlp_solver( slv );
  }
  if( map.count( "MINLPSLV.NLPSOLVER" ) && !_get_nlp_solver( _NLPSOLVERSLV, MINLPSLV.NLPSLV.SOLVER ) ){
    os << "# Error: unknown NLP solver " << _NLPSOLVERSLV << " for key MINLPSLV.NLPSOLVER" << std::endl;
    return false;
  }

  // Log file of the solvers that have one
  if( map.count( "LOGFILE" ) ){
#ifdef CANON__USE_GUROBI
    MINLPBND.MIPSLV.GUROBI.LOGFILE = _LOGFILENAME;
#endif
#ifdef CANON__USE_CPLEX
    MINLPBND.MIPSLV.CPLEX.LOGFILE  = _LOGFILENAME;
#endif
#ifdef CANON__USE_SNOPT
    MINLPSLV.NLPSLV.SNOPT.LOGFILE  = _LOGFILENAME;
#endif
  }

  // as MINLPBND::reformulate_model sets them for the search, whether REDCUTS is read or set in the code
  if( map.count( "REDCUTS" ) ){
    MINLPBND.SRED.ORDER = (REDCUTS>=0? REDCUTS: -REDCUTS);
    MINLPBND.SRED.NODIV = (REDCUTS>=0? 1: 0 );
  }

  if( map.count( "BCHINT" ) ){
    std::string const val = _upper( _BCHINT );
    if(      val == "ALL"  ) BCHINT = ALL;
    else if( val == "TIED" ) BCHINT = TIED;
    else if( val == "NLIN" ) BCHINT = NLIN;
    else{
      os << "# Error: unknown selection " << _BCHINT << " for key BCHINT" << std::endl;
      return false;
    }
  }

  if( map.count( "BCHVAR" ) ){
    std::string const val = _upper( _BCHVAR );
    if(      val == "RGREL" ) BCHVAR = RGREL;
    else if( val == "RGABS" ) BCHVAR = RGABS;
    else if( val == "VIOL"  ) BCHVAR = VIOL;
    else{
      os << "# Error: unknown selection " << _BCHVAR << " for key BCHVAR" << std::endl;
      return false;
    }
  }

  if( map.count( "BCHVIOLSPLIT" ) ){
    std::string const val = _upper( _BCHVIOLSPLIT );
    if(      val == "UNIFORM" ) BCHVIOLSPLIT = UNIFORM;
    else if( val == "WIDTH"   ) BCHVIOLSPLIT = WIDTH;
    else{
      os << "# Error: unknown split " << _BCHVIOLSPLIT << " for key BCHVIOLSPLIT" << std::endl;
      return false;
    }
  }

  if( map.count( "BCHVIOLINT" ) ){
    std::string const val = _upper( _BCHVIOLINT );
    if(      val == "ZERO"     ) BCHVIOLINT = ZERO;
    else if( val == "FIRST"    ) BCHVIOLINT = FIRST;
    else if( val == "PROBE"    ) BCHVIOLINT = PROBE;
    else if( val == "PROBEALL" ) BCHVIOLINT = PROBEALL;
    else{
      os << "# Error: unknown rule " << _BCHVIOLINT << " for key BCHVIOLINT" << std::endl;
      return false;
    }
  }

  if( map.count( "BCHSCORE" ) ){
    std::string const val = _upper( _BCHSCORE );
    if(      val == "WEIGHTED" ) BCHSCORE = WEIGHTED;
    else if( val == "PRODUCT"  ) BCHSCORE = PRODUCT;
    else{
      os << "# Error: unknown score " << _BCHSCORE << " for key BCHSCORE" << std::endl;
      return false;
    }
  }

  if( map.count( "MINLPBND.BKPTVARS" ) && ( MINLPBND.BKPTVARS < MINLPBND.ALLVARS || MINLPBND.BKPTVARS > MINLPBND.ORIGVARS ) ){
    os << "# Error: invalid value " << MINLPBND.BKPTVARS << " for key MINLPBND.BKPTVARS" << std::endl;
    return false;
  }

  if( map.count( "MINLPBND.RELAXMETH" ) ){
    MINLPBND.RELAXMETH.clear();
    std::istringstream is( _RELAXMETH );
    for( std::string meth; std::getline( is, meth, ',' ); ){
      meth.erase( std::remove_if( meth.begin(), meth.end(), []( unsigned char c ){ return std::isspace( c ); } ), meth.end() );
      meth = _upper( meth );
      if(      meth == "DRL"   ) MINLPBND.RELAXMETH.insert( MINLPBND.DRL );
      else if( meth == "DRLQ"  ) MINLPBND.RELAXMETH.insert( MINLPBND.DRLQ );
      else if( meth == "SCDRL" ) MINLPBND.RELAXMETH.insert( MINLPBND.SCDRL );
      else if( meth == "SCQ"   ) MINLPBND.RELAXMETH.insert( MINLPBND.SCQ );
      else if( !meth.empty() ){
        os << "# Error: unknown relaxation method " << meth << " for key MINLPBND.RELAXMETH" << std::endl;
        return false;
      }
    }
  }

  if( map.count( "MINLPBND.RETAINDISJ" ) ){
    MINLPBND.POLIMG.ALLOW_DISJ.clear();
    if( _MINLPBND_ALLOW_DISJ )
      MINLPBND.POLIMG.ALLOW_DISJ.insert( {FFOp::FABS, FFOp::FSTEP, FFOp::MINF, FFOp::MAXF} );
  }

  if( map.count( "MINLPBND.RETAINNLIN" ) ){
    MINLPBND.POLIMG.ALLOW_NLIN.clear();
    switch( _MINLPBND_ALLOW_NLIN ){
      case 2: MINLPBND.POLIMG.ALLOW_NLIN.insert( {FFOp::FABS, FFOp::FSTEP, FFOp::MINF, FFOp::MAXF} ); // no break
      case 1: MINLPBND.POLIMG.ALLOW_NLIN.insert( {FFOp::IPOW, FFOp::DPOW, FFOp::CHEB, FFOp::SQRT, FFOp::EXP,  FFOp::LOG,
                                                  FFOp::COS,  FFOp::SIN,  FFOp::TAN,  FFOp::ACOS, FFOp::ASIN, FFOp::ATAN, 
                                                  FFOp::TANH} ); // no break
      default: break;
    }
  }

  if( map.count( "MINLPBND.POLYOPTIM" ) )
    switch( _MINLPBND_POLYOPTIM ){
      case 2:  MINLPBND.POLY.SQUADOPTIM = 1; MINLPBND.POLY.SQUAD.MIPFIXEDBASIS = 0; break;
      case 1:  MINLPBND.POLY.SQUADOPTIM = 1; MINLPBND.POLY.SQUAD.MIPFIXEDBASIS = 1; break;
      default: MINLPBND.POLY.SQUADOPTIM = 0; break;
    }

  if( map.count( "MINLPBND.SCPOLYPRODUCT" ) )
    MINLPBND.SCPOLY.PRODUCT = ( _MINLPBND_SCPOLYPRODUCT? MINLPBND.SCPOLY.MULTILINEAR: MINLPBND.SCPOLY.BILINEAR );

  // Keys of the bounder that also apply during presolve
  if( map.count( "MINLPBND.CPMAX"        ) ) MINLPPRE.CPMAX                  = MINLPBND.CPMAX;
  if( map.count( "MINLPBND.CPTHRES"      ) ) MINLPPRE.CPTHRES                = MINLPBND.CPTHRES;
  if( map.count( "MINLPBND.NCOCUTS"      ) ) MINLPPRE.NCOCUTS                = MINLPBND.NCOCUTS;
  if( map.count( "MINLPBND.LINCTRSEP"    ) ) MINLPPRE.LINCTRSEP              = MINLPBND.LINCTRSEP;
  if( map.count( "MINLPBND.AGGREGLQ"     ) ) MINLPPRE.POLIMG.AGGREG_LQ       = MINLPBND.POLIMG.AGGREG_LQ;
  if( map.count( "MINLPBND.SANDWICHRTOL" ) ) MINLPPRE.POLIMG.SANDWICH_RTOL   = MINLPBND.POLIMG.SANDWICH_RTOL;
  if( map.count( "MINLPBND.SANDWICHMAX"  ) ) MINLPPRE.POLIMG.SANDWICH_MAXCUT = MINLPBND.POLIMG.SANDWICH_MAXCUT;
  if( map.count( "MINLPBND.SANDWICHBKPT" ) ) MINLPPRE.POLIMG.SANDWICH_ADDBKPT = MINLPBND.POLIMG.SANDWICH_ADDBKPT;

  return true;
}

template <typename T>
inline void
MINLGO<T>::Options::display
( std::ostream&os ) const
{
  // Display MINLGO Options
  os << std::left;
  os << std::setw(60) << "  GLOBAL SEARCH STRATEGY"
     << name( STRATEGY ) << std::endl;
  os << std::setw(60) << "  MIP SOLVER (RELAXATIONS / PRESOLVE / LOCAL SEARCH)"
     << MIP::name( MINLPBND.MIPSLV.SOLVER ) << " / " << MIP::name( MINLPPRE.MIPSLV.SOLVER )
     << " / " << MIP::name( MINLPSLV.MIPSLV.SOLVER ) << std::endl;
  os << std::setw(60) << "  NLP SOLVER (LOCAL SEARCH)"
     << NLP::name( MINLPSLV.NLPSLV.SOLVER ) << std::endl;
  os << std::setw(60) << "  GAMS MODEL EXPORT FILE"
     << (GAMSEXPORT.empty()? "-": GAMSEXPORT) << std::endl;
  os << std::setw(60) << "  CONVERGENCE ABSOLUTE TOLERANCE"
     << std::scientific << std::setprecision(1)
     << CVATOL << std::endl;
  os << std::setw(60) << "  CONVERGENCE RELATIVE TOLERANCE"
     << std::scientific << std::setprecision(1)
     << CVRTOL << std::endl;
  os << std::setw(60) << "  FEASIBILITY TOLERANCE"
     << std::scientific << std::setprecision(1)
     << FEASTOL << std::endl;
  os << std::setw(60) << "  FEASIBILITY CORRECTION"
     << (CORRINC?'Y':'N') << std::endl;
  os << std::setw(60) << "  PRESOLVE LEVEL"
     << PRESOLVE << std::endl;
  os << std::setw(60) << "  PRESOLVE TIME LIMIT (SEC)"
     << std::scientific << std::setprecision(1)
     << PRETIMELIMIT << std::endl;
  os << std::setw(60) << "  REDUCTION LEVEL"
     << REDUCE << std::endl;
  os << std::setw(60) << "  REFORMULATION LEVEL"
     << REFORM << std::endl;
  os << std::setw(60) << "  REDUNDANT CUTS"
     << REDCUTS << std::endl;
  os << std::setw(60) << "  INCUMBENT INITALIZATION"
     << (INIINC?'Y':'N') << std::endl;
  os << std::setw(60) << "  INCUMBENT CUT"
     << (CUTINC?'Y':'N') << std::endl;
  os << std::setw(60) << "  INCUMBENT BREAKPOINT"
     << (BKPTINC?'Y':'N') << std::endl;
  os << std::setw(60) << "  MULTISTART LOCAL SEARCH AFTER EACH RELAXATION"
     << (PWRMSLOC>0? "RELAXATION POINT": PWRMSLOC<0? "EACH SOLUTION OF RELAXATION": "N") << std::endl;
  os << std::setw(60) << "  MAXIMAL ITERATIONS"
     << MAXITER << std::endl;
  os << std::setw(60) << "  TIME LIMIT (SEC)"
     << std::scientific << std::setprecision(1)
     << TIMELIMIT << std::endl;
  os << std::setw(60) << "  SBBSLV WORKER THREADS"
     << SBBTHREADS << std::endl;
  os << std::setw(60) << "  SBBSLV LAZY PRUNING"
     << (SBBLAZYPRUNE?'Y':'N') << std::endl;
  os << std::setw(60) << "  SBBSLV DISPLAY INTERVAL (SEC)"
     << std::scientific << std::setprecision(1)
     << SBBDISPFREQ << std::endl;
  os << std::setw(60) << "  SBBSLV MINIMUM RELATIVE WIDTH OF A BRANCHING VARIABLE"
     << std::scientific << std::setprecision(1)
     << SBBMINDIAM << std::endl;
  os << std::setw(60) << "  SBBSLV INTEGER VARIABLES BRANCHED ON"
     << ( BCHINT == ALL? "ALL": BCHINT == NLIN? "NLIN": "TIED" ) << std::endl;
  os << std::setw(60) << "  SBBSLV SELECTION OF THE BRANCHING VARIABLE";
  switch( BCHVAR ){
    case RGABS: os << "RGABS" << std::endl; break;
    case VIOL:  os << "VIOL" << std::endl;
                os << std::setw(60) << "  SBBSLV RELATIVE TOLERANCE OF THE SELECTION BY VIOLATION"
                   << std::scientific << std::setprecision(1) << BCHVIOLRTOL << std::endl;
                os << std::setw(60) << "  SBBSLV SPLIT OF THE VIOLATION OF AN OPERATION"
                   << ( BCHVIOLSPLIT == UNIFORM? "UNIFORM": "WIDTH" ) << std::endl;
                os << std::setw(60) << "  SBBSLV INTEGER VARIABLES IN THE SELECTION BY VIOLATION"
                   << ( BCHVIOLINT == FIRST? "FIRST": BCHVIOLINT == PROBE? "PROBE": BCHVIOLINT == PROBEALL? "PROBEALL": "ZERO" )
                   << std::endl; break;
    case RGREL: default: os << "RGREL" << std::endl; break;
  }
  os << std::setw(60) << "  SBBSLV RELIABILITY OF THE PSEUDOCOSTS";
  if( BCHRELIAB ){
    os << BCHRELIAB << std::endl;
    os << std::setw(60) << "  SBBSLV LOOKAHEAD OF RELIABILITY BRANCHING";
    if( BCHLOOKAHEAD ) os << BCHLOOKAHEAD << std::endl;
    else               os << "-" << std::endl;
  }
  else{
    os << "-" << std::endl;
    os << std::setw(60) << "  SBBSLV MAXIMUM DEPTH FOR STRONG BRANCHING";
    if( !STGBCHDEPTH ){ os << "-" << std::endl; return; }
    os << STGBCHDEPTH << std::endl;
  }
  os << std::setw(60) << "  SBBSLV SCORE OF A BRANCHING VARIABLE"
     << ( BCHSCORE == PRODUCT? "PRODUCT": "WEIGHTED" ) << std::endl;
  os << std::setw(60) << "  SBBSLV MAXIMUM CANDIDATE VARIABLES FOR STRONG BRANCHING";
  if( STGBCHVMAX ) os << STGBCHVMAX << std::endl;
  else             os << "-" << std::endl;
  os << std::setw(60) << "  SBBSLV MAXIMUM ROUNDS OF OBBT FOR STRONG BRANCHING"
     << STGBCHDRMAX << std::endl;
  os << std::setw(60) << "  SBBSLV RELATIVE TOLERANCE FOR STRONG BRANCHING"
     << std::scientific << std::setprecision(1)
     << STGBCHRTOL << std::endl;
  os << std::setw(60) << "  SBBSLV ABSOLUTE TOLERANCE FOR STRONG BRANCHING"
     << std::scientific << std::setprecision(1)
     << STGBCHATOL << std::endl;
}

template <typename T>
inline std::ostream&
operator <<
( std::ostream & os, MINLGO<T> const& MINLP )
{
  os << std::right << std::endl
     << std::setfill('_') << std::setw(72) << " " << std::endl << std::endl << std::setfill(' ')
     << std::setw(55) << "GLOBAL MIXED-INTEGER NONLINEAR OPTIMIZATION IN CANON\n"
     << std::setfill('_') << std::setw(72) << " " << std::endl << std::endl << std::setfill(' ');

  // Display MINLGO Options
  MINLP.options.display( os );

  os << std::setfill('_') << std::setw(72) << " " << std::endl << std::endl << std::setfill(' ');
  return os;
}

} // end namescape mc

#endif
