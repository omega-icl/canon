// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#ifdef MC__USE_PROFIL
 #include "mcprofil.hpp"
 typedef INTERVAL I;
#else
 #ifdef MC__USE_FILIB
  #include "mcfilib.hpp"
  typedef filib::interval<double,filib::native_switched,filib::i_mode_extended> I;
 #else
  #ifdef MC__USE_BOOST
   #include "mcboost.hpp"
   typedef boost::numeric::interval_lib::save_state<boost::numeric::interval_lib::rounded_transc_opp<double>> T_boost_round;
   typedef boost::numeric::interval_lib::checking_base<double> T_boost_check;
   typedef boost::numeric::interval_lib::policies<T_boost_round,T_boost_check> T_boost_policy;
   typedef boost::numeric::interval<double,T_boost_policy> I;
  #else
   #include "interval.hpp"
   typedef mc::Interval I;
  #endif
 #endif
#endif

// mc::MINLGO searches for a global optimum of a factorable MINLP: local search with
// mc::MINLPSLV and relaxations with mc::MINLPBND, whose NLP and MIP solvers are selected at run
// time through the options. Its options hold those of MINLPSLV and MINLPBND, bound in
// minlpslv.cpp and minlpbnd.cpp, which must be registered before this binder
#include "minlgo.hpp"
typedef mc::BASE_NLP   BASE;
typedef mc::MINLGO<I>  MINLGO;
typedef mc::MIPSLV<I>  MIPSLV;

namespace py = pybind11;

namespace
{

// Point, box or parameter values over the variables or parameters of the model: none if empty,
// else of that size
template <typename U>
U const* values
( std::vector<U> const& val, size_t const size, char const* what )
{
  if( val.empty() ) return nullptr;
  if( val.size() != size )
    throw std::invalid_argument( std::string( what ) + ": " + std::to_string( val.size() )
                                 + " values given, " + std::to_string( size ) + " expected" );
  return val.data();
}

} // end anonymous namespace

void mc_minlgo( py::module_ &m )
{

// MINLGO exceptions (incomplete setup, undefined parameter values, strategy that the MIP solver
// cannot run, ...) raise RuntimeError, as do those of the solvers it calls
py::register_exception_translator(
  []( std::exception_ptr p ){
    try{ if( p ) std::rethrow_exception( p ); }
    catch( MINLGO::Exceptions& e ){ PyErr_SetString( PyExc_RuntimeError, e.what().c_str() ); }
  }
);

py::class_<MINLGO,BASE> pyMINLGO( m, "MINLGO", py::multiple_inheritance(),
  "Global optimization of a nonlinear or mixed-integer nonlinear program declared on an MC++ DAG.  Four strategies\n"
  "(options.STRATEGY) share the preprocessing and the options: spatial branch-and-bound in the full space (FSBB, the\n"
  "default) or in the reduced space after elimination of variables (RSBB); a hierarchy of piecewise-linear\n"
  "relaxations refined with breakpoints (PWREF); a single relaxation that keeps the quadratic, nonlinear and\n"
  "disjunctive terms, solved to global optimality by Gurobi (NCVX).  The call sequence is setup, presolve,\n"
  "optimize; the result is read from status, incumbent, incumbent_value and best_bound." );

py::enum_<MINLGO::STATUS>( pyMINLGO, "STATUS" )
 .value( "SUCCESSFUL",  MINLGO::STATUS::SUCCESSFUL,  "global solution found within tolerances" )
 .value( "INFEASIBLE",  MINLGO::STATUS::INFEASIBLE,  "model is infeasible" )
 .value( "UNBOUNDED",   MINLGO::STATUS::UNBOUNDED,   "model has unbounded variables participating" )
 .value( "INTERRUPTED", MINLGO::STATUS::INTERRUPTED, "search interrupted prior to convergence (iteration or time limit)" )
 .value( "FAILED",      MINLGO::STATUS::FAILED,      "search encountered numerical difficulties" )
 .value( "ABORTED",     MINLGO::STATUS::ABORTED,     "critical error encountered, or no solve yet" )
 .export_values()
;

// Options

py::class_<MINLGO::Options> pyMINLGOOptions( pyMINLGO, "Options",
  "Options of MINLGO: the strategy, the tolerances and limits of the search, branching, and the options of the\n"
  "classes it calls -- MINLPSLV for the local searches, MINLPBND for the relaxations, MINLPPRE for the presolve." );

py::enum_<MINLGO::Options::STRATEGY_TYPE>( pyMINLGOOptions, "STRATEGY_TYPE" )
 .value( "NCVX",  MINLGO::Options::NCVX,  "single relaxation retaining quadratic, nonlinear and disjunctive terms, solved to global optimality by the MIP solver (GUROBI only)" )
 .value( "PWREF", MINLGO::Options::PWREF, "hierarchy of piecewise-linear relaxations refined with breakpoints" )
 .value( "FSBB",  MINLGO::Options::FSBB,  "full-space spatial branch-and-bound" )
 .value( "RSBB",  MINLGO::Options::RSBB,  "reduced-space spatial branch-and-bound, after elimination of variables" )
 .export_values()
;

py::enum_<MINLGO::Options::BCHINT_TYPE>( pyMINLGOOptions, "BCHINT_TYPE" )
 .value( "ALL",  MINLGO::Options::ALL,  "every integer variable" )
 .value( "TIED", MINLGO::Options::TIED, "the integer variables in a nonlinear operation, or in a constraint with a variable in a nonlinear operation" )
 .value( "NLIN", MINLGO::Options::NLIN, "the integer variables in a nonlinear operation only" )
 .export_values()
;

py::enum_<MINLGO::Options::BCHVAR_TYPE>( pyMINLGOOptions, "BCHVAR_TYPE" )
 .value( "RGREL", MINLGO::Options::RGREL, "widest variable relative to its root range" )
 .value( "RGABS", MINLGO::Options::RGABS, "widest variable" )
 .value( "VIOL",  MINLGO::Options::VIOL,  "variables of largest violation score, then widest relative to its root range among them" )
 .export_values()
;

py::enum_<MINLGO::Options::BCHSPLIT_TYPE>( pyMINLGOOptions, "BCHSPLIT_TYPE" )
 .value( "UNIFORM", MINLGO::Options::UNIFORM, "violation of an operation shared among its variables in equal parts" )
 .value( "WIDTH",   MINLGO::Options::WIDTH,   "violation of an operation shared among its variables in proportion to their widths relative to the root ranges" )
 .export_values()
;

py::enum_<MINLGO::Options::BCHVIOLINT_TYPE>( pyMINLGOOptions, "BCHVIOLINT_TYPE" )
 .value( "ZERO",     MINLGO::Options::ZERO,     "an integer variable in no violated operation scores 0, as the other variables" )
 .value( "FIRST",    MINLGO::Options::FIRST,    "the integer variables in no nonlinear operation have no score and stay candidates beside the variables of best score" )
 .value( "PROBE",    MINLGO::Options::PROBE,    "the integer variables in no nonlinear operation are scored by propagating both halves of their range" )
 .value( "PROBEALL", MINLGO::Options::PROBEALL, "every integer variable is scored by propagating both halves of its range" )
 .export_values()
;

py::enum_<MINLGO::Options::BCHSCORE_TYPE>( pyMINLGOOptions, "BCHSCORE_TYPE" )
 .value( "WEIGHTED", MINLGO::Options::WEIGHTED, "weighted sum of the bound gains of the children, 5/6 for the smaller and 1/6 for the larger" )
 .value( "PRODUCT",  MINLGO::Options::PRODUCT,  "product of the bound gains of the children, each at least 1e-6" )
 .export_values()
;

pyMINLGOOptions
 .def( py::init<>() )
 .def( py::init( []( MINLGO::Options::STRATEGY_TYPE const s ){ return new MINLGO::Options( s ); } ),
       py::arg("STRATEGY"), "options with the defaults of global search strategy STRATEGY" )
 .def( py::init<MINLGO::Options const&>() )
 .def( "reset", []( MINLGO::Options& self, MINLGO::Options::STRATEGY_TYPE const s ){ self.reset( s ); },
       py::arg_v("STRATEGY", MINLGO::Options::FSBB, "MINLGO.Options.STRATEGY_TYPE.FSBB"),
       "reset all options to the defaults of global search strategy STRATEGY: the defaults of the other options depend on the strategy, so reset first, then modify" )
 .def( "set_mip_solver", []( MINLGO::Options& self, MIPSLV::SOLVER_TYPE const slv ){ self.set_mip_solver( slv ); },
       py::arg("SOLVER"),
       "select MIP solver SOLVER (MIPSLV.SOLVER_TYPE) in every place a MIP solver is used: MINLPBND.MIPSLV, MINLPPRE.MIPSLV, MINLPSLV.MIPSLV and the reformulations" )
 .def( "set_nlp_solver", []( MINLGO::Options& self, mc::NLPSLV::SOLVER_TYPE const slv ){ self.set_nlp_solver( slv ); },
       py::arg("SOLVER"),
       "select NLP solver SOLVER (NLPSLV.SOLVER) in every place an NLP solver is used: MINLPSLV.NLPSLV, the local search" )
 .def( "read",
       []( MINLGO::Options& self, std::string const& file ){
         std::ostringstream os;
         if( !self.read( file, os ) ) throw std::runtime_error( os.str() ); },
       py::arg("file"),
       "load option file: one KEY = VALUE per line, with sections [MINLPBND] and [MINLPSLV] (see keys). The key STRATEGY resets all options to the defaults of that strategy before the other keys are applied. Raises RuntimeError for a file that cannot be read or holds an unknown key or an invalid value" )
 .def_property_readonly( "keys",
       []( MINLGO::Options const& self ){ std::ostringstream os; os << self.user_options(); return os.str(); },
       "description of the keys of the option file" )
 .def_property_readonly( "logfile",
       []( MINLGO::Options const& self ){ return self.logfile(); },
       "name of the log file given by the key LOGFILE of the last option file, empty if none" )
 .def( "__str__", []( MINLGO::Options const& self ){ std::ostringstream os; self.display( os ); return os.str(); } )
 .def_property( "STRATEGY",
       []( MINLGO::Options const& self ){ return (MINLGO::Options::STRATEGY_TYPE)self.STRATEGY; },
       []( MINLGO::Options& self, MINLGO::Options::STRATEGY_TYPE const s ){ self.STRATEGY = s; },
       "Global search strategy (STRATEGY_TYPE) [Default: FSBB]. Setting it leaves the other options as they are: use reset to take the defaults of a strategy" )
 .def_readwrite( "GAMSEXPORT",   &MINLGO::Options::GAMSEXPORT,   "GAMS file (.gms) where the model is exported after preprocessing, see MINLGO.export [Default: none]" )
 .def_readwrite( "PRESOLVE",     &MINLGO::Options::PRESOLVE,     "Level of preprocessing - 0: bound propagation only; 1: local search and bound tightening; 2: also a relaxation and a second local search [Default: 1]" )
 .def_readwrite( "REFORM",       &MINLGO::Options::REFORM,       "Level of reformulation - -1: none, the model as it is read; 0: the polynomial subexpressions written back in their monomials, with their factors kept and without auxiliary variables, so that a monomial written in several places is one node of the DAG; 1: lifting of polynomial subexpressions preserving factorization; 2: same as 1 plus quadratization; 3: same as 1 without preserving factorization; 4: same as 3 plus quadratization; with MINLPBND.SLIFT.NOAUXIL, levels 1 to 4 add no auxiliary variable either: the subexpressions are written back in their monomials, with the factors kept (1, 2) or expanded (3, 4), and the functions are not flattened [Default: 2 for NCVX and PWREF, 0 for FSBB and RSBB]" )
 .def_readwrite( "REDUCE",       &MINLGO::Options::REDUCE,       "Level of search-space reduction - 0: none; 1 or 2: bound propagation and elimination of variables through invertible equality constraints. The reduced model is held in an FFDAGEXT operation, whose relaxation depends on the variable ranges only: branching narrows it (FSBB, RSBB), but NCVX and PWREF do not refine it: their bound may stall, and the gap not close [Default: 2 for RSBB, 0 otherwise]" )
 .def_readwrite( "REDCUTS",      &MINLGO::Options::REDCUTS,      "Reduction constraints - 0: none; k > 0: search and append the reduction constraints of order k; k < 0: of order abs(k), with divisions (sets MINLPBND.SRED.ORDER and MINLPBND.SRED.NODIV for the search); the search follows the reformulation of level REFORM [Default: 1 with strategies PWREF and FSBB, 0 with NCVX and RSBB]" )
 .def_readwrite( "CORRINC",      &MINLGO::Options::CORRINC,      "Correct the incumbent for feasibility using multipliers [Default: True]" )
 .def_readwrite( "INIINC",       &MINLGO::Options::INIINC,       "Initialize relaxed problem at incumbent point [Default: True]" )
 .def_readwrite( "CUTINC",       &MINLGO::Options::CUTINC,       "Add a cut at incumbent value in relaxed problem [Default: False]" )
 .def_readwrite( "BKPTINC",      &MINLGO::Options::BKPTINC,      "Add a breakpoint at incumbent in relaxed problem [Default: False]" )
 .def_readwrite( "PWRMSLOC",     &MINLGO::Options::PWRMSLOC,     "With PWREF, local searches from random starting points as well, within a bounded box: none (0), MINLPSLV.MSLOC in all from the point of the relaxation (>0), or from each solution of the relaxation searched from (<0) [Default: 0]" )
 .def_readwrite( "FEASTOL",      &MINLGO::Options::FEASTOL,      "Feasibility tolerance [Default: 1e-5]" )
 .def_readwrite( "CVATOL",       &MINLGO::Options::CVATOL,       "Convergence absolute tolerance [Default: 1e-5]" )
 .def_readwrite( "CVRTOL",       &MINLGO::Options::CVRTOL,       "Convergence relative tolerance [Default: 1e-3]" )
 .def_readwrite( "MAXITER",      &MINLGO::Options::MAXITER,      "Maximal number of relaxations (NCVX, PWREF) or nodes (FSBB, RSBB), 0 for no limit -- taken as 1 with NCVX, whose search is its single relaxation; with PWREF and no limit, a search whose bound stalls runs until the time limit [Default: 1 for NCVX, 10 for PWREF, 0 for FSBB and RSBB]" )
 .def_readwrite( "TIMELIMIT",    &MINLGO::Options::TIMELIMIT,    "Maximum run time of a solve (seconds), counted from stats.walltime_all: setup (and read before it), presolve and optimize [Default: 7200]" )
 .def_readwrite( "DISPLEVEL",    &MINLGO::Options::DISPLEVEL,    "Overall display level [Default: 1]" )
 .def_readwrite( "PRETIMELIMIT", &MINLGO::Options::PRETIMELIMIT, "Maximum run time for preprocessing (seconds) [Default: 7200]" )
 .def_readwrite( "SBBTHREADS",   &MINLGO::Options::SBBTHREADS,   "Number of worker threads in the branch-and-bound strategies [Default: 1]" )
 .def_readwrite( "SBBLAZYPRUNE", &MINLGO::Options::SBBLAZYPRUNE, "Lazy pruning of nodes in parallel branch-and-bound [Default: True]" )
 .def_readwrite( "SBBDISPFREQ",  &MINLGO::Options::SBBDISPFREQ,  "Minimum interval (in seconds) between progress displays in branch-and-bound, <=0 for every node [Default: 5]" )
 .def_readwrite( "SBBMINDIAM",   &MINLGO::Options::SBBMINDIAM,   "Width of a continuous variable, relative to its range at the root, below which branch-and-bound no longer branches on it; a node with no variable left to branch on is left unresolved, its bound kept in the best bound, and the search ends INTERRUPTED [Default: 1e-8]" )
 .def_readwrite( "STGBCHDEPTH",  &MINLGO::Options::STGBCHDEPTH,  "Depth below which branch-and-bound selects the branching variable by strong branching: both children of every candidate variable are bounded, and the variable of best score is branched on; 0 for none [Default: 0]" )
 .def_readwrite( "STGBCHVMAX",   &MINLGO::Options::STGBCHVMAX,   "Maximal number of candidate variables in strong branching: those of widest range relative to the root; 0 for every branching variable [Default: 0]" )
 .def_readwrite( "STGBCHDRMAX",  &MINLGO::Options::STGBCHDRMAX,  "Maximum rounds of optimization-based bound tightening in the children bounded for strong branching, at most MINLPBND.OBBTMAX [Default: 1]" )
 .def_readwrite( "STGBCHRTOL",   &MINLGO::Options::STGBCHRTOL,   "Relative tolerance on the scores of strong branching: the variables whose score is within max(STGBCHATOL, STGBCHRTOL x abs(best score)) of the best one are left to the widest relative range [Default: 1e-6]" )
 .def_property( "BCHINT",
       []( MINLGO::Options const& self ){ return (MINLGO::Options::BCHINT_TYPE)self.BCHINT; },
       []( MINLGO::Options& self, MINLGO::Options::BCHINT_TYPE const v ){ self.BCHINT = v; },
       "Integer variables branched on in the branch-and-bound strategies (BCHINT_TYPE): all, all but those in no nonlinear operation that no constraint ties to a variable in a nonlinear operation, or those in a nonlinear operation; the others are left to the MIP relaxation of a node, which enforces their integrality [Default: TIED]" )
 .def_property( "BCHVAR",
       []( MINLGO::Options const& self ){ return (MINLGO::Options::BCHVAR_TYPE)self.BCHVAR; },
       []( MINLGO::Options& self, MINLGO::Options::BCHVAR_TYPE const v ){ self.BCHVAR = v; },
       "Selection of the branching variable in the branch-and-bound strategies (BCHVAR_TYPE): widest relative to its root range, widest, or from the violation of the nonlinear operations at the point of the relaxation [Default: VIOL with FSBB, RGREL with RSBB]" )
 .def_readwrite( "BCHVIOLRTOL",  &MINLGO::Options::BCHVIOLRTOL,  "Relative tolerance of the selection by violation: the variables whose score is within this fraction of the best one are kept, and the widest of them relative to its root range is branched on [Default: 0.1]" )
 .def_property( "BCHVIOLSPLIT",
       []( MINLGO::Options const& self ){ return (MINLGO::Options::BCHSPLIT_TYPE)self.BCHVIOLSPLIT; },
       []( MINLGO::Options& self, MINLGO::Options::BCHSPLIT_TYPE const v ){ self.BCHVIOLSPLIT = v; },
       "Split of the violation of an operation among its variables with BCHVAR = VIOL (BCHSPLIT_TYPE) [Default: WIDTH]" )
 .def_property( "BCHVIOLINT",
       []( MINLGO::Options const& self ){ return (MINLGO::Options::BCHVIOLINT_TYPE)self.BCHVIOLINT; },
       []( MINLGO::Options& self, MINLGO::Options::BCHVIOLINT_TYPE const v ){ self.BCHVIOLINT = v; },
       "Integer variables in the selection by violation, BCHVAR = VIOL (BCHVIOLINT_TYPE): scored as the others, left without score so that they stay candidates, or scored by probing -- those in no nonlinear operation, or all [Default: FIRST]" )
 .def_readwrite( "STGBCHATOL",   &MINLGO::Options::STGBCHATOL,   "Absolute tolerance on the scores of strong branching, see STGBCHRTOL [Default: 1e-9]" )
 .def_readwrite( "BCHRELIAB",    &MINLGO::Options::BCHRELIAB,    "Reliability branching: the branching variable is selected at every node from the pseudocosts of the candidates -- the mean bound gains of their children per unit of relative width removed --, the candidates with fewer than this number of observations in either direction being bounded by strong branching first, at most STGBCHVMAX of them; 0 for no reliability branching, STGBCHDEPTH then applying [Default: 0]" )
 .def_readwrite( "BCHLOOKAHEAD", &MINLGO::Options::BCHLOOKAHEAD, "Number of candidates in a row bounded by strong branching in reliability branching without improving the best score, after which strong branching stops at a node; 0 for no limit [Default: 4]" )
 .def_property( "BCHSCORE",
       []( MINLGO::Options const& self ){ return (MINLGO::Options::BCHSCORE_TYPE)self.BCHSCORE; },
       []( MINLGO::Options& self, MINLGO::Options::BCHSCORE_TYPE const v ){ self.BCHSCORE = v; },
       "Score of a branching variable in strong and reliability branching, from the bound gains of its two children (BCHSCORE_TYPE) [Default: WEIGHTED]" )
 .def_readwrite( "MINLPSLV",     &MINLGO::Options::MINLPSLV,     "Options of the local search (MINLPSLV.Options), incl. the NLP solver MINLPSLV.NLPSLV.SOLVER and the MIP solver MINLPSLV.MIPSLV.SOLVER" )
 .def_readwrite( "MINLPBND",     &MINLGO::Options::MINLPBND,     "Options of the relaxations during the global search (MINLPBND.Options), incl. the MIP solver MINLPBND.MIPSLV.SOLVER" )
 .def_readwrite( "MINLPPRE",     &MINLGO::Options::MINLPPRE,     "Options of the relaxations during presolve (MINLPBND.Options), incl. the MIP solver MINLPPRE.MIPSLV.SOLVER" )
;

// Statistics

py::class_<MINLGO::Stats> pyMINLGOStats( pyMINLGO, "Stats",
  "Statistics of the last solve of MINLGO: wall-clock times of the setup, the preprocessing, the local searches and\n"
  "the relaxations, and the number of threads." );

pyMINLGOStats
 .def( "reset", []( MINLGO::Stats& self ){ self.reset(); }, "Reset statistics. The statistics are those of one solve: setup starts them anew, keeping the time of read if a model was just read, and presolve starts a new solve, keeping the time of the setup" )
 .def( "__str__", []( MINLGO::Stats& self ){ std::ostringstream os; self.display( os ); return os.str(); } )
 .def_property_readonly( "walltime_all",     []( MINLGO::Stats const& self ){ return self.to_time( self.walltime_all ); },     "Total wall-clock time of the solve (seconds): setup, presolve and optimize" )
 .def_property_readonly( "walltime_setup",   []( MINLGO::Stats const& self ){ return self.to_time( self.walltime_setup ); },   "Cumulated wall-clock time of the setup (seconds)" )
 .def_property_readonly( "walltime_preproc", []( MINLGO::Stats const& self ){ return self.to_time( self.walltime_preproc ); }, "Cumulated wall-clock time of the preprocessing (seconds)" )
 .def_property_readonly( "walltime_slvloc",  []( MINLGO::Stats const& self ){ return self.to_time( self.walltime_slvloc ); },  "Cumulated wall-clock time of the local solver, summed over the threads (seconds)" )
 .def_property_readonly( "walltime_slvrel",  []( MINLGO::Stats const& self ){ return self.to_time( self.walltime_slvrel ); },  "Cumulated wall-clock time of the relaxations, summed over the threads (seconds)" )
 .def_readonly( "threads", &MINLGO::Stats::threads, "Largest number of threads used by a search, over which the times of the solvers are summed" )
;

// Solver

pyMINLGO
 .def( py::init<>() )
 .def_readwrite( "options", &MINLGO::options, "options (MINLGO.Options)" )
 .def_readonly( "stats", &MINLGO::stats, "statistics of the last solve (MINLGO.Stats)" )
#if defined( CANON__WITH_GAMS ) || defined( MC__WITH_GAMS ) || defined( CANON__WITH_MP ) || defined( CANON__WITH_AMPL )
 .def(
   "read",
   []( MINLGO& self, std::string const& filename, bool const init, int const disp )
     { return self.read( filename, init, disp ); },
   py::arg("file"),
   py::arg("init")=false,
   py::arg("disp")=0,
   "read optimization model from file: GAMS model (.gms) with CANON__WITH_GAMS, AMPL .nl file with CANON__WITH_MP, AMPL .mod file with CANON__WITH_AMPL; init: whether to take the initial point of the file; returns False if the file cannot be read"
 )
#endif
 .def(
   "setup",
   []( MINLGO& self ){ self.setup(); },
   "setup optimization model, with the options of the local solver and of the relaxations; raises RuntimeError if the NLP solver options.MINLPSLV.NLPSLV.SOLVER is not available in this build"
 )
 .def(
   "presolve",
   []( MINLGO& self, std::vector<I> X, std::vector<double> const& ini, std::vector<double> const& par )
     { size_t const n = self.var().size();
       values( X, n, "X" );
       double const *pini = values( ini, n, "ini" ), *ppar = values( par, self.par().size(), "par" );
       py::gil_scoped_release release;
       return (MINLGO::STATUS)self.presolve( X.empty()? nullptr: X.data(), pini, ppar ); },
   py::arg("X")=std::vector<I>(),
   py::arg("ini")=std::vector<double>(),
   py::arg("par")=std::vector<double>(),
   "preprocess the model after setup, in the box X of the variables (their declared bounds if empty), from the initial point ini, with parameter values par: local search, bound tightening and reformulations, by options.PRESOLVE, REDUCE, REFORM and REDCUTS. Returns the status (MINLGO.STATUS): SUCCESSFUL, also when the incumbent is already proven globally optimal; INFEASIBLE; UNBOUNDED if variables in nonlinear terms remain unbounded; INTERRUPTED; FAILED. The tightened bounds are read from variable_bounds"
 )
 .def(
   "optimize",
   []( MINLGO& self ){ py::gil_scoped_release release; return (MINLGO::STATUS)self.optimize(); },
   "search for a global optimum after presolve, with the strategy options.STRATEGY. Returns the status (MINLGO.STATUS). Raises RuntimeError before presolve, and for strategy NCVX with a MIP solver other than GUROBI in options.MINLPBND.MIPSLV.SOLVER. External operations in the model (FFDAGEXT, FFANN, FFKAN, ...) are relaxed by the methods in their options: all but AUX depend on the variable ranges only, which NCVX and PWREF do not refine, so that the bound of these strategies may stall: they then return with a valid bound and a gap that is not closed (status INTERRUPTED), PWREF after MAXITER relaxations or, with MAXITER = 0, at the time limit. Nothing is displayed about it. This holds for an FFDAGEXT operation given with the model or made by the elimination of variables in presolve (options.REDUCE)"
 )
 .def(
   "export",
   []( MINLGO& self, bool const relax ){ return self.GAMSexport( relax ); },
   py::arg("relax")=false,
   "export the model after presolve, or its relaxation with relax, to the GAMS file options.GAMSEXPORT; returns False if that is not a .gms file name"
 )
 .def(
   "interrupt",
   []( MINLGO& self ){ self.interrupt(); },
   "interrupt the solvers of a search in progress"
 )
 .def_property_readonly(
   "status",
   []( MINLGO const& self ){ return self.get_status(); },
   "status after the last call to presolve or optimize (MINLGO.STATUS), ABORTED before any"
 )
 .def_property_readonly(
   "incumbent",
   []( MINLGO const& self ){ return self.get_incumbent(); },
   py::return_value_policy::reference_internal,
   "incumbent solution (Solution): x is empty without an incumbent"
 )
 .def_property_readonly(
   "incumbent_value",
   []( MINLGO const& self ){ return self.get_incumbent_value(); },
   "incumbent value, including the feasibility correction with options.CORRINC; +1e30 in a minimization or -1e30 in a maximization without an incumbent"
 )
 .def_property_readonly(
   "best_bound",
   []( MINLGO const& self ){ return self.get_best_bound(); },
   "best bound on the global optimum: a lower bound in a minimization, an upper bound in a maximization"
 )
 .def_property_readonly(
   "unresolved_nodes",
   []( MINLGO const& self ){ return self.unresolved_nodes(); },
   "number of nodes left unresolved by the last branch-and-bound search (FSBB, RSBB): not fathomed, with no variable left to branch on (see options.SBBMINDIAM)"
 )
 .def_property_readonly(
   "iterations",
   []( MINLGO const& self ){ return self.iterations(); },
   "number of relaxations solved by the last search with strategy NCVX or PWREF: the first one and its refinements; 0 with the branch-and-bound strategies, and where the presolve settles the model"
 )
 .def_property_readonly(
   "nodes",
   []( MINLGO const& self ){ return self.nodes(); },
   "number of nodes explored by the last search with strategy FSBB or RSBB; 0 with the other strategies, and where the presolve settles the model"
 )
 .def_property_readonly(
   "probes",
   []( MINLGO const& self ){ return self.probes(); },
   "number of child nodes bounded for strong branching by the last search with strategy FSBB or RSBB (see options.STGBCHDEPTH); they are not counted in nodes"
 )
 .def_property_readonly(
   "variable_bounds",
   []( MINLGO const& self ){ return self.variable_bounds(); },
   "bounds of the variables after presolve, as tightened with the incumbent value if any: they enclose the points that improve on the incumbent, not all the feasible points"
 )
 .def( "__str__", []( MINLGO const& self ){ std::ostringstream os; os << self; return os.str(); } )
;
}
