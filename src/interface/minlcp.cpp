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

// mc::MINLCP encloses the feasible set of a factorable MINLP by branch-and-prune search, with
// inclusion tests and relaxations from mc::MINLPBND, whose MIP solver is selected at run time
// through the options. Its options hold those of MINLPBND, bound in minlpbnd.cpp, which must be
// registered before this binder
#include "minlcp.hpp"
typedef mc::BASE_NLP   BASE;
typedef mc::MINLCP<I>  MINLCP;
typedef mc::MIPSLV<I>  MIPSLV;
typedef mc::SBPSLV<I>  SBPSLV;

namespace py = pybind11;

namespace
{

// Box or parameter values over the variables or parameters of the model: none if empty, else of
// that size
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

void mc_minlcp( py::module_ &m )
{

// MINLCP exceptions (incomplete setup, undefined parameter values, ...) raise RuntimeError, as do
// those of the solvers it calls
py::register_exception_translator(
  []( std::exception_ptr p ){
    try{ if( p ) std::rethrow_exception( p ); }
    catch( MINLCP::Exceptions& e ){ PyErr_SetString( PyExc_RuntimeError, e.what().c_str() ); }
  }
);

py::class_<MINLCP,BASE> pyMINLCP( m, "MINLCP", py::multiple_inheritance(),
  "Complete search of the feasible set of a nonlinear or mixed-integer model declared on an MC++ DAG, by\n"
  "branch-and-prune: the declared box is partitioned into boxes proven inner, boxes proven infeasible and\n"
  "discarded, and open boxes refined to a tolerance -- e.g. every solution of a system of nonlinear equations.  The\n"
  "call sequence is setup, presolve, solve; the boxes are read from inner_boxes and open_boxes, and gathered with\n"
  "clusters." );

py::enum_<MINLCP::STATUS>( pyMINLCP, "STATUS" )
 .value( "SUCCESSFUL",  MINLCP::STATUS::SUCCESSFUL,  "presolve completed; search: every open box is below the tolerance" )
 .value( "INFEASIBLE",  MINLCP::STATUS::INFEASIBLE,  "the set is proven empty" )
 .value( "UNBOUNDED",   MINLCP::STATUS::UNBOUNDED,   "some variables are unbounded after presolve: no search is possible" )
 .value( "INTERRUPTED", MINLCP::STATUS::INTERRUPTED, "time or node limit reached, or boxes left unresolved" )
 .value( "FAILED",      MINLCP::STATUS::FAILED,      "search encountered numerical difficulties" )
 .value( "ABORTED",     MINLCP::STATUS::ABORTED,     "critical error encountered, or no run yet" )
 .export_values()
;

// Options

py::class_<MINLCP::Options> pyMINLCPOptions( pyMINLCP, "Options",
  "Options of MINLCP: the tolerance and measure of the boxes, branching, the limits of the search, and the options\n"
  "of the classes it calls -- MINLPBND for the relaxations, MINLPPRE for the presolve." );

py::enum_<MINLCP::Options::STRATEGY_TYPE>( pyMINLCPOptions, "STRATEGY_TYPE" )
 .value( "FSBP", MINLCP::Options::FSBP, "full-space branch-and-prune" )
 .value( "RSBP", MINLCP::Options::RSBP, "reduced-space branch-and-prune, after elimination of variables" )
 .export_values()
;

py::enum_<MINLCP::Options::VARMEAS_TYPE>( pyMINLCPOptions, "VARMEAS_TYPE" )
 .value( "ALLVARS",   MINLCP::Options::ALLVARS,   "all the variables" )
 .value( "INDEPVARS", MINLCP::Options::INDEPVARS, "the variables that are not eliminated" )
 .value( "DEPVARS",   MINLCP::Options::DEPVARS,   "the eliminated variables" )
 .value( "USERVARS",  MINLCP::Options::USERVARS,  "the variables with indices in VARSEL" )
 .export_values()
;

py::enum_<SBPSLV::Options::METRIC>( pyMINLCPOptions, "NODEMEAS_TYPE" )
 .value( "ABSMAXLEN",  SBPSLV::Options::ABSMAXLEN,  "largest width of a box" )
 .value( "RELMAXLEN",  SBPSLV::Options::RELMAXLEN,  "largest width of a box, relative to the root box" )
 .value( "ABSMEANLEN", SBPSLV::Options::ABSMEANLEN, "edge of the cube with the volume of a box" )
 .value( "RELMEANLEN", SBPSLV::Options::RELMEANLEN, "edge of the cube with the volume of a box, relative to the root box" )
 .value( "ABSVOLUME",  SBPSLV::Options::ABSVOLUME,  "volume of a box" )
 .value( "RELVOLUME",  SBPSLV::Options::RELVOLUME,  "volume of a box, relative to the root box" )
 .export_values()
;

py::enum_<SBPSLV::Options::CRITERION>( pyMINLCPOptions, "BRANCHVAR_TYPE" )
 .value( "RGREL", SBPSLV::Options::RGREL, "widest variable relative to its range in the root box" )
 .value( "RGABS", SBPSLV::Options::RGABS, "widest variable" )
 .export_values()
;

pyMINLCPOptions
 .def( py::init<>() )
 .def( py::init( []( MINLCP::Options::STRATEGY_TYPE const s ){ return new MINLCP::Options( s ); } ),
       py::arg("STRATEGY"), "options with the defaults of search strategy STRATEGY" )
 .def( py::init<MINLCP::Options const&>() )
 .def( "reset", []( MINLCP::Options& self, MINLCP::Options::STRATEGY_TYPE const s ){ self.reset( s ); },
       py::arg_v("STRATEGY", MINLCP::Options::FSBP, "MINLCP.Options.STRATEGY_TYPE.FSBP"),
       "reset all options to the defaults of search strategy STRATEGY: the defaults of the other options depend on the strategy, so reset first, then modify. The defaults of MINLPBND and MINLPPRE are set by MINLPBND.Options.reset_search, as in MINLGO for its strategies FSBB and RSBB" )
 .def( "set_mip_solver", []( MINLCP::Options& self, MIPSLV::SOLVER_TYPE const slv ){ self.set_mip_solver( slv ); },
       py::arg("SOLVER"),
       "select MIP solver SOLVER (MIPSLV.SOLVER_TYPE) in every place a MIP solver is used: MINLPBND.MIPSLV, MINLPPRE.MIPSLV and the reformulations" )
 .def( "__str__", []( MINLCP::Options const& self ){ std::ostringstream os; self.display( os ); return os.str(); } )
 .def_property( "STRATEGY",
       []( MINLCP::Options const& self ){ return (MINLCP::Options::STRATEGY_TYPE)self.STRATEGY; },
       []( MINLCP::Options& self, MINLCP::Options::STRATEGY_TYPE const s ){ self.STRATEGY = s; },
       "Search strategy (STRATEGY_TYPE) [Default: FSBP]. Setting it leaves the other options as they are: use reset to take the defaults of a strategy" )
 .def_readwrite( "PRESOLVE",     &MINLCP::Options::PRESOLVE,     "Level of preprocessing - 0: constraint propagation only; 1: also optimization-based bound tightening [Default: 1]" )
 .def_readwrite( "REFORM",       &MINLCP::Options::REFORM,       "Level of reformulation of the model used for contraction and relaxation, as in MINLGO - -1: none, the model as it is read; 0: the polynomial subexpressions written back in their monomials, with their factors kept and without auxiliary variables, so that a monomial written in several places is one node of the DAG; 1: lifting of polynomial subexpressions preserving factorization; 2: same as 1 plus quadratization; 3: same as 1 without preserving factorization; 4: same as 3 plus quadratization; with MINLPBND.SLIFT.NOAUXIL, levels 1 to 4 add no auxiliary variable either: the subexpressions are written back in their monomials, with the factors kept (1, 2) or expanded (3, 4), and the functions are not flattened [Default: -1]" )
 .def_readwrite( "REDUCE",       &MINLCP::Options::REDUCE,       "Level of search-space reduction - 0: none; 1 or 2: elimination of variables through invertible equality constraints [Default: 2 for RSBP, 0 for FSBP]" )
 .def_readwrite( "REDCUTS",      &MINLCP::Options::REDCUTS,      "Reduction constraints - 0: none; k > 0: search and append the reduction constraints of order k; k < 0: of order abs(k), with divisions (sets MINLPBND.SRED.ORDER and MINLPBND.SRED.NODIV for the search) [Default: 0]" )
 .def_readwrite( "FEASTOL",      &MINLCP::Options::FEASTOL,      "Margin of the inclusion tests: a box is discarded if a constraint is violated by more than FEASTOL at all its points, and is an inner box if all the constraints are satisfied with margin FEASTOL at all its points [Default: 1e-5]" )
 .def_readwrite( "CTRBACKOFF",   &MINLCP::Options::CTRBACKOFF,   "Widening of the constraint ranges in the contraction of a box and in the feasibility test of its relaxation, as a safeguard against numerical error; the inclusion tests keep the ranges as declared [Default: 0]" )
 .def_readwrite( "INCLCHEB",     &MINLCP::Options::INCLCHEB,     "Order of the sparse Chebyshev models in the inclusion test, for the constraints the interval enclosures leave undecided; 0 for interval enclosures only [Default: 2]" )
 .def_readwrite( "INCLRELAX",    &MINLCP::Options::INCLRELAX,    "Inner test by relaxation: bound the constraints left undecided over a box by maximising or minimising their polyhedral relaxations, constraints removed [Default: False]" )
 .def_readwrite( "CVTOL",        &MINLCP::Options::CVTOL,        "Stopping tolerance on the measure of the open boxes [Default: 1e-3]" )
 .def_property( "NODEMEAS",
       []( MINLCP::Options const& self ){ return (SBPSLV::Options::METRIC)self.NODEMEAS; },
       []( MINLCP::Options& self, SBPSLV::Options::METRIC const v ){ self.NODEMEAS = v; },
       "Measure of a box (NODEMEAS_TYPE) [Default: RELMEANLEN]" )
 .def_property( "VARMEAS",
       []( MINLCP::Options const& self ){ return (MINLCP::Options::VARMEAS_TYPE)self.VARMEAS; },
       []( MINLCP::Options& self, MINLCP::Options::VARMEAS_TYPE const v ){ self.VARMEAS = v; },
       "Variables counted in the measure of a box (VARMEAS_TYPE) [Default: ALLVARS for FSBP, INDEPVARS for RSBP]" )
 .def_readwrite( "VARSEL",       &MINLCP::Options::VARSEL,       "Indices of the variables counted in the measure of a box with VARMEAS = USERVARS [Default: none]" )
 .def_property( "BRANCHVAR",
       []( MINLCP::Options const& self ){ return (SBPSLV::Options::CRITERION)self.BRANCHVAR; },
       []( MINLCP::Options& self, SBPSLV::Options::CRITERION const v ){ self.BRANCHVAR = v; },
       "Branching-variable selection criterion (BRANCHVAR_TYPE) [Default: RGREL]" )
 .def_readwrite( "STGBCHDEPTH",  &MINLCP::Options::STGBCHDEPTH,  "Maximum depth for strong branching, 0 for none [Default: 0]" )
 .def_readwrite( "STGBCHDRMAX",  &MINLCP::Options::STGBCHDRMAX,  "Maximum rounds of bound tightening in the boxes assessed for strong branching [Default: 1]" )
 .def_readwrite( "STGBCHRTOL",   &MINLCP::Options::STGBCHRTOL,   "Relative tolerance for strong branching interruption [Default: 1e-2]" )
 .def_readwrite( "STGBCHATOL",   &MINLCP::Options::STGBCHATOL,   "Absolute tolerance for strong branching interruption [Default: 0]" )
 .def_readwrite( "MAXITER",      &MINLCP::Options::MAXITER,      "Maximal number of boxes processed, 0 for no limit; cumulated when the search is resumed [Default: 0]" )
 .def_readwrite( "TIMELIMIT",    &MINLCP::Options::TIMELIMIT,    "Maximum run time of a solve (seconds), counted from stats.walltime_all: setup (and read before it), presolve and solve, cumulated when the search is resumed [Default: 7200]" )
 .def_readwrite( "PRETIMELIMIT", &MINLCP::Options::PRETIMELIMIT, "Maximum run time for preprocessing (seconds) [Default: 7200]" )
 .def_readwrite( "DISPLEVEL",    &MINLCP::Options::DISPLEVEL,    "Overall display level [Default: 1]" )
 .def_readwrite( "SBPTHREADS",   &MINLCP::Options::SBPTHREADS,   "Number of worker threads in the search [Default: 1]" )
 .def_readwrite( "SBPDISPFREQ",  &MINLCP::Options::SBPDISPFREQ,  "Minimum interval (in seconds) between progress displays, <=0 for every box [Default: 5]" )
 .def_readwrite( "SBPMINDIAM",   &MINLCP::Options::SBPMINDIAM,   "Width of a continuous variable, relative to its range at the root, below which the search no longer branches on it; an open box above the tolerance with no variable left to branch on is left unresolved, and the search ends INTERRUPTED [Default: 1e-10]" )
 .def_readwrite( "OUTERBOXES",   &MINLCP::Options::OUTERBOXES,   "Whether to keep the boxes proven to hold no point of the set, including the parts of the declared box removed by the presolve (see outer_boxes), e.g. to draw the partition of the domain [Default: False]" )
 .def_readwrite( "MINLPBND",     &MINLCP::Options::MINLPBND,     "Options of the contraction and relaxations of the boxes (MINLPBND.Options), incl. the MIP solver MINLPBND.MIPSLV.SOLVER" )
 .def_readwrite( "MINLPPRE",     &MINLCP::Options::MINLPPRE,     "Options of the relaxations during presolve (MINLPBND.Options), incl. the MIP solver MINLPPRE.MIPSLV.SOLVER" )
;

// Statistics

py::class_<MINLCP::Stats> pyMINLCPStats( pyMINLCP, "Stats",
  "Statistics of the last solve of MINLCP: wall-clock times of its phases, and the number of threads." );

pyMINLCPStats
 .def( "reset", []( MINLCP::Stats& self ){ self.reset(); }, "Reset statistics. The statistics are those of one solve: setup starts them anew, keeping the time of read if a model was just read, and presolve starts a new solve, keeping the time of the setup; a resumed search adds to them" )
 .def( "__str__", []( MINLCP::Stats& self ){ std::ostringstream os; self.display( os ); return os.str(); } )
 .def_property_readonly( "walltime_all",     []( MINLCP::Stats const& self ){ return self.to_time( self.walltime_all ); },     "Total wall-clock time of the solve (seconds): setup, presolve and solve" )
 .def_property_readonly( "walltime_setup",   []( MINLCP::Stats const& self ){ return self.to_time( self.walltime_setup ); },   "Cumulated wall-clock time of the setup (seconds)" )
 .def_property_readonly( "walltime_preproc", []( MINLCP::Stats const& self ){ return self.to_time( self.walltime_preproc ); }, "Cumulated wall-clock time of the preprocessing (seconds)" )
 .def_property_readonly( "walltime_incl",    []( MINLCP::Stats const& self ){ return self.to_time( self.walltime_incl ); },    "Cumulated wall-clock time of the inclusion tests, summed over the threads (seconds)" )
 .def_property_readonly( "walltime_slvrel",  []( MINLCP::Stats const& self ){ return self.to_time( self.walltime_slvrel ); },  "Cumulated wall-clock time of the contraction and relaxations, summed over the threads (seconds)" )
 .def_property_readonly( "walltime_inner",   []( MINLCP::Stats const& self ){ return self.to_time( self.walltime_inner ); },   "Cumulated wall-clock time of the inner tests by relaxation, summed over the threads (seconds)" )
 .def_readonly( "threads",      &MINLCP::Stats::threads,      "Largest number of threads used by a search, over which the times of the tests and relaxations are summed" )
 .def_readonly( "outer_incl",   &MINLCP::Stats::outer_incl,   "Boxes discarded by the interval inclusion test" )
 .def_readonly( "outer_cheb",   &MINLCP::Stats::outer_cheb,   "Boxes discarded by the Chebyshev inclusion test" )
 .def_readonly( "outer_reduc",  &MINLCP::Stats::outer_reduc,  "Boxes discarded by the contraction" )
 .def_readonly( "outer_relax",  &MINLCP::Stats::outer_relax,  "Boxes discarded by the relaxation" )
 .def_readonly( "inner_incl",   &MINLCP::Stats::inner_incl,   "Inner boxes found by the interval inclusion test" )
 .def_readonly( "inner_cheb",   &MINLCP::Stats::inner_cheb,   "Inner boxes found by the Chebyshev inclusion test" )
 .def_readonly( "inner_relax",  &MINLCP::Stats::inner_relax,  "Inner boxes found by relaxation" )
 .def_readonly( "undetermined", &MINLCP::Stats::undetermined, "Assessments that left a box undetermined" )
 .def_readonly( "failed",       &MINLCP::Stats::failed,       "Assessments that failed" )
 .def_readonly( "lp_inner",     &MINLCP::Stats::lp_inner,     "Problems solved by the inner tests by relaxation" )
;

// Solver

pyMINLCP
 .def( py::init<>() )
 .def_readwrite( "options", &MINLCP::options, "options (MINLCP.Options)" )
 .def_readonly( "stats", &MINLCP::stats, "statistics of the last solve (MINLCP.Stats)" )
#if defined( CANON__WITH_GAMS ) || defined( MC__WITH_GAMS ) || defined( CANON__WITH_MP ) || defined( CANON__WITH_AMPL )
 .def(
   "read",
   []( MINLCP& self, std::string const& filename, bool const init, int const disp )
     { return self.read( filename, init, disp ); },
   py::arg("file"),
   py::arg("init")=false,
   py::arg("disp")=0,
   "read model from file: GAMS model (.gms) with CANON__WITH_GAMS, AMPL .nl file with CANON__WITH_MP, AMPL .mod file with CANON__WITH_AMPL; returns False if the file cannot be read"
 )
#endif
 .def(
   "setup",
   []( MINLCP& self ){ self.setup(); },
   "setup the model, with the options of the relaxations. An objective, if any, plays no part"
 )
 .def(
   "presolve",
   []( MINLCP& self, std::vector<I> X, std::vector<double> const& par )
     { size_t const n = self.var().size();
       values( X, n, "X" );
       py::gil_scoped_release release;
       return (MINLCP::STATUS)self.presolve( X.empty()? nullptr: X.data(), values( par, self.par().size(), "par" ) ); },
   py::arg("X")=std::vector<I>(),
   py::arg("par")=std::vector<double>(),
   "preprocess the model after setup, in the box X of the variables (their declared bounds if empty), with parameter values par: bound tightening, elimination and reformulations, by options.PRESOLVE, REDUCE, REFORM and REDCUTS. Returns the status (MINLCP.STATUS): SUCCESSFUL; INFEASIBLE if the set is proven empty; UNBOUNDED if some variables remain unbounded; INTERRUPTED. The tightened bounds are read from variable_bounds"
 )
 .def(
   "solve",
   []( MINLCP& self, bool const resume )
     { py::gil_scoped_release release;
       return (MINLCP::STATUS)self.solve( std::cout, resume ); },
   py::arg("resume")=false,
   "run the branch-and-prune search after presolve, or resume it from the current boxes with resume (e.g. after a limit, or with a tighter options.CVTOL). Returns the status (MINLCP.STATUS): SUCCESSFUL when every open box is below the tolerance; INFEASIBLE when no box is left; INTERRUPTED at a limit or with unresolved boxes; FAILED"
 )
 .def(
   "interrupt",
   []( MINLCP& self ){ self.interrupt(); },
   "interrupt the solvers of a search in progress"
 )
 .def_property_readonly(
   "status",
   []( MINLCP const& self ){ return self.get_status(); },
   "status after the last call to presolve or solve (MINLCP.STATUS), ABORTED before any"
 )
 .def_property_readonly(
   "open_boxes",
   []( MINLCP const& self ){ return self.open_boxes(); },
   "undetermined boxes, below the tolerance or still to be processed: one list of variable ranges per box"
 )
 .def_property_readonly(
   "inner_boxes",
   []( MINLCP const& self ){ return self.inner_boxes(); },
   "boxes proven inside the set: one list of variable ranges per box"
 )
 .def_property_readonly(
   "unresolved_boxes",
   []( MINLCP const& self ){ return self.unresolved_boxes(); },
   "undetermined boxes above the tolerance with no variable left to branch on (see options.SBPMINDIAM)"
 )
 .def_property_readonly(
   "outer_boxes",
   []( MINLCP const& self ){ return self.outer_boxes(); },
   "boxes proven to hold no point of the set, kept with options.OUTERBOXES (empty otherwise): the parts of the declared box removed by the presolve, then the outer boxes of the search; with the inner, open and unresolved boxes, they partition the box"
 )
 .def_property_readonly(
   "hull",
   []( MINLCP const& self ){ return self.hull(); },
   "hull of the inner, open and unresolved boxes: an enclosure of the set; empty if no box is left"
 )
 .def(
   "clusters",
   []( MINLCP const& self, double const rtol, double const atol ){ return self.clusters( rtol, atol ); },
   py::arg("rtol")=1e-4,
   py::arg("atol")=1e-8,
   "hulls of the clusters of adjacent undetermined boxes (open and unresolved)"
 )
 .def_property_readonly(
   "open_measure",
   []( MINLCP const& self ){ return self.open_measure(); },
   "largest measure among the open boxes"
 )
 .def_property_readonly(
   "inner_volume",
   []( MINLCP const& self ){ return self.volume( self.inner_nodes() ); },
   "total volume of the inner boxes over the variables counted in the measure; an integer variable counts its values"
 )
 .def_property_readonly(
   "open_volume",
   []( MINLCP const& self ){ return self.volume( self.open_nodes() ) + self.volume( self.unresolved_nodes() ); },
   "total volume of the undetermined boxes (open and unresolved) over the variables counted in the measure"
 )
 .def_property_readonly(
   "outer_volume",
   []( MINLCP const& self ){ return self.volume( self.outer_boxes() ); },
   "total volume of the outer boxes kept with OUTERBOXES, the parts of the declared box removed by the presolve included: with inner_volume and open_volume it adds up to the volume of the declared box, unless the presolve pins a variable to a single value"
 )
 .def_property_readonly(
   "nodes_processed",
   []( MINLCP const& self ){ return self.nodes_processed(); },
   "number of boxes processed by the search"
 )
 .def_property_readonly(
   "variable_bounds",
   []( MINLCP const& self ){ return self.variable_bounds(); },
   "bounds of the variables after presolve"
 )
 .def_property_readonly(
   "eliminated_variables",
   []( MINLCP const& self ){ return self.eliminated_variables(); },
   "indices of the variables eliminated in presolve"
 )
 .def(
   "output_nodes",
   []( MINLCP const& self, std::string const& open, std::string const& inner, bool const proj, unsigned const dprec,
       std::string const& outer )
     { std::ofstream oo( open );
       if( inner.empty() && outer.empty() ){ self.output_nodes( oo, proj, dprec ); return; }
       std::ofstream oi;
       if( !inner.empty() ) oi.open( inner );
       if( outer.empty() ){ self.output_nodes( oo, oi, proj, dprec ); return; }
       std::ofstream ox( outer );
       self.output_nodes( oo, oi, ox, proj, dprec ); },
   py::arg("open"),
   py::arg("inner")="",
   py::arg("proj")=false,
   py::arg("dprec")=6,
   py::arg("outer")="",
   "write the undetermined boxes to file open and, if given, the inner boxes to file inner and the outer boxes kept with options.OUTERBOXES to file outer: one box per line, lower and upper bound of each variable (with proj: the vertices of each box, for plotting)"
 )
;
}
