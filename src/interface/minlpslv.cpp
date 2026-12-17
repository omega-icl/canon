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

// mc::MINLPSLV selects its local NLP solver (mc::NLPSLV) and its MIP solver (mc::MIPSLV) at
// run time, through options.NLPSLV.SOLVER and options.MIPSLV.SOLVER. The classes NLPSLV.Options
// and MIPSLV.Options of these options are bound in nlpslv.cpp and mipslv.cpp, which must be
// registered before this binder
#include "minlpslv.hpp"
typedef mc::BASE_NLP     BASE;
typedef mc::MINLPSLV<I>  MINLPSLV;

namespace py = pybind11;

void mc_minlpslv( py::module_ &m )
{

// MINLPSLV exceptions (incomplete setup, undefined parameter values, ...) raise RuntimeError, as
// do those of the NLP and MIP solvers (solver not available in this build, ...)
py::register_exception_translator(
  []( std::exception_ptr p ){
    try{ if( p ) std::rethrow_exception( p ); }
    catch( MINLPSLV::Exceptions& e ){ PyErr_SetString( PyExc_RuntimeError, e.what().c_str() ); }
  }
);

py::class_<MINLPSLV,BASE> pyMINLPSLV( m, "MINLPSLV", py::multiple_inheritance(),
  "Local solution of a mixed-integer nonlinear program declared on an MC++ DAG, by outer approximation or by\n"
  "branch-and-bound on the integer variables with a nonlinear program at each node; the NLP and MIP solvers are\n"
  "selected at run time (NLPSLV, MIPSLV)." );

pyMINLPSLV
 .def(
   py::init<>()
 )
#if defined( CANON__WITH_GAMS ) || defined( MC__WITH_GAMS ) || defined( CANON__WITH_MP ) || defined( CANON__WITH_AMPL )
 .def(
   "read",
   []( MINLPSLV& self, std::string const& filename, bool const init )
     { return self.read( filename, init ); },
   py::arg("file"),
   py::arg("init")=true,
   "read optimization model from file: GAMS model (.gms) with CANON__WITH_GAMS, AMPL .nl file with CANON__WITH_MP, AMPL .mod file with CANON__WITH_AMPL (the AMPL executable; environment variable AMPL_EXE to override it); returns False if the file cannot be read"
 )
#endif
 .def(
   "setup",
   []( MINLPSLV& self ){ self.setup(); },
   "setup optimization model, with the NLP solver options.NLPSLV.SOLVER; raises RuntimeError if that solver is not available in this build or cannot handle the model"
 )
 .def(
   "solve",
   []( MINLPSLV& self, std::vector<double> const& xini, std::vector<double> const& pval )
     { py::gil_scoped_release release; return self.optimize( xini.data(), nullptr, pval.data() ); },
   py::arg("ini")=std::vector<double>(),
   py::arg("par")=std::vector<double>(),
   "solve optimization model using local search, with the MIP solver options.MIPSLV.SOLVER; raises RuntimeError if that solver is needed and not available in this build"
 )
 .def_property_readonly(
   "solution",
   []( MINLPSLV const& self ){ return self.get_incumbent(); },
   py::return_value_policy::reference_internal,
   "incumbent solution of optimization model"
 )
 .def(
   "is_feasible",
   []( MINLPSLV& self, double const& tol ){ return self.is_feasible( tol ); },
   py::return_value_policy::reference_internal,
   "test feasibility of optimization model solution"
 )
;

py::enum_<MINLPSLV::STATUS>(pyMINLPSLV, "STATUS")
 .value("SUCCESSFUL", MINLPSLV::STATUS::SUCCESSFUL, "optimal solution found (within required accuracy)" )
 .value("INFEASIBLE", MINLPSLV::STATUS::INFEASIBLE, "model appears to be infeasible" )
 .value("UNBOUNDED", MINLPSLV::STATUS::UNBOUNDED, "model appears to be unbounded" )
 .value("INTERRUPTED", MINLPSLV::STATUS::INTERRUPTED, "resource limit reached" )
 .value("FAILURE", MINLPSLV::STATUS::FAILURE, "search terminated after numerical difficulties" )
 .value("ABORTED", MINLPSLV::STATUS::ABORTED, "critical error encountered" )
 .export_values()
;

py::class_<MINLPSLV::Options> pyMINLPSLVOptions( pyMINLPSLV, "Options",
  "Options of MINLPSLV: the method, its tolerances and limits, and the options of the NLP and MIP solvers." );

// After MINLPSLV.STATUS and MINLPSLV.Options are registered: the signature of a property is written when it is
// defined, with the C++ name of a type that pybind11 does not know yet
pyMINLPSLV
 .def_readwrite(
   "options",
   &MINLPSLV::options,
   "options (MINLPSLV.Options)"
 )
 .def_property_readonly(
   "status",
   []( MINLPSLV const& self ){ return self.get_status(); },
   py::return_value_policy::reference_internal,
   "status of optimization model solution"
 )
;

pyMINLPSLVOptions
 .def( py::init<>() )
 .def( py::init<MINLPSLV::Options const&>() )
 .def( "reset", []( MINLPSLV::Options& self ){ self.reset(); }, "Reset options to default" )
 .def_readwrite( "SEARCHALG",   &MINLPSLV::Options::SEARCHALG,  "Local search algorithm [Default: OA; Other: BB]" )
 .def_readwrite( "LINMETH",     &MINLPSLV::Options::LINMETH,    "Linearization method [Default: PENAL; Other: CVX]" )
 .def_readwrite( "FEASPUMP",    &MINLPSLV::Options::FEASPUMP,   "Apply feasibility pump strategy in OA algorithm [Default: true]" )
 .def_readwrite( "CORRINC",     &MINLPSLV::Options::CORRINC,    "Correct the incumbent for feasibility using KKT multipliers [Default: true]" )
 .def_readwrite( "ROOTCUT",     &MINLPSLV::Options::ROOTCUT,    "Add cut from root-node relaxation in master problem in OA algorithm [Default: true]" )
 .def_readwrite( "FEASTOL",     &MINLPSLV::Options::FEASTOL,    "Feasibility tolerance [Default: 1e-5]" )
 .def_readwrite( "CVATOL",      &MINLPSLV::Options::CVATOL,     "Convergence absolute tolerance [Default: 1e-3]" )
 .def_readwrite( "CVRTOL",      &MINLPSLV::Options::CVRTOL,     "Convergence relative tolerance [Default: 1e-3]" )
 .def_readwrite( "MAXITER",     &MINLPSLV::Options::MAXITER,    "Maximal number of iterations [Default: 20; 0=no limit]" )
 .def_readwrite( "CPMAX",       &MINLPSLV::Options::CPMAX,      "Maximum number of constraint propagation iterations [Default: 20; 0=no limit]" )
 .def_readwrite( "CPTHRES",     &MINLPSLV::Options::CPTHRES,    "Minimal improvement threshold for constraint propagation iteration [Default: 0.]" )
 .def_readwrite( "PENSOFT",     &MINLPSLV::Options::PENSOFT,    "Penalty weight in soft constraints [Default: 1e3 ]" )
 .def_readwrite( "MSLOC",       &MINLPSLV::Options::MSLOC,      "Number of multistart local search [Default: 8]" )
 .def_readwrite( "TIMELIMIT",   &MINLPSLV::Options::TIMELIMIT,  "Maximum run-time of a solve (in seconds), setup included [Default: 600]" )
 .def_readwrite( "DISPLEVEL",   &MINLPSLV::Options::DISPLEVEL,  "Display level during solve [Default: 1]" )
 .def_readwrite( "SBBTHREADS",  &MINLPSLV::Options::SBBTHREADS, "Number of worker threads in the BB algorithm [Default: 1]" )
 .def_readwrite( "SBBLAZYPRUNE",&MINLPSLV::Options::SBBLAZYPRUNE, "Lazy pruning of nodes in the parallel BB algorithm [Default: true]" )
 .def_readwrite( "SBBDISPFREQ", &MINLPSLV::Options::SBBDISPFREQ, "Minimum interval (in seconds) between progress displays in the BB algorithm [Default: 0=every node]" )
 .def_readwrite( "NLPSLV",      &MINLPSLV::Options::NLPSLV,     "NLP local solver options (NLPSLV.Options), including the solver NLPSLV.SOLVER used at the next setup" )
 .def_readwrite( "MIPSLV",      &MINLPSLV::Options::MIPSLV,     "MIP master solver options (MIPSLV.Options), including the solver MIPSLV.SOLVER used at the next solve" )
 .def_readwrite( "POLIMG",      &MINLPSLV::Options::POLIMG,     "Polyhedral relaxation options" )
;

py::enum_<MINLPSLV::Options::ALGORITHM>(pyMINLPSLVOptions, "ALGORITHM")
 .value("OA", MINLPSLV::Options::ALGORITHM::OA, "Outer-approximation algorithm")
 .value("BB", MINLPSLV::Options::ALGORITHM::BB, "Branch-and-bound algorithm")
 .export_values()
;

py::enum_<MINLPSLV::Options::LINEARIZATION>(pyMINLPSLVOptions, "LINEARIZATION")
 .value("CVX",   MINLPSLV::Options::LINEARIZATION::CVX,   "Direct linearization of cost and constraints at NLP solution point (assumes convexity)")
 .value("PENAL", MINLPSLV::Options::LINEARIZATION::PENAL, "Softening and relaxation of constraints in MIP subproblem (does not assume convexity)")
 .export_values()
;
}

