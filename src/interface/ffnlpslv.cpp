// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

// mc::FFNLPSLV embeds the solution of a parametric NLP (mc::NLPSLV) as an operation of an MC++
// DAG: its results (optimal value, solution point, constraint and bound multipliers) are
// functions of the parameters, which can be evaluated and differentiated in the DAG. The base
// class mc::FFOp is that of the MC++ module (pymcpp), which must be imported first; NLPSLV is
// bound by nlpslv.cpp, which must be registered before this file (mc_nlpslv before mc_ffnlpslv)
#include "ffnlpslv.hpp"
typedef mc::NLPSLV   NLPSLV;
typedef mc::FFNLPSLV FFNLPSLV;
typedef mc::NLPMAP   NLPMAP;
typedef mc::FFVar    FFVar;

namespace py = pybind11;

void mc_ffnlpslv( py::module_ &m )
{

// Errors of the operations (solver not set up, inconsistent sizes, no solution, no derivative,
// feature not available) raise RuntimeError, also from the evaluation of a DAG
py::register_exception_translator(
  []( std::exception_ptr p ){
    try{ if( p ) std::rethrow_exception( p ); }
    catch( NLPMAP::Exceptions const& e ){ PyErr_SetString( PyExc_RuntimeError, e.what().c_str() ); }
  }
);

py::class_<FFNLPSLV, mc::FFOp> pyFFNLPSLV( m, "FFNLPSLV", R"doc(
Solution of a parametric NLP as an operation of an MC++ DAG.

Calling the object with parameter values that are DAG variables, and an
NLPSLV that is set up, inserts one operation in the DAG of the parameter
values, whose results are the optimal value, the solution point, the
constraint multipliers and the bound multipliers of the NLP at these
parameter values. The results can be evaluated (DAG.eval, DAG.veval) and
differentiated (DAG.fdiff, DAG.bdiff) as any DAG variable: each evaluation
solves the NLP, or reuses a cached solution, and the derivatives are those
of the solution in the parameters from a sensitivity analysis.

The DAG holds a copy of the solver (policy COPY), which every operation on
that solver in that DAG shares: its options, reached with ``Op.NLP.options``,
apply to the next evaluation or differentiation, e.g.
``Op.NLP.options.ADJOINT = True``.
)doc" );

py::enum_<FFNLPSLV::KIND>( pyFFNLPSLV, "KIND" )
 .value( "SOLUTION", FFNLPSLV::SOLUTION, "The solution, or its derivatives of order `order` in the parameters" )
 .value( "TANGENT",  FFNLPSLV::TANGENT,  "The derivatives of the solution in a direction of the parameters" )
 .value( "ADJOINT",  FFNLPSLV::ADJOINT,  "The adjoint of the parameters for weights of the results of the solution" )
 .export_values()
;

py::enum_<FFNLPSLV::POLICY_TYPE>( pyFFNLPSLV, "POLICY" )
 .value( "SHALLOW",  FFNLPSLV::SHALLOW,  "The DAG refers to the NLPSLV object given, which must be kept alive as long as the DAG is used" )
 .value( "COPY",     FFNLPSLV::COPY,     "The DAG holds a copy of the NLPSLV object given: one per DAG" )
 .value( "TRANSFER", FFNLPSLV::TRANSFER, "Not available in Python: the DAG would delete an object that Python owns" )
 .export_values()
;

// Counters of the solves of the operations on a solver
py::class_<NLPMAP::Stats>( pyFFNLPSLV, "Stats", "Counters of the solves of the operations on a solver" )
 .def_readonly( "nsolve", &NLPMAP::Stats::nsolve, "Number of NLP solves" )
 .def_readonly( "nhit",   &NLPMAP::Stats::nhit,   "Number of evaluations answered from the cache" )
 .def_readonly( "ncopy",  &NLPMAP::Stats::ncopy,  "Number of solver copies made for concurrent evaluations" )
 .def_readonly( "ntan",   &NLPMAP::Stats::ntan,   "Number of directional derivatives computed (one linear solve each)" )
 .def_readonly( "nadj",   &NLPMAP::Stats::nadj,   "Number of adjoints computed (one transposed linear solve each)" )
 .def( "__repr__", []( NLPMAP::Stats const& s ){
     return "<FFNLPSLV.Stats nsolve=" + std::to_string( s.nsolve ) + " nhit=" + std::to_string( s.nhit )
          + " ncopy=" + std::to_string( s.ncopy ) + " ntan=" + std::to_string( s.ntan )
          + " nadj=" + std::to_string( s.nadj ) + ">"; } )
;

// Status of the sensitivity analysis of a solution
py::enum_<mc::NLPSENS::STATUS>( pyFFNLPSLV, "SENS_STATUS" )
 .value( "SUCCESSFUL", mc::NLPSENS::SUCCESSFUL, "Derivatives computed" )
 .value( "NOTKKT",     mc::NLPSENS::NOTKKT,     "Not an accurate KKT point" )
 .value( "DEGENERATE", mc::NLPSENS::DEGENERATE, "Bound or inequality constraint active with a zero multiplier" )
 .value( "SINGULAR",   mc::NLPSENS::SINGULAR,   "Singular system: dependent active constraints or singular reduced Hessian" )
 .value( "NOTSTRICT",  mc::NLPSENS::NOTSTRICT,  "Reduced Hessian not definite: not a strict local optimizer" )
 .value( "ABORTED",    mc::NLPSENS::ABORTED,    "No model, or no analysis yet" )
;

// A solution computed by the operations on a solver (read only)
py::class_<NLPMAP::Result, std::shared_ptr<NLPMAP::Result>>( pyFFNLPSLV, "Result", "A solution computed by the operations on a solver" )
 .def_readonly( "p",     &NLPMAP::Result::p,     "Parameter values" )
 .def_readonly( "x0",    &NLPMAP::Result::x0,    "Initial point given with the parameter values (empty if none)" )
 .def_readonly( "stat",  &NLPMAP::Result::stat,  "Status of the solver (NLPSLV.STATUS)" )
 .def_readonly( "sens",  &NLPMAP::Result::sens,  "Status of the sensitivity analysis (FFNLPSLV.SENS_STATUS; ABORTED if the solver returned no solution)" )
 .def_readonly( "msg",   &NLPMAP::Result::msg,   "Description of the outcome, where either status is not SUCCESSFUL" )
 .def_readonly( "val",   &NLPMAP::Result::val,   "Optimal value, solution point, constraint multipliers and bound multipliers (empty if the solver returned no solution)" )
 .def_readonly( "nsam",  &NLPMAP::Result::nsam,  "Number of multistart points of the solve (0: single solve)" )
 .def_readonly( "warm",  &NLPMAP::Result::warm,  "Whether the solve was warm-started" )
 .def_property_readonly( "jac", []( NLPMAP::Result const& r ){ return r.jac(); },
   "Derivatives of the results in the parameters, that of result k in parameter i at position k*np+i (empty unless sens is SUCCESSFUL)" )
;

pyFFNLPSLV
 .def( py::init<>(), "Construct an operation that is not inserted in a DAG yet" )
 .def( py::init<FFNLPSLV const&>(), "Copy constructor: the copy shares the solver of the operation" )
 .def(
   "__call__",
   []( FFNLPSLV& self, std::vector<FFVar> const& par, NLPSLV* nlp, FFNLPSLV::POLICY_TYPE policy ){
     if( policy == FFNLPSLV::TRANSFER ) throw std::invalid_argument( "FFNLPSLV: policy TRANSFER is not available in Python" );
     return self( par, nlp, policy );
   },
   py::arg("par"), py::arg("nlp"), py::arg_v("policy", FFNLPSLV::COPY, "FFNLPSLV.POLICY.COPY"), py::keep_alive<1,3>(),
   R"doc(
Insert the operation for the solver `nlp`, which must be set up, at the
parameter values `par`, and return its results: the optimal value, the
solution point, the constraint multipliers and the bound multipliers.
Every solve starts from the initial point of the solver (set_ini_decision).

Parameters
----------
par : list of FFVar
    Parameter values, as many as the parameters of the model, in one DAG.
nlp : NLPSLV
    Solver, set up. With policy COPY (default) the DAG holds a copy.
policy : FFNLPSLV.POLICY
    COPY or SHALLOW.
)doc" )
 .def(
   "__call__",
   []( FFNLPSLV& self, std::vector<FFVar> const& par, std::vector<FFVar> const& x0, NLPSLV* nlp,
       FFNLPSLV::POLICY_TYPE policy ){
     if( policy == FFNLPSLV::TRANSFER ) throw std::invalid_argument( "FFNLPSLV: policy TRANSFER is not available in Python" );
     return self( par, x0, nlp, policy );
   },
   py::arg("par"), py::arg("x0"), py::arg("nlp"), py::arg_v("policy", FFNLPSLV::COPY, "FFNLPSLV.POLICY.COPY"), py::keep_alive<1,4>(),
   "Same, with every solve starting from the point x0 (DAG variables, as many as the variables of the model)" )
 .def(
   "__call__",
   []( FFNLPSLV& self, size_t const dep, std::vector<FFVar> const& par, NLPSLV* nlp, FFNLPSLV::POLICY_TYPE policy ){
     if( policy == FFNLPSLV::TRANSFER ) throw std::invalid_argument( "FFNLPSLV: policy TRANSFER is not available in Python" );
     return FFVar( self( dep, par, nlp, policy ) );
   },
   py::arg("dep"), py::arg("par"), py::arg("nlp"), py::arg_v("policy", FFNLPSLV::COPY, "FFNLPSLV.POLICY.COPY"), py::keep_alive<1,4>(),
   "Same, returning result dep only" )
 .def(
   "__call__",
   []( FFNLPSLV& self, size_t const dep, std::vector<FFVar> const& par, std::vector<FFVar> const& x0, NLPSLV* nlp,
       FFNLPSLV::POLICY_TYPE policy ){
     if( policy == FFNLPSLV::TRANSFER ) throw std::invalid_argument( "FFNLPSLV: policy TRANSFER is not available in Python" );
     return FFVar( self( dep, par, x0, nlp, policy ) );
   },
   py::arg("dep"), py::arg("par"), py::arg("x0"), py::arg("nlp"), py::arg_v("policy", FFNLPSLV::COPY, "FFNLPSLV.POLICY.COPY"), py::keep_alive<1,5>(),
   "Same, with every solve starting from the point x0, returning result dep only" )
 .def_property_readonly(
   "NLP",
   []( FFNLPSLV const& self ) -> py::object {
     std::shared_ptr<NLPSLV> sp = self.share_object();
     if( !sp ) return py::none();
     // The NLPSLV of the DAG belongs to the home of the operation: the Python object returned
     // keeps that home alive, through a capsule holding a shared pointer to it
     py::object obj = py::cast( sp.get(), py::return_value_policy::reference );
     auto* hold = new std::shared_ptr<NLPSLV>( sp );
     py::capsule cap( hold, []( void* q ){ delete static_cast<std::shared_ptr<NLPSLV>*>( q ); } );
     py::detail::keep_alive_impl( obj, cap );
     return obj;
   },
   R"doc(
NLPSLV or None: The solver of the operation inserted last, None before the
first call. With policy COPY, the copy that the DAG holds, which every
operation on that solver in that DAG shares; its options apply to their next
evaluation or differentiation, e.g. ``Op.NLP.options.TANGENT = True``, or
``Op.NLP.options.NSAM = 8`` for a multistart search.
)doc" )
 .def_property_readonly( "attached", []( FFNLPSLV const& self ){ return self.attached(); },
   "Whether the object has inserted an operation in a DAG" )
 .def_property_readonly( "kind",  []( FFNLPSLV const& self ){ return self.kind(); },  "Kind of the operation (FFNLPSLV.KIND)" )
 .def_property_readonly( "order", []( FFNLPSLV const& self ){ return self.order(); }, "Order of differentiation of the operation (kind SOLUTION)" )
 .def( "stats", []( FFNLPSLV const& self ){ return self.stats(); },
   "Counters of the solves of the operations on the solver of NLP (FFNLPSLV.Stats)" )
 .def( "stats_all", []( FFNLPSLV const& self ){ return self.stats_all(); },
   "Counters of the solves of the operations on the solver of NLP, summed with those of the operations made from them in other DAGs" )
 .def( "last", []( FFNLPSLV const& self ){ return std::const_pointer_cast<NLPMAP::Result>( self.last() ); },
   "Latest solution computed by the operations on the solver of NLP (FFNLPSLV.Result), None before any" )
 .def( "reset", []( FFNLPSLV& self ){ self.reset(); },
   "Empty the cache of the solutions of the operations on the solver of NLP, and reset the counters" )
 .def( "__str__",  []( FFNLPSLV const& self ){ return self.name(); } )
 .def( "__repr__", []( FFNLPSLV const& self ){ return "<FFNLPSLV " + self.name() + ">"; } )
;
}
