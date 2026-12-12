// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <map>
#include <set>
#include <sstream>
#include <vector>

// mc::SElimEnv eliminates variables of a DAG through equality constraints that can be inverted
// for them; a MIP selects which variable is eliminated through which constraint.
// The options of the MIP solver (Options.MIPSLV) are of the class MIPSLV.Options over
// mc::Interval, and those of the decomposition of the expressions (Options.SLIFT) are bound in
// the MC++ module: mipslv.cpp must be registered before this binder
#include "interval.hpp"
#include "mipslv.hpp"
#include "selim.hpp"

namespace py = pybind11;
typedef mc::SElimEnv SELIM;

namespace
{

// A DAG expression of the eliminations, as a copy that keeps the environment -- hence the DAG
// that it was set with -- alive
py::object expression
( py::handle self, mc::FFVar const* var )
{
  if( !var ) return py::none();
  py::object o = py::cast( *var, py::return_value_policy::copy );
  py::detail::keep_alive_impl( o, self );
  return o;
}

} // end anonymous namespace

void mc_selim( py::module_ &m )
{

// Exceptions raise RuntimeError
py::register_exception_translator(
  []( std::exception_ptr p ){
    try{ if( p ) std::rethrow_exception( p ); }
    catch( SELIM::Exceptions const& e ){ PyErr_SetString( PyExc_RuntimeError, e.what().c_str() ); }
  }
);

py::class_<SELIM> pySELIM( m, "SElim",
  "Elimination of variables through the equality constraints of an MC++ DAG that can be solved for them: the\n"
  "variables to eliminate and their constraints selected by a MIP or a greedy heuristic, and the expressions of the\n"
  "eliminated variables in terms of the others." );

typedef SELIM::Options OPT;
py::class_<OPT> pyOPT( pySELIM, "Options", "Options of SElim" );

pyOPT
 .def( py::init<>() )
 .def( py::init<OPT const&>() )
 .def_readwrite( "MULTMAX",  &OPT::MULTMAX,  "Maximal multiplicity of eliminated variables [Default: 0=no limit]" )
 .def_readwrite( "ELIMLIN",  &OPT::ELIMLIN,  "Whether to invert linear operations [Default: True]" )
 .def_readwrite( "ELIMMLIN", &OPT::ELIMMLIN, "Whether to invert multilinear operations [Default: True]" )
 .def_readwrite( "ELIMNLIN", &OPT::ELIMNLIN, "Set of invertible nonlinear operations (FFInv.Options.NLINV of the MC++ module); assign a set, a set that is read is a copy" )
 .def_readwrite( "SLIFT",    &OPT::SLIFT,    "Options for the decomposition of the expressions (SLift.Options of the MC++ module)" )
 .def_readwrite( "MIPSLV",   &OPT::MIPSLV,   "Options of the MIP solver selecting the eliminations (MIPSLV.Options), including the solver MIPSLV.SOLVER among those in this build" )
 .def_readwrite( "DISPFULL", &OPT::DISPFULL, "Whether to display a full subgraph of the expressions [Default: False]" )
;

typedef std::map<mc::FFVar,double,mc::lt_FFVar>    t_wei;
typedef std::map<mc::FFVar,mc::FFVar,mc::lt_FFVar> t_ctr;

pySELIM
 .def(
   py::init<>()
 )
 .def(
   py::init<mc::FFGraph*>(),
   py::arg("dag"),
   py::keep_alive<1,2>(),
   "environment for the DAG dag"
 )
 .def( "__str__", []( SELIM const& self ){ std::ostringstream os; os << self; return os.str(); } )
 .def_readwrite(
   "options",
   &SELIM::options,
   "options (Options), of this object"
 )
 .def(
   "set",
   []( SELIM& self, mc::FFGraph* dag ){ self.set( dag ); },
   py::arg("dag"),
   py::keep_alive<1,2>(),
   "set the DAG of the expressions, and erase the eliminations"
 )
 .def(
   "reset",
   []( SELIM& self ){ self.reset(); },
   "erase the eliminations"
 )
 .def(
   "process",
   []( SELIM& self, std::vector<mc::FFVar> const& ctr, t_wei const& wei, t_ctr const& ctrvar, bool const add2dag,
       t_wei const& weictr )
     { self.process( ctr, wei, ctrvar, add2dag, weictr ); },
   py::arg("ctr"),
   py::arg("weiVar")=t_wei(),
   py::arg("ctrVar")=t_ctr(),
   py::arg("add2dag")=true,
   py::arg("weiCtr")=t_wei(),
   "search for variables to eliminate through the equality constraints ctr = 0 (list of FFVar), and build their expressions in the DAG if add2dag. weiVar is a dictionary { variable: weight }: the variables of largest total weight are eliminated, and a variable with a non-positive weight is kept; ctrVar is a dictionary { variable: constraint } of eliminations that are imposed; weiCtr is a dictionary { constraint: weight } of weights added to the total for each constraint used, e.g. small negative ones to prefer some constraints among selections of the same weight. Raises RuntimeError if the MIP solver is not in this build or fails"
 )
 .def(
   "process",
   []( SELIM& self, std::set<unsigned> const& ndx, std::vector<mc::FFVar> const& ctr, t_wei const& wei,
       t_ctr const& ctrvar, bool const add2dag, t_wei const& weictr )
     { if( !ndx.empty() && *ndx.rbegin() >= ctr.size() ) throw std::out_of_range( "index of a constraint out of range" );
       self.process( ndx, ctr, wei, ctrvar, add2dag, weictr ); },
   py::arg("ndx"),
   py::arg("ctr"),
   py::arg("weiVar")=t_wei(),
   py::arg("ctrVar")=t_ctr(),
   py::arg("add2dag")=true,
   py::arg("weiCtr")=t_wei(),
   "the same with the constraints of ctr at the positions ndx"
 )
 .def_property_readonly(
   "VarElim",
   []( py::object self )
     { py::list l;
       for( auto const& [pvar,pctr,pexpr] : self.cast<SELIM&>().VarElim() )
         l.append( py::make_tuple( expression( self, pvar ), expression( self, pctr ), expression( self, pexpr ) ) );
       return l; },
   "eliminations in a feasible order, as tuples (variable, constraint it is eliminated through, expression of the variable in the other variables); the expression is None without add2dag"
 )
 .def_property_readonly(
   "VarIndep",
   []( py::object self )
     { py::list l;
       for( auto const& pvar : self.cast<SELIM&>().VarIndep() ) l.append( expression( self, pvar ) );
       return l; },
   "variables of the constraints that are left after elimination"
 )
 .def(
   "release_mip",
   []( SELIM& self ){ self.release_mip(); },
   "release the MIP model and its solver, e.g. its licence"
 )
;

}
