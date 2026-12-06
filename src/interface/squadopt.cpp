// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <string>

// mc::SQuadOpt derives from mc::SQuad of MC++, which reformulates sparse polynomials as quadratic
// forms in a basis of monomials, and adds the optimal quadratization by mixed-integer programming.
// It is bound for the two kinds of sparse polynomials of the MC++ module, each as a subclass of
// the class that pymcpp binds for mc::SQuad:
//  - SQuadOpt, subclass of pymcpp.SQuad, on polynomials in indexed variables (SPoly)
//  - FFQuadOpt, subclass of pymcpp.FFQuad, on polynomials in DAG variables (FFPoly)
// Their options (SQuadOpt.Options, FFQuadOpt.Options) are subclasses of those of pymcpp too.
// The options of the MIP solver (Options.MIPSLV) are of the class MIPSLV.Options over
// mc::Interval: mipslv.cpp must be registered before this binder, and pymcpp imported
#include "interval.hpp"
#include "ffunc.hpp"
#include "spoly.hpp"
#include "mipslv.hpp"
#include "squadopt.hpp"

namespace py = pybind11;

namespace
{

template <typename KEY, typename COMP>
void bind_squadopt
( py::module_& m, char const* name, char const* base )
{
  typedef mc::SQuadOpt<KEY,COMP> SQO;
  typedef mc::SQuad<KEY,COMP>    SQ;
  typedef typename SQO::Options  OPT;
  typedef typename SQ::Options   OPTBASE;

  // Exceptions raise RuntimeError (those of mc::SQuad are translated by pymcpp)
  py::register_exception_translator(
    []( std::exception_ptr p ){
      try{ if( p ) std::rethrow_exception( p ); }
      catch( typename SQO::Exceptions& e ){ PyErr_SetString( PyExc_RuntimeError, e.what().c_str() ); }
    }
  );

  py::class_<SQO,SQ> pySQ( m, name,
    ( std::string( "Reformulation of sparse polynomials as quadratic forms in a basis of monomials, with the optimal quadratization by mixed-integer programming: pymcpp." ) + base + " with the method optimize and the options of its MIP solver" ).c_str() );

  py::class_<OPT,OPTBASE> pyOPT( pySQ, "Options",
    ( std::string( "Options of the reformulation (those of pymcpp." ) + base + ".Options) and of its optimization" ).c_str() );

  pyOPT
   .def( py::init<>() )
   .def( py::init<OPT const&>() )
   .def( "reset", []( OPT& self ){ self.reset(); }, "Reset options to default" )
   .def_readwrite( "MIPFIXEDBASIS", &OPT::MIPFIXEDBASIS, "Whether to restrict the candidate monomials to the basis of the greedy heuristic in optimize [Default: False]" )
   .def_readwrite( "MIPSYMCUTS",    &OPT::MIPSYMCUTS,    "Level of symmetry breaking cuts in optimize [Default: 2]" )
   .def_readwrite( "MIPSLV",        &OPT::MIPSLV,        "Options of the MIP solver of optimize (MIPSLV.Options); the solver must be GUROBI, for the bilinear terms of the MIP model" )
  ;

  pySQ
   .def(
     py::init<>()
   )
   .def(
     py::init<SQO const&>(),
     py::arg("other"),
     "copy of the quadratic forms and options; the state of the MIP optimization is not copied"
   )
   .def_property(
     "options",
     []( SQO& self ) -> OPT& { return self.options; },
     []( SQO& self, OPT const& opt ){ self.options = opt; },
     py::return_value_policy::reference_internal,
     "options (Options), of this object"
   )
   .def(
     "optimize",
     []( SQO& self, bool const warmstart ){ self.optimize( warmstart ); },
     py::arg("warmStart")=true,
     "minimize the number of auxiliary monomials with a MIP, which needs GUROBI; the quadratic forms are unchanged if the MIP is not solved (mip_failed)"
   )
   .def_property_readonly(
     "mip_failed",
     []( SQO const& self ){ return self.mip_failed(); },
     "whether the last call to optimize could not solve its MIP model"
   )
   .def(
     "release_mip",
     []( SQO& self ){ self.release_mip(); },
     "release the MIP model and its solver, e.g. its licence"
   )
  ;
}

} // end anonymous namespace

void mc_squadopt( py::module_ &m )
{
  bind_squadopt<unsigned,std::less<unsigned>>( m, "SQuadOpt", "SQuad" );
  bind_squadopt<mc::FFVar const*,mc::lt_FFVar>( m, "FFQuadOpt", "FFQuad" );
}
