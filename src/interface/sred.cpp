// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <set>
#include <sstream>
#include <string>
#include <vector>

// mc::SRed searches for reduction constraints: polynomial constraints implied by the equality
// constraints of a model, obtained by multiplying or dividing them by variables, through which
// monomials can be linearized. It is bound for the two kinds of sparse polynomials of the MC++
// module:
//  - SRed, on polynomials in indexed variables (SPoly, with monomials SMon)
//  - FFRed, on polynomials in DAG variables (FFPoly, with monomials FFMon)
// The options of the MIP solver (Options.MIPSLV) are of the class MIPSLV.Options over
// mc::Interval: mipslv.cpp must be registered before this binder
#include "interval.hpp"
#include "ffunc.hpp"
#include "spoly.hpp"
#include "mipslv.hpp"
#include "sred.hpp"

namespace py = pybind11;

namespace
{

template <typename KEY, typename COMP>
void bind_sred
( py::module_& m, char const* name, char const* poly )
{
  typedef mc::SRed<KEY,COMP>  SR;
  typedef mc::SPoly<KEY,COMP> POL;
  typedef mc::SMon<KEY,COMP>  MON;
  typedef typename SR::Options OPT;

  // Exceptions raise RuntimeError
  py::register_exception_translator(
    []( std::exception_ptr p ){
      try{ if( p ) std::rethrow_exception( p ); }
      catch( typename SR::Exceptions& e ){ PyErr_SetString( PyExc_RuntimeError, e.what().c_str() ); }
    }
  );

  py::class_<SR> pySR( m, name,
    "Reduction constraints of a set of sparse polynomial equality constraints (reduced RLT): new equality\n"
    "constraints obtained by multiplying or dividing the constraints by monomials of their variables, searched in one\n"
    "graph by a MIP, which make some monomials of the model linear in others -- tightening its relaxation." );

  py::class_<OPT> pyOPT( pySR, "Options", "Options of the search of reduction constraints" );

  py::enum_<typename OPT::PRIORITY_TYPE>( pyOPT, "PRIORITY_TYPE" )
   .value( "COUNT",  OPT::COUNT,  "Monomials found in most reduction constraints first" )
   .value( "DEGREE", OPT::DEGREE, "Monomials of highest degree first" )
   .export_values()
  ;

  py::enum_<typename OPT::SELECT_TYPE>( pyOPT, "SELECT_TYPE" )
   .value( "MATCH", OPT::MATCH, "Maximum matching between the products and the new monomials they create" )
   .value( "MIP",   OPT::MIP,   "Mixed-integer program, or its linear relaxation with MIPSLV.CONTRELAX" )
   .export_values()
  ;

  pyOPT
   .def( py::init<>() )
   .def( py::init<OPT const&>() )
   .def( "reset", []( OPT& self ){ self.reset(); }, "Reset options to default" )
   .def_readwrite( "ORDER",     &OPT::ORDER,     "Reduction order [Default: 1]" )
   .def_readwrite( "NODIV",     &OPT::NODIV,     "Whether the constraints are only multiplied by variables, not divided. A reduction constraint obtained with a division is only implied by the constraints where the divider is not zero: see NODIVVAR [Default: True]" )
   .def_property( "NODIVVAR",
     []( OPT const& self ){ return self.NODIVVAR; },
     []( OPT& self, py::iterable const& vars ){
       typename SR::set_SVar excl;
       for( auto const& var : vars ) excl.insert( var.template cast<KEY>() );
       self.NODIVVAR.swap( excl ); },
     "Variables excluded from the dividers when divisions are enabled (NODIV False), e.g. those whose range contains zero: no constraint is divided by a monomial that holds one of them; they are still used as multipliers. Assign a collection of variables (the set returned is a copy); DAG variables must be kept alive, like those of the polynomials [Default: empty]" )
   .def_readwrite( "REDTOL",    &OPT::REDTOL,    "Tolerance to penalize operations that do not create redundancy [Default: 1e-3]" )
   .def_readwrite( "ZEROTOL",   &OPT::ZEROTOL,   "Tolerance on the polynomial coefficients in reduction constraints [Default: machine precision]" )
   .def_readwrite( "RKATOL",    &OPT::RKATOL,    "Absolute tolerance for rank computation [Default: machine precision]" )
   .def_readwrite( "RKRTOL",    &OPT::RKRTOL,    "Relative tolerance for rank decisions: pivots, linear independence of the reduction constraints, rank computation [Default: 1e-10]" )
   .def_property( "LINPRIO",
     []( OPT const& self ){ return (typename OPT::PRIORITY_TYPE)self.LINPRIO; },
     []( OPT& self, typename OPT::PRIORITY_TYPE const p ){ self.LINPRIO = p; },
     "Priority for the monomials to linearize: those found in most reduction constraints first, or those of highest degree first [Default: COUNT; Other: DEGREE]" )
   .def_property( "SELECT",
     []( OPT const& self ){ return (typename OPT::SELECT_TYPE)self.SELECT; },
     []( OPT& self, typename OPT::SELECT_TYPE const t ){ self.SELECT = t; },
     "Selection of the products passed to the elimination, when not all of them are (see ALLMAX): by maximum matching, without solver, or by mixed-integer program with MIPSLV -- its linear relaxation with MIPSLV.CONTRELAX has the same solution [Default: MATCH; Other: MIP]" )
   .def_readwrite( "PRUNE",     &OPT::PRUNE,     "Whether to remove the products that are combinations of other products through the identities f_i*f_j - f_j*f_i = 0 [Default: True]" )
   .def_readwrite( "ALLMAX",    &OPT::ALLMAX,    "Largest number of products for which all of them are passed to the elimination (exhaustive search), after removing those with a new monomial found in no other product; a selection is made beyond, or always if 0 [Default: 500000]" )
   .def_readwrite( "FILLMAX",   &OPT::FILLMAX,   "Largest growth of the number of coefficients in the elimination of all the products (see ALLMAX), as a multiple of their number at the start: beyond it the search stops being exhaustive, and the elimination is made on a selection of the products; 0 for no limit [Default: 3]" )
   .def_readwrite( "PRODMAX",   &OPT::PRODMAX,   "Largest number of products that are enumerated -- the number of constraints times the number of monomials of degree 1 up to the order in the participating variables. If ORDER gives more, the search is made at the highest order that does not, and is not made if order 1 gives more (see the property order); 0 for no limit [Default: 5000000]" )
   .def_readwrite( "TIMELIMIT", &OPT::TIMELIMIT, "Time limit of a search, in seconds of wall-clock time: a search that takes longer is stopped, and returns the reduction constraints of the orders it has completed (see the properties interrupted and order) [Default: 600]" )
   .def_readwrite( "MIPSLV",    &OPT::MIPSLV,    "Options of the MIP solver for SELECT = MIP (MIPSLV.Options), including the solver MIPSLV.SOLVER among those in this build" )
   .def_readwrite( "DISPLEVEL", &OPT::DISPLEVEL, "Display level of the reduction procedure [Default: 0]" )
   .def_readwrite( "DISPLEN",   &OPT::DISPLEN,   "Number of digits displayed for the coefficients [Default: 5]" )
  ;

  pySR
   .def(
     py::init<>()
   )
   .def( "__str__", []( SR const& self ){ std::ostringstream os; os << self; return os.str(); } )
   .def_readwrite(
     "options",
     &SR::options,
     "options (Options), of this object"
   )
   .def(
     "set_parameter",
     []( SR& self, py::iterable const& par ){
       typename SR::set_SVar Par;
       for( auto const& var : par ) Par.insert( var.template cast<KEY>() );
       self.set_parameter( Par ); },
     py::arg("par")=py::tuple(),
     "declare the variables par as parameters, in place of any declared before (none without argument): they are treated like coefficients, so that the reduction constraints hold for all their values. A monomial stands for its part in the other variables; parameters are neither multipliers nor dividers; terms cancel only if they hold the same parameters; the monomials linearized are those whose coefficients in the reduction constraints hold no parameter. To be called before set_monomials and search_reductions. DAG variables must be kept alive, like those of the polynomials"
   )
   .def_property_readonly(
     "SetPar",
     []( SR const& self ){ return self.SetPar(); },
     "parameters declared with set_parameter"
   )
   .def(
     "set_monomials",
     []( SR& self, std::vector<POL> const& pol, bool const append )
       { self.set_monomials( pol.size(), pol.data(), &POL::mapmon, append ); },
     py::arg("pol"),
     py::arg("APPEND")=false,
     ( std::string( "set the monomials of the model to those of the polynomials pol (list of " ) + poly + "), or add them if APPEND: a monomial that the reduction constraints bring in beyond these counts as new" ).c_str()
   )
   .def(
     "set_monomials",
     []( SR& self, std::set<unsigned> const& ndx, std::vector<POL> const& pol, bool const append )
       { if( !ndx.empty() && *ndx.rbegin() >= pol.size() ) throw std::out_of_range( "index of a polynomial out of range" );
         self.set_monomials( ndx, pol.data(), &POL::mapmon, append ); },
     py::arg("ndx"),
     py::arg("pol"),
     py::arg("APPEND")=false,
     "the same with the polynomials of pol at the positions ndx"
   )
   .def(
     "search_reductions",
     []( SR& self, std::vector<POL> const& pol, bool const linearize )
       { return self.search_reductions( pol.size(), pol.data(), &POL::mapmon, linearize ); },
     py::arg("pol"),
     py::arg("LINEARIZE")=true,
     "search for reduction constraints implied by the polynomial equality constraints pol = 0 (RedCtr); with LINEARIZE, also for the monomials that they linearize (ElimMon), and returns their number, else the number of reduction constraints. Raises RuntimeError with SELECT = MIP if the MIP solver is not in this build"
   )
   .def(
     "search_reductions",
     []( SR& self, std::set<unsigned> const& ndx, std::vector<POL> const& pol, bool const linearize )
       { if( !ndx.empty() && *ndx.rbegin() >= pol.size() ) throw std::out_of_range( "index of a polynomial out of range" );
         return self.search_reductions( ndx, pol.data(), &POL::mapmon, linearize ); },
     py::arg("ndx"),
     py::arg("pol"),
     py::arg("LINEARIZE")=true,
     "the same with the equality constraints of pol at the positions ndx"
   )
   .def_property_readonly(
     "RedCtr",
     []( SR const& self ){ return self.RedCtr(); },
     ( std::string( "reduction constraints, as polynomials (" ) + poly + ") equal to zero; linearly independent of each other and of the constraints" ).c_str()
   )
   .def_property_readonly(
     "ElimMon",
     []( SR& self ){ return std::vector<MON>( self.ElimMon().begin(), self.ElimMon().end() ); },
     "monomials that the reduction constraints linearize: each can be replaced by a variable, which the reduction constraints make equal to the monomial"
   )
   .def_property_readonly(
     "UsedCtr",
     []( SR const& self ){ return self.UsedCtr(); },
     "positions of the constraints that were multiplied or divided to obtain the reduction constraints; their monomials are never in ElimMon, and they are to be kept as they are when the monomials in ElimMon are replaced by variables"
   )
   .def_property_readonly(
     "mip_failed",
     []( SR const& self ){ return self.mip_failed(); },
     "whether the last search could not solve its MIP model (with SELECT = MIP)"
   )
   .def_property_readonly(
     "exhaustive",
     []( SR const& self ){ return self.exhaustive(); },
     "whether the last search passed all the products that can take part in a reduction constraint to the elimination, at its highest order (see ALLMAX, FILLMAX)"
   )
   .def_property_readonly(
     "interrupted",
     []( SR const& self ){ return self.interrupted(); },
     "whether the last search was stopped because it took longer than TIMELIMIT: it then returns the reduction constraints of the orders it has completed (see order)"
   )
   .def_property_readonly(
     "order",
     []( SR const& self ){ return self.order(); },
     "highest order completed by the last search: ORDER, or a lower one if the number of products exceeded PRODMAX or if the search was stopped at the time limit -- 0 if no order was completed"
   )
   .def(
     "release_mip",
     []( SR& self ){ self.release_mip(); },
     "release the MIP model and its solver, e.g. its licence"
   )
  ;
}

} // end anonymous namespace

void mc_sred( py::module_ &m )
{
  bind_sred<unsigned,std::less<unsigned>>( m, "SRed", "SPoly" );
  bind_sred<mc::FFVar const*,mc::lt_FFVar>( m, "FFRed", "FFPoly" );
}
