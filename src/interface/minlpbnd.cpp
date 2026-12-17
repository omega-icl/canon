// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <sstream>
#include <stdexcept>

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

// mc::MINLPBND bounds a factorable MINLP with polyhedral relaxations: relaxation bound, bound
// at a point, and bound tightening, on the model as reformulated with the methods of its base
// class mc::MINLPREF. The MIP solver of the relaxations is selected at run time in
// options.MIPSLV.SOLVER, and is read as a MIPSLV object after a solve (relax_solver).
// The binders mipslv.cpp and minlpref.cpp must be registered before this one; the options of
// MC++ classes (POLIMG, SCMODEL) are bound in the MC++ module, as are the enumerations of the
// bases (SQuad.Options.BASIS_TYPE) and of the products (SPolyBnd.PRODUCT_TYPE) that SCPOLY takes
#include "minlpbnd.hpp"
typedef mc::MINLPREF<I>  MINLPREF;
typedef mc::MINLPBND<I>  MINLPBND;
typedef mc::MIPSLV<I>    MIPSLV;

namespace py = pybind11;

namespace
{

// Access to the DAG of the reformulated model and to the MIP solver
struct MINLPBND_ACCESS : public MINLPBND
{
  using MINLPREF::_dag;
  using MINLPREF::_nX;
  using MINLPREF::_nX0;
  using MINLPREF::_nX1;
  using MINLPREF::_lifted_values;
  using MINLPBND::_MIPSLV;
};

// Values of all the variables of the reformulated model at the point x: as given, or with the
// lifted variables evaluated from their expressions if x holds the original variables only
std::vector<double> full_point
( MINLPBND& self, std::vector<double> const& x, double const* par )
{
  unsigned const nX  = self.*(&MINLPBND_ACCESS::_nX), nX0 = self.*(&MINLPBND_ACCESS::_nX0),
                 nX1 = self.*(&MINLPBND_ACCESS::_nX1);
  if( x.size() == nX ) return x;
  if( x.size() != nX0 || nX1 != nX0 )
    throw std::invalid_argument( "x: " + std::to_string( x.size() ) + " values given, "
      + std::to_string( nX ) + " expected for all the variables"
      + ( nX1 == nX0? " or " + std::to_string( nX0 ) + " for the original variables": std::string() ) );
  return (self.*(&MINLPBND_ACCESS::_lifted_values))( x.data(), par );
}

// mc::MINLPREF::setup and mc::MINLPBND::deep_copy_from delete the DAG of the reformulated model,
// and the latter the MIP solver too, which would leave the expressions, the DAG and the solver
// already handed to Python dangling. They are taken from the object beforehand, and kept for as
// long as the object -- the solver without its model
void retire_dag
( py::handle self )
{
  mc::FFGraph*& dag = self.cast<MINLPBND&>().*(&MINLPBND_ACCESS::_dag);
  if( !dag ) return;
  py::capsule holder( dag, []( void* p ){ delete static_cast<mc::FFGraph*>( p ); } );
  dag = nullptr;
  py::detail::keep_alive_impl( self, holder );
}

void retire_solver
( py::handle self )
{
  MIPSLV*& slv = self.cast<MINLPBND&>().*(&MINLPBND_ACCESS::_MIPSLV);
  if( !slv ) return;
  slv->release();
  py::capsule holder( slv, []( void* p ){ delete static_cast<MIPSLV*>( p ); } );
  slv = nullptr;
  py::detail::keep_alive_impl( self, holder );
}

// Point, box or parameter values over the variables or parameters of the model as it was set
// (before reformulation): none if empty, else of that size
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

// Incumbent value: none, or a number
struct Incumbent
{
  Incumbent( py::object const& inc ) : set( !inc.is_none() ), val( set? inc.cast<double>(): 0. ) {}
  double const* ptr() const { return set? &val: nullptr; }
  bool set; double val;
};

} // end anonymous namespace

void mc_minlpbnd( py::module_ &m )
{

py::class_<MINLPBND,MINLPREF> pyMINLPBND( m, "MINLPBND", py::multiple_inheritance(),
  "Rigorous bounds on the global solution value of a nonlinear or mixed-integer nonlinear program declared on an\n"
  "MC++ DAG: polyhedral relaxations of the DAG -- decomposition-relaxation-linearization, sparse Chebyshev models,\n"
  "quadratic and polynomial cuts, piecewise refinement -- solved by the MIP solver, with constraint propagation and\n"
  "optimization-based bound tightening.  The reformulations of MINLPREF come first." );

// Options for the polynomial parts of the Chebyshev models

typedef MINLPBND::Options::SCPOLY_OPTIONS OPTSCPOLY;
typedef decltype(MINLPREF::Options::POLYREL::SQUAD) OPTSQUAD;
typedef OPTSQUAD::BASIS_TYPE BASIS_TYPE;
py::class_<OPTSCPOLY,MINLPREF::Options::POLYREL> pyOptionsSCPOLY( pyMINLPBND, "OptionsSCPOLY",
  "Options for the polynomial parts of the sparse Chebyshev models of the functions (relaxations SCDRL and SCQ): their monomials and the cuts of their quadratic forms" );
pyOptionsSCPOLY
 .def( py::init<>() )
 .def( py::init<OPTSCPOLY const&>() )
 .def( "reset", []( OPTSCPOLY& self ){ self.reset(); }, "Reset options to default" )
 .def_property( "BASIS",
   []( OPTSCPOLY const& self ){ return (BASIS_TYPE)self.BASIS; },
   []( OPTSCPOLY& self, BASIS_TYPE const b ){ self.BASIS = b; },
   "Basis of the monomials that the cuts of SCDRL are linear in [Default: CHEB=products of Chebyshev polynomials in the scaled variables of the models; MONOM=monomials, in the scaled variables with SCALE and in the model variables otherwise]. The models are propagated in the Chebyshev basis (SCMODEL) and converted afterwards; the basis of the quadratic forms of SCQ is SQUAD.BASIS, with the same meaning" )
 .def_readwrite( "SCALE",   &OPTSCPOLY::SCALE,   "Whether the monomials of the monomial basis (BASIS for SCDRL, SQUAD.BASIS for SCQ) are in the variables scaled to [-1,1], rather than in the model variables. The model variables (False) are refused in this release: a relaxation with them raises RuntimeError (MC++ 5.2.1 converts a model in several variables wrongly; corrected in MC++ 5.2.2) [Default: True]" )
 .def_readwrite( "PRODUCT", &OPTSCPOLY::PRODUCT, "How a monomial with three basis functions or more is relaxed by SCDRL [Default: BILINEAR=a chain of binary products, whose partial products are shared between the monomials and take breakpoints in refine_polrelax; MULTILINEAR=the envelopes of the multilinear term where the ranges of the basis functions are centred at zero, as those of Chebyshev polynomials are, and the chain otherwise]. The monomials in the model variables (BASIS = MONOM without SCALE) are chains whatever this option" )
;
// The enumerations of pymcpp, as attributes of the class
pyOptionsSCPOLY.attr( "MONOM" )       = py::cast( BASIS_TYPE( OPTSQUAD::MONOM ) );
pyOptionsSCPOLY.attr( "CHEB" )        = py::cast( BASIS_TYPE( OPTSQUAD::CHEB ) );
pyOptionsSCPOLY.attr( "BILINEAR" )    = py::cast( OPTSCPOLY::PRODUCT_TYPE( OPTSCPOLY::BILINEAR ) );
pyOptionsSCPOLY.attr( "MULTILINEAR" ) = py::cast( OPTSCPOLY::PRODUCT_TYPE( OPTSCPOLY::MULTILINEAR ) );

// Options

py::class_<MINLPBND::Options,MINLPREF::Options> pyMINLPBNDOptions( pyMINLPBND, "Options",
  "Options of MINLPBND: those of the reformulations (MINLPREF.Options), the relaxation methods, bound tightening, and\n"
  "the options of the MIP solver (MIPSLV)." );

py::enum_<MINLPBND::Options::BKPT_VARS>( pyMINLPBNDOptions, "BKPT_VARS" )
 .value( "ALLVARS",   MINLPBND::Options::BKPT_VARS::ALLVARS,   "every variable of the polyhedral image that takes part in cuts, intermediate factors included" )
 .value( "MODELVARS", MINLPBND::Options::BKPT_VARS::MODELVARS, "variables of the reformulated model: original, lifted and auxiliary" )
 .value( "ORIGVARS",  MINLPBND::Options::BKPT_VARS::ORIGVARS,  "variables of the original model" )
 .export_values()
;

py::enum_<MINLPBND::Options::RELAX>( pyMINLPBNDOptions, "RELAX" )
 .value( "DRL",   MINLPBND::Options::RELAX::DRL,   "McCormick-derived polyhedral cuts" )
 .value( "DRLQ",  MINLPBND::Options::RELAX::DRLQ,  "McCormick-derived polyhedral and quadratic cuts, after quadratize_polynomial_functions" )
 .value( "SCDRL", MINLPBND::Options::RELAX::SCDRL, "Chebyshev-derived polyhedral cuts (SCMODPROP, SCMODCUTS)" )
 .value( "SCQ",   MINLPBND::Options::RELAX::SCQ,   "Chebyshev-derived polyhedral and quadratic cuts (SCMODPROP, SCMODCUTS)" )
 .export_values()
;

pyMINLPBNDOptions
 .def( py::init<>() )
 .def( py::init<MINLPBND::Options const&>() )
 .def( "reset", []( MINLPBND::Options& self ){ self.reset(); }, "Reset options to default" )
 .def( "reset_search",
       []( MINLPBND::Options& self, bool const presolve, bool const reduced, bool const nonconvex )
         { self.reset_search( presolve, reduced, nonconvex ); },
       py::arg("presolve"), py::arg("reduced")=false, py::arg("nonconvex")=false,
       "Reset options to the defaults of a bounder in a complete search (MINLGO, MINLCP): the bounder of the presolve if presolve, else that of the search; reduced for a reduced-space search with elimination of variables; nonconvex for a relaxation that retains quadratic, nonlinear and disjunctive terms for the MIP solver" )
 .def( "__str__", []( MINLPBND::Options const& self ){ std::ostringstream os; self.display( os ); return os.str(); } )
 .def_readwrite( "RELAXMETH", &MINLPBND::Options::RELAXMETH, "Set of relaxation methods (RELAX) [Default: {DRL}]; assign a set, a set that is read is a copy" )
 .def_readwrite( "SUBSETDRL", &MINLPBND::Options::SUBSETDRL, "Exclusion from the McCormick-derived relaxation [Default: 0=none; 1=non-polynomial functions; 2=polynomial functions]" )
 .def_readwrite( "SUBSETSCM", &MINLPBND::Options::SUBSETSCM, "Exclusion from the Chebyshev-derived relaxation [Default: 0=none; 1=non-polynomial functions; 2=polynomial functions]" )
 .def_readwrite( "OBBTMIG",   &MINLPBND::Options::OBBTMIG,   "Minimum variable range for bound tightening [Default: 1e-6]" )
 .def_readwrite( "OBBTMAX",   &MINLPBND::Options::OBBTMAX,   "Maximum rounds of optimization-based bound tightening [Default: 5; 0=none]" )
 .def_readwrite( "OBBTTHRES", &MINLPBND::Options::OBBTTHRES, "Threshold for repeating optimization-based bound tightening: minimum relative reduction in any variable [Default: 5e-2]" )
 .def_readwrite( "OBBTBKOFF", &MINLPBND::Options::OBBTBKOFF, "Back-off of the tightened variable bounds [Default: 1e-7]" )
 .def_readwrite( "OBBTLIN",   &MINLPBND::Options::OBBTLIN,   "Optimization-based bound tightening on [0=linear constraints only; Default: 1=linear constraints first; 2=linear and nonlinear constraints jointly]" )
 .def_readwrite( "OBBTCONT",  &MINLPBND::Options::OBBTCONT,  "Whether to relax the binary/integer variables in optimization-based bound tightening [Default: True]" )
 .def_readwrite( "BKPTDELTA", &MINLPBND::Options::BKPTDELTA, "Breakpoints added by refine_polrelax around the point of the relaxation, at the point -/+ width/BKPTDELTA within the interval between breakpoints that holds it; 0 for the point only [Default: 0]" )
 .def_property( "BKPTVARS",
   []( MINLPBND::Options const& self ){ return (MINLPBND::Options::BKPT_VARS)self.BKPTVARS; },
   []( MINLPBND::Options& self, MINLPBND::Options::BKPT_VARS const v ){ self.BKPTVARS = v; },
   "Variables given breakpoints by refine_polrelax (BKPT_VARS) [Default: ALLVARS]" )
 .def_readwrite( "LINCTRSEP", &MINLPBND::Options::LINCTRSEP, "Whether to separate the linear constraints before relaxation [Default: False]" )
 .def_readwrite( "BCHPRIM",   &MINLPBND::Options::BCHPRIM,   "Branch priority of the primary variables, e.g. over the auxiliary variables of a quadratization [Default: 0]" )
 .def_readwrite( "SCMODPROP", &MINLPBND::Options::SCMODPROP, "Order of the Chebyshev models [Default: 3; 0=none]" )
 .def_readwrite( "SCMODCUTS", &MINLPBND::Options::SCMODCUTS, "Order of the cuts from the Chebyshev models [Default: 0=same as SCMODPROP]" )
 .def_readwrite( "SCMODDMAX", &MINLPBND::Options::SCMODDMAX, "Maximum diameter of the Chebyshev models for cut generation [Default: BASEOPT.INF]" )
 .def_readwrite( "SCMODEL",   &MINLPBND::Options::SCMODEL,   "Options of the Chebyshev models (SCModel.Options of the MC++ module)" )
 .def_readwrite( "POLIMG",    &MINLPBND::Options::POLIMG,    "Options of the polyhedral relaxation (PolImg.Options of the MC++ module)" )
 .def_readwrite( "SCPOLY",    &MINLPBND::Options::SCPOLY,    "Options for the polynomial parts of the Chebyshev models (MINLPBND.OptionsSCPOLY): monomials of SCDRL (SCPOLY.BASIS, SCPOLY.SCALE, SCPOLY.PRODUCT), quadratization of SCQ (SCPOLY.SQUAD, incl. its basis SCPOLY.SQUAD.BASIS) and cuts of its quadratic forms (SCPOLY.DCCUTS, SCPOLY.DCTOL, SCPOLY.DCMAXRATIO, SCPOLY.PSDCUTS)" )
 .def_readwrite( "MIPSLV",    &MINLPBND::Options::MIPSLV,    "Options of the MIP solver of the relaxations (MIPSLV.Options), including the solver MIPSLV.SOLVER, and the safe bounds MIPSLV.SAFEBND [Default: SAFELP]" )
;

// Statistics

py::class_<MINLPBND::Stats> pyMINLPBNDStats( pyMINLPBND, "Stats",
  "Statistics of MINLPBND since the last setup: wall-clock times and counts of the relaxations solved." );

pyMINLPBNDStats
 .def( "reset", []( MINLPBND::Stats& self ){ self.reset(); }, "Reset statistics" )
 .def( "__str__", []( MINLPBND::Stats const& self ){ std::ostringstream os; self.display( os ); return os.str(); } )
 .def_property_readonly( "walltime_cprop",  []( MINLPBND::Stats const& self ){ return self.to_time( self.walltime_cprop ); },  "Cumulated wall-clock time of constraint propagation (seconds)" )
 .def_property_readonly( "walltime_polimg", []( MINLPBND::Stats const& self ){ return self.to_time( self.walltime_polimg ); }, "Cumulated wall-clock time of the construction of the polyhedral relaxations (seconds)" )
 .def_property_readonly( "walltime_setmip", []( MINLPBND::Stats const& self ){ return self.to_time( self.walltime_setmip ); }, "Cumulated wall-clock time of the setup of the MIP models (seconds)" )
 .def_property_readonly( "walltime_slvmip", []( MINLPBND::Stats const& self ){ return self.to_time( self.walltime_slvmip ); }, "Cumulated wall-clock time of the solution of the MIP models (seconds)" )
 .def_readonly( "total_slvmip", &MINLPBND::Stats::total_slvmip, "Number of MIP models solved" )
;

// MINLPBND

pyMINLPBND
 .def(
   py::init<>()
 )
 .def(
   py::init<MINLPBND const&>(),
   py::arg("src"),
   "copy of the reformulated model and options of another object, with a DAG and a MIP solver of its own; the relaxation and its solution are not copied"
 )
 .def(
   "__copy__",
   []( MINLPBND const& self ){ return new MINLPBND( self ); }
 )
 .def(
   "__deepcopy__",
   []( MINLPBND const& self, py::dict ){ return new MINLPBND( self ); }
 )
 .def_readwrite(
   "options",
   &MINLPBND::options,
   "options (MINLPBND.Options)"
 )
 .def_readonly(
   "stats",
   &MINLPBND::stats,
   "statistics since the last setup (MINLPBND.Stats)"
 )
 .def(
   "setup",
   []( py::object self ){ retire_dag( self ); self.cast<MINLPBND&>().setup(); },
   "set up the model for reformulation and bounding: the model is copied into a DAG of its own, with the cuts from the necessary conditions of optimality if options.NCOCUTS is set. The expressions obtained before stay valid, and describe the model as it was"
 )
 .def(
   "copy_from",
   []( py::object self, MINLPBND const& src, bool const copy_stats )
     { if( &self.cast<MINLPBND&>() == &src ) return;
       retire_dag( self ); retire_solver( self );
       self.cast<MINLPBND&>().deep_copy_from( src, copy_stats ); },
   py::arg("src"),
   py::arg("copy_stats")=true,
   "copy the reformulated model and options of another object, with a DAG and a MIP solver of its own; the relaxation and its solution are not copied"
 )
 .def(
   "propagate_bounds",
   []( MINLPBND& self, std::vector<I> const& X, std::vector<double> const& par, py::object inc, bool const resetbnd )
     { Incumbent const finc( inc );
       return self.propagate_bounds( values( X, self.var().size(), "X" ), values( par, self.par().size(), "par" ),
                                     finc.ptr(), resetbnd ); },
   py::arg("X")=std::vector<I>(),
   py::arg("par")=std::vector<double>(),
   py::arg("inc")=py::none(),
   py::arg("resetbnd")=true,
   "tighten the variable bounds by constraint propagation (options.CPMAX, options.CPTHRES), starting from the box X of the original variables (their declared bounds if empty), with parameter values par and incumbent value inc. Returns False if the model is found infeasible; the bounds are read from variable_bounds"
 )
 .def(
   "init_polrelax",
   []( MINLPBND& self ){ self.init_polrelax(); },
   "set the polyhedral relaxation of the model in the current variable bounds"
 )
 .def(
   "update_polrelax",
   []( MINLPBND& self, unsigned const addcut, bool const contcuts, bool const resetcut )
     { self.update_polrelax( addcut, contcuts, resetcut ); },
   py::arg("addcut")=2,
   py::arg("contcuts")=false,
   py::arg("resetcut")=true,
   "update the cuts of the polyhedral relaxation in the current variable bounds"
 )
 .def(
   "refine_polrelax",
   []( MINLPBND& self, std::vector<double> const& xinc, bool const resetcuts )
     { return self.refine_polrelax( values( xinc, self.var().size(), "xinc" ), resetcuts ); },
   py::arg("xinc")=std::vector<double>(),
   py::arg("resetcuts")=true,
   "refine the polyhedral relaxation by adding breakpoints to the variables selected by options.BKPTVARS, at the solution of the relaxation (and around it with options.BKPTDELTA) and at the point xinc of the original variables; if none of these is new, the widest interval between breakpoints of each variable is bisected. Returns the number of breakpoints added, 0 only if no interval can be divided"
 )
 .def(
   "relax_model",
   []( MINLPBND& self, std::vector<I> const& X, std::vector<double> const& par, py::object inc,
       std::vector<double> const& xinc, unsigned const nref, bool const resetbnd, bool const reinit,
       std::string const& gmsfile )
     { Incumbent const finc( inc );
       auto const pX = values( X, self.var().size(), "X" );
       double const *ppar = values( par, self.par().size(), "par" ), *pxinc = values( xinc, self.var().size(), "xinc" );
       py::gil_scoped_release release;
       return (MIPSLV::STATUS)self.relax_model( pX, ppar, finc.ptr(), pxinc, nref, resetbnd, reinit, gmsfile ); },
   py::arg("X")=std::vector<I>(),
   py::arg("par")=std::vector<double>(),
   py::arg("inc")=py::none(),
   py::arg("xinc")=std::vector<double>(),
   py::arg("nref")=0,
   py::arg("resetbnd")=true,
   py::arg("reinit")=true,
   py::arg("file")=std::string(),
   "set up and solve the relaxation of the model in the box X of the original variables (their declared bounds if empty), with parameter values par, incumbent value inc at the point xinc, and nref breakpoint refinements; the relaxation is also written to a GAMS file if given. Returns the status (MIPSLV.STATUS); the bound and solution are read from relax_solver"
 )
 .def(
   "relax_eval",
   []( MINLPBND& self, std::vector<double> const& x, std::vector<I> const& X, std::vector<double> const& par,
       py::object inc, std::vector<double> const& xinc, unsigned const nref, bool const resetbnd, bool const reinit )
     { Incumbent const finc( inc );
       double const* pval = values( par, self.par().size(), "par" );
       std::vector<double> const xfull = full_point( self, x, pval );
       return (MIPSLV::STATUS)self.relax_eval( xfull.data(), values( X, self.var().size(), "X" ), pval, finc.ptr(),
                                               values( xinc, self.var().size(), "xinc" ), nref, resetbnd, reinit ); },
   py::arg("x"),
   py::arg("X")=std::vector<I>(),
   py::arg("par")=std::vector<double>(),
   py::arg("inc")=py::none(),
   py::arg("xinc")=std::vector<double>(),
   py::arg("nref")=0,
   py::arg("resetbnd")=true,
   py::arg("reinit")=true,
   "set up and solve the relaxation of the model at the point x, in the box X of the original variables (their declared bounds if empty), with parameter values par, incumbent value inc at the point xinc, and nref breakpoint refinements. The point x holds the values of all the variables of the reformulated model, or of the original variables only, in which case the lifted variables are evaluated from their expressions (not with the cuts from the necessary conditions of optimality, whose multipliers are variables too). Returns the status (MIPSLV.STATUS); the bound is read from relax_solver"
 )
 .def(
   "reduce_bounds",
   []( MINLPBND& self, std::vector<I> X, std::vector<double> const& par, py::object inc, bool const resetbnd,
       bool const reinit )
     { Incumbent const finc( inc );
       unsigned nred = 0;
       values( X, self.var().size(), "X" );
       int const stat = self.reduce_bounds( nred, X.empty()? nullptr: X.data(), values( par, self.par().size(), "par" ),
                                            finc.ptr(), resetbnd, reinit );
       return py::make_tuple( (MIPSLV::STATUS)stat, nred ); },
   py::arg("X")=std::vector<I>(),
   py::arg("par")=std::vector<double>(),
   py::arg("inc")=py::none(),
   py::arg("resetbnd")=true,
   py::arg("reinit")=true,
   "tighten the variable bounds by optimization over the relaxation (options.OBBTMAX, options.OBBTTHRES, ...), starting from the box X of the original variables (their declared bounds if empty), with parameter values par and incumbent value inc. Returns the status (MIPSLV.STATUS; INFEASIBLE if the model is found infeasible) and the number of rounds; the bounds are read from variable_bounds"
 )
 .def(
   "reduce_model",
   []( MINLPBND& self, int const level, std::vector<I> X, std::vector<double> const& par )
     { values( X, self.var().size(), "X" );
       return self.reduce_model( level, X.empty()? nullptr: X.data(), values( par, self.par().size(), "par" ) ); },
   py::arg("level"),
   py::arg("X")=std::vector<I>(),
   py::arg("par")=std::vector<double>(),
   "constraint propagation from the box X of the original variables (their declared bounds if empty), with parameter values par, then, with level 1 or 2, elimination of variables through invertible equality constraints for a reduced-space search. Returns False if constraint propagation finds the model infeasible; the propagated bounds are read from variable_bounds"
 )
 .def(
   "reformulate_model",
   []( MINLPBND& self, int const level, int const redcuts ){ self.reformulate_model( level, redcuts ); },
   py::arg("level"),
   py::arg("redcuts")=0,
   "reformulate the model by level - -1 (or below): none, the model as it is read; 0: the polynomial subexpressions written back in their monomials, with their factors kept and without auxiliary variables, so that a monomial written in several places is one node of the DAG, and the linear functions flattened (level 1 with options.SLIFT.NOAUXIL, whatever that option holds); 1: lifting of polynomial subexpressions preserving factorization, then flattening; 2: as 1, with quadratization; 3: as 1, without preserving factorization and with lifting of divisions; 4: as 3, with quadratization; with options.SLIFT.NOAUXIL, the lifting of levels 1 to 4 adds no auxiliary variable either: the subexpressions are written back in their monomials, with the factors kept (1, 2) or expanded (3, 4), and the quadratic and polynomial functions are not flattened - then, unless redcuts is 0, search and append reduction constraints of order abs(redcuts), with divisions if redcuts < 0 (this sets options.SRED.ORDER and options.SRED.NODIV). options.TIMELIMIT is the time allowed for the whole"
 )
 .def(
   "enclose_functions",
   []( MINLPBND& self, std::vector<I> const& X, std::vector<double> const& par, unsigned const scmord,
       py::object ndx )
     { std::vector<I> Fenc, Xenc;
       std::set<unsigned> Fndx;
       if( !ndx.is_none() ) Fndx = ndx.cast<std::set<unsigned>>();
       if( !self.enclose_functions( Fenc, values( X, self.var().size(), "X" ), values( par, self.par().size(), "par" ),
                                    scmord, ndx.is_none()? nullptr: &Fndx, &Xenc ) )
         return py::object( py::none() );
       return py::object( py::make_tuple( Fenc, Xenc ) ); },
   py::arg("X")=std::vector<I>(),
   py::arg("par")=std::vector<double>(),
   py::arg("scmord")=0,
   py::arg("ndx")=py::none(),
   "enclose the range of the functions over the box X of the original variables (their declared bounds if empty), with parameter values par, by forward evaluation in interval arithmetic and, with scmord > 0, in sparse Chebyshev model arithmetic of that order for the functions with indices ndx (all if None); the two enclosures are intersected, and the ranges the functions are constrained to play no part. Returns the enclosures of the functions and the box of the original variables, where the range of an eliminated variable encloses its expression; None if X is empty within the declared bounds"
 )
 .def(
   "bound_function",
   []( MINLPBND& self, unsigned const ndx, bool const upper, std::vector<I> const& X, std::vector<double> const& par,
       bool const setup, bool const reinit )
     { double bnd = 0.; std::vector<double> xsol;
       int const stat = self.bound_function( ndx, upper, bnd, values( X, self.var().size(), "X" ),
                                             values( par, self.par().size(), "par" ), setup, reinit, &xsol );
       bool const ok = ( stat == MIPSLV::OPTIMAL || stat == MIPSLV::SUBOPTIMAL );
       return py::make_tuple( (MIPSLV::STATUS)stat, ok? py::object( py::float_( bnd ) ): py::object( py::none() ), xsol ); },
   py::arg("ndx"),
   py::arg("upper"),
   py::arg("X")=std::vector<I>(),
   py::arg("par")=std::vector<double>(),
   py::arg("setup")=true,
   py::arg("reinit")=true,
   "bound function ndx from above (upper) or from below over the box X of the original variables, with parameter values par, by maximising or minimising its polyhedral relaxation with the ranges of all the functions ignored: the bound holds at every point of the box, whether or not it satisfies the constraints. With setup False, the relaxation of the previous call is solved again for another function or direction. Returns the status (MIPSLV.STATUS), the bound (None unless OPTIMAL or SUBOPTIMAL) and the point of the relaxation for the original variables (empty without a solution)"
 )
 .def(
   "eval_function",
   []( MINLPBND& self, unsigned const ndx, std::vector<double> const& x, std::vector<double> const& par )
     { if( x.size() != self.var().size() )
         throw std::invalid_argument( "x: " + std::to_string( x.size() ) + " values given, " + std::to_string( self.var().size() ) + " expected" );
       return self.eval_function( ndx, x.data(), values( par, self.par().size(), "par" ) ); },
   py::arg("ndx"),
   py::arg("x"),
   py::arg("par")=std::vector<double>(),
   "value of function ndx of the reformulated model at the point x of the original variables, with parameter values par; NaN if it cannot be evaluated"
 )
 .def(
   "bounded_domain",
   []( MINLPBND const& self, double const maxdiam, mc::FFDep::TYPE const type )
     { return self.bounded_domain( maxdiam, type ); },
   py::arg("maxdiam"),
   py::arg("type"),
   "whether the variables that take part in the model with the dependence type (FFDep.TYPE of the MC++ module: L linearly, Q quadratically, P polynomially, N otherwise) all have a range narrower than maxdiam"
 )
 .def_property_readonly(
   "relax_solver",
   []( MINLPBND& self ){ return self.relax_solver(); },
   py::return_value_policy::reference_internal,
   "MIP solver of the relaxations (MIPSLV): status, bnd_objective, val_objective and val_variable for an expression in variables, bound_proven and bound_correction after relax_model, relax_eval or reduce_bounds"
 )
;

}
