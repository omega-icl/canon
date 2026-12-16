// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <limits>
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

// mc::MINLPREF reformulates a factorable MINLP: constraint propagation, lifting, flattening,
// quadratization, reduction constraints and variable elimination. The reformulated model lives
// in a DAG owned by the object, and is read through the properties variables, functions,
// lifted_variables, eliminated_variables, reduced_variables, invertible_constraints and contains_dagext.
// The options of the classes used by the reformulations are those of these classes: SElim.Options
// (SELIM), SQuadOpt.Options (POLY.SQUAD) and FFRed.Options (SRED), bound in selim.cpp, squadopt.cpp
// and sred.cpp, which must be registered before this binder; SLIFT and OPELIM are bound in the MC++
// module, which must be imported before the options are used
#include "mipslv.hpp"
#include "minlpref.hpp"
typedef mc::BASE_NLP     BASE;
typedef mc::MINLPREF<I>  MINLPREF;

namespace py = pybind11;

namespace
{

// Access to the DAG of the reformulated model
struct MINLPREF_ACCESS : public MINLPREF
{
  using MINLPREF::_dag;
};

// mc::MINLPREF::setup and mc::MINLPREF::deep_copy_from delete the DAG of the reformulated model
// and start a new one, which would leave the expressions and the DAG already handed to Python
// dangling. The DAG is taken from the object beforehand, and kept for as long as the object:
// expressions obtained before a setup stay valid, and describe the model as it was
void retire_dag
( py::handle self )
{
  mc::FFGraph*& dag = self.cast<MINLPREF&>().*(&MINLPREF_ACCESS::_dag);
  if( !dag ) return;
  py::capsule holder( dag, []( void* p ){ delete static_cast<mc::FFGraph*>( p ); } );
  dag = nullptr;
  py::detail::keep_alive_impl( self, holder );
}

// An expression of the reformulated model, as a copy that keeps the model -- hence its DAG --
// alive
py::object expression
( py::handle self, mc::FFVar const& var )
{
  py::object o = py::cast( var, py::return_value_policy::copy );
  py::detail::keep_alive_impl( o, self );
  return o;
}

py::list expressions
( py::handle self, std::vector<mc::FFVar> const& vars )
{
  py::list l;
  for( auto const& var : vars ) l.append( expression( self, var ) );
  return l;
}

py::dict expressions
( py::handle self, std::map<unsigned,mc::FFVar> const& vars )
{
  py::dict d;
  for( auto const& [i,var] : vars ) d[py::int_(i)] = expression( self, var );
  return d;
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

} // end anonymous namespace

void mc_minlpref( py::module_ &m )
{

// Exceptions of MINLPREF, AEBND and the DAG raise RuntimeError, as do those of SElim, SQuadOpt and
// SRed through their own binders
py::register_exception_translator(
  []( std::exception_ptr p ){
    try{ if( p ) std::rethrow_exception( p ); }
    catch( MINLPREF::Exceptions& e ){ PyErr_SetString( PyExc_RuntimeError, e.what().c_str() ); }
    catch( MINLPREF::t_aebnd::Exceptions& e ){ PyErr_SetString( PyExc_RuntimeError, e.what().c_str() ); }
    catch( mc::FFBase::Exceptions& e ){ PyErr_SetString( PyExc_RuntimeError, e.what().c_str() ); }
  }
);

py::class_<MINLPREF,BASE> pyMINLPREF( m, "MINLPREF", py::multiple_inheritance(),
  "Reformulation of a model declared on an MC++ DAG: lifting of the nonlinear subexpressions, quadratic forms of\n"
  "sparse polynomials (SQuadOpt), elimination of variables through invertible equality constraints (SElim), and the\n"
  "reduction constraints implied by polynomial equalities (SRed).  MINLPBND derives from it." );

// Options of the bounding of eliminated variables. The options of the other classes used in the
// reformulations (SELIM, POLY.SQUAD, SRED) are those of SElim, SQuadOpt and FFRed, bound in
// selim.cpp, squadopt.cpp and sred.cpp

typedef MINLPREF::t_aebnd::Options OPTAEBND;
py::class_<OPTAEBND> pyOptionsAEBND( pyMINLPREF, "OptionsAEBND",
  "Options of the bounding of the solutions of the equality constraints that eliminate variables, which proves them\n"
  "uniquely solvable over the ranges of the variables (MINLPREF.Options.AEBND)." );

py::enum_<OPTAEBND::ALGORITHM>( pyOptionsAEBND, "ALGORITHM" )
 .value( "AUTO",  OPTAEBND::ALGORITHM::AUTO,  "Automatic selection" )
 .value( "KRAW",  OPTAEBND::ALGORITHM::KRAW,  "Krawczyk method" )
 .value( "KRAWS", OPTAEBND::ALGORITHM::KRAWS, "Simplified Krawczyk method" )
 .value( "GS",    OPTAEBND::ALGORITHM::GS,    "Gauss-Seidel method" )
 .value( "GSS",   OPTAEBND::ALGORITHM::GSS,   "Simplified Gauss-Seidel method" )
 .value( "GE",    OPTAEBND::ALGORITHM::GE,    "Gauss elimination" )
;

py::enum_<OPTAEBND::PRECONDITIONING>( pyOptionsAEBND, "PRECONDITIONING" )
 .value( "NONE",  OPTAEBND::PRECONDITIONING::NONE,  "No preconditioning" )
 .value( "INVMD", OPTAEBND::PRECONDITIONING::INVMD, "Inverse of the Jacobian mid-point (dense)" )
 .value( "INVMB", OPTAEBND::PRECONDITIONING::INVMB, "Inverse of the Jacobian mid-point (banded)" )
 .value( "QRMD",  OPTAEBND::PRECONDITIONING::QRMD,  "QR decomposition of the Jacobian mid-point (dense)" )
;

py::enum_<OPTAEBND::DECOMPOSITION>( pyOptionsAEBND, "DECOMPOSITION" )
 .value( "NONE",  OPTAEBND::DECOMPOSITION::NONE,  "No decomposition" )
 .value( "DIAG",  OPTAEBND::DECOMPOSITION::DIAG,  "Independent diagonal blocks" )
 .value( "RECUR", OPTAEBND::DECOMPOSITION::RECUR, "Recursive triangular blocks" )
;

py::enum_<OPTAEBND::DIFFERENTIATION>( pyOptionsAEBND, "DIFFERENTIATION" )
 .value( "FSA", OPTAEBND::DIFFERENTIATION::FSA, "Forward sensitivity analysis" )
 .value( "ASA", OPTAEBND::DIFFERENTIATION::ASA, "Adjoint sensitivity analysis" )
;

pyOptionsAEBND
 .def( py::init<>() )
 .def( py::init<OPTAEBND const&>() )
 .def_readwrite( "BOUNDER",   &OPTAEBND::BOUNDER,   "Bounding method (ALGORITHM) [Default in MINLPREF: GS]" )
 .def_readwrite( "PRECOND",   &OPTAEBND::PRECOND,   "Preconditioning method (PRECONDITIONING) [Default: INVMD]" )
 .def_readwrite( "BLKDEC",    &OPTAEBND::BLKDEC,    "Block decomposition (DECOMPOSITION) [Default: RECUR]" )
 .def_readwrite( "AUTODIFF",  &OPTAEBND::AUTODIFF,  "Differentiation strategy for the Jacobian matrix (DIFFERENTIATION) [Default: FSA]" )
 .def_readwrite( "MAXREC",    &OPTAEBND::MAXREC,    "Maximum number of recursive blocks [Default: 0=no limit]" )
 .def_readwrite( "INTERBND",  &OPTAEBND::INTERBND,  "Whether to intersect the bounds with those of the previous iteration [Default: True]" )
 .def_readwrite( "MAXIT",     &OPTAEBND::MAXIT,     "Maximum number of iterations [Default: 10; 0=no limit]" )
 .def_readwrite( "RTOL",      &OPTAEBND::RTOL,      "Relative stopping tolerance [Default: 1e-7]" )
 .def_readwrite( "ATOL",      &OPTAEBND::ATOL,      "Absolute stopping tolerance [Default: machine precision]" )
 .def_readwrite( "PMNOREM",   &OPTAEBND::PMNOREM,   "Whether to cancel the remainder term in polynomial models [Default: False]" )
 .def_readwrite( "DISPLEVEL", &OPTAEBND::DISPLEVEL, "Display level" )
;

// Options of the relaxation of polynomials as quadratic forms in a vector of monomials: the part
// common to the polynomial functions of the model (POLY) and to the Chebyshev models of MINLPBND
// (SCPOLY, bound in minlpbnd.cpp), then those of the polynomial functions

typedef MINLPREF::Options::POLYREL OPTPOLYREL;
py::class_<OPTPOLYREL> pyOptionsPOLYREL( pyMINLPREF, "OptionsPOLYREL",
  "Options of a relaxation of polynomials as quadratic forms in a vector of monomials, common to MINLPREF.OptionsPOLY and MINLPBND.OptionsSCPOLY" );
pyOptionsPOLYREL
 .def( py::init<>() )
 .def( py::init<OPTPOLYREL const&>() )
 .def( "reset", []( OPTPOLYREL& self ){ self.reset(); }, "Reset options to default" )
 .def_readwrite( "SQUAD",      &OPTPOLYREL::SQUAD,      "Options of the decomposition into quadratic forms (SQuadOpt.Options: BASIS, ORDER, PREPROC, REDUC, ...; MIPSLV for its optimization)" )
 .def_readwrite( "DCCUTS",     &OPTPOLYREL::DCCUTS,     "Cuts of the quadratic forms [Default: 0=the products of two monomials separately; 1=each separable part of a form decomposed, by the eigenvalues of its matrix, into a combination of squares of linear terms in the monomials (DC cuts), in place of its separate products; 2=both]" )
 .def_readwrite( "DCTOL",      &OPTPOLYREL::DCTOL,      "Relative tolerance on the eigenvalues in the DC cuts: an eigen-term whose eigenvalue is smaller in magnitude than this tolerance times the largest eigenvalue magnitude of its quadratic form is not given an auxiliary variable and cuts; its range goes into the right-hand side of the DC cut, which remains valid. All the eigen-terms are kept with 0 [Default: 1e-12]" )
 .def_readwrite( "DCMAXRATIO", &OPTPOLYREL::DCMAXRATIO, "Maximal width of the terms of the DC cuts relative to the quadratic form: a quadratic form gets no DC cuts if one of its retained eigen-terms (its eigenvalue times its square) varies over a range wider than this ratio times the range of the form; such cuts are hardly tighter than the bounds of the form and make the relaxation badly scaled. No limit with BASEOPT.INF [Default: 10]" )
 .def_readwrite( "PSDCUTS",    &OPTPOLYREL::PSDCUTS,    "Positive semi-definite conditions on the vector of monomials, as cuts [Default: 0=none; 1=on pairs of monomials (2-by-2); >1=on triplets too (3-by-3)]" )
;

typedef MINLPREF::Options::POLY_OPTIONS OPTPOLY;
py::class_<OPTPOLY,OPTPOLYREL> pyOptionsPOLY( pyMINLPREF, "OptionsPOLY",
  "Options for the polynomial functions of the model: their quadratization (quadratize_polynomial_functions) and the cuts of their quadratic forms (relaxation DRLQ of MINLPBND)" );
pyOptionsPOLY
 .def( py::init<>() )
 .def( py::init<OPTPOLY const&>() )
 .def( "reset", []( OPTPOLY& self ){ self.reset(); }, "Reset options to default" )
 .def_readwrite( "SQUADOPTIM", &OPTPOLY::SQUADOPTIM, "Whether to minimize the number of auxiliary monomials of the quadratization with a MIP, which needs GUROBI (solver in SQUAD.MIPSLV) [Default: False]" )
;

// Options of MINLPREF

py::class_<MINLPREF::Options> pyMINLPREFOptions( pyMINLPREF, "Options",
  "Options of MINLPREF: the reformulation level, the elimination of variables, the reduction constraints, and the\n"
  "options of the classes it calls." );

py::enum_<MINLPREF::Options::SENS>( pyMINLPREFOptions, "SENS" )
 .value( "FSA", MINLPREF::Options::SENS::FSA, "Forward sensitivity analysis" )
 .value( "ASA", MINLPREF::Options::SENS::ASA, "Adjoint sensitivity analysis" )
 .export_values()
;

pyMINLPREFOptions
 .def( py::init<>() )
 .def( py::init<MINLPREF::Options const&>() )
 .def( "reset", []( MINLPREF::Options& self ){ self.reset(); }, "Reset options to default" )
 .def( "__str__", []( MINLPREF::Options const& self ){ std::ostringstream os; self.display( os ); return os.str(); } )
 .def_readwrite( "CPMAX",        &MINLPREF::Options::CPMAX,        "Maximum rounds of constraint propagation [Default: 20; 0=none]" )
 .def_readwrite( "CPTHRES",      &MINLPREF::Options::CPTHRES,      "Threshold for repeating constraint propagation: minimum relative reduction in any variable [Default: 1e-10]" )
 .def_readwrite( "ELIMDISCR",    &MINLPREF::Options::ELIMDISCR,    "Whether to include binary/integer variables in the elimination search [Default: False]" )
 .def_readwrite( "ELIMLINCTR",   &MINLPREF::Options::ELIMLINCTR,   "Whether to include linear constraints in the reduced-space subexpressions [Default: False]" )
 .def_readwrite( "ELIMLINPREF", &MINLPREF::Options::ELIMLINPREF, "Whether to prefer, among the eliminations of as many variables, the variables that participate linearly in all the functions of the model, and their elimination through linear equality constraints; the eliminations are selected by a single MIP that maximizes their number first [Default: True]" )
 .def_readwrite( "ELIMGSBND",    &MINLPREF::Options::ELIMGSBND,    "Whether to bound the eliminated variables and check invertibility with the interval Gauss-Seidel method: a variable is eliminated only if its inverted constraint has a unique solution over the variable ranges, which refuses non-unique inverses and quotients by an expression whose range contains zero, and only if its expression is defined over the variable ranges, which refuses an inverse through an operation whose argument can leave its domain [Default: False]" )
 .def_readwrite( "ELIMMAXDIAM",  &MINLPREF::Options::ELIMMAXDIAM,  "Widest range of a variable in the functions held by the reduced-space operation for an elimination to be made: the operation is relaxed from the ranges of its variables (OPELIM.RELAX; McCormick cuts at the mid-point of the ranges), and with a range that is wider or unbounded the constants of the cuts are lost to rounding. No variable is then eliminated and the model is unchanged. No test where the operation is relaxed by INT or AUX only" )
 .def_readwrite( "ELIMVARKEEP",  &MINLPREF::Options::ELIMVARKEEP,  "Set of names of DAG variables to exclude from elimination; assign a set, a set that is read is a copy" )
 .def_readwrite( "REDELIM",      &MINLPREF::Options::REDELIM,      "Whether to eliminate monomials through exact linearization from the reduction constraints [Default: False]" )
 .def_readwrite( "REDDIVCHK",    &MINLPREF::Options::REDDIVCHK,    "Whether to exclude the variables whose range contains zero from the dividers in the search for reduction constraints, when divisions are enabled (SRED.NODIV False): a reduction constraint obtained with a division is only implied where the divider is not zero. The range is given by the variable bounds, tightened by the last bound propagation if any [Default: True]" )
 .def_readwrite( "NCOCUTS",      &MINLPREF::Options::NCOCUTS,      "Whether to add cuts from the necessary conditions of optimality at setup [Default: False]" )
 .def_property( "NCOADIFF",
   []( MINLPREF::Options const& self ){ return (MINLPREF::Options::SENS)self.NCOADIFF; },
   []( MINLPREF::Options& self, MINLPREF::Options::SENS const ad ){ self.NCOADIFF = ad; },
   "Differentiation of the necessary conditions of optimality [Default: FSA; Other: ASA]" )
 .def_readwrite( "TIMELIMIT",    &MINLPREF::Options::TIMELIMIT,    "Maximum run time in seconds; the MIPs of the reformulations (SELIM, POLY.SQUAD, SRED) run in the time left, within their own MIPSLV.TIMELIMIT [Default: 600]" )
 .def_readwrite( "DISPLEVEL",    &MINLPREF::Options::DISPLEVEL,    "Display level [Default: 1]" )
 .def_readwrite( "SELIM",        &MINLPREF::Options::SELIM,        "Options of the variable elimination (SElim.Options)" )
 .def_readwrite( "OPELIM",       &MINLPREF::Options::OPELIM,       "Options of the reduced-space operation that holds the functions of the model after an elimination (FFDAGEXT.Options of the MC++ module). Its relaxation methods RELAX are all valid; every one but AUX depends on the ranges of the variables only, and is narrowed by tighter bounds or branching, not by breakpoints" )
 .def_readwrite( "SLIFT",        &MINLPREF::Options::SLIFT,        "Options of the lifting of polynomial subexpressions (SLift.Options of the MC++ module)" )
 .def_readwrite( "AUXINT",       &MINLPREF::Options::AUXINT,       "Whether the auxiliary variables of the reformulations -- lifting, quadratisation, monomials linearised from the reduction constraints -- are integer when they stand for a polynomial with integer coefficients in integer variables, a product of binary or integer variables say, so that a MIP solver may linearise their products exactly [Default: False]" )
 .def_readwrite( "POLY",         &MINLPREF::Options::POLY,         "Options for the polynomial functions of the model (MINLPREF.OptionsPOLY): quadratization (POLY.SQUAD, POLY.SQUADOPTIM) and cuts of the quadratic forms (POLY.DCCUTS, POLY.DCTOL, POLY.DCMAXRATIO, POLY.PSDCUTS)" )
 .def_readwrite( "SRED",         &MINLPREF::Options::SRED,         "Options of the search for reduction constraints (FFRed.Options)" )
 .def_readwrite( "AEBND",        &MINLPREF::Options::AEBND,        "Options of the bounding of eliminated variables (MINLPREF.OptionsAEBND)" )
;

// MINLPREF

pyMINLPREF
 .def(
   py::init<>()
 )
 .def_readwrite(
   "options",
   &MINLPREF::options,
   "options (MINLPREF.Options)"
 )
#if defined( CANON__WITH_GAMS ) || defined( MC__WITH_GAMS ) || defined( CANON__WITH_MP ) || defined( CANON__WITH_AMPL )
 .def(
   "read",
   []( MINLPREF& self, std::string const& filename, bool const init )
     { return self.read( filename, init ); },
   py::arg("file"),
   py::arg("init")=true,
   "read optimization model from file: GAMS model (.gms) with CANON__WITH_GAMS, AMPL .nl file with CANON__WITH_MP, AMPL .mod file with CANON__WITH_AMPL; returns False if the file cannot be read"
 )
#endif
 .def(
   "setup",
   []( py::object self ){ retire_dag( self ); self.cast<MINLPREF&>().setup(); },
   "set up the model for reformulation: the model is copied into a DAG of its own, with the cuts from the necessary conditions of optimality if options.NCOCUTS is set. The expressions obtained before stay valid, and describe the model as it was"
 )
 .def(
   "copy_from",
   []( py::object self, MINLPREF const& src )
     { if( &self.cast<MINLPREF&>() == &src ) return;
       retire_dag( self ); self.cast<MINLPREF&>().deep_copy_from( src ); },
   py::arg("src"),
   "copy the reformulated model of another object, with a DAG of its own"
 )
 .def_property_readonly(
   "problem_class",
   []( MINLPREF const& self ){ return self.problem_class(); },
   "worst dependence type of the functions in the variables (FFDep.TYPE of the MC++ module)"
 )
 .def(
   "dag",
   []( MINLPREF& self ){ return self.dag(); },
   py::return_value_policy::reference_internal,
   "DAG of the reformulated model, None before setup; the DAG passed to set_dag is left untouched"
 )
 .def_property_readonly(
   "variables",
   []( py::object self ){ return expressions( self, self.cast<MINLPREF&>().variables() ); },
   "variables of the reformulated model: those of the original model first, then the lifted and auxiliary ones"
 )
 .def_property_readonly(
   "variable_types",
   []( MINLPREF const& self ){ return self.variable_types(); },
   "types of the variables of the reformulated model (0: continuous; 1: integer), in the order of variables"
 )
 .def_property_readonly(
   "functions",
   []( py::object self ){ return expressions( self, self.cast<MINLPREF&>().functions() ); },
   "functions of the reformulated model: the objective first, then the constraints"
 )
 .def_property_readonly(
   "parameters",
   []( py::object self ){ return expressions( self, self.cast<MINLPREF&>().parameters() ); },
   "parameters of the reformulated model, in its DAG: the functions and the expressions of the lifted variables may depend on them (evaluate with the variables and the parameters)"
 )
 .def_property_readonly(
   "lifted_variables",
   []( py::object self ){ return expressions( self, self.cast<MINLPREF&>().lifted_variables() ); },
   "lifted variables, as a dictionary from the index in variables to the expression that the variable stands for"
 )
 .def_property_readonly(
   "eliminated_variables",
   []( py::object self ){ return expressions( self, self.cast<MINLPREF&>().eliminated_variables() ); },
   "eliminated variables, as a dictionary from the index in variables to the expression of the variable in the remaining ones"
 )
 .def_property_readonly(
   "reduced_variables",
   []( MINLPREF const& self ){ return self.reduced_variables(); },
   "indices in variables of the variables that remain after eliminate_invertible_constraints, i.e. those not in eliminated_variables; empty before an elimination"
 )
 .def_property_readonly(
   "contains_dagext",
   []( MINLPREF const& self ){ return self.contains_dagext(); },
   "whether the functions of the reformulated model hold an FFDAGEXT operation of the MC++ module: in the model as it was given, or after eliminate_invertible_constraints, which holds the functions of the reduced model in one. The relaxation of such an operation depends on the ranges of its operands only: breakpoints do not refine it"
 )
 .def_property_readonly(
   "invertible_constraints",
   []( MINLPREF const& self ){ return self.invertible_constraints(); },
   "invertible constraints selected by the last call of eliminate_invertible_constraints, as a list of pairs (index in variables, index in functions) in the order of elimination: the variable can be eliminated through the function, with the indices of that call. With options.ELIMGSBND, an elimination whose inverse is not proven unique is refused afterwards: the variables eliminated are those of eliminated_variables"
 )
 .def_property_readonly(
   "variable_initials",
   []( MINLPREF const& self ){ return self.variable_initials(); },
   "initial values of the variables"
 )
 .def_property_readonly(
   "variable_bounds",
   []( MINLPREF const& self ){ return self.variable_bounds(); },
   "bounds of the variables of the reformulated model, after update_bounds or propagate_bounds"
 )
 .def_property_readonly(
   "function_bounds",
   []( MINLPREF const& self ){ return self.function_bounds(); },
   "bounds of the functions of the reformulated model, after update_bounds or propagate_bounds"
 )
 .def_property_readonly(
   "function_range_lower",
   []( MINLPREF const& self ){ return self.function_range_lower(); },
   "lower end of the range each function of the reformulated model is constrained to: -1e30 for the objective (function 0) and for a constraint without lower end"
 )
 .def_property_readonly(
   "function_range_upper",
   []( MINLPREF const& self ){ return self.function_range_upper(); },
   "upper end of the range each function of the reformulated model is constrained to: 1e30 for the objective (function 0) and for a constraint without upper end"
 )
 .def(
   "widen_function_ranges",
   []( MINLPREF& self, double const tol ){ self.widen_function_ranges( tol ); },
   py::arg("tol"),
   "widen the range each constraint function is held in by tol at each finite end. An equality so widened is no longer used as one (elimination, reduction constraints): widen after these"
 )
 .def(
   "update_parameters",
   []( MINLPREF& self, std::vector<double> const& par )
     { self.update_parameters( values( par, self.par().size(), "par" ) ); },
   py::arg("par"),
   "set the values of the parameters"
 )
 .def(
   "update_bounds",
   []( MINLPREF& self, std::vector<I> const& X, std::vector<double> const& par, py::object inc, bool const resetbnd )
     { double finc = 0.; if( !inc.is_none() ) finc = inc.cast<double>();
       return self.update_bounds( values( X, self.var().size(), "X" ), values( par, self.par().size(), "par" ),
                                  inc.is_none()? nullptr: &finc, resetbnd ); },
   py::arg("X")=std::vector<I>(),
   py::arg("par")=std::vector<double>(),
   py::arg("inc")=py::none(),
   py::arg("resetbnd")=true,
   "update the variable and function bounds in the box X of the original variables (their declared bounds if empty), with parameter values par and incumbent value inc; intersected with the current bounds unless resetbnd. Returns False if the box is found empty"
 )
 .def(
   "propagate_bounds",
   []( MINLPREF& self, std::vector<I> const& X, std::vector<double> const& par, py::object inc, bool const resetbnd )
     { double finc = 0.; if( !inc.is_none() ) finc = inc.cast<double>();
       return self.propagate_bounds( values( X, self.var().size(), "X" ), values( par, self.par().size(), "par" ),
                                     inc.is_none()? nullptr: &finc, resetbnd ); },
   py::arg("X")=std::vector<I>(),
   py::arg("par")=std::vector<double>(),
   py::arg("inc")=py::none(),
   py::arg("resetbnd")=true,
   "tighten the variable bounds by constraint propagation (options.CPMAX, options.CPTHRES), starting from the box X of the original variables (their declared bounds if empty), with parameter values par and incumbent value inc. Returns False if the model is found infeasible; the bounds are read from variable_bounds"
 )
 .def(
   "lift_polynomial_subexpressions",
   []( MINLPREF& self, bool const add2dag ){ return self.lift_polynomial_subexpressions( add2dag ); },
   py::arg("add2dag"),
   "lift the polynomial subexpressions of the nonlinear functions into new variables (options.SLIFT), in the reformulated model if add2dag; returns False if there is nothing to lift"
 )
 .def(
   "flatten_linear_functions",
   []( MINLPREF& self, bool const add2dag ){ return self.flatten_linear_functions( add2dag ); },
   py::arg("add2dag"),
   "expand the linear functions into sums of terms, in the reformulated model if add2dag. In the flattening methods, parameters are treated like coefficients; a function that is not polynomial in the parameters is left as it is, and False is returned if no function was flattened; with add2dag, the flattened functions are those that the bound propagation and the relaxations then use"
 )
 .def(
   "flatten_quadratic_functions",
   []( MINLPREF& self, bool const add2dag ){ return self.flatten_quadratic_functions( add2dag ); },
   py::arg("add2dag"),
   "expand the quadratic functions into sums of terms, in the reformulated model if add2dag"
 )
 .def(
   "flatten_polynomial_functions",
   []( MINLPREF& self, bool const add2dag ){ return self.flatten_polynomial_functions( add2dag ); },
   py::arg("add2dag"),
   "expand the polynomial functions into sums of monomials, in the reformulated model if add2dag"
 )
 .def(
   "quadratize_polynomial_functions",
   []( MINLPREF& self, bool const add2dag ){ return self.quadratize_polynomial_functions( add2dag ); },
   py::arg("add2dag"),
   "reformulate the polynomial functions as quadratic ones in new variables (options.POLY.SQUAD, options.POLY.SQUADOPTIM), in the reformulated model if add2dag; otherwise the quadratic forms are only kept for quadratic cuts in MINLPBND. Parameters are treated like coefficients: no new variable for them, and the reformulation holds for all their values"
 )
 .def(
   "append_reduction_constraints",
   []( MINLPREF& self, bool const add2dag ){ return self.append_reduction_constraints( add2dag ); },
   py::arg("add2dag"),
   "search for redundant polynomial constraints (options.SRED), appended to the reformulated model if add2dag, and used to eliminate monomials if options.REDELIM. Parameters are treated like coefficients: the constraints found hold for all their values"
 )
 .def(
   "eliminate_invertible_constraints",
   []( MINLPREF& self, bool const add2dag ){ return self.eliminate_invertible_constraints( add2dag ); },
   py::arg("add2dag"),
   "eliminate variables through equality constraints that can be inverted (options.SELIM, options.ELIM...), in the reformulated model if add2dag; otherwise the eliminations are only searched for, read from invertible_constraints, and the model is unchanged. Returns False if no invertible constraint is found or, with add2dag, if no variable is eliminated -- e.g. all refused by options.ELIMGSBND -- in which case the model is unchanged too"
 )
 .def(
   "export_model",
   []( MINLPREF& self, std::string const& gmsfile, std::vector<double> const& inc )
     { return self.export_model( gmsfile, values( inc, self.var().size(), "inc" ) ); },
   py::arg("file"),
   py::arg("inc")=std::vector<double>(),
   "export the reformulated model to a GAMS file, with the point inc of the original variables as initial values"
 )
;

}
