// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <memory>
#include <stdexcept>
#include <vector>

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

// mc::MIPSLV selects its solver (GUROBI, CPLEX, HIGHS) at run time; the solvers bound are
// those enabled at compilation with CANON__USE_GUROBI, CANON__USE_CPLEX and CANON__USE_HIGHS
// (or MC__USE_GUROBI, MC__USE_CPLEX and MC__USE_HIGHS as before).
// The options of mc::MIPSLV<T> are a distinct type for each interval type T. Classes that hold
// a MIP solver over mc::Interval whatever the interval type of this module (mc::SElimEnv,
// mc::SQuadOpt, mc::SRed, hence the options SELIM.MIPSLV, SQUAD.MIPSLV and SRED.MIPSLV of MINLPREF)
// have options of the type mc::MIPSLV<mc::Interval>::Options: if the interval type of this
// module is another one, these are bound as MIPSLV.Options_Interval, with the same fields, the
// same enumerations MIPSLV.SOLVER and MIPSLV.SAFE, and conversions from and to MIPSLV.Options
#include "interval.hpp"
#include "mipslv.hpp"
typedef mc::MIPSLV<I> MIPSLV;
typedef mc::BASE_OPT  BASEOPT;
typedef mc::PolImg<I> PI;
typedef mc::PolVar<I> PV;

namespace py = pybind11;

// The solvers may keep a pointer to a PolVar passed with appvar set, for as long as the model.
// A PolVar is therefore passed as the entry of its polyhedral image, which outlives the model
// (MIPSLV.set_cuts keeps the image alive); a PolVar without such an entry is itself kept alive
static PV const& mc_mipslv_entry( PV const& X )
{
  PI const* img = X.image();
  if( !img ) return X;
  switch( X.id().first ){
    case PV::VARCONT:
    case PV::VARINT: {
      auto it = img->Vars().find( X.var().id() );
      if( it != img->Vars().end() ) return *it->second;
      break; }
    case PV::AUXCONT:
    case PV::AUXINT: {
      auto const& aux = img->Aux();
      if( X.id().second < aux.size() && aux[X.id().second]->id() == X.id() ) return *aux[X.id().second];
      break; }
    default:
      break;
  }
  return X;
}

// The terms of a sum are passed to the solvers as an array, hence as copies: these are kept
// alive with the MIPSLV object if the solver may point to them (appvar set)
static std::shared_ptr< std::vector<PV> > mc_mipslv_terms
( py::handle self, std::vector<PV>&& vars, std::vector<double> const& coef, bool const keep )
{
  if( vars.size() != coef.size() )
    throw std::invalid_argument( "MIPSLV: " + std::to_string( vars.size() ) + " variables for "
                                 + std::to_string( coef.size() ) + " coefficients" );
  auto terms = std::make_shared< std::vector<PV> >( std::move( vars ) );
  if( keep ){
    typedef std::shared_ptr< std::vector<PV> > HOLDER;
    py::capsule holder( new HOLDER( terms ), []( void* p ){ delete static_cast<HOLDER*>( p ); } );
    py::detail::keep_alive_impl( self, holder );
  }
  return terms;
}

// Options shared by all the solvers, in the options class of one solver. In mc::MIPSLV these
// are set through MIPSLV.Options, which overrides them; they are bound here too so that the
// options classes of the solvers are complete when used on their own
template <typename OPT>
void mc_mipslv_common_options( py::class_<OPT>& pyOPT )
{
  pyOPT
   .def( py::init<>() )
   .def( py::init<OPT const&>() )
   .def( "reset", []( OPT& self ){ self.reset(); }, "Reset options to default" )
   .def_readwrite( "CONTRELAX",  &OPT::CONTRELAX,  "Relaxation of binary/integer variables as continuous variables; set by MIPSLV.Options.CONTRELAX in MIPSLV" )
   .def_readwrite( "FEASTOL",    &OPT::FEASTOL,    "Tolerance for constraint feasibility; set by MIPSLV.Options.FEASTOL in MIPSLV" )
   .def_readwrite( "INTFEASTOL", &OPT::INTFEASTOL, "Tolerance for integral feasibility; set by MIPSLV.Options.INTFEASTOL in MIPSLV" )
   .def_readwrite( "OPTIMTOL",   &OPT::OPTIMTOL,   "Tolerance for reduced costs; set by MIPSLV.Options.OPTIMTOL in MIPSLV" )
   .def_readwrite( "MIPRELGAP",  &OPT::MIPRELGAP,  "Relative convergence tolerance in MIP solve; set by MIPSLV.Options.MIPRELGAP in MIPSLV" )
   .def_readwrite( "MIPABSGAP",  &OPT::MIPABSGAP,  "Absolute convergence tolerance in MIP solve; set by MIPSLV.Options.MIPABSGAP in MIPSLV" )
   .def_readwrite( "TIMELIMIT",  &OPT::TIMELIMIT,  "Maximal run-time (in seconds); set by MIPSLV.Options.TIMELIMIT in MIPSLV" )
   .def_readwrite( "MAXTHREAD",  &OPT::THREADS,    "Maximal number of threads used by MIP solver; set by MIPSLV.Options.MAXTHREAD in MIPSLV" )
   .def_readwrite( "POOLSIZE",   &OPT::POOLSIZE,   "Largest number of solutions of a solve returned, the best one first; set by MIPSLV.Options.POOLSIZE in MIPSLV" )
   .def_readwrite( "DISPLEVEL",  &OPT::DISPLEVEL,  "Solver output level; set by MIPSLV.Options.DISPLEVEL in MIPSLV" )
   .def_readwrite( "OUTPUTFILE", &OPT::OUTPUTFILE, "Name of file to be written before solving the model; set by MIPSLV.Options.OUTPUTFILE in MIPSLV" )
   .def_readwrite( "DUALRAY",    &OPT::DUALRAY,    "Whether a ray proving infeasibility is wanted from an infeasible LP; set from MIPSLV.Options.SAFEBND in MIPSLV" )
  ;
}

// Conversions between the options OPT of a solver over mc::Interval and the options OPTI of the
// same solver over the interval type of this module, whose class is pyOPTI: constructors both
// ways, used implicitly where one is given for the other
template <typename OPT, typename OPTI>
void mc_mipslv_convertible( py::class_<OPT>& pyOPT, py::object pyOPTI )
{
  pyOPT.def( py::init<OPTI const&>() );
  py::reinterpret_borrow< py::class_<OPTI> >( pyOPTI ).def( py::init<OPT const&>() );
  py::implicitly_convertible<OPTI,OPT>();
  py::implicitly_convertible<OPT,OPTI>();
}

// Options of mc::MIPSLV over the interval type TI: options common to all the solvers, and
// options of each solver available in this build, in classes named with the suffix sfx
template <typename TI>
void mc_mipslv_options( py::class_<MIPSLV,BASEOPT>& pyMIPSLV, std::string const& sfx )
{
typedef mc::MIPSLV<TI> MIP;
typedef typename MIP::Options OPT;
bool const other = !std::is_same<TI,I>::value;

py::class_<OPT> pyMIPSLVOptions( pyMIPSLV, ( "Options" + sfx ).c_str(),
  sfx.empty()
    ? "Options of MIPSLV: those common to all the MIP solvers, copied to the solver selected (SOLVER), and the\n"
      "complete options of each solver compiled in (GUROBI, CPLEX, HIGHS)."
    : "Options of MIPSLV for a relaxation in another interval type: as MIPSLV.Options, to which they convert." );

#ifdef CANON__USE_GUROBI
typedef typename mc::MIPSLV_GUROBI<TI>::Options OPTGUROBI;
py::class_<OPTGUROBI> pyOptionsGUROBI( pyMIPSLV, ( "OptionsGUROBI" + sfx ).c_str() );
if( other ) mc_mipslv_convertible<OPTGUROBI,typename mc::MIPSLV_GUROBI<I>::Options>( pyOptionsGUROBI, pyMIPSLV.attr( "OptionsGUROBI" ) );
mc_mipslv_common_options( pyOptionsGUROBI );
pyOptionsGUROBI
 .def_readwrite( "ALGO",             &OPTGUROBI::ALGO,             "Algorithm used to solve continuous models [Default: -1=automatic; Other options: 0=primal simplex, 1=dual simplex, 2=barrier, 3=concurrent, 4=deterministic concurrent, 5=deterministic concurrent simplex]" )
 .def_readwrite( "PRESOLVE",         &OPTGUROBI::PRESOLVE,         "Presolve level [Default: -1=automatic; Other options: 0=off, 1=conservative, 2=aggressive]" )
 .def_readwrite( "LPWARMSTART",      &OPTGUROBI::LPWARMSTART,      "Use of warm start information for LP optimization [Default: 1=use before presolve; Other options: 0=ignore; 2=use after presolve]" )
 .def_readwrite( "DUALRED",          &OPTGUROBI::DUALRED,          "Perform dual reductions in presolve [Default: 1=enabled; Other option: 0=disabled]" )
 .def_readwrite( "NONCONVEX",        &OPTGUROBI::NONCONVEX,        "Handling of non-convex quadratic objectives or non-convex quadratic constraints [Default: -1=enabled with convexity detection; Other options: 0=disabled; 1=detection only; 2=enabled]" )
 .def_readwrite( "OBBT",             &OPTGUROBI::OBBT,             "Aggressiveness of Optimality-Based Bound Tightening [Default: -1=automatic; 0=disabled; 1-3=increase aggresiveness]" )
 .def_readwrite( "INTEGRALITYFOCUS", &OPTGUROBI::INTEGRALITYFOCUS, "Attempt to avoid solutions that exploit integrality tolerances [Default: 0=disabled; 1=enabled]" )
 .def_readwrite( "NUMERICFOCUS",     &OPTGUROBI::NUMERICFOCUS,     "Attempt to detect and manage numerical issues [Default: 0=automatic; 1-3= increased focus]" )
 .def_readwrite( "SCALEFLAG",        &OPTGUROBI::SCALEFLAG,        "Handling of model scaling [Default: -1=automatic; 0=disabled; 1-3= increased scaling]" )
 .def_readwrite( "MIPFOCUS",         &OPTGUROBI::MIPFOCUS,         "High-level MIP solution strategy [Default: 0=automatic; 1=feasibility focus; 2=incumbent focus; 3: bound focus]" )
 .def_readwrite( "HEURISTICS",       &OPTGUROBI::HEURISTICS,       "Work devoted to MIP heuristic in solve [Default: 0.05]" )
 .def_readwrite( "PRESOS1BIGM",      &OPTGUROBI::PRESOS1BIGM,      "Threshold for automatic reformulation of SOS1 constraints into binary form [Default: -1=automatic; >0 max big-M value]" )
 .def_readwrite( "PRESOS2BIGM",      &OPTGUROBI::PRESOS2BIGM,      "Threshold for automatic reformulation of SOS2 constraints into binary form [Default: -1=automatic; >0 max big-M value]" )
 .def_readwrite( "QCPEQFACTOR",      &OPTGUROBI::QCPEQFACTOR,      "Handling of redundant constraints to describe a factored out quadratic term [Default: 1=enabled; 0=disabled]" )
 .def_readwrite( "FUNCNONLINEAR",    &OPTGUROBI::FUNCNONLINEAR,    "Handling of general function constraints [Default: 1=nonlinear; 0: piecewise linear]" )
 .def_readwrite( "FUNCMAXVAL",       &OPTGUROBI::FUNCMAXVAL,       "Maximal allowed x-y values in function constraints [Default: 1e6]" )
 .def_readwrite( "PWLRELGAP",        &OPTGUROBI::PWLRELGAP,        "Maximal relative error in piecewise-linear approximations of general function constraints [Default: 1e-5]" )
 .def_readwrite( "LOGFILE",          &OPTGUROBI::LOGFILE,          "Name of Gurobi log file [Default: -]" )
;
#endif

#ifdef CANON__USE_CPLEX
typedef typename mc::MIPSLV_CPLEX<TI>::Options OPTCPLEX;
py::class_<OPTCPLEX> pyOptionsCPLEX( pyMIPSLV, ( "OptionsCPLEX" + sfx ).c_str() );
if( other ) mc_mipslv_convertible<OPTCPLEX,typename mc::MIPSLV_CPLEX<I>::Options>( pyOptionsCPLEX, pyMIPSLV.attr( "OptionsCPLEX" ) );
mc_mipslv_common_options( pyOptionsCPLEX );
pyOptionsCPLEX
 .def_readwrite( "ALGO",         &OPTCPLEX::ALGO,         "Algorithm used to solve the root relaxation [Default: 0=automatic; Other options: 1=primal simplex, 2=dual simplex, 3=network simplex, 4=barrier, 5=sifting, 6=concurrent]" )
 .def_readwrite( "PRESOLVE",     &OPTCPLEX::PRESOLVE,     "Whether presolve is applied [Default: True]" )
 .def_readwrite( "LPWARMSTART",  &OPTCPLEX::LPWARMSTART,  "Use of warm start information for LP optimization [Default: 1=use; Other options: 0=ignore; 2=use also after presolve]" )
 .def_readwrite( "NUMERICFOCUS", &OPTCPLEX::NUMERICFOCUS, "Emphasis on precision over speed, for numerically difficult models [Default: False]" )
 .def_readwrite( "MIPFOCUS",     &OPTCPLEX::MIPFOCUS,     "MIP emphasis [Default: 0=balanced; 1=feasibility; 2=optimality; 3=best bound; 4=hidden feasibility]" )
 .def_readwrite( "LOGFILE",      &OPTCPLEX::LOGFILE,      "Name of CPLEX log file, which receives the output of CPLEX in place of the screen [Default: -]" )
;
#endif

#ifdef CANON__USE_HIGHS
typedef typename mc::MIPSLV_HIGHS<TI>::Options OPTHIGHS;
py::class_<OPTHIGHS> pyOptionsHIGHS( pyMIPSLV, ( "OptionsHIGHS" + sfx ).c_str() );
if( other ) mc_mipslv_convertible<OPTHIGHS,typename mc::MIPSLV_HIGHS<I>::Options>( pyOptionsHIGHS, pyMIPSLV.attr( "OptionsHIGHS" ) );
mc_mipslv_common_options( pyOptionsHIGHS );
pyOptionsHIGHS
 .def_readwrite( "ALGO",        &OPTHIGHS::ALGO,        "Algorithm used to solve continuous models [Default: 0=simplex; Other option: 1=interior point]" )
 .def_readwrite( "PRESOLVE",    &OPTHIGHS::PRESOLVE,    "Whether presolve is applied [Default: True]" )
 .def_readwrite( "LPWARMSTART", &OPTHIGHS::LPWARMSTART, "Whether start values are passed to the solver [Default: True]" )
;
#endif

pyMIPSLVOptions
 .def( py::init<>() )
 .def( py::init<OPT const&>() )
 .def( "reset", []( OPT& self ){ self.reset(); }, "Reset options to default, including the options of each solver" )
 .def_property( "SOLVER",
   []( OPT const& self ){ return (MIPSLV::SOLVER_TYPE)(int)self.SOLVER; },
   []( OPT& self, MIPSLV::SOLVER_TYPE const slv ){ self.SOLVER = (typename MIP::SOLVER_TYPE)(int)slv; },
   "MIP solver (GUROBI, CPLEX, HIGHS), in effect at the next reset or set_cuts [Default: first available, a Community Edition of CPLEX after HIGHS]" )
 .def_readwrite( "CONTRELAX",  &OPT::CONTRELAX,  "Relaxation of binary/integer variables as continuous variables, for the variables added after it is set [Default: False=no relaxation; Other options: True=enable continuous relaxation]" )
 .def_readwrite( "FEASTOL",    &OPT::FEASTOL,    "Tolerance for constraint feasibility in LP solve [Default: 1e-6]" )
 .def_readwrite( "INTFEASTOL", &OPT::INTFEASTOL, "Tolerance for integral feasibility [Default: 1e-5]" )
 .def_readwrite( "OPTIMTOL",   &OPT::OPTIMTOL,   "Tolerance for reduced costs in LP solve [Default: 1e-6]" )
 .def_readwrite( "MIPRELGAP",  &OPT::MIPRELGAP,  "Relative convergence tolerance in MIP solve [Default: 1e-4]" )
 .def_readwrite( "MIPABSGAP",  &OPT::MIPABSGAP,  "Absolute convergence tolerance in MIP solve [Default: 1e-10]" )
 .def_readwrite( "TIMELIMIT",  &OPT::TIMELIMIT,  "Maximal run-time (in seconds) [Default: 600]" )
 .def_readwrite( "MAXTHREAD",  &OPT::THREADS,    "Maximal number of threads used by MIP solver [Default: 0 (all threads)]" )
 .def_readwrite( "POOLSIZE",   &OPT::POOLSIZE,   "Largest number of feasible solutions of a solve that val_variable returns, the best one first: those that the solver keeps (GUROBI: solution pool, PoolSolutions raised to POOLSIZE above 10; CPLEX: solution pool; HIGHS: improving solutions) [Default: 1]" )
 .def_readwrite( "DISPLEVEL",  &OPT::DISPLEVEL,  "Solver output level [Default: 1=solver iterations and results]" )
 .def_readwrite( "OUTPUTFILE", &OPT::OUTPUTFILE, "Name of file to be written before solving the model [Default: -]" )
 .def_property( "SAFEBND",
   []( OPT const& self ){ return (MIPSLV::SAFE_TYPE)(int)self.SAFEBND; },
   []( OPT& self, MIPSLV::SAFE_TYPE const safe ){ self.SAFEBND = (typename MIP::SAFE_TYPE)(int)safe; },
   "Safe bounds: whether the bound and status are checked after a solve [Default: NOSAFE; SAFELP in MINLPBND; Other option: SAFEALL]" )
 .def_readwrite( "SAFEBKOFF",  &OPT::SAFEBKOFF,  "Back-off of a bound that cannot be proven with SAFEBND = SAFELP, relative to 1 + the magnitude of the bound [Default: 1e-6]" )
 .def_readwrite( "SAFEPOLISH", &OPT::SAFEPOLISH, "With safe bounds, whether an LP whose proven bound is further than 10*SAFEBKOFF from the solver's value is solved again with the tightest tolerances [Default: True]" )
 .def_readwrite( "CUTCOEFMAX", &OPT::CUTCOEFMAX, "Magnitude from which a coefficient of a cut of a polyhedral image is too large for a solver: the cut is left out of the model (see dropped); float('inf') to keep every finite coefficient; HiGHS leaves out a row with a coefficient of 1e15 or more by itself [1e15]" )
 .def_readwrite( "CUTRHSMAX",  &OPT::CUTRHSMAX,  "Magnitude from which the right-hand side of a cut of a polyhedral image is too large for a solver, which takes it as infinite: the cut is left out of the model (see dropped); float('inf') to keep every finite right-hand side [1e20]" )
#ifdef CANON__USE_GUROBI
 .def_readwrite( "GUROBI",     &OPT::GUROBI,     "Options specific to GUROBI; the options common to all the solvers are taken from above" )
#endif
#ifdef CANON__USE_CPLEX
 .def_readwrite( "CPLEX",      &OPT::CPLEX,      "Options specific to CPLEX; the options common to all the solvers are taken from above" )
#endif
#ifdef CANON__USE_HIGHS
 .def_readwrite( "HIGHS",      &OPT::HIGHS,      "Options specific to HIGHS; the options common to all the solvers are taken from above" )
#endif
;
if( other ) mc_mipslv_convertible<OPT,MIPSLV::Options>( pyMIPSLVOptions, pyMIPSLV.attr( "Options" ) );
}

// Exceptions of mc::MIPSLV over the interval type TI
template <typename TI>
void mc_mipslv_exceptions()
{
  py::register_exception_translator(
    []( std::exception_ptr p ){
      try{ if( p ) std::rethrow_exception( p ); }
      catch( typename mc::MIPSLV<TI>::Exceptions const& e ){ PyErr_SetString( PyExc_RuntimeError, e.what().c_str() ); }
    }
  );
}

void mc_mipslv( py::module_ &m )
{

// MIPSLV exceptions (solver unavailable, no model, no solution, solver error, ...) raise RuntimeError
mc_mipslv_exceptions<I>();
if( !std::is_same<I,mc::Interval>::value ) mc_mipslv_exceptions<mc::Interval>();

py::class_<MIPSLV,BASEOPT> pyMIPSLV( m, "MIPSLV", py::multiple_inheritance(),
  "Mixed-integer linear and quadratic programs, and the polyhedral relaxations of an MC++ DAG (pymcpp.PolImg),\n"
  "solved by Gurobi, CPLEX or HiGHS, selected at run time (options.SOLVER) among those compiled in and available\n"
  "(available, unavailable_reason).  Safe bounds on request (options.SAFEBND): LP bounds recomputed from the duals in\n"
  "interval arithmetic, infeasibility certified by a Farkas ray." );

py::enum_<MIPSLV::SOLVER_TYPE>(pyMIPSLV, "SOLVER")
 .value("GUROBI", MIPSLV::SOLVER_TYPE::GUROBI, "Gurobi (MILP, MIQCP including nonconvex, function constraints)" )
 .value("CPLEX",  MIPSLV::SOLVER_TYPE::CPLEX,  "CPLEX (MILP, convex MIQCP)" )
 .value("HIGHS",  MIPSLV::SOLVER_TYPE::HIGHS,  "HiGHS (MILP)" )
 .export_values()
;

py::enum_<MIPSLV::SAFE_TYPE>(pyMIPSLV, "SAFE")
 .value("NOSAFE",  MIPSLV::SAFE_TYPE::NOSAFE,  "bound and infeasibility as the solver reports them" )
 .value("SAFELP",  MIPSLV::SAFE_TYPE::SAFELP,  "LP: bound recomputed from the row multipliers in interval arithmetic, infeasibility checked with a ray; MIP, QCP: bound of the solver with a back-off, infeasibility as the solver reports it" )
 .value("SAFEALL", MIPSLV::SAFE_TYPE::SAFEALL, "proven bounds and infeasibility only: as SAFELP for an LP, with the integer variables relaxed; no bound otherwise" )
 .export_values()
;

py::enum_<MIPSLV::STATUS>(pyMIPSLV, "STATUS")
 .value("OPTIMAL",     MIPSLV::STATUS::OPTIMAL,     "optimal solution found within tolerances" )
 .value("SUBOPTIMAL",  MIPSLV::STATUS::SUBOPTIMAL,  "unable to satisfy optimality tolerances (but sub-optimal solution available)" )
 .value("INFEASIBLE",  MIPSLV::STATUS::INFEASIBLE,  "infeasible (but not unbounded)" )
 .value("INFORUNBND",  MIPSLV::STATUS::INFORUNBND,  "infeasible or unbounded" )
 .value("UNBOUNDED",   MIPSLV::STATUS::UNBOUNDED,   "unbounded" )
 .value("TIMELIMIT",   MIPSLV::STATUS::TIMELIMIT,   "time limit reached" )
 .value("OTHER",       MIPSLV::STATUS::OTHER,       "other status, or no model" )
 .export_values()
;

// Constraint returned by add_constraint, for update_constraint and remove_constraint
py::class_<MIPSLV::t_MIPCtr>( pyMIPSLV, "Constraint", "A constraint added to the model of MIPSLV, to update or remove" )
 .def_property_readonly(
   "null",
   []( MIPSLV::t_MIPCtr const& self ){ return self.null(); },
   "whether this is no constraint (dummy or removed constraint)"
 )
;

pyMIPSLV
 .def(
   py::init<>()
 )
 .def_static(
   "available",
   []( MIPSLV::SOLVER_TYPE const& slv ){ return MIPSLV::available( slv ); },
   py::arg("solver"),
   "whether a solver can be used: compiled in and, for GUROBI and CPLEX, whose library is found at run time -- and for GUROBI finds a licence (tried once)"
 )
 .def_static(
   "unavailable_reason",
   []( MIPSLV::SOLVER_TYPE const& slv ){ return MIPSLV::unavailable_reason( slv ); },
   py::arg("solver"),
   "why a solver cannot be used: not compiled in, or -- GUROBI, CPLEX -- no library found (the places looked at), or for GUROBI no licence; empty for a solver that can be used"
 )
 .def_static(
   "available_solvers",
   [](){ std::vector<MIPSLV::SOLVER_TYPE> v;
         for( int s = MIPSLV::GUROBI; s <= MIPSLV::HIGHS; ++s )
           if( MIPSLV::available( (MIPSLV::SOLVER_TYPE)s ) ) v.push_back( (MIPSLV::SOLVER_TYPE)s );
         return v; },
   "solvers that can be used (see available)"
 )
 .def_property_readonly(
   "solver",
   []( MIPSLV const& self ){ return self.solver(); },
   "solver of the current model, or options.SOLVER without a model"
 )
 .def_property_readonly(
   "has_model",
   []( MIPSLV const& self ){ return self.has_model(); },
   "whether a model was started, by reset or set_cuts"
 )
 .def_property_readonly(
   "refused",
   []( MIPSLV const& self ){ return self.refused(); },
   "whether the polyhedral image passed to set_cuts was refused for a variable range that is not a number, or an objective or constraint added since for such a range, coefficient or right-hand side: no model, status OTHER"
 )
 .def_property_readonly(
   "dropped",
   []( MIPSLV const& self ){ return self.dropped(); },
   "number of cuts of the polyhedral image last passed to set_cuts that were left out of the model, for a coefficient or a right-hand side that is not finite, or too large for a solver (options.CUTCOEFMAX, options.CUTRHSMAX)"
 )
 .def(
   "reset",
   []( MIPSLV& self ){ self.reset(); },
   "reset MIP model, with the solver options.SOLVER; raises RuntimeError if that solver is not available in this build"
 )
 .def(
   "set_cuts",
   []( MIPSLV& self, PI* img, bool const reset ){ self.set_cuts( img, reset ); },
   py::arg("img"), py::arg("reset") = true,
   py::keep_alive<1,2>(),
   "set the variables and cuts of a polyhedral image in the MIP model: in a new model with the solver options.SOLVER, or appended to the current model if reset is False"
 )
 .def(
   "set_objective",
   []( MIPSLV& self, PV const& var, BASEOPT::t_OBJ const type, bool const appvar )
     { self.set_objective( mc_mipslv_entry( var ), type, appvar ); },
   py::arg("var"), py::arg("type"), py::arg("appvar") = true,
   py::keep_alive<1,2>(),
   "set a variable as the objective of the MIP model, to minimize (MIN) or maximize (MAX)"
 )
 .def(
   "set_objective",
   []( py::object self, std::vector<PV> vars, std::vector<double> const& coef, BASEOPT::t_OBJ const type, bool const appvar )
     { auto terms = mc_mipslv_terms( self, std::move( vars ), coef, appvar );
       self.cast<MIPSLV&>().set_objective( terms->size(), terms->data(), coef.data(), type, appvar ); },
   py::arg("vars"), py::arg("coef"), py::arg("type"), py::arg("appvar") = true,
   "set a weighted sum of variables as the objective of the MIP model, to minimize (MIN) or maximize (MAX)"
 )
 .def(
   "update_objective",
   []( MIPSLV& self, PV const& var, double const coef, bool const appvar )
     { self.update_objective( mc_mipslv_entry( var ), coef, appvar ); },
   py::arg("var"), py::arg("coef"), py::arg("appvar") = true,
   py::keep_alive<1,2>(),
   "set the coefficient of a variable in the objective of the MIP model"
 )
 .def(
   "update_objective",
   []( py::object self, std::vector<PV> vars, std::vector<double> const& coef, bool const appvar )
     { auto terms = mc_mipslv_terms( self, std::move( vars ), coef, appvar );
       self.cast<MIPSLV&>().update_objective( terms->size(), terms->data(), coef.data(), appvar ); },
   py::arg("vars"), py::arg("coef"), py::arg("appvar") = true,
   "set the coefficients of variables in the objective of the MIP model"
 )
 .def(
   "add_constraint",
   []( MIPSLV& self, PV const& var, BASEOPT::t_CTR const type, double const rhs, bool const appvar )
     { return self.add_constraint( mc_mipslv_entry( var ), type, rhs, appvar ); },
   py::arg("var"), py::arg("type"), py::arg("rhs") = 0., py::arg("appvar") = true,
   py::keep_alive<1,2>(),
   "add the constraint var EQ, LE or GE rhs to the MIP model"
 )
 .def(
   "add_constraint",
   []( py::object self, std::vector<PV> vars, std::vector<double> const& coef, BASEOPT::t_CTR const type, double const rhs, bool const appvar )
     { auto terms = mc_mipslv_terms( self, std::move( vars ), coef, appvar );
       return self.cast<MIPSLV&>().add_constraint( terms->size(), terms->data(), coef.data(), type, rhs, appvar ); },
   py::arg("vars"), py::arg("coef"), py::arg("type"), py::arg("rhs") = 0., py::arg("appvar") = true,
   "add the constraint sum(coef*vars) EQ, LE or GE rhs to the MIP model"
 )
 .def(
   "update_constraint",
   []( MIPSLV& self, MIPSLV::t_MIPCtr& ctr, double const rhs ){ self.update_constraint( ctr, rhs ); },
   py::arg("ctr"), py::arg("rhs"),
   "set the right-hand side of a constraint of the MIP model"
 )
 .def(
   "remove_constraint",
   []( MIPSLV& self, MIPSLV::t_MIPCtr& ctr ){ self.remove_constraint( ctr ); },
   py::arg("ctr"),
   "remove a constraint from the MIP model"
 )
 .def(
   "dummy_constraint",
   []( MIPSLV const& self ){ return self.dummy_constraint(); },
   "constraint that stands for none"
 )
 .def(
   "set_variable",
   []( MIPSLV& self, PV const& var, py::object const& val, unsigned const priority, bool const appvar )
     { double const v = val.is_none()? 0.: val.cast<double>();
       return self.set_variable( mc_mipslv_entry( var ), val.is_none()? nullptr: &v, priority, appvar ); },
   py::arg("var"), py::arg("val") = py::none(), py::arg("priority") = 0, py::arg("appvar") = true,
   py::keep_alive<1,2>(),
   "set the start value (None for no value) and branching priority of a variable; returns False if the variable is not in the MIP model"
 )
 .def(
   "solve",
   []( MIPSLV& self ){ py::gil_scoped_release release; self.solve(); },
   "solve MIP model"
 )
 .def(
   "terminate",
   []( MIPSLV& self ){ self.terminate(); },
   "terminate the solve in progress"
 )
 .def(
   "val_variable",
   []( MIPSLV& self, mc::FFVar const& X, size_t const k )
     { return self.get_variable( X, k ); },
   py::arg("X"), py::arg("k") = 0,
   "get variable value after MIP solve, in the solution k (0: the best one; see solution_count)"
 )
 .def(
   "val_variable",
   []( MIPSLV& self, PV const& X, size_t const k )
     { return self.get_variable( X, k ); },
   py::arg("X"), py::arg("k") = 0,
   "get variable value after MIP solve, in the solution k (0: the best one; see solution_count)"
 )
 .def_property_readonly(
   "solution_count",
   []( MIPSLV const& self ){ return self.solution_count(); },
   "number of feasible solutions of the last solve that val_variable returns -- at most options.POOLSIZE, 0 without a solution"
 )
 .def(
   "val_objective",
   []( MIPSLV& self )
     { return self.get_objective(); },
   "get objective value after MIP solve"
 )
 .def(
   "bnd_objective",
   []( MIPSLV& self )
     { return self.get_objective_bound(); },
   "get best objective bound after MIP solve"
 )
 .def_property_readonly(
   "status",
   []( MIPSLV const& self ){ return self.get_status(); },
   "status of optimization model solution -- checked with safe bounds (options.SAFEBND): an LP reported infeasible whose infeasibility cannot be proven has status INFORUNBND"
 )
 .def_property_readonly(
   "bound_proven",
   []( MIPSLV const& self ){ return self.bound_proven(); },
   "whether the bound of bnd_objective, or the infeasibility reported by status, is proven after the last solve: recomputed from the row multipliers of an LP, or checked with a ray; False without safe bounds (options.SAFEBND)"
 )
 .def_property_readonly(
   "bound_correction",
   []( MIPSLV const& self ){ return self.bound_correction(); },
   "magnitude of the correction made to the bound of the solver after the last solve, with safe bounds (options.SAFEBND); 0 without them"
 )
 .def(
   "set_objective_floor",
   []( MIPSLV& self, double const bound, double const backoff ){ self.set_objective_floor( bound, backoff ); },
   py::arg("bound"),
   py::arg("backoff")=0.,
   "set a bound on the objective that is known to hold for the problem the model relaxes (a lower bound if minimized, an upper bound if maximized): with safe bounds, the tighter of this bound and the bound of the solve is returned by bnd_objective, and a bound that cannot be proven is backed off by at least backoff; dropped when the objective or a constraint is changed or the model is reset"
 )
;

// Options of the solver class bound here, and of mc::MIPSLV over mc::Interval if distinct
mc_mipslv_options<I>( pyMIPSLV, "" );
if( !std::is_same<I,mc::Interval>::value ) mc_mipslv_options<mc::Interval>( pyMIPSLV, "_Interval" );

// After MIPSLV.Options is registered: the signature of a property is written when it is defined, with the C++
// name of a type that pybind11 does not know yet
pyMIPSLV
 .def_readwrite(
   "options",
   &MIPSLV::options,
   "options (MIPSLV.Options)"
 )
;

}
