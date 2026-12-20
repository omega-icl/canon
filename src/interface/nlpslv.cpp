// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

// mc::NLPSLV selects its solver (SNOPT, IPOPT, SLSQP, TORCH) at run time; the solvers
// bound are those enabled at compilation with CANON__USE_SNOPT, CANON__USE_IPOPT and
// CANON__USE_SLSQP, and TORCH (the optimizers of PyTorch, ported in extern/torch) always
#include "nlpslv.hpp"
typedef mc::NLPSLV    NLPSLV;
typedef mc::BASE_NLP  BASE;

namespace py = pybind11;

// Options shared by all the solvers, in the options class of one solver. In mc::NLPSLV these
// are set through NLPSLV.Options, which overrides them; they are bound here too so that the
// options classes of the solvers are complete when used on their own (e.g. in MINLPSLV)
template <typename OPT>
void mc_nlpslv_common_options( py::class_<OPT>& pyOPT )
{
  py::enum_<typename OPT::GRADIENT_STRATEGY>(pyOPT, "GRADIENT_STRATEGY")
   .value("FSYM", OPT::GRADIENT_STRATEGY::FSYM, "Forward symbolic AD")
   .value("BSYM", OPT::GRADIENT_STRATEGY::BSYM, "Backward symbolic AD")
   .value("FAD",  OPT::GRADIENT_STRATEGY::FAD,  "Forward numeric AD")
   .value("BAD",  OPT::GRADIENT_STRATEGY::BAD,  "Backward numeric AD")
   .value("FD",   OPT::GRADIENT_STRATEGY::FD,   "Finite differences")
   .export_values()
  ;
  pyOPT
   .def( py::init<>() )
   .def( py::init<OPT const&>() )
   .def( "reset", []( OPT& self ){ self.reset(); }, "Reset options to default" )
   .def_readwrite( "FEASTOL",   &OPT::FEASTOL,   "Final accuracy on the constraints; set by NLPSLV.Options.FEASTOL in NLPSLV" )
   .def_readwrite( "OPTIMTOL",  &OPT::OPTIMTOL,  "Final accuracy on the optimality conditions; set by NLPSLV.Options.OPTIMTOL in NLPSLV" )
   .def_readwrite( "MAXITER",   &OPT::MAXITER,   "Maximum number of (major) iterations; set by NLPSLV.Options.MAXITER in NLPSLV" )
   .def_readwrite( "GRADMETH",  &OPT::GRADMETH,  "Method for computing derivatives (FSYM, BSYM, FAD, BAD, FD); set by NLPSLV.Options.GRADMETH in NLPSLV" )
   .def_readwrite( "GRADCHECK", &OPT::GRADCHECK, "Finite-difference checks on the derivatives; set by NLPSLV.Options.GRADCHECK in NLPSLV" )
   .def_readwrite( "DISPLEVEL", &OPT::DISPLEVEL, "Display level; set by NLPSLV.Options.DISPLEVEL in NLPSLV" )
   .def_readwrite( "TIMELIMIT", &OPT::TIMELIMIT, "Maximum run-time (in seconds); set by NLPSLV.Options.TIMELIMIT in NLPSLV" )
   .def_readwrite( "MAXTHREAD", &OPT::MAXTHREAD, "Maximum number of threads for multistart solve; set by NLPSLV.Options.MAXTHREAD in NLPSLV" )
  ;
}

void mc_nlpslv( py::module_ &m )
{

// NLPSLV exceptions (solver unavailable, incomplete setup, ...) raise RuntimeError
py::register_exception_translator(
  []( std::exception_ptr p ){
    try{ if( p ) std::rethrow_exception( p ); }
    catch( NLPSLV::Exceptions const& e ){ PyErr_SetString( PyExc_RuntimeError, e.what().c_str() ); }
  }
);

py::class_<NLPSLV,BASE> pyNLPSLV( m, "NLPSLV", py::multiple_inheritance(),
  "Local solution of a nonlinear program declared on an MC++ DAG by Ipopt, SNOPT, SLSQP or the optimizers of PyTorch,\n"
  "selected at run time (options.SOLVER) among those compiled in: from one point, by a multistart on Sobol'\n"
  "sequences, or over interval bounds; the sensitivities of the solution with respect to the parameters." );

py::enum_<NLPSLV::SOLVER_TYPE>(pyNLPSLV, "SOLVER")
 .value("SNOPT", NLPSLV::SOLVER_TYPE::SNOPT, "sparse SQP solver SNOPT" )
 .value("IPOPT", NLPSLV::SOLVER_TYPE::IPOPT, "interior-point solver IPOPT" )
 .value("SLSQP", NLPSLV::SOLVER_TYPE::SLSQP, "dense SQP solver SLSQP" )
 .value("TORCH", NLPSLV::SOLVER_TYPE::TORCH, "optimizers of PyTorch, ported to CANON (unconstrained and bound-constrained models only)" )
 .export_values()
;

py::enum_<NLPSLV::STATUS>(pyNLPSLV, "STATUS")
 .value("SUCCESSFUL",  NLPSLV::STATUS::SUCCESSFUL,  "optimal solution found (possibly not within required accuracy)" )
 .value("INFEASIBLE",  NLPSLV::STATUS::INFEASIBLE,  "model appears to be infeasible" )
 .value("UNBOUNDED",   NLPSLV::STATUS::UNBOUNDED,   "model appears to be unbounded" )
 .value("INTERRUPTED", NLPSLV::STATUS::INTERRUPTED, "resource limit reached" )
 .value("FAILURE",     NLPSLV::STATUS::FAILURE,     "search terminated after numerical difficulties" )
 .value("ABORTED",     NLPSLV::STATUS::ABORTED,     "critical error encountered, or no solve yet" )
 .export_values()
;

pyNLPSLV
 .def(
   py::init<>()
 )
 .def_static(
   "available",
   []( NLPSLV::SOLVER_TYPE const& slv ){ return NLPSLV::available( slv ); },
   py::arg("solver"),
   "whether a solver is available in this build"
 )
 .def_static(
   "available_solvers",
   [](){ std::vector<NLPSLV::SOLVER_TYPE> v;
         for( int s = NLPSLV::SNOPT; s <= NLPSLV::TORCH; ++s )
           if( NLPSLV::available( (NLPSLV::SOLVER_TYPE)s ) ) v.push_back( (NLPSLV::SOLVER_TYPE)s );
         return v; },
   "solvers available in this build"
 )
 .def_property_readonly(
   "solver",
   []( NLPSLV const& self ){ return self.solver(); },
   "solver set up, or options.SOLVER before setup"
 )
 .def(
   "read",
   []( NLPSLV& self, std::string const& filename, bool const init, int const verb )
     { return self.read( filename, init, verb ); },
   py::arg("file"),
   py::arg("init")=true,
   py::arg("verb")=0,
   "Read optimization model from file: GAMS model (.gms) with CANON__WITH_GAMS, AMPL .nl file with CANON__WITH_MP, AMPL .mod file with CANON__WITH_AMPL (the AMPL executable; environment variable AMPL_EXE to override it); returns False if the file cannot be read, raises RuntimeError for a kind of model this build cannot read"
 )
 .def(
   "setup",
   []( NLPSLV& self ){ self.setup(); },
   "setup optimization model with the solver options.SOLVER; raises RuntimeError if that solver is not available in this build or cannot handle the model"
 )
 .def(
   "solve",
   []( NLPSLV& self, size_t const& NSAM, std::vector<double> const& pval )
     { py::gil_scoped_release release;
       return self.solve( NSAM, nullptr, nullptr, pval.empty()? nullptr: pval.data() ); },
   py::arg("nsam"),
   py::arg("par")=std::vector<double>(),
   "solve optimization model using multistart local search"
 )
 .def(
   "solve",
   []( NLPSLV& self, std::vector<double> const& xini, std::vector<double> const& pval, bool const warm )
     { py::gil_scoped_release release;
       return self.solve( xini.empty()? nullptr: xini.data(), nullptr, nullptr, pval.empty()? nullptr: pval.data(), warm ); },
   py::arg("ini")=std::vector<double>(),
   py::arg("par")=std::vector<double>(),
   py::arg("warm")=false,
   "solve optimization model using local search, from the point ini if given; otherwise from the previous solution with warm; otherwise from the initial point of the model (set_ini_decision, or read with the model)"
 )
 .def(
   "set_ini_decision",
   []( NLPSLV& self, std::vector<double> const& xini ){ self.set_varini( xini ); },
   py::arg("ini"),
   "set the initial point of the variables for the solves that are given none; an empty list removes it"
 )
 .def_property_readonly(
   "ini_decision",
   []( NLPSLV const& self ){ return self.varini(); },
   "initial point of the variables, as set or read with the model (empty if none)"
 )
 .def_property_readonly(
   "solution",
   []( NLPSLV const& self ){ return self.solution(); },
   py::return_value_policy::reference_internal,
   "current solution of optimization model"
 )
 .def(
   "is_feasible",
   []( NLPSLV& self, double const& tol ){ return self.is_feasible( tol ); },
   "test feasibility of optimization model solution"
 )
 .def(
   "is_stationary",
   []( NLPSLV& self, double const& tol ){ return self.is_stationary( tol ); },
   "test stationarity of optimization model solution (not supported by TORCH)"
 )
 .def_property_readonly(
   "status",
   []( NLPSLV const& self ){ return self.get_status(); },
   "status of optimization model solution"
 )
 .def_property_readonly(
   "evaluation_errors",
   []( NLPSLV const& self ){ auto const err = self.evaluation_errors(); return py::make_tuple( err.count, err.first ); },
   "evaluations of the model that threw inside the solver during the last solve, as (number, message of the first exception): the solver is told that the model is undefined at such a point and backtracks or stops ('undefined function' for SNOPT, an aborted solve for IPOPT), and the exception is not passed on -- e.g. an operation of the DAG without an evaluation in the arithmetic of options.GRADMETH; (0, '') if none; also displayed after a solve with DISPLEVEL > 0"
 )
;

// Options common to all the solvers, and options of each solver available in this build

py::class_<NLPSLV::Options> pyNLPSLVOptions( pyNLPSLV, "Options",
  "Options of NLPSLV: those common to all the NLP solvers, copied to the solver selected (SOLVER), the multistart,\n"
  "and the complete options of each solver compiled in (IPOPT, SNOPT, SLSQP, TORCH)." );

// After NLPSLV.Options is registered: the signature of a property is written when it is defined, with the C++
// name of a type that pybind11 does not know yet
pyNLPSLV
 .def_readwrite(
   "options",
   &NLPSLV::options,
   "options (NLPSLV.Options)"
 )
;

py::enum_<NLPSLV::Options::GRADIENT_STRATEGY>(pyNLPSLVOptions, "GRADIENT_STRATEGY")
 .value("FSYM", NLPSLV::Options::GRADIENT_STRATEGY::FSYM, "Forward symbolic AD")
 .value("BSYM", NLPSLV::Options::GRADIENT_STRATEGY::BSYM, "Backward symbolic AD")
 .value("FAD",  NLPSLV::Options::GRADIENT_STRATEGY::FAD,  "Forward numeric AD")
 .value("BAD",  NLPSLV::Options::GRADIENT_STRATEGY::BAD,  "Backward numeric AD")
 .value("FD",   NLPSLV::Options::GRADIENT_STRATEGY::FD,   "Finite differences")
 .export_values()
;

// Options of the sensitivity analysis of the solutions of FFNLPSLV operations (NLPSLV.Options.SENS)
typedef mc::NLPSENS_OPTIONS OPTSENS;
py::class_<OPTSENS> pyOptionsSENS( pyNLPSLV, "OptionsSENS",
  "Options of the sensitivity analysis of a local solution (NLPSLV.Options.SENS)." );

py::enum_<OPTSENS::DIFF_STRATEGY>(pyOptionsSENS, "DIFF_STRATEGY")
 .value("FSYM",  OPTSENS::DIFF_STRATEGY::FSYM,  "Forward mode")
 .value("BSYM",  OPTSENS::DIFF_STRATEGY::BSYM,  "Backward mode")
 .value("DAUTO", OPTSENS::DIFF_STRATEGY::DAUTO, "Backward mode for the constraints if they are fewer than the variables and parameters, forward mode otherwise")
 .export_values()
;

py::enum_<OPTSENS::SENS_STRATEGY>(pyOptionsSENS, "SENS_STRATEGY")
 .value("FORWARD", OPTSENS::SENS_STRATEGY::FORWARD, "One linear solve per parameter")
 .value("ADJOINT", OPTSENS::SENS_STRATEGY::ADJOINT, "One transposed linear solve per variable and constraint")
 .value("AUTO",    OPTSENS::SENS_STRATEGY::AUTO,    "Whichever takes fewer solves")
 .export_values()
;

pyOptionsSENS
 .def( py::init<>() )
 .def( py::init<OPTSENS const&>() )
 .def( "reset", []( OPTSENS& self ){ self.reset(); }, "Reset options to default" )
 .def( "__eq__", []( OPTSENS const& a, OPTSENS const& b ){ return a == b; } )
 .def_readwrite( "DIFFMETH",  &OPTSENS::DIFFMETH,  "Mode of the symbolic differentiation of the constraints and of the gradient of the Lagrangian in the variables and parameters; read when the analysis is set up [Default: DAUTO]" )
 .def_readwrite( "SENSMETH",  &OPTSENS::SENSMETH,  "Linear solves for the derivatives of the solution in the parameters, with the same result [Default: AUTO]" )
 .def_readwrite( "JACOBIAN",  &OPTSENS::JACOBIAN,  "Whether the analysis computes the derivatives of the solution in the parameters; otherwise they are computed on demand from the linearization of the solution [Default: True]" )
 .def_readwrite( "ACTTOL",    &OPTSENS::ACTTOL,    "Slack below which an inactive bound or constraint is taken as active, hence degenerate [Default: 1e-6]" )
 .def_readwrite( "MULTOL",    &OPTSENS::MULTOL,    "Multiplier below which an active bound or constraint is degenerate, relative to the largest multiplier above 1 [Default: 1e-6]" )
 .def_readwrite( "KKTTOL",    &OPTSENS::KKTTOL,    "Largest residual of the KKT conditions accepted at the solver's point [Default: 1e-4]" )
 .def_readwrite( "MAXREFINE", &OPTSENS::MAXREFINE, "Maximum number of Newton iterations refining the solver's point, 0 for none [Default: 5]" )
 .def_readwrite( "REFTOL",    &OPTSENS::REFTOL,    "Residual of the KKT conditions at which the refinement stops [Default: 1e-12]" )
 .def_readwrite( "RCONDTOL",  &OPTSENS::RCONDTOL,  "Reciprocal condition number below which the sensitivity system is taken as singular [Default: 1e-12]" )
 .def_readwrite( "SOSC",      &OPTSENS::SOSC,      "Whether to test that the reduced Hessian is definite, i.e. the point is a strict local optimizer [Default: True]" )
 .def_readwrite( "SOSCTOL",   &OPTSENS::SOSCTOL,   "Smallest eigenvalue accepted for the reduced Hessian, relative to its largest eigenvalue above 1 [Default: 1e-8]" )
 .def_readwrite( "SOSCMAXIT", &OPTSENS::SOSCMAXIT, "Maximum number of Lanczos iterations in the second-order test [Default: 200]" )
;

#ifdef CANON__USE_SNOPT
typedef mc::NLPSLV_SNOPT::Options OPTSNOPT;
py::class_<OPTSNOPT> pyOptionsSNOPT( pyNLPSLV, "OptionsSNOPT", "Options of SNOPT (NLPSLV.Options.SNOPT)" );

py::enum_<OPTSNOPT::QP_STRATEGY>(pyOptionsSNOPT, "QP_STRATEGY")
 .value("CHOL", OPTSNOPT::QP_STRATEGY::CHOL, "Cholesky QP solver")
 .value("CG",   OPTSNOPT::QP_STRATEGY::CG,   "Conjugate-gradient QP solver")
 .value("QN",   OPTSNOPT::QP_STRATEGY::QN,   "Quasi-Newton QP solver")
 .export_values()
;

mc_nlpslv_common_options( pyOptionsSNOPT );
pyOptionsSNOPT
 .def_readwrite( "FCTPREC",     &OPTSNOPT::FCTPREC,     "Corresponds to 'Function precision' in snOptA, a measure of the relative accuracy with which the nonlinear functions can be computed [Default: 0e0]" )
 .def_readwrite( "GRADBATCH",   &OPTSNOPT::GRADBATCH,   "Whether to setup gradients row-by-row (False) or batch-wise (True) [Default: True]" )
 .def_readwrite( "GRADLSEARCH", &OPTSNOPT::GRADLSEARCH, "Corresponds to 'derivative linesearch' vs. 'Nonderivative linesearch' in snOptA [Default: True]" )
 .def_readwrite( "QPFEASTOL",   &OPTSNOPT::QPFEASTOL,   "Corresponds to 'Minor feasibility tolerance' in snOptA, which ensures that all linear constraints eventually satisfy their upper and lower bounds to within this tolerance [Default: 1e-7]" )
 .def_readwrite( "QPMAXITER",   &OPTSNOPT::QPMAXITER,   "Corresponds to 'Minor iterations limit' in snOptA. If the number of minor iterations for the optimality phase of the QP subproblem exceeds this value, then all nonbasic QP variables that have not yet moved are frozen at their current values and the reduced QP is solved to optimality [Default: 500]" )
 .def_readwrite( "QPMETH",      &OPTSNOPT::QPMETH,      "Corresponds to 'QPSolver' in snOptA, which specifies the method used to solve the QP subproblems: Cholesky QP solver (CHOL), conjugate-gradient QP solver (CG), quasi-Newton QP solver (QN) [Default: CHOL]" )
 .def_readwrite( "SCALING",     &OPTSNOPT::SCALING,     "Corresponds to 'Scale option' in snOptA, which controls scaling of the variables and constraints: none (0), linear constraints and variables (1), additionally nonlinear variables using the initial Jacobian (2); a negative value leaves snOptA's own default in place [Default: -1]" )
 .def_readwrite( "FEASPB",      &OPTSNOPT::FEASPB,      "Corresponds to 'Feasible point' in snOptA, which specifies to ignore the objective function while finding a feasible point for the linear and nonlinear constraints [Default: False]" )
 .def_readwrite( "LOGFILE",     &OPTSNOPT::LOGFILE,     "Corresponds to 'Print file' in snOptA, which specifies the file name for the detailed output [Default: empty, no file]" )
;
#endif

#ifdef CANON__USE_IPOPT
typedef mc::NLPSLV_IPOPT::Options OPTIPOPT;
py::class_<OPTIPOPT> pyOptionsIPOPT( pyNLPSLV, "OptionsIPOPT", "Options of Ipopt (NLPSLV.Options.IPOPT)" );

py::enum_<OPTIPOPT::HESSIAN_STRATEGY>(pyOptionsIPOPT, "HESSIAN_STRATEGY")
 .value("EXACT", OPTIPOPT::HESSIAN_STRATEGY::EXACT, "Exact second derivatives from AD")
 .value("LBFGS", OPTIPOPT::HESSIAN_STRATEGY::LBFGS, "Limited-memory quasi-Newton approximation")
 .export_values()
;

py::enum_<OPTIPOPT::LINEAR_SOLVER>(pyOptionsIPOPT, "LINEAR_SOLVER")
 .value("MA27",       OPTIPOPT::LINEAR_SOLVER::MA27,       "Harwell routine MA27")
 .value("MA57",       OPTIPOPT::LINEAR_SOLVER::MA57,       "Harwell routine MA57")
 .value("MA77",       OPTIPOPT::LINEAR_SOLVER::MA77,       "Harwell routine HSL_MA77")
 .value("MA86",       OPTIPOPT::LINEAR_SOLVER::MA86,       "Harwell routine HSL_MA86")
 .value("MA97",       OPTIPOPT::LINEAR_SOLVER::MA97,       "Harwell routine HSL_MA97")
 .value("PARDISO",    OPTIPOPT::LINEAR_SOLVER::PARDISO,    "Pardiso package from pardiso-project.org")
 .value("WSMP",       OPTIPOPT::LINEAR_SOLVER::WSMP,       "WSMP package")
 .value("MUMPS",      OPTIPOPT::LINEAR_SOLVER::MUMPS,      "MUMPS package")
 .value("PARDISOMKL", OPTIPOPT::LINEAR_SOLVER::PARDISOMKL, "Pardiso package from Intel MKL (Ipopt 3.14 or later)")
 .value("SPRAL",      OPTIPOPT::LINEAR_SOLVER::SPRAL,      "SPRAL SSIDS package (Ipopt 3.14 or later)")
 .value("AUTO",       OPTIPOPT::LINEAR_SOLVER::AUTO,       "First solver that can be used among MA57, MA27 and MUMPS")
 .export_values()
;

mc_nlpslv_common_options( pyOptionsIPOPT );
pyOptionsIPOPT
 .def_readwrite( "GRADBATCH", &OPTIPOPT::GRADBATCH, "Whether to setup constraint gradients row-by-row (False) or batch-wise (True) [Default: True]" )
 .def_readwrite( "HESSMETH",  &OPTIPOPT::HESSMETH,  "Corresponds to 'hessian_approximation' in Ipopt, which specifies the method for computing the Hessian, either exactly via symbolic or automatic differentiation (EXACT) or using a limited-memory BFGS update (LBFGS) [Default: LBFGS]" )
 .def_readwrite( "LINMETH",   &OPTIPOPT::LINMETH,   "Corresponds to 'linear_solver' in Ipopt, which specifies the linear solver [Default: AUTO, the first solver that can be used among MA57, MA27 and MUMPS]; a solver named explicitly that is missing from the Ipopt build, or cannot be loaded, makes solve return Ipopt's Invalid_Option (-12) with an empty solution" )
 .def_readwrite( "HSLLIB",    &OPTIPOPT::HSLLIB,    "Corresponds to 'hsllib' in Ipopt 3.14 or later: the shared library from which an Ipopt built without the HSL routines loads them at run time [Default: empty -- the library named by the environment variable CANON_HSLLIB if set, otherwise the default of Ipopt, libhsl on the library search path]" )
 .def_static( "linear_solver_available",
   []( OPTIPOPT::LINEAR_SOLVER solver, std::string const& HSLLIB ){ return mc::NLPSLV_IPOPT::linear_solver_available( solver, HSLLIB ); },
   py::arg("solver"), py::arg("HSLLIB")="",
   "Whether Ipopt can use a linear solver -- compiled in, or loaded from the library of HSL routines (HSLLIB, else the environment variable CANON_HSLLIB, else the default of Ipopt). Tested once per process by solving a two-variable problem; HSL_MA97 is first looked up in the library, as Ipopt crashes on it when it cannot load it" )
 .def_static( "default_linear_solver",
   []( std::string const& HSLLIB ){ return mc::NLPSLV_IPOPT::default_linear_solver( HSLLIB ); },
   py::arg("HSLLIB")="",
   "Linear solver that AUTO stands for: the first that can be used among MA57, MA27 and MUMPS" )
 .def( "linear_solver",
   []( OPTIPOPT const& self ){ return mc::NLPSLV_IPOPT::linear_solver( self ); },
   "Linear solver used with these options: LINMETH, or the solver that AUTO stands for" )
;
#endif

#ifdef CANON__USE_SLSQP
typedef mc::NLPSLV_SLSQP::Options OPTSLSQP;
py::class_<OPTSLSQP> pyOptionsSLSQP( pyNLPSLV, "OptionsSLSQP", "Options of SLSQP (NLPSLV.Options.SLSQP)" );

py::enum_<OPTSLSQP::QP_STRATEGY>(pyOptionsSLSQP, "QP_STRATEGY")
 .value("NNLS", OPTSLSQP::QP_STRATEGY::NNLS, "Lawson-Hanson non-negative least squares")
 .value("BVLS", OPTSLSQP::QP_STRATEGY::BVLS, "Bounded-variable least squares")
 .export_values()
;

mc_nlpslv_common_options( pyOptionsSLSQP );
pyOptionsSLSQP
 .def_readwrite( "GRADBATCH",   &OPTSLSQP::GRADBATCH,   "Whether to setup gradients row-by-row (False) or batch-wise (True) [Default: True]" )
 .def_readwrite( "GRADLSEARCH", &OPTSLSQP::GRADLSEARCH, "Corresponds to 'linesearch_mode' in SLSQP: exact linesearch (True) or inexact Armijo-type linesearch (False) [Default: False]" )
 .def_readwrite( "FDSTEP",      &OPTSLSQP::FDSTEP,      "Relative perturbation step for finite-difference derivatives (GRADMETH=FD and GRADCHECK)" )
 .def_readwrite( "LSALPHAMIN",  &OPTSLSQP::LSALPHAMIN,  "Corresponds to 'alphamin' in SLSQP, the minimal linesearch step [Default: 0.1]" )
 .def_readwrite( "LSALPHAMAX",  &OPTSLSQP::LSALPHAMAX,  "Corresponds to 'alphamax' in SLSQP, the maximal linesearch step [Default: 1]" )
 .def_readwrite( "TOLF",        &OPTSLSQP::TOLF,        "Corresponds to 'tolf' in SLSQP: stop if abs(f) < TOLF (inactive if negative)" )
 .def_readwrite( "TOLDF",       &OPTSLSQP::TOLDF,       "Corresponds to 'toldf' in SLSQP: stop if the change in f is less than TOLDF (inactive if negative)" )
 .def_readwrite( "TOLDX",       &OPTSLSQP::TOLDX,       "Corresponds to 'toldx' in SLSQP: stop if the step norm is less than TOLDX (inactive if negative)" )
 .def_readwrite( "QPMAXITER",   &OPTSLSQP::QPMAXITER,   "Corresponds to 'max_iter_ls' in SLSQP, the maximal number of iterations in the least-squares subproblems [Default: 0, 3 times the number of variables]" )
 .def_readwrite( "QPMETH",      &OPTSLSQP::QPMETH,      "Corresponds to 'nnls_mode' in SLSQP, the method for the non-negative least-squares subproblems: Lawson-Hanson (NNLS) or bounded-variable least squares (BVLS) [Default: NNLS]" )
 .def_readwrite( "FEASPB",      &OPTSLSQP::FEASPB,      "Whether to ignore the objective function and search a feasible point for the constraints [Default: False]" )
 .def_readwrite( "LOGFILE",     &OPTSLSQP::LOGFILE,     "File receiving the display [Default: empty, display to screen]" )
;
#endif

typedef mc::NLPSLV_TORCH::Options OPTTORCH;
py::class_<OPTTORCH> pyOptionsTORCH( pyNLPSLV, "OptionsTORCH",
  "Options of the optimizers of PyTorch, for bound-constrained models (NLPSLV.Options.TORCH)" );

py::enum_<OPTTORCH::SOLVER_TYPE>(pyOptionsTORCH, "SOLVER_TYPE")
 .value("SGD",     OPTTORCH::SOLVER_TYPE::SGD,     "gradient descent, optional Nesterov momentum")
 .value("ADAM",    OPTTORCH::SOLVER_TYPE::ADAM,    "adaptive moments, optional AMSGrad")
 .value("ADAMW",   OPTTORCH::SOLVER_TYPE::ADAMW,   "Adam with decoupled weight decay")
 .value("ADAGRAD", OPTTORCH::SOLVER_TYPE::ADAGRAD, "accumulated squared gradients")
 .value("RMSPROP", OPTTORCH::SOLVER_TYPE::RMSPROP, "running mean of squared gradients")
 .value("LBFGS",   OPTTORCH::SOLVER_TYPE::LBFGS,   "limited-memory quasi-Newton")
 .export_values()
;

mc_nlpslv_common_options( pyOptionsTORCH );
pyOptionsTORCH
 .def_readwrite( "SOLVER",        &OPTTORCH::SOLVER,        "LibTorch optimizer [Default: LBFGS]" )
 .def_readwrite( "LR",            &OPTTORCH::LR,            "Learning rate / step size [Default: 1]" )
 .def_readwrite( "MOMENTUM",      &OPTTORCH::MOMENTUM,      "SGD and RMSprop momentum [Default: 0]" )
 .def_readwrite( "WEIGHT_DECAY",  &OPTTORCH::WEIGHT_DECAY,  "L2 weight decay [Default: 0]" )
 .def_readwrite( "NESTEROV",      &OPTTORCH::NESTEROV,      "Nesterov momentum for SGD [Default: False]" )
 .def_readwrite( "BETA1",         &OPTTORCH::BETA1,         "Adam first-moment decay [Default: 0.9]" )
 .def_readwrite( "BETA2",         &OPTTORCH::BETA2,         "Adam second-moment decay [Default: 0.999]" )
 .def_readwrite( "EPS",           &OPTTORCH::EPS,           "Adam and Adagrad epsilon [Default: 1e-8]" )
 .def_readwrite( "AMSGRAD",       &OPTTORCH::AMSGRAD,       "AMSGrad variant of Adam [Default: False]" )
 .def_readwrite( "LR_DECAY",      &OPTTORCH::LR_DECAY,      "Adagrad learning rate decay [Default: 0]" )
 .def_readwrite( "INIT_ACCUM",    &OPTTORCH::INIT_ACCUM,    "Adagrad initial accumulator [Default: 1e-8]" )
 .def_readwrite( "ALPHA",         &OPTTORCH::ALPHA,         "RMSprop smoothing constant [Default: 0.99]" )
 .def_readwrite( "EPS_RMS",       &OPTTORCH::EPS_RMS,       "RMSprop epsilon [Default: 1e-8]" )
 .def_readwrite( "CENTERED",      &OPTTORCH::CENTERED,      "Centred RMSprop [Default: False]" )
 .def_readwrite( "LBFGS_HIST",    &OPTTORCH::LBFGS_HIST,    "L-BFGS history size [Default: 10]" )
 .def_readwrite( "LBFGS_MAXEVAL", &OPTTORCH::LBFGS_MAXEVAL, "L-BFGS maximum number of function evaluations per iteration, for the line search [Default: 25]" )
 .def_readwrite( "LBFGS_LSRCH",   &OPTTORCH::LBFGS_LSRCH,   "L-BFGS line search: 'strong_wolfe' or '' for no line search [Default: 'strong_wolfe']" )
 .def_readwrite( "FEASPB",        &OPTTORCH::FEASPB,        "Whether to ignore the objective function and return the starting point projected onto the bounds [Default: False]" )
 .def_readwrite( "LOGFILE",       &OPTTORCH::LOGFILE,       "File the display is appended to [Default: empty, display to screen]" )
;

pyNLPSLVOptions
 .def( py::init<>() )
 .def( py::init<NLPSLV::Options const&>() )
 .def( "reset", []( NLPSLV::Options& self ){ self.reset(); }, "Reset options to default, including the options of each solver" )
 .def_readwrite( "SOLVER",    &NLPSLV::Options::SOLVER,    "Solver (SNOPT, IPOPT, SLSQP, TORCH); a change of solver takes effect at the next setup [Default: first available in this build]" )
 .def_readwrite( "FEASTOL",   &NLPSLV::Options::FEASTOL,   "Final accuracy on the constraints [Default: 1e-7]" )
 .def_readwrite( "FEASREL",   &NLPSLV::Options::FEASREL,   "Relative tolerance with which is_feasible also accepts a point that is not feasible within its absolute tolerance: a bound b within FEASREL*(1+abs(b)), a constraint g within FEASREL*(1+sum_j abs(dg/dx_j*x_j)); 0 for the absolute tolerance only [Default: 0]" )
 .def_readwrite( "OPTIMTOL",  &NLPSLV::Options::OPTIMTOL,  "Final accuracy on the optimality conditions [Default: 1e-5]" )
 .def_readwrite( "MAXITER",   &NLPSLV::Options::MAXITER,   "Maximum number of (major) iterations [Default: 200]" )
 .def_readwrite( "GRADMETH",  &NLPSLV::Options::GRADMETH,  "Specifies the method for computing derivatives, either analytically (FSYM, BSYM), computed using automatic differentiation (FAD, BAD), or estimated using finite differences (FD); a change takes effect at the next setup [Default: FSYM]" )
 .def_readwrite( "GRADCHECK", &NLPSLV::Options::GRADCHECK, "Enables finite-difference checks on the derivatives [Default: False]" )
 .def_readwrite( "DISPLEVEL", &NLPSLV::Options::DISPLEVEL, "Display level of the solver, 0 for no output [Default: 1]" )
 .def_readwrite( "TIMELIMIT", &NLPSLV::Options::TIMELIMIT, "Maximum run-time (in seconds) [Default: 7200]" )
 .def_readwrite( "MAXTHREAD", &NLPSLV::Options::MAXTHREAD, "Maximum number of threads for multistart solve [Default: 0 (all threads)]" )
 // Options of the solver embedded as an operation in a DAG (FFNLPSLV); a solve of NLPSLV ignores them
 .def_readwrite( "TANGENT",   &NLPSLV::Options::TANGENT,   "For FFNLPSLV: whether the forward differentiation of the operation (fdiff) inserts its directional derivative along the tangents of the parameters -- one linear solve per sweep -- in place of its Jacobian, where the sweeps are no more than the linear solves of the Jacobian [Default: False]" )
 .def_readwrite( "ADJOINT",   &NLPSLV::Options::ADJOINT,   "For FFNLPSLV: whether the backward differentiation of the operation (bdiff) inserts the adjoint of the parameters for the adjoints of its results -- one transposed linear solve per sweep -- in place of its Jacobian, under the same condition [Default: False]" )
 .def_readwrite( "NSAM",      &NLPSLV::Options::NSAM,      "For FFNLPSLV: number of initial points of a multistart search within the variable bounds, the best local solution being the result of the operation; 0 for a single solve [Default: 0]" )
 .def_readwrite( "WARMSTART", &NLPSLV::Options::WARMSTART, "For FFNLPSLV: whether a solve that is given no initial point starts from the previous solution of the same solver copy, where there is one [Default: False]" )
 .def_readwrite( "CACHESIZE", &NLPSLV::Options::CACHESIZE, "For FFNLPSLV: number of solutions kept, 0 for none; the latest solution used by each thread is kept besides, unless 0 [Default: 16]" )
 .def_readwrite( "SENS",      &NLPSLV::Options::SENS,      "For FFNLPSLV: options of the sensitivity analysis of the solutions (NLPSLV.OptionsSENS)" )
#ifdef CANON__USE_SNOPT
 .def_readwrite( "SNOPT",     &NLPSLV::Options::SNOPT,     "Options specific to SNOPT" )
#endif
#ifdef CANON__USE_IPOPT
 .def_readwrite( "IPOPT",     &NLPSLV::Options::IPOPT,     "Options specific to IPOPT" )
#endif
#ifdef CANON__USE_SLSQP
 .def_readwrite( "SLSQP",     &NLPSLV::Options::SLSQP,     "Options specific to SLSQP" )
#endif
 .def_readwrite( "TORCH",     &NLPSLV::Options::TORCH,     "Options specific to TORCH" )
;
}
