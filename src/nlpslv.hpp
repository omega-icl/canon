// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

/*!
\page page_NLPSLV Local Nonlinear Optimization with a Solver Selected at Run Time
\author Benoit Chachuat <tt>(b.chachuat@imperial.ac.uk)</tt>
\version 5
\date 2026

The class mc::NLPSLV solves a nonlinear optimization model with one of the local solvers
interfaced in CANON, chosen at run time through the option mc::NLPSLV::Options::SOLVER:

| Value             | Class              | Problems                                | Build flag            |
|-------------------|--------------------|-----------------------------------------|-----------------------|
| mc::NLPSLV::SNOPT | mc::NLPSLV_SNOPT   | general constraints                     | CANON__USE_SNOPT      |
| mc::NLPSLV::IPOPT | mc::NLPSLV_IPOPT   | general constraints                     | CANON__USE_IPOPT      |
| mc::NLPSLV::SLSQP | mc::NLPSLV_SLSQP   | general constraints                     | CANON__USE_SLSQP      |
| mc::NLPSLV::TORCH | mc::NLPSLV_TORCH   | unconstrained and bound-constrained     | (always)              |

The multistart solve needs CANON__USE_SOBOL (Boost.Random), and is refused otherwise
(mc::NLPSLV::Exceptions::UNSUPPORTED).

Only the solvers whose build flag is defined are compiled in, which mc::NLPSLV::available
reports; TORCH, which runs the optimizers of PyTorch ported to CANON (\c extern/torch), needs no
library and is always compiled in. Selecting another solver is refused cleanly: mc::NLPSLV::setup throws
mc::NLPSLV::Exceptions::UNAVAILABLE without solving anything. The class itself is not a
template, so that it can be exposed as such to Python.

The model is defined through the mc::BASE_NLP interface as for the individual solvers, and the
methods are those common to all the solvers. The options are in two layers:
- the options common to all the solvers (FEASTOL, OPTIMTOL, MAXITER, GRADMETH, GRADCHECK,
  DISPLEVEL, TIMELIMIT, MAXTHREAD) are fields of mc::NLPSLV::Options, and are copied to the
  selected solver at mc::NLPSLV::setup and before each solve, overriding the same fields of
  the solver-specific options;
- the solver-specific options are the complete option structures of the compiled-in solvers,
  mc::NLPSLV::Options::SNOPT, <tt>IPOPT</tt>, <tt>SLSQP</tt> and <tt>TORCH</tt> (e.g. IPOPT.LINMETH, IPOPT.HESSMETH,
  SNOPT.FEASPB, TORCH.SOLVER), passed to the selected solver as they are.

\code
  mc::FFGraph DAG;
  std::vector<mc::FFVar> X = DAG.add_vars( 2 );

  mc::NLPSLV NLP;
  NLP.set_dag( &DAG );
  NLP.add_var( X[0], -2., 2. );
  NLP.add_var( X[1], -2., 2. );
  NLP.set_obj( mc::BASE_OPT::MIN, 100.*sqr(X[1]-sqr(X[0]))+sqr(1.-X[0]) );
  NLP.add_ctr( mc::BASE_OPT::LE, X[0]+X[1]-1.5 );

  NLP.options.SOLVER        = mc::NLPSLV::IPOPT;
  NLP.options.MAXITER       = 500;
  NLP.options.IPOPT.LINMETH = mc::NLPSLV_IPOPT::Options::MUMPS;
  NLP.setup();
  double x0[2] = { -1.2, 1. };
  NLP.solve( x0 );
  std::cout << NLP.solution();
\endcode

A solve starts from the initial point passed to mc::NLPSLV::solve. Without one, it starts from
the point of the previous solution if a warm start is asked for; otherwise from the initial
point of the model, as set with mc::NLPSLV::set_varini or read with the model; otherwise from
that of the solver.

Changing mc::NLPSLV::Options::SOLVER requires a new call to mc::NLPSLV::setup; solving without
it throws mc::NLPSLV::Exceptions::SETUP. Exceptions of the underlying solvers are rethrown as
mc::NLPSLV::Exceptions, with the solver's message.
*/

#ifndef CANON__NLPSLV_HPP
#define CANON__NLPSLV_HPP

#include <memory>
#include <string>
#include <vector>
#include <stdexcept>

// Former spellings of the build flags
#if defined(MC__USE_SNOPT) && !defined(CANON__USE_SNOPT)
  #define CANON__USE_SNOPT
#endif
#if defined(MC__USE_IPOPT) && !defined(CANON__USE_IPOPT)
  #define CANON__USE_IPOPT
#endif
#if defined(MC__USE_SLSQP) && !defined(CANON__USE_SLSQP)
  #define CANON__USE_SLSQP
#endif
#if defined(MC__USE_SOBOL) && !defined(CANON__USE_SOBOL)
  #define CANON__USE_SOBOL
#endif

// The headers of the solver libraries, and those of MC++ and Boost used by the solver
// interfaces, are included here ahead of reader.hpp. With the AMPL interface enabled
// (CANON__WITH_AMPL), reader.hpp includes the AMPL solver library header asl.h, which defines
// many short macros (nlc, objtype, Sizeof, n_var, ...) that break the declarations of any
// header included after it
#ifdef CANON__USE_SNOPT
  #include "snoptProblem.hpp"
#endif
#ifdef CANON__USE_IPOPT
  #include "coin-or/IpTNLP.hpp"
  #include "coin-or/IpIpoptApplication.hpp"
#endif
#include "torch_optim.hpp"        // the optimizers of PyTorch, ported (extern/torch): mc::NLPSLV_TORCH
#ifdef CANON__USE_SOBOL
  #include <boost/random/sobol.hpp>
  #include <boost/random/uniform_01.hpp>
  #include <boost/random/variate_generator.hpp>
#endif
#include "ffdep.hpp"
#include "ffexpr.hpp"

#include "ffhome.hpp"
#include "base_nlp.hpp"
#include "reader.hpp"

#ifdef CANON__USE_SNOPT
  #include "nlpslv_snopt.hpp"
#endif
#ifdef CANON__USE_IPOPT
  #include "nlpslv_ipopt.hpp"
#endif
#ifdef CANON__USE_SLSQP
  #include "nlpslv_slsqp.hpp"
#endif
  #include "nlpslv_torch.hpp"

namespace mc
{

//! @brief Options of the sensitivity analysis of the solution of a parametric NLP: those of
//!        mc::NLPSENS, and of the solver embedded as an operation in a DAG (mc::FFNLPSLV), where
//!        they are mc::NLPSLV::Options::SENS. Defined here, so that the options of mc::NLPSLV
//!        do not need the linear algebra of mc::NLPSENS
struct NLPSENS_OPTIONS
{
  //! @brief Constructor
  NLPSENS_OPTIONS()
    { reset(); }
  //! @brief Symbolic differentiation of the model
  enum DIFF_STRATEGY{
    FSYM=0,   //!< Forward mode
    BSYM,     //!< Backward mode
    DAUTO     //!< Backward mode for the constraints if they are fewer than the variables and parameters, forward mode otherwise
  };
  //! @brief Linear solves for the derivatives of the solution in the parameters
  enum SENS_STRATEGY{
    FORWARD=0,  //!< One solve per parameter
    ADJOINT,    //!< One transposed solve per variable and constraint
    AUTO        //!< Whichever takes fewer solves
  };
  //! @brief Reset options to default
  void reset
    ()
    {
      DIFFMETH  = DAUTO;
      SENSMETH  = AUTO;
      JACOBIAN  = true;
      ACTTOL    = 1e-6;
      MULTOL    = 1e-6;
      KKTTOL    = 1e-4;
      MAXREFINE = 5;
      REFTOL    = 1e-12;
      RCONDTOL  = 1e-12;
      SOSC      = true;
      SOSCTOL   = 1e-8;
      SOSCMAXIT = 200;
    }
  //! @brief Whether two sets of options give the same analysis
  bool operator==
    ( NLPSENS_OPTIONS const& o )
    const
    {
      return DIFFMETH == o.DIFFMETH && SENSMETH == o.SENSMETH && JACOBIAN == o.JACOBIAN
          && ACTTOL == o.ACTTOL && MULTOL == o.MULTOL && KKTTOL == o.KKTTOL && MAXREFINE == o.MAXREFINE
          && REFTOL == o.REFTOL && RCONDTOL == o.RCONDTOL && SOSC == o.SOSC && SOSCTOL == o.SOSCTOL
          && SOSCMAXIT == o.SOSCMAXIT;
    }
  bool operator!=
    ( NLPSENS_OPTIONS const& o )
    const
    { return !( *this == o ); }
  //! @brief Mode of the symbolic differentiation that generates the derivatives of the constraints, and those of the gradient of the Lagrangian (itself by backward mode), in the variables and parameters; read by setup [Default: DAUTO]
  DIFF_STRATEGY DIFFMETH;
  //! @brief Linear solves for the derivatives of the solution in the parameters, with the same result [Default: AUTO]
  SENS_STRATEGY SENSMETH;
  //! @brief Whether the analysis computes the derivatives of the solution in the parameters (mc::NLPSENS::dxdp, ...). Otherwise they are computed on demand from the linearization of the solution (mc::NLPSENS::linearization), as are directional derivatives and adjoints [Default: true]
  bool JACOBIAN;
  //! @brief Slack below which an inactive bound or constraint is taken as active, hence degenerate; absolute for constraints, relative to the bound value above 1 for bounds [Default: 1e-6]
  double ACTTOL;
  //! @brief Multiplier below which an active bound or constraint is degenerate, relative to the largest multiplier above 1 [Default: 1e-6]
  double MULTOL;
  //! @brief Largest residual of the KKT conditions accepted at the solver's point: constraint values, and stationarity relative to the largest multiplier above 1 [Default: 1e-4]
  double KKTTOL;
  //! @brief Maximum number of Newton iterations refining the solver's point, 0 for none [Default: 5]
  unsigned MAXREFINE;
  //! @brief Residual of the KKT conditions at which the refinement stops [Default: 1e-12]
  double REFTOL;
  //! @brief Estimate of the reciprocal condition number (1-norm) below which the sensitivity system is taken as singular [Default: 1e-12]
  double RCONDTOL;
  //! @brief Whether to test that the reduced Hessian is definite, i.e. the point is a strict local optimizer [Default: true]
  bool SOSC;
  //! @brief Smallest eigenvalue accepted for the reduced Hessian, relative to its largest eigenvalue above 1 [Default: 1e-8]
  double SOSCTOL;
  //! @brief Maximum number of Lanczos iterations in the second-order test, with the reduced Hessian and with its inverse: the test is exact if the null space of the active constraint gradients has no more dimensions than that; beyond, it only detects the curvature of the wrong sign that these iterations reach, and keeps that many vectors of this dimension [Default: 200]
  unsigned SOSCMAXIT;
};

////////////////////////////////////////////////////////////////////////
//! @brief C++ class for local NLP solution with a solver selected at run time
////////////////////////////////////////////////////////////////////////
//! mc::NLPSLV is a C++ class dispatching the solution of an NLP model
//! to mc::NLPSLV_SNOPT, mc::NLPSLV_IPOPT, mc::NLPSLV_SLSQP or
//! mc::NLPSLV_TORCH, selected at run time. Further details can be found
//! at: \ref page_NLPSLV
////////////////////////////////////////////////////////////////////////
class NLPSLV
: public    virtual BASE_NLP,
  protected virtual ModelReader
{
public:

  using BASE_NLP::dag;          using BASE_NLP::set_dag;       using BASE_NLP::reset;
  using BASE_NLP::par;          using BASE_NLP::set_par;       using BASE_NLP::add_par;
  using BASE_NLP::reset_par;
  using BASE_NLP::var;          using BASE_NLP::set_var;       using BASE_NLP::add_var;
  using BASE_NLP::reset_var;    using BASE_NLP::update_vartyp; using BASE_NLP::vartyp;
  using BASE_NLP::varlb;        using BASE_NLP::varub;
  using BASE_NLP::set;          using BASE_NLP::set_obj;       using BASE_NLP::obj;
  using BASE_NLP::add_ctr;      using BASE_NLP::ctr;           using BASE_NLP::reset_ctr;
  using ModelReader::read;

  //! @brief Local NLP solvers
  enum SOLVER_TYPE{
    SNOPT=0,  //!< mc::NLPSLV_SNOPT
    IPOPT,    //!< mc::NLPSLV_IPOPT
    SLSQP,    //!< mc::NLPSLV_SLSQP
    TORCH     //!< mc::NLPSLV_TORCH (unconstrained and bound-constrained problems only)
  };

  //! @brief NLP solution status -- same values as in every interfaced solver
  enum STATUS{
    SUCCESSFUL=0,  //!< Optimal solution found (possibly not within required accuracy)
    INFEASIBLE,    //!< The problem appears to be infeasible
    UNBOUNDED,     //!< The problem appears to be unbounded
    INTERRUPTED,   //!< Resource limit reached
    FAILURE,       //!< Terminated after numerical difficulties
    ABORTED        //!< Critical error encountered, or no solve yet
  };

  //! @brief Whether a solver is compiled in
  static bool available
    ( SOLVER_TYPE const slv )
    {
      switch( slv ){
#ifdef CANON__USE_SNOPT
        case SNOPT: return true;
#endif
#ifdef CANON__USE_IPOPT
        case IPOPT: return true;
#endif
#ifdef CANON__USE_SLSQP
        case SLSQP: return true;
#endif
        case TORCH: return true;
        default:    return false;
      }
    }

  //! @brief Solver name
  static std::string name
    ( SOLVER_TYPE const slv )
    {
      switch( slv ){
        case SNOPT: return "SNOPT";
        case IPOPT: return "IPOPT";
        case SLSQP: return "SLSQP";
        case TORCH: return "TORCH";
        default:    return "UNKNOWN";
      }
    }

  //! @brief NLPSLV options
  struct Options
  {
    //! @brief Constructor
    Options()
      { reset(); }

    //! @brief Gradient strategy -- same values as in every interfaced solver
    enum GRADIENT_STRATEGY{
      FSYM=0,   //!< Forward symbolic AD
      BSYM,     //!< Backward symbolic AD
      FAD,      //!< Forward numeric AD
      BAD,      //!< Backward numeric AD
      FD        //!< Finite differences
    };

    //! @brief Reset options to default: common options, and the default options of each solver
    void reset
      ()
      {
        SOLVER    = _default_solver();
        FEASTOL   = 1e-7;
        FEASREL   = 0.;
        OPTIMTOL  = 1e-5;
        MAXITER   = 200;
        GRADMETH  = FSYM;
        GRADCHECK = false;
        DISPLEVEL = 1;
        TIMELIMIT = 72e2;
        MAXTHREAD = 1;
        TANGENT   = false;
        ADJOINT   = false;
        NSAM      = 0;
        WARMSTART = false;
        CACHESIZE = 16;
        SENS.reset();
#ifdef CANON__USE_SNOPT
        SNOPT.reset();
#endif
#ifdef CANON__USE_IPOPT
        IPOPT.reset();
#endif
#ifdef CANON__USE_SLSQP
        SLSQP.reset();
#endif
        TORCH.reset();
      }

    //! @brief Selected solver [Default: first compiled-in among SNOPT, IPOPT, SLSQP, TORCH]
    SOLVER_TYPE SOLVER;
    //! @brief Final accuracy on the constraints [Default: 1e-7]
    double FEASTOL;
    //! @brief Relative tolerance with which is_feasible also accepts a point that is not feasible within its absolute tolerance: a bound b satisfied within FEASREL*(1+|b|), and a constraint g(x) within FEASREL*(1+sum_j |dg/dx_j(x)*x_j|), the change in g for a relative change FEASREL in the variables; 0 for the absolute tolerance only. A solver may return a solution feasible in that sense only, e.g. IPOPT, which moves the solution back onto the variable bounds it relaxes during the solve [Default: 0]
    double FEASREL;
    //! @brief Final accuracy on the optimality conditions [Default: 1e-5]
    double OPTIMTOL;
    //! @brief Maximum number of (major) iterations [Default: 200]
    int MAXITER;
    //! @brief Derivative method [Default: FSYM]
    GRADIENT_STRATEGY GRADMETH;
    //! @brief Derivative check against finite differences [Default: false]
    bool GRADCHECK;
    //! @brief Display level [Default: 1]
    int DISPLEVEL;
    //! @brief Maximum run time in seconds [Default: 7200]
    double TIMELIMIT;
    //! @brief Maximum number of threads in multistart, 0 for the hardware concurrency [Default: 0]
    unsigned MAXTHREAD;

    // Options of the solver as an operation in a DAG (mc::FFNLPSLV): read by the operations on
    // the copy of the solver that the DAG holds -- mc::FFNLPSLV::NLP() -- or on the solver itself
    // (policy SHALLOW), at their next evaluation or differentiation

    //! @brief Whether the forward symbolic differentiation of the operation (FAD, SFAD, DFAD) inserts its directional derivative along the tangents of the parameters -- one linear solve per sweep -- in place of its Jacobian, where the sweeps through the operation are no more than the linear solves that the Jacobian takes [Default: false]
    bool TANGENT;
    //! @brief Whether the backward symbolic differentiation of the operation (BAD, SBAD, DBAD) inserts the adjoint of the parameters for the adjoints of its results -- one transposed linear solve per sweep -- in place of its Jacobian, under the same condition [Default: false]
    bool ADJOINT;
    //! @brief Number of initial points of a multistart search within the variable bounds, whose best local solution is the result of the operation; 0 for a single solve. The points are those of a Sobol sequence and the same in every search, on as many threads as MAXTHREAD (needs CANON__USE_SOBOL) [Default: 0]
    unsigned NSAM;
    //! @brief Whether a solve of the operation that is given no initial point starts from the previous solution of the same solver copy, where there is one, without multistart search [Default: false]
    bool WARMSTART;
    //! @brief Number of solutions of the operation kept, 0 for none. The latest solution used by each thread is kept besides, unless 0 [Default: 16]
    unsigned CACHESIZE;
    //! @brief Options of the sensitivity analysis of the solutions of the operation (DIFFMETH is read when the analysis is set up, on the first solve or after a new setup of the solver)
    NLPSENS_OPTIONS SENS;

#ifdef CANON__USE_SNOPT
    //! @brief SNOPT-specific options (the common options above override the same fields)
    NLPSLV_SNOPT::Options SNOPT;
#endif
#ifdef CANON__USE_IPOPT
    //! @brief IPOPT-specific options (the common options above override the same fields)
    NLPSLV_IPOPT::Options IPOPT;
#endif
#ifdef CANON__USE_SLSQP
    //! @brief SLSQP-specific options (the common options above override the same fields)
    NLPSLV_SLSQP::Options SLSQP;
#endif
    //! @brief TORCH-specific options (the common options above override the same fields)
    NLPSLV_TORCH::Options TORCH;

    //! @brief Whether all the options are the same
    bool operator==
      ( Options const& ) const = default;

    //! @brief Whether the options give the same solutions as other: all the same but the
    //!        display options (DISPLEVEL, and LOGFILE where a solver has one) and the options of
    //!        the operations mc::FFNLPSLV that do not change a solve (TANGENT, ADJOINT,
    //!        CACHESIZE) -- the solutions computed with either may be reused for the other
    bool same_solution
      ( Options const& other )
      const
      {
        auto const norm = []( Options o ){
          o.DISPLEVEL = 0;
          o.TANGENT   = o.ADJOINT = false;
          o.CACHESIZE = 0;
#ifdef CANON__USE_SNOPT
          _nodisp( o.SNOPT );
#endif
#ifdef CANON__USE_IPOPT
          _nodisp( o.IPOPT );
#endif
#ifdef CANON__USE_SLSQP
          _nodisp( o.SLSQP );
#endif
          _nodisp( o.TORCH );
          return o;
        };
        return norm( *this ) == norm( other );
      }

  private:
    //! @brief Display options of a solver set to their defaults
    template <typename OPT>
    static void _nodisp
      ( OPT& o )
      {
        if constexpr( requires{ o.DISPLEVEL; } ) o.DISPLEVEL = 0;
        if constexpr( requires{ o.LOGFILE; } ) o.LOGFILE.clear();
      }

    static SOLVER_TYPE _default_solver
      ()
      {
        for( int s = NLPSLV::SNOPT; s <= NLPSLV::TORCH; ++s )
          if( NLPSLV::available( (SOLVER_TYPE)s ) ) return (SOLVER_TYPE)s;
        return NLPSLV::SNOPT;
      }

  } options;

  //! @brief NLPSLV exceptions
  class Exceptions
  {
  public:
    //! @brief Enumeration type for NLPSLV exceptions
    enum TYPE{
      SETUP=0,       //!< Incomplete setup before a solve, or solver changed since setup
      PARAM,         //!< Undefined parameter values
      UNAVAILABLE,   //!< Selected solver not compiled in
      UNSUPPORTED,   //!< Model or method not supported by the selected solver, or in this build
      INTERN=-33     //!< Internal error
    };
    //! @brief Constructor for error <a>ierr</a>, with an optional message
    Exceptions( TYPE ierr, std::string const& msg="" ) : _ierr( ierr ), _msg( msg ){}
    //! @brief Error flag
    int ierr() const { return _ierr; }
    //! @brief Error description
    std::string what() const {
      std::string w;
      switch( _ierr ){
        case SETUP:       w = "NLPSLV::Exceptions  Incomplete setup before a solve"; break;
        case PARAM:       w = "NLPSLV::Exceptions  Undefined parameter values"; break;
        case UNAVAILABLE: w = "NLPSLV::Exceptions  Solver not available in this build"; break;
        case UNSUPPORTED: w = "NLPSLV::Exceptions  Not supported by the selected solver or in this build"; break;
        case INTERN:
        default:          w = "NLPSLV::Exceptions  Internal error"; break;
      }
      return _msg.empty()? w: w + ": " + _msg;
    }
  private:
    TYPE        _ierr;
    std::string _msg;
  };

  //! @brief Default constructor
  NLPSLV
    ()
    : _active( -1 ), _gradmeth( Options::FSYM ), _uid( ffhome_uid() )
    {}

  //! @brief Stamp of the model and initial point of the solver: a number that no other solver
  //!        has had, drawn again by setup, set_varini, set_obj_lazy, add_ctr_lazy and
  //!        restore_model, and kept by deep_copy_from. The options are not part of it. An
  //!        operation mc::FFNLPSLV that holds a copy of the solver is identified in a DAG by
  //!        this stamp (see mc::FFHOME)
  size_t uid
    ()
    const
    { return _uid; }

  //! @brief Destructor
  virtual ~NLPSLV
    ()
    {}

  NLPSLV( NLPSLV const& ) = delete;
  NLPSLV& operator=( NLPSLV const& ) = delete;

  //! @brief Solver set up -- options.SOLVER until a setup
  SOLVER_TYPE solver
    ()
    const
    { return _active < 0? options.SOLVER: (SOLVER_TYPE)_active; }

  //! @brief Set up the model with the solver options.SOLVER, with the model inserted in the
  //!        DAG dag if given -- throws UNAVAILABLE if that solver is not compiled in, and
  //!        UNSUPPORTED for a model it cannot handle (TORCH: general constraints)
  bool setup
    ( FFGraph* dag=nullptr );

  //! @brief Copy a set-up solver, with its model inserted in the DAG dag: the copy, its model
  //!        and its solver no longer refer to the source or its DAG
  bool deep_copy_from
    ( NLPSLV const& src, FFGraph& dag );

  //! @brief Change the objective without a new setup
  bool set_obj_lazy
    ( BASE_OPT::t_OBJ const& type, FFVar const& obj );

  //! @brief Append a constraint without a new setup (not supported by TORCH: returns false)
  bool add_ctr_lazy
    ( BASE_OPT::t_CTR const type, FFVar const& ctr );

  //! @brief Restore the model before set_obj_lazy / add_ctr_lazy
  bool restore_model
    ();

  //! @brief Set the initial point of the variables, for the solves that are given none: it
  //!        replaces the one read with a model, if any, and an empty vector removes it. No new
  //!        setup is needed
  void set_varini
    ( std::vector<double> const& Xini )
    { ModelReader::_varini = Xini; _uid = ffhome_uid(); }

  //! @brief Initial point of the variables, as set or read with a model (empty if none)
  std::vector<double> const& varini
    ()
    const
    { return ModelReader::_varini; }

  //! @brief Solve within the variable bounds Xlow/Xupp (the model's bounds if null), for the
  //!        parameter values Pval -- the return value is the solver's own status code. The
  //!        initial point is Xini if given; otherwise the point of the previous solution with
  //!        warm, where there is one; otherwise the initial point of the model (set_varini, or
  //!        read with the model); otherwise that of the solver. With warm, SNOPT also starts
  //!        from the states and multipliers of the previous solution
  int solve
    ( double const* Xini=nullptr, double const* Xlow=nullptr, double const* Xupp=nullptr,
      double const* Pval=nullptr, bool const warm=false );

  //! @brief Solve from Xini within the variable bounds Xbnd (interval type T)
  template <typename T>
  int solve
    ( double const* Xini, T const* Xbnd, double const* Pval=nullptr, bool const warm=false );

  //! @brief Multistart solve from NSAM Sobol points within the variable bounds Xlow/Xupp
  //!        (UNSUPPORTED unless compiled with CANON__USE_SOBOL)
  int solve
    ( size_t const NSAM, double const* Xlow=nullptr, double const* Xupp=nullptr,
      double const* Pval=nullptr, bool const* logscal=nullptr, bool const disp=false );

  //! @brief Multistart solve from NSAM Sobol points within the variable bounds Xbnd
  //!        (UNSUPPORTED unless compiled with CANON__USE_SOBOL)
  template <typename T>
  int solve
    ( size_t const NSAM, T const* Xbnd, double const* Pval=nullptr,
      bool const* logscal=nullptr, bool const disp=false );

  //! @brief Test primal feasibility at x, within the absolute tolerance CTRTOL, or within the
  //!        relative tolerance options.FEASREL scaled by the size of the terms if it is not 0
  bool is_feasible
    ( double const& CTRTOL, double const* x, double const* p=nullptr );

  //! @brief Test primal feasibility of the current solution, as above
  bool is_feasible
    ( double const& CTRTOL );

  //! @brief Test primal feasibility at x within the relative tolerance RELTOL scaled by the
  //!        size of the terms (see options.FEASREL)
  bool is_feasible_scaled
    ( double const& RELTOL, double const* x, double const* p=nullptr );

  //! @brief Test stationarity at x with multipliers ux, uf (UNSUPPORTED by TORCH)
  bool is_stationary
    ( double const& GRADTOL, double const* x, double const* ux, double const* uf, double const* p=nullptr );

  //! @brief Test stationarity of the current solution (UNSUPPORTED by TORCH)
  bool is_stationary
    ( double const& GRADTOL );

  //! @brief Objective value at x (UNSUPPORTED by TORCH)
  double cost_value
    ( double const* x, double const* p=nullptr );

  //! @brief Cost correction for the infeasibility of the current solution (UNSUPPORTED by TORCH)
  double cost_correction
    ();

  //! @brief Cost correction for the infeasibility at x (UNSUPPORTED by TORCH)
  double cost_correction
    ( double const* x, double const* ux, double const* uf, double const* p=nullptr );

  //! @brief Current solution (empty before a solve)
  SOLUTION_OPT const& solution
    ()
    const;

  //! @brief Status of the current solution (ABORTED before a solve)
  STATUS get_status
    ()
    const;

  //! @brief Evaluations of the model that threw inside the solver during the last solve: their number and the message
  //!        of the first exception (see mc::NLPEVALERR). The solver is told that the model is undefined at such a
  //!        point and backtracks or stops -- "undefined function" for SNOPT, an aborted solve for IPOPT --, and the
  //!        exception is not passed on: this is where its message is found, e.g. the name of an operation of the DAG
  //!        without an evaluation in the arithmetic of options.GRADMETH. Displayed after a solve with DISPLEVEL > 0.
  //!        The evaluation of the functions at the point returned is recorded likewise if it throws -- the solver
  //!        stopped where the model is undefined, e.g. at its starting point: the solution is then empty, with the
  //!        status of the solver
  NLPEVALERR evaluation_errors
    ()
    const;

private:

  //! @brief Display the evaluations of the model that threw during the last solve, with options.DISPLEVEL > 0
  void _display_evalerr
    ()
    const
    {
      if( options.DISPLEVEL < 1 ) return;
      NLPEVALERR const err = evaluation_errors();
      if( !err.count ) return;
      std::cout << "#  " << name( static_cast<SOLVER_TYPE>( _active ) ) << ": " << err.count
                << ( err.count > 1? " evaluations": " evaluation" ) << " of the model failed in the solver"
                << ( err.count > 1? " -- first: ": ": " ) << err.first << std::endl;
    }

  //! @brief Solver set up (-1: none)
  int _active;

  //! @brief Empty solution returned before a setup
  SOLUTION_OPT _nosolution;

  //! @brief Point of the previous solution, as the initial point of a warm start
  std::vector<double> _Xwarm;

#ifdef CANON__USE_SNOPT
  std::unique_ptr<NLPSLV_SNOPT> _snopt;
#endif
#ifdef CANON__USE_IPOPT
  std::unique_ptr<NLPSLV_IPOPT> _ipopt;
#endif
#ifdef CANON__USE_SLSQP
  std::unique_ptr<NLPSLV_SLSQP> _slsqp;
#endif
  std::unique_ptr<NLPSLV_TORCH> _torch;

  //! @brief Throw UNAVAILABLE if solver slv is not compiled in
  static void _check_available
    ( SOLVER_TYPE const slv )
    {
      if( !available( slv ) )
        throw Exceptions( Exceptions::UNAVAILABLE, "solver " + name( slv )
          + " (rebuild with CANON__USE_" + name( slv ) + ")" );
    }

  //! @brief Derivative method at setup (the derivative structures depend on it)
  Options::GRADIENT_STRATEGY _gradmeth;

  //! @brief Stamp of the model: see uid()
  size_t _uid;

  //! @brief Throw SETUP if no setup, or if options.SOLVER or options.GRADMETH changed since setup
  void _check_setup
    ()
    const
    {
      if( _active < 0 )
        throw Exceptions( Exceptions::SETUP, "call setup() first" );
      if( options.SOLVER != (SOLVER_TYPE)_active )
        throw Exceptions( Exceptions::SETUP, "options.SOLVER changed from " + name( (SOLVER_TYPE)_active )
          + " to " + name( options.SOLVER ) + " since setup(): call setup() again" );
      if( options.GRADMETH != _gradmeth )
        throw Exceptions( Exceptions::SETUP, "options.GRADMETH changed since setup(): call setup() again" );
    }

  //! @brief Copy the common options to the options of a solver
  template <typename OPT>
  void _copy_common
    ( OPT& o )
    const
    {
      o.FEASTOL   = options.FEASTOL;
      o.OPTIMTOL  = options.OPTIMTOL;
      o.MAXITER   = options.MAXITER;
      o.GRADMETH  = static_cast<decltype(o.GRADMETH)>( options.GRADMETH );
      o.GRADCHECK = options.GRADCHECK;
      o.DISPLEVEL = options.DISPLEVEL;
      o.TIMELIMIT = options.TIMELIMIT;
      o.MAXTHREAD = options.MAXTHREAD;
    }

  //! @brief Pass the options (specific, then common) to the solver set up
  void _set_options
    ();

  //! @brief Call f on the solver set up, translating its exceptions into NLPSLV::Exceptions;
  //!        strict: also check that options.SOLVER and options.GRADMETH are those of the setup
  template <typename R, typename F>
  R _apply
    ( F&& f, bool const strict=true );

  template <typename R, typename F>
  R _apply
    ( F&& f, bool const strict=true )
    const;

  //! @brief Translate an exception of a solver
  template <typename E>
  [[noreturn]] static void _rethrow
    ( E& e, SOLVER_TYPE const slv )
    {
      // SETUP=0 and PARAM=1 in every solver; TORCH's CONSTRAINED=2 (general constraints)
      Exceptions::TYPE const t = ( e.ierr() == 0? Exceptions::SETUP:
                                   e.ierr() == 1? Exceptions::PARAM:
                                   e.ierr() == 2? Exceptions::UNSUPPORTED: Exceptions::INTERN );
      throw Exceptions( t, name( slv ) + ": " + e.what() );
    }

  //! @brief Single-start solve on a solver (IPOPT has no warm start)
  template <typename S>
  static int _solve
    ( S& s, double const* Xini, double const* Xlow, double const* Xupp, double const* Pval, bool const warm )
    { return s.solve( Xini, Xlow, Xupp, Pval, warm ); }
#ifdef CANON__USE_IPOPT
  static int _solve
    ( NLPSLV_IPOPT& s, double const* Xini, double const* Xlow, double const* Xupp, double const* Pval, bool const )
    { return s.solve( Xini, Xlow, Xupp, Pval ); }
#endif

  //! @brief Methods not available in TORCH
  template <typename S>
  static bool _is_stationary
    ( S& s, double const& tol, double const* x, double const* ux, double const* uf, double const* p )
    { return s.is_stationary( tol, x, ux, uf, p ); }
  template <typename S>
  static double _cost_value
    ( S& s, double const* x, double const* p )
    { return s.cost_value( x, p ); }
  template <typename S>
  static double _cost_correction
    ( S& s )
    { return s.cost_correction(); }
  template <typename S>
  static double _cost_correction
    ( S& s, double const* x, double const* ux, double const* uf, double const* p )
    { return s.cost_correction( x, ux, uf, p ); }
  [[noreturn]] static void _torch_unsupported
    ( std::string const& method )
    { throw Exceptions( Exceptions::UNSUPPORTED, "TORCH: " + method + " (no multipliers from first-order methods)" ); }
  static bool _is_stationary
    ( NLPSLV_TORCH&, double const&, double const*, double const*, double const*, double const* )
    { _torch_unsupported( "is_stationary" ); }
  static double _cost_value
    ( NLPSLV_TORCH&, double const*, double const* )
    { _torch_unsupported( "cost_value" ); }
  static double _cost_correction
    ( NLPSLV_TORCH& )
    { _torch_unsupported( "cost_correction" ); }
  static double _cost_correction
    ( NLPSLV_TORCH&, double const*, double const*, double const*, double const* )
    { _torch_unsupported( "cost_correction" ); }
};

//! @brief The message of mc::NLPSLV::Exceptions in the record of the evaluations that fail inside an NLP solver
//! (mc::NLPEVALERR)
inline bool const NLPSLV_EVALERR_TRANSLATOR = NLPEVALERR::add_translator<NLPSLV::Exceptions>();

////////////////////////////////////////////////////////////////////////

template <typename R, typename F>
inline
R
NLPSLV::_apply
( F&& f, bool const strict )
{
  if( strict ) _check_setup();
  else if( _active < 0 ) throw Exceptions( Exceptions::SETUP, "call setup() first" );
  switch( _active ){
#ifdef CANON__USE_SNOPT
    case SNOPT:
      try{ return f( *_snopt ); }
      catch( NLPSLV_SNOPT::Exceptions& e ){ _rethrow( e, SNOPT ); }
#endif
#ifdef CANON__USE_IPOPT
    case IPOPT:
      try{ return f( *_ipopt ); }
      catch( NLPSLV_IPOPT::Exceptions& e ){ _rethrow( e, IPOPT ); }
#endif
#ifdef CANON__USE_SLSQP
    case SLSQP:
      try{ return f( *_slsqp ); }
      catch( NLPSLV_SLSQP::Exceptions& e ){ _rethrow( e, SLSQP ); }
#endif
    case TORCH:
      try{ return f( *_torch ); }
      catch( NLPSLV_TORCH::Exceptions& e ){ _rethrow( e, TORCH ); }
    default:
      throw Exceptions( Exceptions::INTERN );
  }
}

template <typename R, typename F>
inline
R
NLPSLV::_apply
( F&& f, bool const strict )
const
{
  return const_cast<NLPSLV*>( this )->_apply<R>( std::forward<F>( f ), strict );
}

inline
void
NLPSLV::_set_options
()
{
  switch( _active ){
#ifdef CANON__USE_SNOPT
    case SNOPT: _snopt->options = options.SNOPT; _copy_common( _snopt->options ); break;
#endif
#ifdef CANON__USE_IPOPT
    case IPOPT: _ipopt->options = options.IPOPT; _copy_common( _ipopt->options ); break;
#endif
#ifdef CANON__USE_SLSQP
    case SLSQP: _slsqp->options = options.SLSQP; _copy_common( _slsqp->options ); break;
#endif
    case TORCH: _torch->options = options.TORCH; _copy_common( _torch->options ); break;
    default: break;
  }
}

inline
bool
NLPSLV::setup
( FFGraph* dag )
{
  _check_available( options.SOLVER );

  // A new solver object for each setup; the other solvers are released
  _active = -1;
#ifdef CANON__USE_SNOPT
  _snopt.reset();
#endif
#ifdef CANON__USE_IPOPT
  _ipopt.reset();
#endif
#ifdef CANON__USE_SLSQP
  _slsqp.reset();
#endif
  _torch.reset();
  switch( options.SOLVER ){
#ifdef CANON__USE_SNOPT
    case SNOPT: _snopt = std::make_unique<NLPSLV_SNOPT>(); break;
#endif
#ifdef CANON__USE_IPOPT
    case IPOPT: _ipopt = std::make_unique<NLPSLV_IPOPT>(); break;
#endif
#ifdef CANON__USE_SLSQP
    case SLSQP: _slsqp = std::make_unique<NLPSLV_SLSQP>(); break;
#endif
    case TORCH: _torch = std::make_unique<NLPSLV_TORCH>(); break;
    default: throw Exceptions( Exceptions::INTERN );
  }
  _active   = options.SOLVER;
  _gradmeth = options.GRADMETH;
  _uid      = ffhome_uid();
  _set_options();

  try{
    return _apply<bool>( [&]( auto& s ){ s.set( *this ); return s.setup( dag ); } );
  }
  catch( Exceptions& ){
    _active = -1; // no solver set up after a failed setup
    throw;
  }
}

inline
bool
NLPSLV::deep_copy_from
( NLPSLV const& src, FFGraph& dag )
{
  if( this == &src || src._active < 0 ) return false;

  BASE_NLP::set( src );
  this->ModelReader::_varini = src.ModelReader::_varini;
  options = src.options;
  options.SOLVER = (SOLVER_TYPE)src._active;
  _active = -1;
#ifdef CANON__USE_SNOPT
  _snopt.reset();
#endif
#ifdef CANON__USE_IPOPT
  _ipopt.reset();
#endif
#ifdef CANON__USE_SLSQP
  _slsqp.reset();
#endif
  _torch.reset();

  bool ok = false;
  switch( src._active ){
#ifdef CANON__USE_SNOPT
    case SNOPT: _snopt = std::make_unique<NLPSLV_SNOPT>(); ok = _snopt->deep_copy_from( *src._snopt, dag ); break;
#endif
#ifdef CANON__USE_IPOPT
    case IPOPT: _ipopt = std::make_unique<NLPSLV_IPOPT>(); ok = _ipopt->deep_copy_from( *src._ipopt, dag ); break;
#endif
#ifdef CANON__USE_SLSQP
    case SLSQP: _slsqp = std::make_unique<NLPSLV_SLSQP>(); ok = _slsqp->deep_copy_from( *src._slsqp, dag ); break;
#endif
    case TORCH: _torch = std::make_unique<NLPSLV_TORCH>(); ok = _torch->deep_copy_from( *src._torch, dag ); break;
    default: return false;
  }
  if( !ok ) return false;
  _active = src._active; _gradmeth = src._gradmeth; options.GRADMETH = src._gradmeth; _uid = src._uid;

  // Model of the copy in the DAG dag -- the variables are found by their indices, so that the
  // parameters, variables and multipliers are those that the solver copy inserted there
  // BASE_NLP::_dag explicitly: in NLPSLV, the unqualified name is AMPLIO::_dag (the DAG of a model
  // read from file, which AMPLIO deletes)
  FFGraph* sdag = src.BASE_NLP::_dag;
  BASE_NLP::_dag = &dag;
  if( sdag && sdag != &dag ){
    auto rebase = [&]( std::vector<FFVar>& vec ){
      std::vector<unsigned> ndx;
      std::vector<FFVar> in, out;
      for( unsigned i=0; i<vec.size(); ++i ){
        if( vec[i].dag() != sdag ) continue;  // constants
        ndx.push_back( i ); in.push_back( vec[i] );
      }
      if( in.empty() ) return;
      out.resize( in.size() );
      dag.insert( sdag, in.size(), in.data(), out.data() );
      for( unsigned k=0; k<ndx.size(); ++k ) vec[ndx[k]] = out[k];
    };
    // BASE_NLP:: explicitly: GAMSIO and AMPLIO both redeclare some of these members (using
    // BASE_NLP::_var, ...), which GCC then takes as ambiguous in NLPSLV
    rebase( BASE_NLP::_par );
    rebase( BASE_NLP::_var );
    rebase( BASE_NLP::_varlm );
    rebase( BASE_NLP::_varum );
    rebase( std::get<1>( BASE_NLP::_ctr ) );
    rebase( std::get<2>( BASE_NLP::_ctr ) );
    rebase( std::get<1>( BASE_NLP::_obj ) );
    rebase( std::get<2>( BASE_NLP::_obj ) );
    rebase( std::get<1>( BASE_NLP::_nco ) );
  }
  return true;
}

inline
bool
NLPSLV::set_obj_lazy
( BASE_OPT::t_OBJ const& type, FFVar const& obj )
{
  _uid = ffhome_uid();
  return _apply<bool>( [&]( auto& s ){ return s.set_obj_lazy( type, obj ); } );
}

inline
bool
NLPSLV::add_ctr_lazy
( BASE_OPT::t_CTR const type, FFVar const& ctr )
{
  _uid = ffhome_uid();
  return _apply<bool>( [&]( auto& s ){ return s.add_ctr_lazy( type, ctr ); } );
}

inline
bool
NLPSLV::restore_model
()
{
  _uid = ffhome_uid();
  return _apply<bool>( [&]( auto& s ){ return s.restore_model(); } );
}

inline
int
NLPSLV::solve
( double const* Xini, double const* Xlow, double const* Xupp, double const* Pval, bool const warm )
{
  _check_setup();
  _set_options();
  // Initial point when none is given: the point of the previous solution for a warm start,
  // else the one set or read with the model, else that of the solver
  if( !Xini ){
    size_t const nX = BASE_NLP::_var.size();
    SOLUTION_OPT const& prev = solution();
    if( warm && nX && prev.x.size() == nX ){
      _Xwarm = prev.x;
      Xini = _Xwarm.data();
    }
    else if( !ModelReader::_varini.empty() ){
      if( ModelReader::_varini.size() != nX )
        throw Exceptions( Exceptions::SETUP, "initial point of " + std::to_string( ModelReader::_varini.size() )
                          + " values for " + std::to_string( nX ) + " variables" );
      Xini = ModelReader::_varini.data();
    }
  }
  int const stat = _apply<int>( [&]( auto& s ){ return _solve( s, Xini, Xlow, Xupp, Pval, warm ); } );
  _display_evalerr();
  return stat;
}

template <typename T>
inline
int
NLPSLV::solve
( double const* Xini, T const* Xbnd, double const* Pval, bool const warm )
{
  if( !Xbnd ) return solve( Xini, (double const*)nullptr, (double const*)nullptr, Pval, warm );
  size_t const nX = BASE_NLP::_var.size();
  std::vector<double> Xlow( nX ), Xupp( nX );
  for( size_t i=0; i<nX; i++ ){
    Xlow[i] = Op<T>::l( Xbnd[i] );
    Xupp[i] = Op<T>::u( Xbnd[i] );
  }
  return solve( Xini, Xlow.data(), Xupp.data(), Pval, warm );
}

inline
int
NLPSLV::solve
( size_t const NSAM, double const* Xlow, double const* Xupp, double const* Pval,
  bool const* logscal, bool const disp )
{
  _check_setup();
#ifdef CANON__USE_SOBOL
  _set_options();
  int const stat = _apply<int>( [&]( auto& s ){ return s.solve( static_cast<unsigned>( NSAM ), Xlow, Xupp, Pval, logscal, disp ); } );
  _display_evalerr();
  return stat;
#else
  throw Exceptions( Exceptions::UNSUPPORTED, "multistart solve (rebuild with CANON__USE_SOBOL)" );
#endif
}

template <typename T>
inline
int
NLPSLV::solve
( size_t const NSAM, T const* Xbnd, double const* Pval, bool const* logscal, bool const disp )
{
  if( !Xbnd ) return solve( NSAM, (double const*)nullptr, (double const*)nullptr, Pval, logscal, disp );
  size_t const nX = BASE_NLP::_var.size();
  std::vector<double> Xlow( nX ), Xupp( nX );
  for( size_t i=0; i<nX; i++ ){
    Xlow[i] = Op<T>::l( Xbnd[i] );
    Xupp[i] = Op<T>::u( Xbnd[i] );
  }
  return solve( NSAM, Xlow.data(), Xupp.data(), Pval, logscal, disp );
}

inline
bool
NLPSLV::is_feasible
( double const& CTRTOL, double const* x, double const* p )
{
  if( _apply<bool>( [&]( auto& s ){ return s.is_feasible( CTRTOL, x, p ); } ) ) return true;
  return options.FEASREL > 0. && is_feasible_scaled( options.FEASREL, x, p );
}

inline
bool
NLPSLV::is_feasible
( double const& CTRTOL )
{
  if( _apply<bool>( [&]( auto& s ){ return s.is_feasible( CTRTOL ); } ) ) return true;
  if( !( options.FEASREL > 0. ) ) return false;
  SOLUTION_OPT const& sol = solution();
  if( sol.x.empty() ) return false;
  return is_feasible_scaled( options.FEASREL, sol.x.data(), sol.p.empty()? nullptr: sol.p.data() );
}

inline
bool
NLPSLV::is_feasible_scaled
( double const& RELTOL, double const* x, double const* p )
{
  // BASE_NLP:: explicitly: GAMSIO and AMPLIO redeclare some of these members
  FFGraph* dag = BASE_NLP::_dag;
  auto const& var = BASE_NLP::_var;
  auto const& par = BASE_NLP::_par;
  size_t const nX = var.size(), nP = par.size();
  if( !x || !dag || ( nP && !p ) ) return false;

  // Variable bounds, within RELTOL relative to their magnitude
  for( size_t i=0; i<nX; ++i ){
    double const lb = i < BASE_NLP::_varlb.size()? BASE_NLP::_varlb[i]: -BASE_OPT::INF;
    double const ub = i < BASE_NLP::_varub.size()? BASE_NLP::_varub[i]:  BASE_OPT::INF;
    if( !( lb - x[i] <= RELTOL * ( 1. + std::fabs( lb ) ) ) ) return false; // also NaN
    if( !( x[i] - ub <= RELTOL * ( 1. + std::fabs( ub ) ) ) ) return false;
  }

  // Constraints, within RELTOL times the change in each for a relative change of the variables
  auto const& ctrtyp = std::get<0>( BASE_NLP::_ctr );
  auto const& ctrvar = std::get<1>( BASE_NLP::_ctr );
  size_t const nG = ctrvar.size();
  if( !nG ) return true;
  std::vector<FADType<double>> FX( nX ), FP( nP ), FG( nG );
  for( size_t i=0; i<nX; ++i ){ FX[i] = x[i]; FX[i].diff( i, nX ); }
  for( size_t i=0; i<nP; ++i ) FP[i] = p[i];
  try{
    if( nP ) dag->eval( nG, ctrvar.data(), FG.data(), nX, var.data(), FX.data(), nP, par.data(), FP.data() );
    else     dag->eval( nG, ctrvar.data(), FG.data(), nX, var.data(), FX.data() );
  }
  catch(...){
    return false;
  }
  for( size_t k=0; k<nG; ++k ){
    double const g = FG[k].x();
    double scale = 1.;
    for( size_t i=0; i<nX && i<FG[k].size(); ++i ) scale += std::fabs( FG[k].d(i) * x[i] );
    double viol = 0.;
    switch( ctrtyp[k] ){
      case BASE_OPT::EQ: viol = std::fabs( g ); break;
      case BASE_OPT::LE: viol = g;              break;
      case BASE_OPT::GE: viol = -g;             break;
    }
    if( !( viol <= RELTOL * scale ) ) return false; // also NaN
  }
  return true;
}

inline
bool
NLPSLV::is_stationary
( double const& GRADTOL, double const* x, double const* ux, double const* uf, double const* p )
{
  return _apply<bool>( [&]( auto& s ){ return _is_stationary( s, GRADTOL, x, ux, uf, p ); } );
}

inline
bool
NLPSLV::is_stationary
( double const& GRADTOL )
{
  SOLUTION_OPT const& sol = solution();
  if( sol.x.empty() || sol.ux.empty() || sol.uf.empty() ) return false;
  return is_stationary( GRADTOL, sol.x.data(), sol.ux.data(), sol.uf.data(),
                        !sol.p.empty()? sol.p.data(): nullptr );
}

inline
double
NLPSLV::cost_value
( double const* x, double const* p )
{
  return _apply<double>( [&]( auto& s ){ return _cost_value( s, x, p ); } );
}

inline
double
NLPSLV::cost_correction
()
{
  return _apply<double>( [&]( auto& s ){ return _cost_correction( s ); } );
}

inline
double
NLPSLV::cost_correction
( double const* x, double const* ux, double const* uf, double const* p )
{
  return _apply<double>( [&]( auto& s ){ return _cost_correction( s, x, ux, uf, p ); } );
}

inline
SOLUTION_OPT const&
NLPSLV::solution
()
const
{
  if( _active < 0 ) return _nosolution;
  return _apply<SOLUTION_OPT const&>( [&]( auto& s ) -> SOLUTION_OPT const& { return s.solution(); }, false );
}

inline
NLPSLV::STATUS
NLPSLV::get_status
()
const
{
  if( _active < 0 || solution().stat == -999 ) return ABORTED;
  return _apply<STATUS>( [&]( auto& s ){ return static_cast<STATUS>( static_cast<int>( s.get_status() ) ); }, false );
}

inline
NLPEVALERR
NLPSLV::evaluation_errors
()
const
{
  if( _active < 0 ) return NLPEVALERR();
  return _apply<NLPEVALERR>( [&]( auto& s ){ return s.evaluation_errors(); }, false );
}

} // end namespace mc

#endif
