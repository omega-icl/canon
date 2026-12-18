// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

/*!
\page page_NLPSLV_SLSQP Local (Continuous) Nonlinear Optimization interfacing SLSQP with MC++
\author Benoit Chachuat <tt>(b.chachuat@imperial.ac.uk)</tt>
\version 4.2
\date 2026

Consider a nonlinear optimization problem in the form:
\f{align*}
\mathcal{P}:\quad & \min_{x_1,\ldots,x_n}\ f(x_1,\ldots,x_n)\\
& {\rm s.t.}\ \ g_j(x_1,\ldots,x_n)\ \leq,=,\geq\ 0,\ \ j=1,\ldots,m\\
& \qquad x_i^L\leq x_i\leq x_i^U,\ \ i=1,\ldots,n\,,
\f}
where \f$f, g_1, \ldots, g_m\f$ are factorable, potentially nonlinear, real-valued functions; and \f$x_1, \ldots, x_n\f$ are continuous decision variables. The class mc::NLPSLV_SLSQP solves such NLP problems using the software package <A href="https://github.com/jacobwilliams/slsqp">SLSQP</A> (Modern Fortran edition by J. Williams of the code by D. Kraft), which implements a dense sequential least-squares quadratic programming (SQP) algorithm with a quasi-Newton (BFGS) approximation to the Hessian of the Lagrangian. SLSQP requires the first-order derivatives of the objective and constraint functions in the NLP model. This information is generated using direct acyclic graphs (DAG) in <A href="https://projects.coin-or.org/MCpp">MC++</A>. SLSQP is dense: it suits problems with up to a few hundred variables.

The interface calls the reverse-communication routine of SLSQP through the C binding in <tt>slsqp_c.f90</tt>, which must be compiled and linked together with the SLSQP library.

\section sec_NLPSLV_SLSQP_solve How to Solve an NLP Model using mc::NLPSLV_SLSQP?

Consider the following NLP:
\f{align*}
  \max_{\bf p}\ & p_1+p_2 \\
  \text{s.t.} \ & p_1\,p_2 \leq 4 \\
  & 0 \leq p_1 \leq 6\\
  & 0 \leq p_2 \leq 4\,.
\f}

Start by instantiating an mc::NLPSLV_SLSQP class object, which is defined in the header file <tt>nlpslv_slsqp.hpp</tt>:

\code
  mc::NLPSLV_SLSQP NLP;
\endcode

Next, set the variables and objective/constraint functions after creating a DAG of the problem:

\code
  mc::FFGraph DAG;
  const unsigned NP = 2; mc::FFVar P[NP];
  for( unsigned i=0; i<NP; i++ ) P[i].set( &DAG );

  NLP.set_dag( &DAG );                           // DAG
  NLP.add_var( P[0], 0, 6 );                     // decision variables and bounds
  NLP.add_var( P[1], 0, 4 );
  NLP.set_obj( mc::BASE_OPT::MAX, P[0]+P[1] );   // objective function
  NLP.add_ctr( mc::BASE_OPT::LE, P[0]*P[1]-4. ); // constraints
\endcode

Possibly set options using the class member NLPSLV_SLSQP::options:

\code
  NLP.options.DISPLEVEL = 0;
  NLP.options.FEASTOL   = 1e-8;
  NLP.options.OPTIMTOL  = 1e-8;
\endcode

Finally, set up the NLP problem and solve it from a specified initial point:

\code
  NLP.setup();
  double p0[NP] = { 5., 1. };
  NLP.solve( p0 );
\endcode

The optimization results can be retrieved or displayed as an instance of mc::SOLUTION_OPT using the method <a>NLPSLV_SLSQP::solution</a>:

\code
  std::cout << NLP.solution();
\endcode

producing the following display:

\verbatim
  STATUS: 0
  X[0]:  LEVEL =  6.000000e+00  MARGINAL =  8.888889e-01
  X[1]:  LEVEL =  6.666667e-01  MARGINAL =  0.000000e+00
  F[0]:  LEVEL =  6.666667e+00  MARGINAL = -1.000000e+00
  F[1]:  LEVEL = -4.884981e-15  MARGINAL =  1.666667e-01
\endverbatim

The multipliers follow the convention of mc::NLPSLV_SNOPT: \f$\nabla f = u_x + \sum_j u_{f_j} \nabla g_j\f$, with the objective multiplier set to -1. SLSQP returns the constraint multipliers only; the bound multipliers \f$u_x\f$ are recovered from this stationarity condition for the variables at a bound, and set to zero for the others.
*/

#ifndef CANON__NLPSLV_SLSQP_HPP
#define CANON__NLPSLV_SLSQP_HPP

#include <stdexcept>
#include <cassert>
#include <thread>
#include <fstream>
#include <iomanip>
#include <cmath>
#include <limits>

#include "ffdep.hpp"
#include "ffexpr.hpp"

#include "base_nlp.hpp"
#include "reader.hpp"

#if defined( CANON__USE_SOBOL )
  #include <boost/random/sobol.hpp>
  #include <boost/random/uniform_01.hpp>
  #include <boost/random/variate_generator.hpp>
#endif

#define CANON__NLPSLV_SLSQP_CHECK
//#define CANON__NLPSLV_SLSQP_DEBUG
//#define CANON__NLPSLV_SLSQP_TRACE

//! @brief C binding of the reverse-communication SLSQP routine (slsqp_c.f90)
extern "C"
{
  //! @brief Create a SLSQP state for n variables, m constraints of which meq equalities
  void* slsqp_c_create
    ( int n, int m, int meq );
  //! @brief Release a SLSQP state
  void slsqp_c_destroy
    ( void* h );
  //! @brief Clear a SLSQP state before a new solve
  void slsqp_c_reset
    ( void* h );
  //! @brief One reverse-communication step of SLSQP
  void slsqp_c_iterate
    ( void* h, double* x, double const* xl, double const* xu, double f, double const* c,
      double const* g, double const* a, double* acc, int* iter, int* mode,
      double alphamin, double alphamax, double tolf, double toldf, double toldx,
      int max_iter_ls, int nnls_mode, double infbnd );
  //! @brief Multipliers of the general constraints from the last QP subproblem
  void slsqp_c_multipliers
    ( void* h, double* y );
}

namespace mc
{

class NLPSLV_SLSQP;

//! @brief C++ class for calling SLSQP on local threads
////////////////////////////////////////////////////////////////////////
//! mc::WORKER_SLSQP is a C++ class for calling SLSQP on local threads.
//! SLSQP is driven by reverse communication, so each worker owns its
//! complete solver state and no callback registration is needed.
////////////////////////////////////////////////////////////////////////
struct WORKER_SLSQP
{
  //! @brief Constructor
  WORKER_SLSQP
    ()
    : handle( nullptr ), hn( -1 ), hm( -1 ), hmeq( -1 )
    {}

  //! @brief Destructor
  virtual ~WORKER_SLSQP
    ()
    {
      if( handle ) slsqp_c_destroy( handle );
    }

  //! @brief SLSQP state (C binding handle)
  void*               handle;
  //! @brief dimensions of SLSQP state
  int                 hn, hm, hmeq;

  //! @brief local copy of DAG
  FFGraph dag;

  //! @brief size of parameters in DAG
  size_t nP;
  //! @brief vector of parameters in DAG
  std::vector<FFVar>  Pvar;
  //! @brief vector of parameter values
  std::vector<double> Pval;
  //!@brief vector of parameter values in FADType<double> arithmetic
  std::vector<FADType<double>> FPval;
  //!@brief vector of parameter values in BADType<double> arithmetic
  std::vector<BADType<double>> BPval;

  //! @brief decision variables in DAG
  std::vector<FFVar>  Xvar;
  //! @brief vector of decision variable values
  std::vector<double> Xval;
  //! @brief vector of decision variable multipliers
  std::vector<double> Xmul;
  //! @brief vector of decision variable lower bounds
  std::vector<double> Xlow;
  //! @brief vector of decision variable upper bounds
  std::vector<double> Xupp;
  //!@brief vector of variable values in FADType<double> arithmetic
  std::vector<FADType<double>> FXval;
  //!@brief vector of variable values in BADType<double> arithmetic
  std::vector<BADType<double>> BXval;

  //! @brief functions in DAG
  std::vector<FFVar>  Fvar;
  //! @brief vector of function values
  std::vector<double> Fval;
  //! @brief vector of function multipliers
  std::vector<double> Fmul;
  //! @brief vector of function constant terms (linear functions)
  std::vector<double> Fcst;
  //! @brief vector of constraint lower bounds
  std::vector<double> Flow;
  //! @brief vector of constraint upper bounds
  std::vector<double> Fupp;
  //!@brief vector of function values in FADType<double> arithmetic
  std::vector<FADType<double>> FFval;
  //!@brief vector of function values in BADType<double> arithmetic
  std::vector<BADType<double>> BFval;
  //! @brief list of operations in functions
  FFSubgraph          op_F;

  //! @brief nonzero derivatives in the linear part of each function
  std::vector<FFVar>  Avar;
  //!@brief row coordinates of nonzero elements in the linear part of each function
  std::vector<int>    iAfun;
  //!@brief column coordinates of nonzero elements in the linear part of each function
  std::vector<int>    jAvar;
  //!@brief values of nonzero elements in the linear part of each function
  std::vector<double> Aval;
  //!@brief set of indices of linear constraints
  std::set<unsigned>  Andx;

  //! @brief nonzero derivatives in the nonlinear part of each function
  std::vector<FFVar>  Gvar;
  //!@brief row coordinates of nonzero elements in the derivative of the nonlinear part of each function
  std::vector<int>    iGfun;
  //!@brief column coordinates of nonzero elements in the derivative of the nonlinear part of each function
  std::vector<int>    jGvar;
  //!@brief set of indices of nonlinear constraints
  std::set<unsigned>  Gndx;
  //!@brief values of nonzero elements in the derivative of the nonlinear part of each function
  std::vector<double> Gval;
  //! @brief Gradient option
  int                 Gmeth;
  //! @brief list of operations in function derivatives
  FFSubgraph          op_G;

  //! @brief SLSQP constraints: function row, sign (+1: F-bound>=0, -1: bound-F>=0) and bound
  std::vector<std::tuple<int,double,double>> Ctr;
  //! @brief SLSQP constraints associated with each function row
  std::vector<std::vector<int>> Ctrndx;
  //! @brief number of SLSQP equality constraints
  int                 nEq;
  //! @brief objective sign in SLSQP (1: minimize; -1: maximize; 0: feasibility)
  double              Osgn;
  //! @brief objective row
  int                 Orow;

  //! @brief SLSQP objective gradient (size nX+1)
  std::vector<double> Sg;
  //! @brief SLSQP constraint values (size max(1,m))
  std::vector<double> Sc;
  //! @brief SLSQP constraint Jacobian, column-major max(1,m) x nX+1
  std::vector<double> Sa;
  //! @brief SLSQP constraint multipliers
  std::vector<double> Sy;
  //! @brief Number of SLSQP iterations in last solve
  int                 iter;

  //! @brief SLSQP accuracy
  double              acc;
  //! @brief SLSQP maximal number of iterations
  int                 maxiter;
  //! @brief SLSQP exact (true) or inexact linesearch
  bool                exactls;
  //! @brief SLSQP linesearch bounds
  double              alphamin, alphamax;
  //! @brief SLSQP extra stopping tolerances
  double              tolf, toldf, toldx;
  //! @brief SLSQP NNLS iteration limit and method
  int                 nnlsiter, nnlsmeth;
  //! @brief Finite-difference relative step
  double              fdstep;
  //! @brief Tolerance for active bounds in multiplier recovery
  double              bndtol;
  //! @brief Whether to check derivatives against finite differences
  bool                gradcheck;
  //! @brief Display level
  int                 displevel;
  //! @brief Output stream for display
  std::ostream*       os;

  //! @brief Storage vector for DAG evaluation in double arithmetic
  std::vector<double> dwk;
  //! @brief Storage vector for DAG evaluation in FADType<double> arithmetic
  std::vector<FADType<double>> Fwk;
  //! @brief Storage vector for DAG evaluation in BADType<double> arithmetic
  std::vector<BADType<double>> Bwk;

  //! @brief Time limit
  double              tMAX;
  //! @brief Structure holding solution information
  SOLUTION_OPT        solution;
  //! @brief Evaluations of the model that threw in the callbacks of the solver
  NLPEVALERR          evalerr;

  //! @brief Function updating NLP bounds and parameters
  void update
    ( int const nF, double const* Fl, double const* Fu, int const nX, double const* Xl, double const* Xu,
      int const nP, double const* P0, int const ObjRow, int const ObjDir, int const nA );

  //! @brief Function initializing NLP solution
  void initialize
    ( int const nF, int const nX, double const* Xini, bool const warm );

  //! @brief Function calling NLP solver
  void solve
    ( int& stat, int nF, int nX );

  //! @brief Function finalizing NLP solution
  void finalize
    ( int const stat, int const ObjRow, double const ObjMul );

  //! @brief Function evaluating all functions at X
  void eval_functions
    ( double const* X, double* F );

  //! @brief Function evaluating the nonzero nonlinear derivatives at X into Gval
  void eval_derivatives
    ( double const* X, double const* F );

  //! @brief Function estimating the nonzero nonlinear derivatives at X by finite differences
  void fd_derivatives
    ( double const* X, double const* F, std::vector<double>& G );

  //! @brief Function testing NLP solution feasibility
  bool feasible
    ( double const CTRTOL, int const nP, int const nX, int const nF, int const ObjRow,
      int const nA );

private:

  //! @brief Private methods to block default compiler methods
  WORKER_SLSQP( WORKER_SLSQP const& ) = delete;
  WORKER_SLSQP& operator=( WORKER_SLSQP const& ) = delete;
};

//! @brief C++ class for NLP solution using SLSQP and MC++
////////////////////////////////////////////////////////////////////////
//! mc::NLPSLV_SLSQP is a C++ class for solving NLP problems
//! using SLSQP and MC++
////////////////////////////////////////////////////////////////////////
class NLPSLV_SLSQP
: public virtual BASE_NLP,
  protected virtual ModelReader
{
public:

  using BASE_NLP::dag;
  using BASE_NLP::set_dag;
  using BASE_NLP::reset;

  using BASE_NLP::par;
  using BASE_NLP::set_par;
  using BASE_NLP::add_par;
  using BASE_NLP::reset_par;

  using BASE_NLP::var;
  using BASE_NLP::set_var;
  using BASE_NLP::add_var;
  using BASE_NLP::reset_var;
  using BASE_NLP::update_vartyp;
  using BASE_NLP::vartyp;
  using BASE_NLP::varlb;
  using BASE_NLP::varub;

  using BASE_NLP::set;
  using BASE_NLP::set_obj;
  using BASE_NLP::obj;
  using BASE_NLP::add_ctr;
  using BASE_NLP::ctr;
  using BASE_NLP::reset_ctr;

  using ModelReader::read;

protected:

  using BASE_NLP::_var;
  using BASE_NLP::_vartyp;
  using BASE_NLP::_varlb;
  using BASE_NLP::_varlm;
  using BASE_NLP::_varub;
  using BASE_NLP::_varum;
  using BASE_NLP::_par;
  using BASE_NLP::_obj;
  using BASE_NLP::_ctr;

public:

  //! @brief NLP solution status
  enum STATUS{
     SUCCESSFUL=0,	//!< Optimal solution found (possibly not within required accuracy)
     INFEASIBLE,	//!< The problem appears to be infeasible
     UNBOUNDED,	        //!< The problem appears to be unbounded
     INTERRUPTED,       //!< Resource limit reached
     FAILURE,           //!< Terminated after numerical difficulties
     ABORTED            //!< Critical error encountered
  };

  //! @brief NLP starting point
  enum START{
     COLD=0,            //!< Start from the given initial point
     WARM=2             //!< Start from the solution point of the previous call, unless an initial point is given (SLSQP itself has no warm start)
  };

  //! @brief Status codes returned by solve in addition to the SLSQP modes
  enum STATCODE{
     TIMELIMIT=-2,      //!< Time limit reached (same code as a user-triggered stop in SLSQP)
     EVALERROR=-3       //!< Exception raised in a function or derivative evaluation
  };

private:

  //! @brief vector of SLSQP workers
  std::vector<WORKER_SLSQP*> _worker;

  //! @brief current DAG (overides BASE_NLP::_dag)
  FFGraph*            _dag;

  //! @brief number of parameters in problem
  size_t              _nP;
  //! @brief vector of parameters in DAG
  std::vector<FFVar>  _Pvar;
  //! @brief vector of parameter dependencies
  std::vector<FFDep>  _Pdep;

  //! @brief number of decision variables (independent and dependent) in problem
  size_t              _nX;
  //! @brief vector of decision variables in DAG
  std::vector<FFVar>  _Xvar;
  //! @brief vector of decision variable dependencies
  std::vector<FFDep>  _Xdep;
  //! @brief vector of decision variable lower bounds
  std::vector<double> _Xlow;
  //! @brief vector of decision variable upper bounds
  std::vector<double> _Xupp;
  //! @brief vector of decision variable levels (size _nX0)
  std::vector<double> _Xini;

  //! @brief number of functions (objective and constraints) in problem
  size_t              _nF;
  //! @brief vector of functions in DAG
  std::vector<FFVar>  _Fvar;
  //! @brief vector of functions dependencies
  std::vector<FFDep>  _Fdep;
  //! @brief vector of function lower bounds
  std::vector<double> _Flow;
  //! @brief vector of function upper bounds
  std::vector<double> _Fupp;

  //! @brief specifies how a starting point is to be obtained
  START               _iStart;
  //! @brief direction of objective function (-1:minmize; 0:feasibility; 1:maximize)
  int                 _ObjDir;
  //! @brief row to act as the objective function (-1 for feasibility problem)
  int                 _ObjRow;
  //! @brief multiplier associated to the objective
  double              _ObjMul;

  //!@brief number of nonzero elements in the linear part of each function
  size_t              _nA;
  //!@brief row coordinates of nonzero elements in the linear part of each function
  std::vector<int>    _iAfun;
  //!@brief column coordinates of nonzero elements in the linear part of each function
  std::vector<int>    _jAvar;
  //!@brief expressions of nonzero elements in the linear part of each function
  std::vector<FFVar>  _Avar;
  //!@brief set of indices of linear constraints
  std::set<unsigned>  _Andx;

  //!@brief number of nonzero elements in the derivative of the nonlinear part of each function
  size_t              _nG;
  //!@brief row coordinates of nonzero elements in the derivative of the nonlinear part of each function
  std::vector<int>    _iGfun;
  //!@brief column coordinates of nonzero elements in the derivative of the nonlinear part of each function
  std::vector<int>    _jGvar;
  //! @brief expressions of derivatives for the nonlinear part of each function
  std::vector<FFVar>  _Gvar;
  //!@brief set of indices of nonlinear constraints
  std::set<unsigned>  _Gndx;

  //! @brief function sparse derivatives
  std::tuple< unsigned, unsigned const*, unsigned const*, FFVar const* > _Fgrad;

  //! @brief whether a record of the original model is available
  bool                _recModel;
  //! @brief direction of objective function (-1:minmize; 0:feasibility; 1:maximize)
  int                 _recObjDir;
  //! @brief row to act as the objective function (-1 for feasibility problem)
  int                 _recObjRow;
  //! @brief multiplier associated to the objective
  double              _recObjMul;

  //! @brief number of functions (objective and constraints) in problem
  size_t              _recnF;
  //! @brief functions in DAG
  std::vector<FFVar>  _recFvar;
  //! @brief function lower bounds
  std::vector<FFDep>  _recFdep;
  std::vector<double> _recFlow;
  //! @brief function upper bounds
  std::vector<double> _recFupp;

  //!@brief number of nonzero elements in the linear part of each function
  size_t              _recnA;
  //!@brief row coordinates of nonzero elements in the linear part of each function
  std::vector<int>    _reciAfun;
  //!@brief column coordinates of nonzero elements in the linear part of each function
  std::vector<int>    _recjAvar;
  //!@brief expression of nonzero elements in the linear part of each function
  std::vector<FFVar>  _recAvar;
  //!@brief set of indices of linear constraints
  std::set<unsigned>  _recAndx;

  //!@brief number of nonzero elements in the derivative of the nonlinear part of each function
  size_t              _recnG;
  //!@brief row coordinates of nonzero elements in the derivative of the nonlinear part of each function
  std::vector<int>    _reciGfun;
  //!@brief column coordinates of nonzero elements in the derivative of the nonlinear part of each function
  std::vector<int>    _recjGvar;
  //! @brief expression of derivatives for the nonlinear part of each function
  std::vector<FFVar>  _recGvar;
  //!@brief set of indices of nonlinear constraints
  std::set<unsigned>  _recGndx;

  //! @brief Structure holding solution information
  SOLUTION_OPT        _solution;

  //! @brief Log file stream
  std::ofstream       _logfile;

  //! @brief Flag for setup function
  bool                _issetup;

public:

  //! @brief Constructor
  NLPSLV_SLSQP()
    : _dag( nullptr ),
      _nP( 0 ),
      _nX( 0 ),
      _nF( 0 ),
      _iStart( COLD ),
      _ObjDir( 0 ),
      _ObjRow( -1 ),
      _ObjMul( 0. ),
      _nA( 0 ),
      _nG( 0 ),
      _Fgrad( 0, nullptr, nullptr, nullptr ),
      _recModel( false ),
      _solution( FAILURE ),
      _issetup( false )
    {}

  //! @brief Destructor
  virtual ~NLPSLV_SLSQP()
    {
      _cleanup_gradient();
      for( auto && th : _worker ) delete th;
    }

  //! @brief NLP solver options
  struct Options
  {
    //! @brief Constructor
    Options
      ()
      {
        reset();
      }
    //! @brief Reset to default options
    void reset
      ()
      {
        FEASTOL     = 1e-7;
        OPTIMTOL    = 1e-7;
        MAXITER     = 200;
        GRADMETH    = FSYM;
        GRADBATCH   = true;
        GRADCHECK   = false;
        GRADLSEARCH = false;
        FDSTEP      = 1e-7;
        LSALPHAMIN  = 0.1;
        LSALPHAMAX  = 1.0;
        TOLF        = -1.;
        TOLDF       = -1.;
        TOLDX       = -1.;
        QPMAXITER   = 0;
        QPMETH      = NNLS;
        DISPLEVEL   = 1;
        LOGFILE.clear();
        FEASPB      = false;
        TIMELIMIT   = 72e2;
        MAXTHREAD   = 0;
      }
    //! @brief Assignment operator
    Options& operator= ( Options const& options ){
        FEASTOL      = options.FEASTOL;
        OPTIMTOL     = options.OPTIMTOL;
        MAXITER      = options.MAXITER;
        GRADMETH     = options.GRADMETH;
        GRADBATCH    = options.GRADBATCH;
        GRADCHECK    = options.GRADCHECK;
        GRADLSEARCH  = options.GRADLSEARCH;
        FDSTEP       = options.FDSTEP;
        LSALPHAMIN   = options.LSALPHAMIN;
        LSALPHAMAX   = options.LSALPHAMAX;
        TOLF         = options.TOLF;
        TOLDF        = options.TOLDF;
        TOLDX        = options.TOLDX;
        QPMAXITER    = options.QPMAXITER;
        QPMETH       = options.QPMETH;
        DISPLEVEL    = options.DISPLEVEL;
        LOGFILE      = options.LOGFILE;
        TIMELIMIT    = options.TIMELIMIT;
        FEASPB       = options.FEASPB;
        MAXTHREAD    = options.MAXTHREAD;
        return *this;
      }
    //! @brief Enumeration type for the non-negative least-squares method
    enum QP_STRATEGY{
      NNLS=1,  //!< Lawson-Hanson NNLS
      BVLS     //!< Bounded-variable least squares
    };
    //! @brief Enumeration type for gradient strategy
    enum GRADIENT_STRATEGY{
      FSYM=0,	//!< Forward symbolic AD
      BSYM,	//!< Backward symbolic AD
      FAD,	//!< Forward numeric AD
      BAD,	//!< Backward numeric AD
      FD        //!< Finite differences
    };
    //! @brief Tolerance on the constraint violation, used to check the feasibility of multistart solutions and to identify active variable bounds when recovering the bound multipliers. SLSQP itself has a single accuracy tolerance, OPTIMTOL.
    double FEASTOL;
    //! @brief Corresponds to "acc" in SLSQP, the final accuracy. SLSQP stops when the change in objective function, the step norm and the sum of constraint violations are all below this value.
    double OPTIMTOL;
    //! @brief Corresponds to "max_iter" in SLSQP, the maximum number of SQP iterations.
    int MAXITER;
    //! @brief Specifies whether nonlinear function gradients are known analytically (FSYM, BSYM), computed using automatic differentiation (FAD, BAD), or estimated using finite differences (FD).
    GRADIENT_STRATEGY GRADMETH;
    //! @brief Whether to setup gradients row-by-row (false) or batch-wise (true, default).
    bool GRADBATCH;
    //! @brief Whether to compare the derivatives against finite differences at the initial point, reporting discrepancies when DISPLEVEL>0.
    bool GRADCHECK;
    //! @brief Corresponds to "linesearch_mode" in SLSQP: exact linesearch (true) or inexact Armijo-type linesearch (false, default).
    bool GRADLSEARCH;
    //! @brief Relative perturbation step for finite-difference derivatives (GRADMETH=FD and GRADCHECK).
    double FDSTEP;
    //! @brief Corresponds to "alphamin" in SLSQP, the minimal linesearch step (default 0.1).
    double LSALPHAMIN;
    //! @brief Corresponds to "alphamax" in SLSQP, the maximal linesearch step (default 1).
    double LSALPHAMAX;
    //! @brief Corresponds to "tolf" in SLSQP: stop if |f|<TOLF (inactive if negative).
    double TOLF;
    //! @brief Corresponds to "toldf" in SLSQP: stop if the change in f is less than TOLDF (inactive if negative).
    double TOLDF;
    //! @brief Corresponds to "toldx" in SLSQP: stop if the step norm is less than TOLDX (inactive if negative).
    double TOLDX;
    //! @brief Corresponds to "max_iter_ls" in SLSQP, the maximal number of iterations in the least-squares subproblems (default 0: 3 times the number of variables).
    int QPMAXITER;
    //! @brief Corresponds to "nnls_mode" in SLSQP, the method for the non-negative least-squares subproblems: Lawson-Hanson NNLS (default) or BVLS.
    QP_STRATEGY QPMETH;
    //! @brief Display level: 0 for no output, 1 for a summary after each solve, 2 or more for a line per SQP iteration.
    int DISPLEVEL;
    //! @brief File receiving the display. Displays to screen if an empty string is passed (default).
    std::string LOGFILE;
    //! @brief Whether to ignore the objective function and search a feasible point for the constraints.
    bool FEASPB;
    //! @brief Maximum run-time (in seconds) - this is checked between SLSQP iterations based on the wall clock.
    double TIMELIMIT;
    //! @brief Maximum number of threads for multistart solve.
    unsigned MAXTHREAD;

    //! @brief Whether all the options are the same
    bool operator==
      ( Options const& ) const = default;
  } options;

  //! @brief NLPSLV exceptions
  class Exceptions
  {
  public:
    //! @brief Enumeration type for NLPSLV exception handling
    enum TYPE{
      SETUP,		//!< Incomplete setup before a solve
      PARAM,	        //!< Undefined parameter values
      INTERN=-33	//!< Internal error
    };
    //! @brief Constructor for error <a>ierr</a>
    Exceptions( TYPE ierr ) : _ierr( ierr ){}
    //! @brief Inline function returning the error flag
    int ierr(){ return _ierr; }
    //! @brief Inline function returning the error description
    std::string what(){
      switch( _ierr ){
        case SETUP:
          return "NLPSLV_SLSQP::Exceptions  Incomplete setup before a solve";
        case PARAM:
          return "NLPSLV_SLSQP::Exceptions  Undefined parameter values";
        case INTERN:
        default:
          return "NLPSLV_SLSQP::Exceptions  Internal error";
      }
    }
  private:
    TYPE _ierr;
  };

  //! @brief Setup NLP model before solution
  bool setup
    ( FFGraph* dag=nullptr );

  //! @brief Deep-copy prepared NLP local state from a setup source
  bool deep_copy_from
    ( NLPSLV_SLSQP const& src, FFGraph& dag );

  //! @brief Change objective function of NLP model
  bool set_obj_lazy
    ( BASE_OPT::t_OBJ const& type, FFVar const& obj );

  //! @brief Append general constraint to NLP model
  bool add_ctr_lazy
    ( BASE_OPT::t_CTR const type, FFVar const& ctr );

  //! @brief Restore original NLP model
  bool restore_model
    ();

  //! @brief Solve NLP model -- return value is SLSQP status
  template <typename T>
  int solve
    ( double const* Xini, T const* Xbnd, double const* Pval=nullptr,
      bool const warm=false );

  //! @brief Solve NLP model -- return value is SLSQP status
  int solve
    ( double const* Xini=nullptr, double const* Xlow=nullptr, double const* Xupp=nullptr,
      double const* Pval=nullptr, bool const warm=false );

#ifdef CANON__USE_SOBOL
  //! @brief Solve NLP model using multistart search -- return value is SLSQP status
  template <typename T>
  int solve
    ( size_t const NSAM, T const* Xbnd, double const* Pval=nullptr,
      bool const* logscal=nullptr, bool const disp=false );

  //! @brief Solve NLP model using multistart search -- return value is SLSQP status
  int solve
    ( size_t const NSAM, double const* Xlow=nullptr, double const* Xupp=nullptr,
      double const* Pval=nullptr, bool const* logscal=nullptr, bool const disp=false );
#endif

  //! @brief Test primal feasibility
  bool is_feasible
    ( double const& CTRTOL, double const* x, double const* p=nullptr );

  //! @brief Test primal feasibility of current solution point
  bool is_feasible
    ( const double& CTRTOL );

  //! @brief Test dual feasibility
  bool is_stationary
    ( double const& GRADTOL, double const* x, double const* ux, double const* uf, double const* p=nullptr );

  //! @brief Test dual feasibility of current solution point
  bool is_stationary
    ( double const& GRADTOL );

  //! @brief Compute cost value
  double cost_value
    ( double const* x, double const* p=nullptr );

  //! @brief Compute cost correction to compensate for infeasibility of current solution
  double cost_correction
    ();

  //! @brief Compute cost correction to compensate for infeasibility
  double cost_correction
    ( double const* x, double const* ux, double const* uf, double const* p=nullptr );

  //! @brief Evaluations of the model that threw in the callbacks of the last solve, over its workers: their number
  //!        and the message of the first one (see mc::NLPEVALERR)
  NLPEVALERR evaluation_errors() const
    {
      NLPEVALERR err;
      for( auto const& th : _worker ) err.merge( th->evalerr );
      return err;
    }

  //! @brief Get solution info
  SOLUTION_OPT const& solution() const
    {
      return _solution;
    }

  //! @brief Status after last NLP call
  STATUS get_status
    ()
    const
    {
      return get_status( _solution.stat );
    }

  //! @brief Status
  static STATUS get_status
    ( int const stat )
    {
      switch( stat ){
        case 0:          return SUCCESSFUL;  // Required accuracy for solution obtained
        case 4:          return INFEASIBLE;  // Inequality constraints incompatible
        case 9:                              // More than MAXITER iterations
        case TIMELIMIT:  return INTERRUPTED; // Time limit reached
        case 3:                              // More than 3*n iterations in LSQ subproblem
        case 5:                              // Singular matrix E in LSQ subproblem
        case 6:                              // Singular matrix C in LSQ subproblem
        case 7:                              // Rank-deficient equality constraint subproblem HFTI
        case 8:                              // Positive directional derivative for linesearch
        case EVALERROR:  return FAILURE;     // Exception in function or derivative evaluation
        default:         return ABORTED;     // 2: more equalities than variables; >=10: workspace too small
      }
    }

  //! @brief Status message
  static std::string status_message
    ( int const stat )
    {
      switch( stat ){
        case 0:          return "Required accuracy for solution obtained";
        case 2:          return "Number of equality constraints larger than n";
        case 3:          return "More than 3*n iterations in LSQ subproblem";
        case 4:          return "Inequality constraints incompatible";
        case 5:          return "Singular matrix E in LSQ subproblem";
        case 6:          return "Singular matrix C in LSQ subproblem";
        case 7:          return "Rank-deficient equality constraint subproblem HFTI";
        case 8:          return "Positive directional derivative for linesearch";
        case 9:          return "More than MAXITER iterations in SLSQP";
        case TIMELIMIT:  return "Time limit reached";
        case EVALERROR:  return "Error in function or derivative evaluation";
        default:         return stat >= 10? "Work space too small": "Unknown SLSQP error";
      }
    }

protected:

  //! @brief Make a local copy of the original NLP model
  bool _record_model
    ();

  //! @brief set the solver options
  int _set_options
    ( WORKER_SLSQP* th );

  //! @brief set the worker internal variables
  void _set_worker
    ( WORKER_SLSQP* th );

  //! @brief resize the number of workers
  void _resize_workers
    ( int const noth );

#ifdef CANON__USE_SOBOL
  //! @brief call multistart NLP solver on worker th
  void _mssolve
    ( size_t const th, size_t const NOTHREADS, size_t const NSAM, bool const* logscal,
      bool const DISP, int& feasible, SOLUTION_OPT& stat );
#endif

  //! @brief Set function gradient storage
  bool _set_gradient_rowwise
    ();

  //! @brief Set function gradient storage
  bool _set_gradient_batchwise
    ();

  //! @brief Add function gradient to storage
  bool _add_gradient
    ( unsigned const ndx );

  //! @brief Cleanup gradient storage
  void _cleanup_gradient
    ()
    {
      std::get<0>(_Fgrad) = 0;
      delete[] std::get<1>(_Fgrad);  std::get<1>(_Fgrad) = nullptr;
      delete[] std::get<2>(_Fgrad);  std::get<2>(_Fgrad) = nullptr;
      delete[] std::get<3>(_Fgrad);  std::get<3>(_Fgrad) = nullptr;
    }

private:

  //! @brief Private methods to block default compiler methods
  NLPSLV_SLSQP( NLPSLV_SLSQP const& ) = delete;
  NLPSLV_SLSQP& operator=( NLPSLV_SLSQP const& ) = delete;
};

inline
void
WORKER_SLSQP::update
( int const nF, double const* Fl, double const* Fu, int const nX, double const* Xl, double const* Xu,
  int const nP, double const* P0, int const ObjRow, int const ObjDir, int const nA )
{
#ifdef CANON__NLPSLV_SLSQP_TRACE
    std::cout << "  WORKER_SLSQP::update" << std::endl;
#endif

  // variable bounds
  if( Xl ) Xlow.assign( Xl, Xl+nX );
  if( Xu ) Xupp.assign( Xu, Xu+nX );
#ifdef CANON__NLPSLV_SLSQP_DEBUG
  for( int i=0; i<nX; i++ )
    std::cout << "  Xlow[" << i << "] = " << Xlow[i]
              << "  Xupp[" << i << "] = " << Xupp[i] << std::endl;
#endif

  // parameter values
  this->nP = nP;
  if( !Pvar.empty() && !P0 ) throw NLPSLV_SLSQP::Exceptions( NLPSLV_SLSQP::Exceptions::PARAM );
  if( P0 ) Pval.assign( P0, P0+nP );
#ifdef CANON__NLPSLV_SLSQP_DEBUG
  for( int i=0; !Pvar.empty() && P0 && i<nP; i++ )
    std::cout << "  Pval[" << i << "] = " << Pval[i] << std::endl;
#endif

  // linear function coefficients and constant terms
  Aval.resize( nA );
  Fcst.assign( nF, 0. );
  Xval.assign( nX, 0. );
  // Include variables Xvar in the below since external operations like DAGEXT may have such dependencies
  dag.eval( dwk, nA,   Avar.data(), Aval.data(), nX, Xvar.data(), Xval.data(), nP, Pvar.data(), Pval.data() );
  dag.eval( dwk, Andx, Fvar.data(), Fcst.data(), nX, Xvar.data(), Xval.data(), nP, Pvar.data(), Pval.data() );

  // function bounds
  Flow.assign( Fl, Fl+nF );
  Fupp.assign( Fu, Fu+nF );
#ifdef CANON__NLPSLV_SLSQP_DEBUG
  for( int i=0; i<nF; i++ )
    std::cout << "  Flow[" << i << "] = " << Flow[i]
              << "  Fupp[" << i << "] = " << Fupp[i] << std::endl;
#endif

  // SLSQP constraints c(x)>=0 or c(x)=0, equalities first
  Orow = ObjRow;
  Osgn = ( ObjRow < 0 || ObjDir == 0? 0.: ( ObjDir < 0? 1.: -1. ) );
  Ctr.clear();
  Ctrndx.assign( nF, std::vector<int>() );
  for( int i=0; i<nF; i++ ){
    if( i == ObjRow || Flow[i] != Fupp[i] ) continue;
    Ctrndx[i].push_back( Ctr.size() );
    Ctr.push_back( std::make_tuple( i, 1., Flow[i] ) );
  }
  nEq = Ctr.size();
  for( int i=0; i<nF; i++ ){
    if( i == ObjRow || Flow[i] == Fupp[i] ) continue;
    if( Flow[i] > -BASE_OPT::INF ){
      Ctrndx[i].push_back( Ctr.size() );
      Ctr.push_back( std::make_tuple( i, 1., Flow[i] ) );
    }
    if( Fupp[i] < BASE_OPT::INF ){
      Ctrndx[i].push_back( Ctr.size() );
      Ctr.push_back( std::make_tuple( i, -1., Fupp[i] ) );
    }
  }
}

inline
void
WORKER_SLSQP::initialize
( int const nF, int const nX, double const* Xini, bool const warm )
{
#ifdef CANON__NLPSLV_SLSQP_TRACE
    std::cout << "  WORKER_SLSQP::initialize  " << warm << std::endl;
#endif

  // initial starting point
  if( Xini )
    Xval.assign( Xini, Xini+nX );
  else if( warm && solution.x.size() == (size_t)nX )
    Xval = solution.x;
  else
    Xval.assign( nX, 0. );

  // SLSQP requires a starting point within the variable bounds
  for( int i=0; i<nX; i++ ){
    if( Xval[i] < Xlow[i] ) Xval[i] = Xlow[i];
    if( Xval[i] > Xupp[i] ) Xval[i] = Xupp[i];
  }
#ifdef CANON__NLPSLV_SLSQP_DEBUG
  for( int i=0; i<nX; i++ )
    std::cout << "  Xval[" << i << "] = " << Xval[i] << std::endl;
#endif

  Xmul.assign( nX, 0. );
  Fval.assign( nF, 0. );
  Fmul.assign( nF, 0. );
}

inline
void
WORKER_SLSQP::eval_functions
( double const* X, double* F )
{
  // nonlinear functions
  if( !Gndx.empty() ){
    if( nP ) dag.eval( op_F, dwk, Gndx, Fvar.data(), F, Xvar.size(), Xvar.data(), X, nP, Pvar.data(), Pval.data() );
    else     dag.eval( op_F, dwk, Gndx, Fvar.data(), F, Xvar.size(), Xvar.data(), X );
  }
  // linear functions
  for( auto const& iF : Andx ) F[iF] = Fcst[iF];
  for( size_t iA=0; iA<Aval.size(); iA++ )
    F[iAfun[iA]] += Aval[iA] * X[jAvar[iA]];
}

inline
void
WORKER_SLSQP::fd_derivatives
( double const* X, double const* F, std::vector<double>& G )
{
  size_t const nX = Xvar.size(), nG = iGfun.size();
  std::vector<double> Xp( X, X+nX ), Fp( Fvar.size() );
  G.assign( nG, 0. );
  for( size_t iX=0; iX<nX; iX++ ){
    // forward step, or backward step at the upper bound
    double h = fdstep * std::max( 1., std::fabs( X[iX] ) );
    if( X[iX] + h > Xupp[iX] ) h = -h;
    Xp[iX] = X[iX] + h;
    eval_functions( Xp.data(), Fp.data() );
    Xp[iX] = X[iX];
    for( size_t ie=0; ie<nG; ie++ )
      if( jGvar[ie] == (int)iX ) G[ie] = ( Fp[iGfun[ie]] - F[iGfun[ie]] ) / h;
  }
}

inline
void
WORKER_SLSQP::eval_derivatives
( double const* X, double const* F )
{
  size_t const nX = Xvar.size(), nF = Fvar.size(), nG = iGfun.size();
  Gval.resize( nG );
  if( !nG ) return;

  switch( Gmeth ){
    // Compute symbolic derivative
    case NLPSLV_SLSQP::Options::FSYM:
    case NLPSLV_SLSQP::Options::BSYM:
      if( nP ) dag.eval( op_G, dwk, nG, Gvar.data(), Gval.data(), nX, Xvar.data(), X, nP, Pvar.data(), Pval.data() );
      else     dag.eval( op_G, dwk, nG, Gvar.data(), Gval.data(), nX, Xvar.data(), X );
      break;

    // Compute forward numeric derivative
    case NLPSLV_SLSQP::Options::FAD:
      FXval.resize( nX );
      // Initialize participating variables in FADType<double>
      for( size_t iX=0; iX<nX; ++iX ){
        FXval[iX] = X[iX];
        FXval[iX].diff( iX, nX );
      }
      FFval.resize( nF );
      if( nP ){
        FPval.resize( nP );
        // Initialize parameters in FADType<double>
        for( size_t iP=0; iP<nP; ++iP ) FPval[iP] = Pval[iP];
        dag.eval( op_F, Fwk, Gndx, Fvar.data(), FFval.data(), nX, Xvar.data(), FXval.data(), nP, Pvar.data(), FPval.data() );
      }
      else{
        dag.eval( op_F, Fwk, Gndx, Fvar.data(), FFval.data(), nX, Xvar.data(), FXval.data() );
      }
      // Gather derivatives
      for( size_t ie=0; ie<nG; ie++ )
        Gval[ie] = FFval[ iGfun[ie] ].d( jGvar[ie] );
      break;

    // Compute backward numeric derivative
    case NLPSLV_SLSQP::Options::BAD:
      BXval.resize( nX );
      // Initialize participating variables in BADType<double>
      for( size_t iX=0; iX<nX; ++iX ) BXval[iX] = X[iX];
      BFval.resize( nF );
      if( nP ){
        BPval.resize( nP );
        // Initialize parameters in BADType<double>
        for( size_t iP=0; iP<nP; ++iP ) BPval[iP] = Pval[iP];
        dag.eval( op_F, Bwk, Gndx, Fvar.data(), BFval.data(), nX, Xvar.data(), BXval.data(), nP, Pvar.data(), BPval.data() );
      }
      else{
        dag.eval( op_F, Bwk, Gndx, Fvar.data(), BFval.data(), nX, Xvar.data(), BXval.data() );
      }
      Bwk.clear();
      for( auto const& iF : Gndx )
        BFval[iF].diff( iF, nF );
      // Gather derivatives
      for( size_t ie=0; ie<nG; ie++ )
        Gval[ie] = BXval[ jGvar[ie] ].d( iGfun[ie] );
      break;

    // Compute finite-difference derivative
    case NLPSLV_SLSQP::Options::FD:
      fd_derivatives( X, F, Gval );
      break;

    // Other derivative method - error
    default:
      throw NLPSLV_SLSQP::Exceptions( NLPSLV_SLSQP::Exceptions::INTERN );
  }
}

inline
void
WORKER_SLSQP::solve
( int& stat, int nF, int nX )
{
#ifdef CANON__NLPSLV_SLSQP_TRACE
  std::cout << "  WORKER_SLSQP::solve\n";
#endif
  int const m = Ctr.size(), la = std::max( 1, m );

  // SLSQP state
  if( !handle || hn != nX || hm != m || hmeq != nEq ){
    if( handle ) slsqp_c_destroy( handle );
    handle = slsqp_c_create( nX, m, nEq );
    hn = nX; hm = m; hmeq = nEq;
  }
  else
    slsqp_c_reset( handle );

  Sg.assign( nX+1, 0. );
  Sc.assign( la, 0. );
  Sa.assign( la*(nX+1), 0. );
  Sy.assign( la, 0. );

  // Reverse-communication loop
  double f = 0., accur = exactls? -std::fabs(acc): std::fabs(acc);
  int mode = 0;
  iter = maxiter;
  bool firstgrad = true;
  int ngrad = 0;
  if( displevel > 1 )
    *os << std::setw(6) << "ITER" << std::setw(16) << "OBJECTIVE" << std::setw(16) << "MAX VIOLATION" << std::endl;

  for( ;; ){

    try{
      // Function evaluation (f & c)
      if( mode == 0 || mode == 1 ){
        eval_functions( Xval.data(), Fval.data() );
        f = ( Osgn != 0.? Osgn * Fval[Orow]: 0. );
        for( int j=0; j<m; j++ ){
          auto const& [iF, sgn, bnd] = Ctr[j];
          Sc[j] = sgn * ( Fval[iF] - bnd );
        }
      }

      // Gradient evaluation (g & a)
      if( mode == 0 || mode == -1 ){
        // SLSQP requests the gradients at the point of the last function evaluation,
        // so Fval is current for the finite differences
        eval_derivatives( Xval.data(), Fval.data() );

        // Compare derivatives against finite differences at the initial point
        if( gradcheck && firstgrad && displevel > 0 && Gmeth != NLPSLV_SLSQP::Options::FD ){
          std::vector<double> Gfd;
          fd_derivatives( Xval.data(), Fval.data(), Gfd );
          for( size_t ie=0; ie<Gval.size(); ie++ ){
            if( std::fabs( Gval[ie] - Gfd[ie] ) <= 1e-4 * ( 1. + std::fabs( Gval[ie] ) ) ) continue;
            *os << "  GRADCHECK: dF[" << iGfun[ie] << "]/dX[" << jGvar[ie] << "] = " << Gval[ie]
                << "  FD: " << Gfd[ie] << std::endl;
          }
        }
        firstgrad = false;
        ++ngrad;

        // Assemble dense SLSQP gradients
        std::fill( Sg.begin(), Sg.end(), 0. );
        std::fill( Sa.begin(), Sa.end(), 0. );
        auto assemble = [&]( int const iF, int const jX, double const val ){
          if( iF == Orow ){
            Sg[jX] += Osgn * val;
            return;
          }
          for( auto const& j : Ctrndx[iF] )
            Sa[ j + la*jX ] += std::get<1>( Ctr[j] ) * val;
        };
        for( size_t ie=0; ie<Gval.size(); ie++ ) assemble( iGfun[ie], jGvar[ie], Gval[ie] );
        for( size_t ie=0; ie<Aval.size(); ie++ ) assemble( iAfun[ie], jAvar[ie], Aval[ie] );

        // Iteration display
        if( displevel > 1 ){
          double maxviol = 0.;
          for( int j=0; j<m; j++ )
            maxviol = std::max( maxviol, j < nEq? std::fabs( Sc[j] ): -Sc[j] );
          *os << std::setw(6) << ngrad-1 << std::scientific << std::setprecision(6)
              << std::setw(16) << ( Orow >= 0? Fval[Orow]: 0. ) << std::setw(16) << maxviol << std::endl;
        }
      }
    }
    catch(...){
      evalerr.record();
      mode = NLPSLV_SLSQP::EVALERROR;
      break;
    }

    // Time limit
    if( wallclock() > tMAX ){
      mode = NLPSLV_SLSQP::TIMELIMIT;
      break;
    }

    // SLSQP iteration
    slsqp_c_iterate( handle, Xval.data(), Xlow.data(), Xupp.data(), f, Sc.data(), Sg.data(), Sa.data(),
                     &accur, &iter, &mode, alphamin, alphamax, tolf, toldf, toldx, nnlsiter,
                     nnlsmeth, BASE_OPT::INF );
    if( mode != 1 && mode != -1 ) break;
  }

  stat = mode;
  if( m ) slsqp_c_multipliers( handle, Sy.data() );

  if( displevel > 0 )
    *os << "SLSQP: " << NLPSLV_SLSQP::status_message( stat ) << " (mode " << stat << ") after "
        << iter << " iterations" << std::endl;
}

inline
void
WORKER_SLSQP::finalize
( int const stat, int const ObjRow, double const ObjMul )
{
#ifdef CANON__NLPSLV_SLSQP_TRACE
  std::cout << "  WORKER_SLSQP::finalize\n";
#endif
  solution.stat = stat;
  solution.p    = Pval;
  solution.x    = Xval;

  size_t nX = Xvar.size();
  size_t nF = Fvar.size();
  solution.f.assign( nF, 0. );
  // The functions at the point returned. They may be undefined there -- SLSQP stops at a point where the model
  // throws, e.g. its starting point -- in which case the exception is recorded with those of the solve
  // (evalerr), not passed on, and the solution is left empty with the status of the solver, as when
  // Ipopt stops without a point
  try{
    if( nP )
      dag.eval( dwk, nF, Fvar.data(), solution.f.data(), nX, Xvar.data(), solution.x.data(),
                nP, Pvar.data(), solution.p.data() );
    else
      dag.eval( dwk, nF, Fvar.data(), solution.f.data(), nX, Xvar.data(), solution.x.data() );
  }
  catch(...){
    evalerr.record();
    solution.reset( stat );
    return;
  }

  // Function multipliers, in the convention dF[ObjRow] = ux + sum_i uf[i] dF[i]
  // SLSQP: d(Osgn*F[ObjRow]) = sum_j Sy[j] dc[j], with c[j] = sgn[j]*(F[iF[j]]-bnd[j])
  double const Osig = ( Osgn != 0.? Osgn: 1. );
  Fmul.assign( nF, 0. );
  for( size_t j=0; j<Ctr.size(); j++ ){
    if( std::isnan( Sy[j] ) ) continue;
    Fmul[ std::get<0>( Ctr[j] ) ] += Osig * std::get<1>( Ctr[j] ) * Sy[j];
  }
  if( ObjRow >= 0 ) Fmul[ObjRow] = ( Osgn != 0.? ObjMul: 0. );
  solution.uf = Fmul;

  // Variable multipliers, recovered from stationarity at the active bounds:
  // ux = - sum_i uf[i] dF[i] (objective row included, with uf[ObjRow] = ObjMul)
  Xmul.assign( nX, 0. );
  try{
    std::vector<double> F( solution.f );
    eval_derivatives( solution.x.data(), F.data() );
    std::vector<double> rL( nX, 0. );
    for( size_t ie=0; ie<Gval.size(); ie++ )
      rL[jGvar[ie]] -= Gval[ie] * Fmul[iGfun[ie]];
    for( size_t ie=0; ie<Aval.size(); ie++ )
      rL[jAvar[ie]] -= Aval[ie] * Fmul[iAfun[ie]];
    for( size_t i=0; i<nX; i++ ){
      bool const atlow = Xlow[i] > -BASE_OPT::INF && solution.x[i] - Xlow[i] <= bndtol * ( 1. + std::fabs( Xlow[i] ) );
      bool const atupp = Xupp[i] <  BASE_OPT::INF && Xupp[i] - solution.x[i] <= bndtol * ( 1. + std::fabs( Xupp[i] ) );
      if( atlow || atupp ) Xmul[i] = rL[i];
    }
  }
  catch(...){}
  solution.ux = Xmul;
}

inline
bool
WORKER_SLSQP::feasible
( double const CTRTOL, int const nP, int const nX, int const nF, int const ObjRow,
  int const nA )
{
  // No point: the model is undefined at the point that the solver returned (see finalize)
  if( solution.x.size() < (size_t)nX || ( nP && solution.p.size() < (size_t)nP ) ) return false;
  double maxinfeas = 0.;
  for( int i=0; i<nX; i++ ){
#ifdef CANON__NLPSLV_SLSQP_DEBUG
    std::cout << "X[" << i << "]: " << Xlow[i] << " <= " << solution.x[i] << " <= " << Xupp[i] << std::endl;
#endif
    maxinfeas = Xlow[i] - solution.x[i];
    if( maxinfeas > CTRTOL ) return false;
    maxinfeas = solution.x[i] - Xupp[i];
    if( maxinfeas > CTRTOL ) return false;
  }

  try{
    solution.f.assign( nF, 0. );
    eval_functions( solution.x.data(), solution.f.data() );
  }
  catch(...){
    return false;
  }
  for( int i=0; i<nF; i++ ){
    if( i == ObjRow ) continue;
#ifdef CANON__NLPSLV_SLSQP_DEBUG
    std::cout << "F[" << i << "]: " << Flow[i] << " <= " << solution.f[i] << " <= " << Fupp[i] << std::endl;
#endif
    maxinfeas = Flow[i] - solution.f[i];
    if( maxinfeas > CTRTOL ) return false;
    maxinfeas = solution.f[i] - Fupp[i];
    if( maxinfeas > CTRTOL ) return false;
  }

  return true;
}

inline
bool
NLPSLV_SLSQP::_set_gradient_rowwise
()
{
#ifdef CANON__NLPSLV_SLSQP_TRACE
  std::cout << "entering: _set_gradient_rowwise" << std::endl;
#endif

  // sparse linear function gradients
  _iAfun.clear(); _jAvar.clear(); _Avar.clear();
  for( auto const& iF : _Andx ){
    _cleanup_gradient();
    try{
      switch( options.GRADMETH ){
        default:
        case Options::FSYM: _Fgrad = _dag->SFAD( 1, &_Fvar[iF], _nX, _Xvar.data() ); break;
        case Options::BSYM: _Fgrad = _dag->SBAD( 1, &_Fvar[iF], _nX, _Xvar.data() ); break;
      }
    }
    catch(...){
      return false;
    }

    // Gather derivative expressions
    for( unsigned k=0; k<std::get<0>(_Fgrad); ++k ){
      _iAfun.push_back( iF );
      _jAvar.push_back( std::get<2>(_Fgrad)[k] );
      _Avar.push_back( std::get<3>(_Fgrad)[k] );
#ifdef CANON__NLPSLV_SLSQP_DEBUG
      std::cout << "  _Avar[" << _iAfun.back() << "," << _jAvar.back() << "] = " << _Avar.back() << std::endl;
#endif
    }
  }
  _nA = _Avar.size();

  // sparse nonlinear function gradients
  _iGfun.clear(); _jGvar.clear(); _Gvar.clear();
  for( auto const& iF : _Gndx ){
    _cleanup_gradient();
    try{
      switch( options.GRADMETH ){
        case Options::FSYM: _Fgrad = _dag->SFAD( 1, &_Fvar[iF], _nX, _Xvar.data() ); break;
        case Options::BSYM: _Fgrad = _dag->SBAD( 1, &_Fvar[iF], _nX, _Xvar.data() ); break;
        default: break;
      }
    }
    catch(...){
      return false;
    }

    // Gather derivative expressions
    for( unsigned k=0; k<std::get<0>(_Fgrad); ++k ){
      _iGfun.push_back( iF );
      _jGvar.push_back( std::get<2>(_Fgrad)[k] );
      _Gvar.push_back( std::get<3>(_Fgrad)[k] );
#ifdef CANON__NLPSLV_SLSQP_DEBUG
       std::cout << "  _Gvar[" << _iGfun.back() << "," << _jGvar.back() << "] = " << _Gvar.back() << std::endl;
#endif
    }

    // Gather derivative entries for numerical-gradient modes.  In symbolic
    // modes, the entries have already been gathered from _Fgrad above.
    switch( options.GRADMETH ){
      case Options::FAD:
      case Options::BAD:
      case Options::FD:
        for( size_t iX=0; iX<_nX; ++iX ){
          if( !_Fdep[iF].dep( _Xvar[iX].id().second ).first ) continue;
          _iGfun.push_back( iF );
          _jGvar.push_back( iX );
#ifdef CANON__NLPSLV_SLSQP_DEBUG
          std::cout << "  _Gvar[" << iF << "," << iX << "]" << std::endl;
#endif
        }
        break;

      case Options::FSYM:
      case Options::BSYM:
        break;

      default:
        return false;
    }
  }
  _nG = _jGvar.size();
  _cleanup_gradient();

#ifdef CANON__NLPSLV_SLSQP_TRACE
  std::cout << "exiting: _set_gradient_rowwise" << std::endl;
#endif
  return true;
}

inline
bool
NLPSLV_SLSQP::_set_gradient_batchwise
()
{
#ifdef CANON__NLPSLV_SLSQP_TRACE
  std::cout << "entering: _set_gradient_batchwise" << std::endl;
#endif

  // sparse linear function gradients
  _iAfun.clear(); _jAvar.clear(); _Avar.clear();
  _cleanup_gradient();
  try{
    switch( options.GRADMETH ){
      default:
      case Options::FSYM:
        _Fgrad = _dag->SFAD( _Andx, _Fvar.data(), _nX, _Xvar.data() );
        break;

      case Options::BSYM:
        _Fgrad = _dag->SBAD( _Andx, _Fvar.data(), _nX, _Xvar.data() );
        break;
    }
  }

  catch(...){
    return false;
  }

  auto const& [nA, rowA, colA, varA] = _Fgrad;
  _nA = nA;
  _iAfun.reserve( _nA );
  _jAvar.reserve( _nA );
  _Avar.reserve( _nA );
  for( size_t k = 0; k < _nA; ++k ){
    _iAfun.push_back( rowA[k] );
    _jAvar.push_back( colA[k] );
    _Avar.push_back( varA[k] );
  }

  // sparse nonlinear function gradients
  _iGfun.clear(); _jGvar.clear(); _Gvar.clear();
  _cleanup_gradient();
  try{
    switch( options.GRADMETH ){
      case Options::FAD:
      case Options::BAD:
      case Options::FD:
        for( auto const& iF : _Gndx ){
          for( size_t iX=0; iX<_nX; ++iX ){
            if( !_Fdep[iF].dep( _Xvar[iX].id().second ).first ) continue;
            _iGfun.push_back( iF );
            _jGvar.push_back( iX );
          }
        }
        _nG = _jGvar.size();
        return true;

      case Options::FSYM:
        _Fgrad = _dag->SFAD( _Gndx, _Fvar.data(), _nX, _Xvar.data() );
        break;

      case Options::BSYM:
        _Fgrad = _dag->SBAD( _Gndx, _Fvar.data(), _nX, _Xvar.data() );
        break;

      default:
        return false;
    }
  }

  catch(...){
    return false;
  }

  auto const& [nG, rowG, colG, varG] = _Fgrad;
  _nG = nG;
  _iGfun.reserve( _nG );
  _jGvar.reserve( _nG );
  _Gvar.reserve( _nG );
  for( size_t k = 0; k < _nG; ++k ){
    _iGfun.push_back( rowG[k] );
    _jGvar.push_back( colG[k] );
    _Gvar.push_back( varG[k] );
  }

  _cleanup_gradient();
#ifdef CANON__NLPSLV_SLSQP_TRACE
  std::cout << "exiting: _set_gradient_batchwise" << std::endl;
#endif
  return true;
}

inline
bool
NLPSLV_SLSQP::_add_gradient
( unsigned const ndxF )
{
  // sparse linear function gradients
  if( _Andx.find( ndxF ) != _Andx.end() ){
    _cleanup_gradient();
    switch( options.GRADMETH ){
      default:
      case Options::FSYM: _Fgrad = _dag->SFAD( 1, &_Fvar[ndxF], _nX, _Xvar.data() ); break;
      case Options::BSYM: _Fgrad = _dag->SBAD( 1, &_Fvar[ndxF], _nX, _Xvar.data() ); break;
    }

    // Gather derivative expressions
    for( unsigned k=0; k<std::get<0>(_Fgrad); ++k ){
      _iAfun.push_back( ndxF );
      _jAvar.push_back( std::get<2>(_Fgrad)[k] );
      _Avar.push_back( std::get<3>(_Fgrad)[k] );
    }
    _nA = _Avar.size();
    _cleanup_gradient();
    return true;
  }

  // sparse nonlinear function gradients
  else if( _Gndx.find( ndxF ) != _Gndx.end() ){
    _cleanup_gradient();
    switch( options.GRADMETH ){
      case Options::FSYM: _Fgrad = _dag->SFAD( 1, &_Fvar[ndxF], _nX, _Xvar.data() ); break;
      case Options::BSYM: _Fgrad = _dag->SBAD( 1, &_Fvar[ndxF], _nX, _Xvar.data() ); break;
      default: break;
    }
    // Gather derivative expressions
    for( unsigned k=0; k<std::get<0>(_Fgrad); ++k ){
      _iGfun.push_back( ndxF );
      _jGvar.push_back( std::get<2>(_Fgrad)[k] );
      _Gvar.push_back( std::get<3>(_Fgrad)[k] );
    }

    // Gather derivative entries
    switch( options.GRADMETH ){
      case Options::FAD:
      case Options::BAD:
      case Options::FD:
        for( size_t iX=0; iX<_nX; ++iX ){
          if( !_Fdep[ndxF].dep( _Xvar[iX].id().second ).first ) continue;
          _iGfun.push_back( ndxF );
          _jGvar.push_back( iX );
        }
        break;

      default:
        break;
    }
    _nG = _jGvar.size();
    _cleanup_gradient();
    return true;
  }

  return false;
}

inline
bool
NLPSLV_SLSQP::deep_copy_from
( NLPSLV_SLSQP const& src, FFGraph& dag )
{
  if( this == &src || !src._issetup ) return false;

  _cleanup_gradient();
  for( auto && th : _worker ) delete th;
  _worker.clear();

  BASE_NLP::set( src ); // shallow underlying copy
  options    = src.options;

  _dag = &dag;

  _nP        = src._nP;
  _Pdep      = src._Pdep;
  _Pvar.resize( _nP );
  if( _nP ) _dag->insert( src._dag, _nP, src._Pvar.data(), _Pvar.data() );

  _nX        = src._nX;
  _Xdep      = src._Xdep;
  _Xlow      = src._Xlow;
  _Xupp      = src._Xupp;
  _Xini      = src._Xini;
  _Xvar.resize( _nX );
  if( _nX ) _dag->insert( src._dag, _nX, src._Xvar.data(), _Xvar.data() );

  _nF        = src._nF;
  _Fdep      = src._Fdep;
  _Flow      = src._Flow;
  _Fupp      = src._Fupp;
  _Fvar.resize( _nF );
  if( _nF ) _dag->insert( src._dag, _nF, src._Fvar.data(), _Fvar.data() );

  _iStart    = src._iStart;
  _ObjDir    = src._ObjDir;
  _ObjRow    = src._ObjRow;
  _ObjMul    = src._ObjMul;

  _nA        = src._nA;
  _iAfun     = src._iAfun;
  _jAvar     = src._jAvar;
  _Andx      = src._Andx;
  _Avar.resize( _nA );
  if( _nA ) _dag->insert( src._dag, _nA, src._Avar.data(), _Avar.data() );

  _nG        = src._nG;
  _iGfun     = src._iGfun;
  _jGvar     = src._jGvar;
  _Gndx      = src._Gndx;
  _Gvar.resize( src._Gvar.size() );
  if( !_Gvar.empty() )
    _dag->insert( src._dag, _Gvar.size(), src._Gvar.data(), _Gvar.data() );

  _Fgrad = {0, nullptr, nullptr, nullptr};

  _recModel  = src._recModel;
  if( _recModel ){
    _recObjDir = src._recObjDir;
    _recObjRow = src._recObjRow;
    _recObjMul = src._recObjMul;

    _recnF     = src._recnF;
    _recFdep   = src._recFdep;
    _recFlow   = src._recFlow;
    _recFupp   = src._recFupp;
    _recFvar.resize( _recnF );
    if( _recnF )
      _dag->insert( src._dag, _recnF, src._recFvar.data(), _recFvar.data() );

    _recnA     = src._recnA;
    _reciAfun  = src._reciAfun;
    _recjAvar  = src._recjAvar;
    _recAndx   = src._recAndx;
    _recAvar.resize( src._recAvar.size() );
    if( src._recAvar.size() )
      _dag->insert( src._dag, src._recAvar.size(), src._recAvar.data(), _recAvar.data() );

    _recnG     = src._recnG;
    _reciGfun  = src._reciGfun;
    _recjGvar  = src._recjGvar;
    _recGndx   = src._recGndx;
    _recGvar.resize( src._recGvar.size() );
    if( src._recGvar.size() )
      _dag->insert( src._dag, src._recGvar.size(), src._recGvar.data(), _recGvar.data() );
  }

  _solution.reset();
  _issetup = true;
  return true;
}

inline
bool
NLPSLV_SLSQP::setup
( FFGraph* dag )
{
#ifdef CANON__NLPSLV_SLSQP_DEBUG
  std::cout << "DAG: " << BASE_NLP::_dag << std::endl;
  std::cout << "Pvar:";
  for( auto p : _par ) std::cout << " " << p;
  std::cout << std::endl;
#endif

  // parameters
  std::vector<FFVar> Pvar = _par;
  _nP = Pvar.size();

  // decision variables
  _Xlow = _varlb;
  _Xupp = _varub;
  _Xini = ModelReader::_varini;
  std::vector<FFVar> Xvar = _var;
  _nX = Xvar.size();

  // full set of nonlinear functions (cost, constraints & equations)
  std::vector<FFVar> Fvar; Fvar.reserve( std::get<0>(_ctr).size()+1 );
  _Flow.clear(); _Flow.reserve( std::get<0>(_ctr).size()+1 );
  _Fupp.clear(); _Fupp.reserve( std::get<0>(_ctr).size()+1 );

  int ndxF = 0;
  if( std::get<0>(_obj).size() ){   // First, cost function
    Fvar.push_back( std::get<1>(_obj)[0] );
    _ObjDir = (std::get<0>(_obj)[0]==BASE_OPT::MIN? -1: 1 );
    _ObjRow = ndxF;
    _ObjMul = -1.;
    _Flow.push_back( -BASE_OPT::INF );
    _Fupp.push_back(  BASE_OPT::INF );
  }
  else{
    _ObjDir = 0;
    _ObjRow = ndxF = -1;
    _ObjMul = 0.;
  }

  for( unsigned i=0; i<std::get<0>(_ctr).size(); i++ ){ // Then, regular constraints
    if( std::get<3>(_ctr)[i] ) continue; // ignore if redundant
    ++ndxF;
    Fvar.push_back( std::get<1>(_ctr)[i] );
    switch( std::get<0>(_ctr)[i] ){
      case BASE_OPT::EQ: _Flow.push_back( 0. );             _Fupp.push_back( 0. );            break;
      case BASE_OPT::LE: _Flow.push_back( -BASE_OPT::INF ); _Fupp.push_back( 0. );            break;
      case BASE_OPT::GE: _Flow.push_back( 0. );             _Fupp.push_back( BASE_OPT::INF ); break;
    }
  }

  _nF = Fvar.size();
#ifdef CANON__NLPSLV_SLSQP_CHECK
  assert( static_cast<int>(_nF) == ndxF+1 );
#endif

  // set local DAG
  if( dag ){
    _dag = dag;
    _Pvar.resize( _nP );
    _dag->insert( BASE_NLP::_dag, _nP, Pvar.data(), _Pvar.data() );
    _Xvar.resize( _nX );
    _dag->insert( BASE_NLP::_dag, _nX, Xvar.data(), _Xvar.data() );
    _Fvar.resize( _nF );
    _dag->insert( BASE_NLP::_dag, _nF, Fvar.data(), _Fvar.data() );
  }
  else{
    _dag = BASE_NLP::_dag;
    std::swap( Pvar, _Pvar );
    std::swap( Xvar, _Xvar );
    std::swap( Fvar, _Fvar );
  }

#ifdef CANON__NLPSLV_SLSQP_DEBUG
  std::cout << "_dag = " << _dag << std::endl;
  std::cout << "_nP = " << _nP << std::endl;
  std::cout << "_nX = " << _nX << std::endl;
  std::cout << "_nF = " << _nF << std::endl;
  _dag->output( _dag->subgraph( _nF, _Fvar.data() ) );
#endif

  // set dependencies
  if( _nP ) _Pdep.assign( _nP, 0. );
  else      _Pdep.clear();

  _Xdep.resize( _nX );
  for( size_t i=0; i<_nX; ++i )
    _Xdep[i].indep( _Xvar[i].id().second );

  _Fdep.resize( _nF ); // one per function: lazy objective/constraints insert and append to it
  _dag->eval( _nF, _Fvar.data(), _Fdep.data(), _nX, _Xvar.data(), _Xdep.data(), _nP, _Pvar.data(), _Pdep.data() );

  // set gradients
  _Andx.clear();
  _Gndx.clear();
  for( size_t i=0; i<_nF; ++i ){
    if( _Fdep[i].worst() > FFDep::L )
      _Gndx.insert( i );
    else
      _Andx.insert( i );
  }

  if( options.GRADBATCH ){
    if( !_set_gradient_batchwise() ) return false;
  }
  else{
    if( !_set_gradient_rowwise() )   return false;
  }

  _recModel = false;
  _issetup = true;
  return true;
}

inline
bool
NLPSLV_SLSQP::_record_model
()
{
  if( _recModel ) return false;

  _recObjDir = _ObjDir;
  _recObjRow = _ObjRow;
  _recObjMul = _ObjMul;
  _recFvar   = _Fvar;
  _recFdep   = _Fdep;
  _recFlow   = _Flow;
  _recFupp   = _Fupp;
  _recnF     = _nF;
  _recGndx   = _Gndx;
  _reciGfun  = _iGfun;
  _recjGvar  = _jGvar;
  _recGvar   = _Gvar;
  _recnG     = _nG;
  _reciAfun  = _iAfun;
  _recjAvar  = _jAvar;
  _recAvar   = _Avar;
  _recAndx   = _Andx;
  _recnA     = _nA;

  _recModel = true;
  return true;
}

inline
bool
NLPSLV_SLSQP::restore_model
()
{
  if( !_recModel ) return false;

  _ObjDir = _recObjDir;
  _ObjRow = _recObjRow;
  _ObjMul = _recObjMul;
  _Fvar.swap( _recFvar );
  _Fdep.swap( _recFdep );
  _Flow.swap( _recFlow );
  _Fupp.swap( _recFupp );
  _nF = _recnF;
  _Gndx.swap( _recGndx );
  _iGfun.swap( _reciGfun );
  _jGvar.swap( _recjGvar );
  _Gvar.swap( _recGvar );
  _nG = _recnG;
  _Andx.swap( _recAndx );
  _iAfun.swap( _reciAfun );
  _jAvar.swap( _recjAvar );
  _Avar.swap( _recAvar );
  _nA = _recnA;

  _recModel = false;
  return true;
}

inline
bool
NLPSLV_SLSQP::set_obj_lazy
( BASE_OPT::t_OBJ const& type, FFVar const& obj )
{
  if( !_issetup ) throw Exceptions( Exceptions::SETUP );

  // Keep track of original model
  _record_model();

  // Dependencies
  FFDep dep;
  _dag->eval( 1, &obj, &dep, _nX, _Xvar.data(), _Xdep.data(), _nP, _Pvar.data(), _Pdep.data() );

  // Change to new objective
  _ObjDir = (type==BASE_OPT::MIN? -1: 1 );
  if( _ObjRow < 0 ){
    _ObjRow = 0;
    _Fvar.insert( _Fvar.begin(), obj );
    _Fdep.insert( _Fdep.begin(), dep );
    _Flow.insert( _Flow.begin(), -BASE_OPT::INF );
    _Fupp.insert( _Fupp.begin(),  BASE_OPT::INF );
    // Shift the row indices of the existing functions
    std::set<unsigned> Andx, Gndx;
    for( auto const& i : _Andx ) Andx.insert( i+1 );
    for( auto const& i : _Gndx ) Gndx.insert( i+1 );
    _Andx.swap( Andx );
    _Gndx.swap( Gndx );
    for( auto& i : _iAfun ) ++i;
    for( auto& i : _iGfun ) ++i;
  }
  else{
    _Fvar[_ObjRow] = obj;
    _Fdep[_ObjRow] = dep;
    // Previous objective function was nonlinear
    if( _Gndx.erase( _ObjRow ) ){
      auto it_iGfun = _iGfun.begin();
      auto it_jGvar = _jGvar.begin();
      auto it_Gvar  = _Gvar.begin();
      for( ; it_iGfun != _iGfun.end(); ){
        if( *it_iGfun != _ObjRow ){
          ++it_iGfun;
          ++it_jGvar;
          if( !_Gvar.empty() ) ++it_Gvar;
          continue;
        }
        it_iGfun = _iGfun.erase( it_iGfun );
        it_jGvar = _jGvar.erase( it_jGvar );
        if( !_Gvar.empty() ) it_Gvar  = _Gvar.erase( it_Gvar );
        --_nG;
      }
    }
    // Previous objective function was linear
    else if( _Andx.erase( _ObjRow ) ){
      auto it_iAfun = _iAfun.begin();
      auto it_jAvar = _jAvar.begin();
      auto it_Avar  = _Avar.begin();
      for( ; it_iAfun != _iAfun.end(); ){
        if( *it_iAfun != _ObjRow ){
          ++it_iAfun;
          ++it_jAvar;
          ++it_Avar;
          continue;
        }
        it_iAfun = _iAfun.erase( it_iAfun );
        it_jAvar = _jAvar.erase( it_jAvar );
        it_Avar  = _Avar.erase( it_Avar );
        --_nA;
      }
    }
  }
  _ObjMul = -1.;
  if( _Fdep[_ObjRow].worst() > FFDep::L )
    _Gndx.insert( _ObjRow );
  else
    _Andx.insert( _ObjRow );
  _nF = _Fvar.size();

  // Update objective derivatives
  return _add_gradient( _ObjRow );
}

inline
bool
NLPSLV_SLSQP::add_ctr_lazy
( BASE_OPT::t_CTR const type, FFVar const& ctr )
{
  if( !_issetup ) throw Exceptions( Exceptions::SETUP );

  // Keep track of original model
  _record_model();

  // Dependencies
  FFDep dep;
  _dag->eval( 1, &ctr, &dep, _nX, _Xvar.data(), _Xdep.data(), _nP, _Pvar.data(), _Pdep.data() );

  // Append new constraint
  unsigned pos = _Fvar.size();
  _Fvar.push_back( ctr );
  _Fdep.push_back( dep );

  if( dep.worst() > FFDep::L )
    _Gndx.insert( pos );
  else
    _Andx.insert( pos );
  switch( type ){
    case BASE_OPT::EQ: _Flow.push_back( 0. );             _Fupp.push_back( 0. );            break;
    case BASE_OPT::LE: _Flow.push_back( -BASE_OPT::INF ); _Fupp.push_back( 0. );            break;
    case BASE_OPT::GE: _Flow.push_back( 0. );             _Fupp.push_back( BASE_OPT::INF ); break;
  }
  _nF = _Fvar.size();

  // Append new constraint derivatives
  return _add_gradient( pos );
}

inline
int
NLPSLV_SLSQP::_set_options
( WORKER_SLSQP* th )
{
  int error = 0;

  // Display
  if( !options.LOGFILE.empty() && options.DISPLEVEL > 0 ){
    if( !_logfile.is_open() ) _logfile.open( options.LOGFILE, std::ios_base::app );
    if( !_logfile.is_open() ) error++;
  }
  th->os        = ( _logfile.is_open()? static_cast<std::ostream*>( &_logfile ): &std::cout );
  th->displevel = options.DISPLEVEL;

  // SLSQP options
  th->acc       = options.OPTIMTOL > 0.? options.OPTIMTOL: 1e-7;
  th->maxiter   = options.MAXITER  > 0 ? options.MAXITER: 100;
  th->exactls   = options.GRADLSEARCH;
  th->alphamin  = options.LSALPHAMIN;
  th->alphamax  = options.LSALPHAMAX;
  if( !( 0. < th->alphamin && th->alphamin < th->alphamax && th->alphamax <= 1. ) ){
    th->alphamin = 0.1;
    th->alphamax = 1.0;
    error++;
  }
  th->tolf      = options.TOLF;
  th->toldf     = options.TOLDF;
  th->toldx     = options.TOLDX;
  th->nnlsiter  = options.QPMAXITER > 0? options.QPMAXITER: 0;
  th->nnlsmeth  = options.QPMETH;
  th->fdstep    = options.FDSTEP > 0.? options.FDSTEP: 1e-7;
  th->bndtol    = options.FEASTOL > 0.? options.FEASTOL: 1e-7;
  th->gradcheck = options.GRADCHECK;

#ifdef CANON__NLPSLV_SLSQP_CHECK
  assert( !error );
#endif
  return error;
}

inline
void
NLPSLV_SLSQP::_set_worker
( WORKER_SLSQP* th )
{
  th->Pvar.resize( _nP );
  th->Xvar.resize( _nX );
  th->Fvar.resize( _nF );
  th->Avar.resize( _Avar.size() );
  th->Gvar.resize( _Gvar.size() );
  th->dag.insert( _dag, _nP, _Pvar.data(), th->Pvar.data() );
  th->dag.insert( _dag, _nX, _Xvar.data(), th->Xvar.data() );
  th->dag.insert( _dag, _nF, _Fvar.data(), th->Fvar.data() );
  th->dag.insert( _dag, _Avar.size(), _Avar.data(), th->Avar.data() );
  th->dag.insert( _dag, _Gvar.size(), _Gvar.data(), th->Gvar.data() );
  th->op_F.clear();
  th->op_G.clear();
  th->iAfun = _iAfun;
  th->jAvar = _jAvar;
  th->Andx  = _Andx;
  th->iGfun = _iGfun;
  th->jGvar = _jGvar;
  th->Gndx  = _Gndx;
  th->Gmeth = options.GRADMETH;
  th->Xlow  = _Xlow;
  th->Xupp  = _Xupp;
  th->tMAX  = wallclock() + options.TIMELIMIT;
}

inline
void
NLPSLV_SLSQP::_resize_workers
( int const noth )
{
  while( (int)_worker.size() < noth )
    _worker.push_back( new WORKER_SLSQP );
  // a new solve: the record of the evaluations that threw starts again
  for( auto && th : _worker ) th->evalerr.reset();
}

template <typename T>
inline
int
NLPSLV_SLSQP::solve
( double const* Xini, T const* Xbnd, double const* Pval, bool const warm )
{
  if( !_issetup ) throw Exceptions( Exceptions::SETUP );

  std::vector<double> Xlow, Xupp;
  if( Xbnd ){
    Xlow.resize(_nX);
    Xupp.resize(_nX);
    for( size_t i=0; i<_nX; i++ ){
      Xlow[i] = Op<T>::l( Xbnd[i] );
      Xupp[i] = Op<T>::u( Xbnd[i] );
    }
  }
  return solve( Xini, Xlow.data(), Xupp.data(), Pval, warm );
}

inline
int
NLPSLV_SLSQP::solve
( double const* Xini, double const* Xlow, double const* Xupp, double const* Pval,
  bool const warm )
{
  if( !_issetup ) throw Exceptions( Exceptions::SETUP );

  // Set worker
  const int th = 0, noth = 1;
  _resize_workers( noth );
  _set_worker( _worker[th] );
  _set_options( _worker[th] );
  _worker[th]->update( _nF, _Flow.data(), _Fupp.data(), _nX, Xlow, Xupp, _nP, Pval, _ObjRow,
                       options.FEASPB? 0: _ObjDir, _nA );

  // Run NLP solver
  _iStart = ( warm? WARM: COLD );
  int stat;
  _worker[th]->initialize( _nF, _nX, !Xini && !_Xini.empty()? _Xini.data(): Xini, warm );
  _worker[th]->solve( stat, _nF, _nX );
  _worker[th]->finalize( stat, _ObjRow, _ObjMul );
  _solution = _worker[th]->solution;

  return stat;
}

#ifdef CANON__USE_SOBOL
template <typename T>
inline
int
NLPSLV_SLSQP::solve
( size_t const NSAM, T const* Xbnd, double const* Pval, bool const* logscal,
  bool const DISP )
{
  if( !_issetup ) throw Exceptions( Exceptions::SETUP );

  std::vector<double> Xlow(_nX), Xupp(_nX);
  for( size_t i=0; i<_nX; i++ ){
    Xlow[i] = Op<T>::l( Xbnd[i] );
    Xupp[i] = Op<T>::u( Xbnd[i] );
  }
  return solve( NSAM, Xlow.data(), Xupp.data(), Pval, logscal, DISP );
}

inline
int
NLPSLV_SLSQP::solve
( size_t const NSAM, double const* Xlow, double const* Xupp, double const* Pval,
  bool const* logscal, bool const DISP )
{
  if( !_issetup ) throw Exceptions( Exceptions::SETUP );

  // Set workers
  const size_t NOTHREADS = ( options.MAXTHREAD>0? options.MAXTHREAD: std::thread::hardware_concurrency() );
  _resize_workers( NOTHREADS );
  for( size_t th=0; th<NOTHREADS; th++ ){
    _set_options( _worker[th] );
    _set_worker( _worker[th] );
    _worker[th]->update( _nF, _Flow.data(), _Fupp.data(), _nX, Xlow, Xupp, _nP, Pval, _ObjRow,
                         options.FEASPB? 0: _ObjDir, _nA );
  }
  std::vector<std::thread> vth( NOTHREADS-1 ); // Main threads also solves some NLPs

  // Initialize multistart
  if( DISP ) std::cout << "\nMULTISTART: ";
  std::vector<int> feasible( NOTHREADS, false );
  std::vector<SOLUTION_OPT> solution( NOTHREADS );
  _iStart = COLD;
  _solution.reset();

  // Run NLP solver on auxiliary threads
  for( size_t th=1; th<NOTHREADS; th++ )
    vth[th-1] = std::thread( &NLPSLV_SLSQP::_mssolve, this, th, NOTHREADS, NSAM,
                             logscal, DISP, std::ref(feasible[th]), std::ref(solution[th]) );

  // Run NLP solver on main thread
  _mssolve( 0, NOTHREADS, NSAM, logscal, DISP, feasible[0], solution[0] );

  bool found = false;
  if( feasible[0] ){
    _solution = solution[0];
    found = true;
  }

  // Join all the threads to the main one
  for( size_t th=1; th<NOTHREADS; th++ ){
    vth[th-1].join();
    if( !feasible[th] ) continue;
    if( !found ){
      _solution = solution[th];
      found = true;
    }
    else if( options.FEASPB || !_ObjDir )
      continue;
    else if( _ObjDir == -1 && solution[th].f[_ObjRow] < _solution.f[_ObjRow] )
      _solution = solution[th];
    else if( _ObjDir == 1  && solution[th].f[_ObjRow] > _solution.f[_ObjRow] )
      _solution = solution[th];
  }

  if( DISP ) std::cout << std::endl;

  return _solution.stat;
}

inline
void
NLPSLV_SLSQP::_mssolve
( size_t const th, size_t const NOTHREADS, size_t const NSAM, bool const* logscal,
  bool const DISP, int& feasible, SOLUTION_OPT& solution )
{
  // Initialize multistart and seed at position th
  std::vector<double> vSAM(_nX), Xini(_nX);
  typedef boost::random::sobol_engine< boost::uint_least64_t, 64u > sobol64;
  typedef boost::variate_generator< sobol64, boost::uniform_01< double > > qrgen;
  sobol64 eng( _nX );
  qrgen gen( eng, boost::uniform_01<double>() );
  gen.engine().seed( th );

  // Run multistart
  int stat;
  for( size_t k=th; k<NSAM && wallclock()<_worker[th]->tMAX; k+=NOTHREADS ){

    // Sample variable domain
    for( size_t i=0; i<_nX; i++ ){
      vSAM[i] = gen();
      if( !logscal || !logscal[i] || _worker[th]->Xlow[i] <= 0. )
        Xini[i] = _worker[th]->Xlow[i] + ( _worker[th]->Xupp[i] - _worker[th]->Xlow[i] ) * vSAM[i];
      else
        Xini[i] = std::exp( std::log(_worker[th]->Xlow[i]) + ( std::log(_worker[th]->Xupp[i]) - std::log(_worker[th]->Xlow[i]) ) * vSAM[i] );
    }

    // Set initial point and run NLP solver
    _worker[th]->initialize( _nF, _nX, Xini.data(), false );
    _worker[th]->solve( stat, _nF, _nX );
    _worker[th]->finalize( stat, _ObjRow, _ObjMul );

    // Test for feasibility and improvement
    if( !_worker[th]->feasible( options.FEASTOL, _nP, _nX, _nF, _ObjRow, _nA ) ){
      if( DISP ) std::cout << "·";
    }
    // Solution point is feasible
    else{
      if( DISP ) std::cout << "*";
      if( options.FEASPB || !_ObjDir ){
        solution = _worker[th]->solution;
        feasible = true;
        break;
      }
      else if( !feasible ){
        solution = _worker[th]->solution;
        feasible = true;
      }
      else if( _ObjDir == -1 && _worker[th]->solution.f[_ObjRow] < solution.f[_ObjRow] ){
        solution = _worker[th]->solution;
      }
      else if( _ObjDir == 1  && _worker[th]->solution.f[_ObjRow] > solution.f[_ObjRow] ){
        solution = _worker[th]->solution;
      }
    }

    // Advance quasi-random counter
    gen.engine().discard( (NOTHREADS-1) * _nX );
  }
}
#endif

inline
bool
NLPSLV_SLSQP::is_feasible
( double const& CTRTOL, double const* x, double const* p )
{
  if( !x ) return false;
  if( !_issetup ) throw Exceptions( Exceptions::SETUP );

  // Variable bound check
  for( size_t i=0; i<_nX; i++ ){
    if( _Xlow[i] - x[i] > CTRTOL ) return false;
    if( x[i] - _Xupp[i] > CTRTOL ) return false;
  }

  // Evaluate full function vector directly — no worker needed
  std::vector<double> _f( _nF );
  try{
    if( _nP && p )
      _dag->eval( _nF, _Fvar.data(), _f.data(), _nX, _Xvar.data(), x, _nP, _Pvar.data(), p );
    else
      _dag->eval( _nF, _Fvar.data(), _f.data(), _nX, _Xvar.data(), x );
  }
  catch(...){ return false; }

  // Constraint bound check
  for( size_t i=0; i<_nF; i++ ){
    if( (int)i == _ObjRow ) continue;
    if( _Flow[i] - _f[i] > CTRTOL ) return false;
    if( _f[i] - _Fupp[i] > CTRTOL ) return false;
  }

  return true;
}

inline
bool
NLPSLV_SLSQP::is_feasible
( double const& CTRTOL )
{
  if( _solution.x.empty() ) return false;
  return is_feasible( CTRTOL, _solution.x.data(),
                      _nP && !_solution.p.empty()? _solution.p.data(): nullptr );
}

inline
bool
NLPSLV_SLSQP::is_stationary
( double const& GRADTOL, double const* x, double const* ux, double const* uf, double const* p )
{
  if( !x || !ux || !uf ) return false;
  if( !_issetup ) throw Exceptions( Exceptions::SETUP );

  // Evaluate nonlinear constraint derivatives directly — no worker needed
  std::vector<double> Gval( _nG );
  try{
    switch( options.GRADMETH ){
      case Options::BSYM:
      case Options::FSYM:
        if( _nP && p )
          _dag->eval( _nG, _Gvar.data(), Gval.data(), _nX, _Xvar.data(), x, _nP, _Pvar.data(), p );
        else
          _dag->eval( _nG, _Gvar.data(), Gval.data(), _nX, _Xvar.data(), x );
        break;
      case Options::FAD:
      case Options::FD:{
        std::vector<FADType<double>> FXval( _nX ), FFval( _nF );
        for( size_t iX=0; iX<_nX; ++iX ){ FXval[iX] = x[iX]; FXval[iX].diff( iX, _nX ); }
        if( _nP && p ){
          std::vector<FADType<double>> FPval( _nP );
          for( size_t iP=0; iP<_nP; ++iP ) FPval[iP] = p[iP];
          _dag->eval( _Gndx, _Fvar.data(), FFval.data(), _nX, _Xvar.data(), FXval.data(), _nP, _Pvar.data(), FPval.data() );
        }
        else
          _dag->eval( _Gndx, _Fvar.data(), FFval.data(), _nX, _Xvar.data(), FXval.data() );
        for( size_t ie=0; ie<_nG; ie++ )
          Gval[ie] = FFval[ _iGfun[ie] ].d( _jGvar[ie] );
        break;
      }
      case Options::BAD:{
        std::vector<BADType<double>> BXval( _nX ), BFval( _nF );
        for( size_t iX=0; iX<_nX; ++iX ) BXval[iX] = x[iX];
        std::vector<BADType<double>> Bwk;
        if( _nP && p ){
          std::vector<BADType<double>> BPval( _nP );
          for( size_t iP=0; iP<_nP; ++iP ) BPval[iP] = p[iP];
          _dag->eval( Bwk, _Gndx, _Fvar.data(), BFval.data(), _nX, _Xvar.data(), BXval.data(), _nP, _Pvar.data(), BPval.data() );
        }
        else
          _dag->eval( Bwk, _Gndx, _Fvar.data(), BFval.data(), _nX, _Xvar.data(), BXval.data() );
        Bwk.clear();
        for( auto const& iF : _Gndx ) BFval[iF].diff( iF, _nF );
        for( size_t ie=0; ie<_nG; ie++ )
          Gval[ie] = BXval[ _jGvar[ie] ].d( _iGfun[ie] );
        break;
      }
      default:
        throw Exceptions( Exceptions::INTERN );
    }
  }
  catch(...){ return false; }

  // Evaluate linear constraint derivatives (constant — stored as FFVar in _Avar,
  // but their values at any x are just the coefficients; evaluate at x to get them)
  std::vector<double> Aval( _nA, 0. );
  if( _nA ){
    try{
      if( _nP && p )
        _dag->eval( _nA, _Avar.data(), Aval.data(), _nX, _Xvar.data(), x, _nP, _Pvar.data(), p );
      else
        _dag->eval( _nA, _Avar.data(), Aval.data(), _nX, _Xvar.data(), x );
    }
    catch(...){ return false; }
  }

  // Lagrangian gradient: ux + Jg^T * uf
  std::vector<double> gradL( ux, ux+_nX );
  for( size_t ie=0; ie<_nG; ie++ )
    gradL[_jGvar[ie]] += Gval[ie] * uf[_iGfun[ie]];
  for( size_t ie=0; ie<_nA; ie++ )
    gradL[_jAvar[ie]] += Aval[ie] * uf[_iAfun[ie]];

  for( size_t i=0; i<_nX; i++ )
    if( std::fabs( gradL[i] ) > GRADTOL ) return false;
  return true;
}

inline
bool
NLPSLV_SLSQP::is_stationary
( double const& GRADTOL )
{
  if( _solution.x.empty() || _solution.ux.empty() || _solution.uf.empty() ) return false;
  return is_stationary( GRADTOL, _solution.x.data(), _solution.ux.data(), _solution.uf.data(),
                        _nP && !_solution.p.empty()? _solution.p.data(): nullptr );
}

inline
double
NLPSLV_SLSQP::cost_value
( double const* x, double const* p )
{
  if( !x ) return std::numeric_limits<double>::quiet_NaN();
  if( !_issetup ) throw Exceptions( Exceptions::SETUP );

  if( _ObjRow == -1 ) return std::numeric_limits<double>::quiet_NaN();

  // Evaluate cost function
  try{
    double obj;
    if( _nP && p )
      _dag->eval( 1, _Fvar.data()+_ObjRow, &obj, _nX, _Xvar.data(), x, _nP, _Pvar.data(), p );
    else
      _dag->eval( 1, _Fvar.data()+_ObjRow, &obj, _nX, _Xvar.data(), x );
    return obj;
  }
  catch(...){
    return std::numeric_limits<double>::quiet_NaN();
  }
}

inline
double
NLPSLV_SLSQP::cost_correction
( double const* x, double const* ux, double const* uf, double const* p )
{
  if( !x || !ux || !uf ) return 0.;
  if( !_issetup ) throw Exceptions( Exceptions::SETUP );

  // Variable bound correction terms
  double costcorr = 0.;
  for( size_t i=0; i<_nX; i++ ){
    costcorr += std::max( _Xlow[i] - x[i], 0. ) * ux[i];
    costcorr -= std::max( x[i] - _Xupp[i], 0. ) * ux[i];
  }

  // Evaluate full function vector directly — no worker needed
  std::vector<double> Fval( _nF );
  try{
    if( _nP && p )
      _dag->eval( _nF, _Fvar.data(), Fval.data(), _nX, _Xvar.data(), x, _nP, _Pvar.data(), p );
    else
      _dag->eval( _nF, _Fvar.data(), Fval.data(), _nX, _Xvar.data(), x );
  }
  catch(...){ return costcorr; }

  // Constraint bound correction terms
  for( size_t i=0; i<_nF; i++ ){
    if( (int)i == _ObjRow ) continue;
    costcorr += std::max( _Flow[i] - Fval[i], 0. ) * uf[i];
    costcorr -= std::max( Fval[i] - _Fupp[i], 0. ) * uf[i];
  }
  return costcorr;
}

inline
double
NLPSLV_SLSQP::cost_correction
()
{
  if( _solution.x.empty() || _solution.ux.empty() || _solution.uf.empty() ) return 0.;
  return cost_correction( _solution.x.data(), _solution.ux.data(), _solution.uf.data(),
                          _nP && !_solution.p.empty()? _solution.p.data(): nullptr );
}

} // end namescape mc

#endif
