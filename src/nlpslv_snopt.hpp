// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

/*!
\page page_NLPSLV_SNOPT Local (Continuous) Nonlinear Optimization interfacing SNOPT with MC++
\author Benoit Chachuat <tt>(b.chachuat@imperial.ac.uk)</tt>
\version 5
\date 2026

Consider a nonlinear optimization problem in the form:
\f{align*}
\mathcal{P}:\quad & \min_{x_1,\ldots,x_n}\ f(x_1,\ldots,x_n)\\
& {\rm s.t.}\ \ g_j(x_1,\ldots,x_n)\ \leq,=,\geq\ 0,\ \ j=1,\ldots,m\\
& \qquad x_i^L\leq x_i\leq x_i^U,\ \ i=1,\ldots,n\,,
\f}
where \f$f, g_1, \ldots, g_m\f$ are factorable, potentially nonlinear, real-valued functions; and \f$x_1, \ldots, x_n\f$ are continuous decision variables. The class mc::NLPSLV_SNOPT solves such NLP problems using the software package <A href="https://web.stanford.edu/group/SOL/snopt.htm">SNOPT</A>, which implements a a sparse sequential quadratic programming (SQP) algorithm with limited-memory quasi-Newton approximations to the Hessian of the Lagrangian. SNOPT requires the first-order derivatives and exploits the sparsity pattern of the objective and constraint functions in the NLP model. This information is generated using direct acyclic graphs (DAG) in <A href="https://projects.coin-or.org/MCpp">MC++</A>.

\section sec_NLPSLV_SNOPT_solve How to Solve an NLP Model using mc::NLPSLV_SNOPT?

Consider the following NLP:
\f{align*}
  \max_{\bf p}\ & p_1+p_2 \\
  \text{s.t.} \ & p_1\,p_2 \leq 4 \\
  & 0 \leq p_1 \leq 6\\
  & 0 \leq p_2 \leq 4\,.
\f}

Start by instantiating an mc::NLPSLV_SNOPT class object, which is defined in the header file <tt>nlpslv_snopt.hpp</tt>:

\code
  mc::NLPSLV_SNOPT NLP;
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

Possibly set options using the class member NLPSLV_SNOPT::options:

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

The optimization results can be retrieved or displayed as an instance of mc::SOLUTION_OPT using the method <a>NLPSLV_SNOPT::solution</a>:

\code
  std::cout << NLP.solution();
\endcode

producing the following display:

\verbatim
  STATUS: 1
  X[0]:  LEVEL =  6.000000e+00  MARGINAL =  8.888889e-01
  X[1]:  LEVEL =  6.666667e-01  MARGINAL =  0.000000e+00
  F[0]:  LEVEL =  6.666667e+00  MARGINAL =  0.000000e+00
  F[1]:  LEVEL =  8.881784e-16  MARGINAL =  1.666667e-01
\endverbatim
*/

#ifndef CANON__NLPSLV_SNOPT_HPP
#define CANON__NLPSLV_SNOPT_HPP

#include <stdexcept>
#include <cassert>
#include <thread>
#include <cmath>
#include <limits>
#include "snoptProblem.hpp"

#include "ffdep.hpp"
#include "ffexpr.hpp"

#include "base_nlp.hpp"
#include "reader.hpp"

#if defined( CANON__USE_SOBOL )
  #include <boost/random/sobol.hpp>
  #include <boost/random/uniform_01.hpp>
  #include <boost/random/variate_generator.hpp>
#endif

#define CANON__NLPSLV_SNOPT_CHECK
//#define CANON__NLPSLV_SNOPT_DEBUG
//#define CANON__NLPSLV_SNOPT_TRACE

namespace mc
{

class NLPSLV_SNOPT;

//! @brief C++ class for calling SNOPT on local threads
////////////////////////////////////////////////////////////////////////
//! mc::WORKER_SNOPT and mc::WORKER_BASE are C++ class for calling
//! SNOPT on local threads
////////////////////////////////////////////////////////////////////////
struct WORKER_BASE
{
  //! @brief Constructor
  WORKER_BASE
    ()
    : is_registered( false )
    {}

  //! @brief flag indicating whether the thread is registered
  bool is_registered;

  //! @brief thread-safe static pointer to SNOPT worker
  thread_local static WORKER_BASE* PTR_WORKER_SNOPT;

  //! @brief pure virtual callback function
  virtual void callback
    ( int *Status, int *neX, double *X, int *needF, int *neF, double *F,
      int *needG, int *neG, double *G, int *fdG )
    = 0;
};

inline thread_local WORKER_BASE* WORKER_BASE::PTR_WORKER_SNOPT = nullptr;
inline thread_local void (WORKER_BASE::*PTR_CBACK_SNOPT)( int*, int*, double*,
  int*, int*, double*, int*, int*, double*, int* ) = nullptr;

//! @brief Type of the callback registered for SNOPT
typedef void (WORKER_BASE::*CBACK_SNOPT)( int*, int*, double*, int*, int*, double*, int*, int*,
  double*, int* );

//! @brief Register a worker and its callback for the SNOPT solves on the current thread, and
//!        return the worker previously registered (nullptr if none): a solve may be nested in
//!        the callback of another one on the same thread, e.g. an NLP model with an operation
//!        mc::FFNLPSLV evaluated in its functions, so the registration is a stack whose previous
//!        top is restored by UNREG_CBACK_SNOPT
inline 
WORKER_BASE*
REG_CBACK_SNOPT
( WORKER_BASE*th, CBACK_SNOPT usr, CBACK_SNOPT& prevusr )
{
#ifdef CANON__NLPSLV_SNOPT_CHECK
  assert( th != nullptr && usr != nullptr && th != WORKER_BASE::PTR_WORKER_SNOPT );
#endif
  WORKER_BASE* prev = WORKER_BASE::PTR_WORKER_SNOPT;
  prevusr = PTR_CBACK_SNOPT;
  WORKER_BASE::PTR_WORKER_SNOPT = th;
  PTR_CBACK_SNOPT  = usr;
  return prev;
}

//! @brief Unregister the worker th registered last on the current thread, and restore the
//!        worker prev and its callback prevusr registered before it
inline
void
UNREG_CBACK_SNOPT
( WORKER_BASE*th, WORKER_BASE*prev, CBACK_SNOPT prevusr )
{
#ifdef CANON__NLPSLV_SNOPT_CHECK
  assert( WORKER_BASE::PTR_WORKER_SNOPT == th && PTR_CBACK_SNOPT != nullptr );
#endif
  WORKER_BASE::PTR_WORKER_SNOPT = prev;
  PTR_CBACK_SNOPT  = prevusr;
}

extern "C"
inline
void
WRP_CBACK_SNOPT
( int *Status, int *n, double *x, int *needF, int *neF, double *F, int *needG, int *neG,
  double *G, char *cu, int *lencu, int *iu, int *leniu, double *ru, int *lenru )
{
#ifdef CANON__NLPSLV_SNOPT_CHECK
  //std::cout << "PTR_WORKER_SNOPT: " << PTR_WORKER_SNOPT << "  PTR_CBACK_SNOPT: " << PTR_CBACK_SNOPT << std::endl;
  assert( WORKER_BASE::PTR_WORKER_SNOPT != nullptr && PTR_CBACK_SNOPT != nullptr);
#endif
  return (WORKER_BASE::PTR_WORKER_SNOPT->*PTR_CBACK_SNOPT)( Status, n, x, needF, neF, F, needG, neG, G, iu );
}

struct WORKER_SNOPT
: WORKER_BASE
{
  //! @brief Constructor
  WORKER_SNOPT
    ()
    : WORKER_BASE()
    {
      snOptA.initialize( "", 0, "", 0 );
    }

  //! @brief Destructor
  virtual ~WORKER_SNOPT
    ()
    {}

  //! @brief Function registering the worker on the current thread, on top of any worker
  //!        registered there by an enclosing solve
  void registration
    ()
    {
      if( is_registered ) return;
      prev_worker = REG_CBACK_SNOPT( this, &WORKER_BASE::callback, prev_cback );
      is_registered = true;
    }

  //! @brief Function unregistering the worker, and restoring the one of an enclosing solve
  void unregistration
    ()
    {
      if( !is_registered ) return;
      UNREG_CBACK_SNOPT( this, prev_worker, prev_cback );
      prev_worker = nullptr;
      prev_cback  = nullptr;
      is_registered = false;
    }

  //! @brief Registration of the worker for the scope of a solve, released on exit from the
  //!        scope, including by an exception
  struct Registration
  {
    WORKER_SNOPT* worker;
    explicit Registration( WORKER_SNOPT* w ): worker( w ) { worker->registration(); }
    ~Registration() { worker->unregistration(); }
    Registration( Registration const& ) = delete;
    Registration& operator=( Registration const& ) = delete;
  };

  //! @brief Worker registered on the thread before this one, by an enclosing solve
  WORKER_BASE* prev_worker = nullptr;
  //! @brief Callback registered on the thread before this one, by an enclosing solve
  CBACK_SNOPT prev_cback = nullptr;
  
  //! @brief SNOPTA class object
  snoptProblemA       snOptA;
  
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
  //! @brief vector of decision variable states
  std::vector<int>    Xstate;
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
  //! @brief vector of function states
  std::vector<int>    Fstate;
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

  //! @brief constant to be added to the objective rowF (_ObjRow) for printing purposes
  double              ObjAdd;

  //!@brief number of superbasic variables
  int                 nS;
  //!@brief sum of constraints that lie outside of their bounds by more than the 'minor feasibility tolerance' before the solution is unscaled
  int                 nInf;
  //!@brief sum of infeasibilities for the constraints that lie outside of their bounds by more than the 'minor feasibility tolerance' before the solution is unscaled
  double              sInf;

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
      int const nP, double const* P0, int const ObjRow, int const nA );
  
  //! @brief Function initializing NLP solution -- returns true if a warm start is possible
  //!        (states and multipliers of a previous solve of the same size), false otherwise
  bool initialize
    ( int const nF, int const nX, double const* Xini, bool const warm );
    
  //! @brief Function calling NLP solver
  void solve
    ( int& stat, int iStart, int nF, int nX, int ObjRow, int nA, int nG );

  //! @brief Function finalizing NLP solution -- with feas (feasibility problem: FEASPB or no
  //!        objective), the multipliers are those of a zero objective, i.e. zero
  void finalize
    ( int const stat, int const ObjRow, double const ObjMul, bool const feas=false );

  //! @brief User function evaluating nonlinear functions and gradients
  void callback
   ( int *Status, int *neX, double *X, int *needF, int *neF, double *F,
     int *needG, int *neG, double *G, int *fdG );

  //! @brief Function testing NLP solution feasibility
  bool feasible
    ( double const CTRTOL, int const nP, int const nX, int const nF, int const ObjRow,
      int const nA );

  //! @brief Function testing NLP solution stationarity
  bool stationary
    ( double const GRADTOL, int const nP, int const nX, int const nF, int const nA, int const nG );

  //! @brief Function computing NLP cost correction to compensate for infeasibility
  double correction
    ( int const nP, int const nX, int const nF, int const ObjRow, int const nA );
};

//! @brief C++ class for NLP solution using SNOPT and MC++
////////////////////////////////////////////////////////////////////////
//! mc::NLPSLV_SNOPT is a C++ class for solving NLP problems
//! using SNOPT and MC++
////////////////////////////////////////////////////////////////////////
class NLPSLV_SNOPT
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
     COLD=0,            //!< Crash procedure used
     WARM=2             //!< Warm start with _nS, _Xstate, _Fstate defining a valid starting point from previous call
  };

private:

  //! @brief vector of SNOPTA workers
  std::vector<WORKER_SNOPT*> _worker;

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
  //! @brief row to act as the objective function (0 for feasibility problem)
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
  //!@brief pointer to user array passed to snOptA
  int*  _iusr;

  //! @brief whether a record of the original model is available
  bool                _recModel;
  //! @brief direction of objective function (-1:minmize; 0:feasibility; 1:maximize)
  int                 _recObjDir;
  //! @brief row to act as the objective function (0 for feasibility problem)
  int                 _recObjRow;
  //! @brief multiplier associated to the objective
  double              _recObjMul;

  //! @brief number of functions (objective and constraints) in problem
  size_t              _recnF;
  //! @brief functions in DAG
  std::vector<FFVar>  _recFvar;
  //! @brief function dependencies
  std::vector<FFDep>  _recFdep;
  //! @brief function lower bounds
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

  //! @brief Flag for setup function
  bool                _issetup;

public:

  //! @brief Constructor
  NLPSLV_SNOPT()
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
      _recModel( false ),
      _solution( FAILURE ),
      _issetup( false )
    {
      _iusr = new int[1];
    }

  //! @brief Destructor
  virtual ~NLPSLV_SNOPT()
    {
      _cleanup_gradient();
      delete[] _iusr;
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
        OPTIMTOL    = 1e-5;
        MAXITER     = 200;
        GRADMETH    = FSYM;
        GRADBATCH   = true;
        GRADCHECK   = false;
        GRADLSEARCH = true;
        QPFEASTOL   = 1e-7;
        QPMAXITER   = 500;
        QPMETH      = CHOL;
        FCTPREC     = 0.;
        SCALING     = -1;
        DISPLEVEL   = 1;
        LOGFILE.clear();
        FEASPB      = false;
        TIMELIMIT   = 72e2;
        MAXTHREAD   = 1;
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
        QPFEASTOL    = options.QPFEASTOL;
        QPMAXITER    = options.QPMAXITER;
        QPMETH       = options.QPMETH;
        FCTPREC      = options.FCTPREC;
        SCALING      = options.SCALING;
        DISPLEVEL    = options.DISPLEVEL;
        LOGFILE      = options.LOGFILE;
        TIMELIMIT    = options.TIMELIMIT;
        FEASPB       = options.FEASPB;
        MAXTHREAD    = options.MAXTHREAD;
        return *this;
      }
    //! @brief Enumeration type for Hessian strategy
    enum QP_STRATEGY{
      CHOL=0,  //!< Cholesky QP solver
      CG,      //!< Conjugate-gradient QP solver 
      QN       //!< Quasi-Newton QP solver       
    };
    //! @brief Enumeration type for gradient strategy
    enum GRADIENT_STRATEGY{
      FSYM=0,	//!< Forward symbolic AD
      BSYM,	//!< Backward symbolic AD
      FAD,	//!< Forward numeric AD
      BAD,	//!< Backward numeric AD
      FD        //!< Finite differences
    };
    //! @brief Corresponds to "Major feasibility tolerance" in snOptA, which specifies how accurately the nonlinear constraints should be satisfied.
    double FEASTOL;
    //! @brief Corresponds to "Major optimality tolerance" in snOptA, which specifies the final accuracy of the dual variables.
    double OPTIMTOL;
   //! @brief Corresponds to "Major iterations limit" in snOptA, which is the maximum number of major iterations allowed. It is intended to guard againstan excessive number of linearizations of the constraints. If non-positive value given, both feasibility and optimality are checked.
    int MAXITER;
    //! @brief Corresponds to "Derivative option" in snOptA, which specifies whether nonlinear function gradients are known analytically (FSYM, BSYM), computed using automatic differentiation (FAD, BAD), or estimated using finite differences (FD).
    GRADIENT_STRATEGY GRADMETH;
    //! @brief Whether to setup gradients row-by-row (false) or batch-wise (true, default).
    bool GRADBATCH;
    //! @brief Corresponds to "Verify level" in snOptA, which enables finite-difference checks on the derivatives computed by the user-provided routines at the first point that satisfies all bounds and linear constraints.
    bool GRADCHECK;
    //! @brief Corresponds to "derivative linesearch" vs. "Nonderivative linesearch" in snOptA. A Derivative linesearch uses safeguarded cubic interpolation and requires both function and gradient values to compute estimates of the step. If some analytic derivatives are not provided, or a Nonderivative linesearch is specified, SNOPT employs a line search based upon safeguarded quadratic interpolation, which does not require gradient evaluations.
    bool GRADLSEARCH;
    //! @brief Corresponds to "Minor feasibility tolerance" in snOptA, which ensures that all linear constraints eventually satisfy their upper and lower bounds to within this tolerance.
    double QPFEASTOL;
   //! @brief Corresponds to "Minor iterations limit" in snOptA. If the number of minor iterations for the optimality phase of the QP subproblem exceeds this value, then all nonbasic QP variables that have not yet moved are frozen at their current values and the reduced QP is solved to optimality.
    int QPMAXITER;
    //! @brief Corresponds to "QPSolver" in snOptA, which specifies the method used to solve the QP subproblems: Cholesky QP solver (CHOL), conjugate-gradient QP solver (CG), quasi-Newton QP solver (QN).
    QP_STRATEGY QPMETH;
    //! @brief Corresponds to "Function precision" in snOptA, a measure of the relative accuracy with which the nonlinear functions can be computed. The default value is appropriate for simple analytic functions. In some cases the function values will be the result of extensive computation, possibly involving an iterative procedure that can provide rather few digits of precision at reasonable cost. Specifying an appropriate Function precision may lead to savings, by allowing the linesearch procedure to terminate when the difference between function values along the search direction becomes as small as the absolute error in the values.
    double FCTPREC;
    //! @brief Corresponds to "Scale option" in snOptA, which controls scaling of the variables and constraints: 0 = none, 1 = scale linear constraints/variables, 2 = additionally scale nonlinear variables using the initial Jacobian. A negative value leaves snOptA's own default in place.
    int SCALING;
    //! @brief Corresponds to "Summary file" in snOptA, which specifies whether (>0) or not (<=0) to generate the summary file.
    int DISPLEVEL;
    //! @brief Corresponds to "Print file" in snOptA, which specifies the file name for the "Summary file". Displays to screen if an empty string is passed (default).
    std::string LOGFILE;
    //! @brief Corresponds to "Feasible point" in snOptA, which specifies to “Ignore the objective function” while finding afeasible point for the linear and nonlinear constraints.
    bool FEASPB;
    //! @brief Maximum run-time (in seconds) - this is checked externally to snOptA based on the wall clock.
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
          return "NLPSLV_SNOPT::Exceptions  Incomplete setup before a solve";
        case PARAM:
          return "NLPSLV_SNOPT::Exceptions  Undefined parameter values";
        case INTERN:
        default:
          return "NLPSLV_SNOPT::Exceptions  Internal error";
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
    ( NLPSLV_SNOPT const& src, FFGraph& dag );

  //! @brief Change objective function of NLP model
  bool set_obj_lazy
    ( BASE_OPT::t_OBJ const& type, FFVar const& obj );

  //! @brief Append general constraint to NLP model
  bool add_ctr_lazy
    ( BASE_OPT::t_CTR const type, FFVar const& ctr );

  //! @brief Restore original NLP model
  bool restore_model
    ();

  //! @brief Solve NLP model -- return value is SNOPT status
  template <typename T>
  int solve
    ( double const* Xini, T const* Xbnd, double const* Pval=nullptr,
      bool const warm=false );

  //! @brief Solve NLP model -- return value is SNOPT status
  int solve
    ( double const* Xini=nullptr, double const* Xlow=nullptr, double const* Xupp=nullptr,
      double const* Pval=nullptr, bool const warm=false );

#ifdef CANON__USE_SOBOL
  //! @brief Solve NLP model using multistart search -- return value is SNOPT status
  template <typename T>
  int solve
    ( size_t const NSAM, T const* Xbnd, double const* Pval=nullptr,
      bool const* logscal=nullptr, bool const disp=false );

  //! @brief Solve NLP model using multistart search -- return value is SNOPT status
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
    ( double const& GRADTOL );//, const double NUMTOL=1e-8 );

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
      if     ( stat < 10 ) return SUCCESSFUL;
      else if( stat < 20 ) return INFEASIBLE;
      else if( stat < 30 ) return UNBOUNDED;
      else if( stat < 40 ) return INTERRUPTED;
      else if( stat < 50 ) return FAILURE;
      else if( stat < 70 ) return ABORTED;
      else if( stat < 80 ) return INTERRUPTED;
      else                 return ABORTED;
    }

protected:

  //! @brief Make a local copy of the original NLP model
  bool _record_model
    ();

  //! @brief set the solver options
  int _set_options
    ( WORKER_SNOPT* th );

  //! @brief set the worker internal variables
  void _set_worker
    ( WORKER_SNOPT* th );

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
  NLPSLV_SNOPT( NLPSLV_SNOPT const& ) = delete;
  NLPSLV_SNOPT& operator=( NLPSLV_SNOPT const& ) = delete;
};

inline
void
WORKER_SNOPT::update
( int const nF, double const* Fl, double const* Fu, int const nX, double const* Xl, double const* Xu,
  int const nP, double const* P0, int const ObjRow, int const nA )
{
#ifdef CANON__NLPSLV_SNOPT_TRACE
    std::cout << "  WORKER_SNOPT::update" << std::endl;
#endif

  // variable bounds
  if( Xl ) Xlow.assign( Xl, Xl+nX );
  if( Xu ) Xupp.assign( Xu, Xu+nX );
#ifdef CANON__NLPSLV_SNOPT_DEBUG
  for( int i=0; i<nX; i++ )
    std::cout << "  Xlow[" << i << "] = " << Xlow[i]
              << "  Xupp[" << i << "] = " << Xupp[i] << std::endl;
#endif

  // parameter values
  this->nP = nP;
  if( !Pvar.empty() && !P0 ) throw NLPSLV_SNOPT::Exceptions( NLPSLV_SNOPT::Exceptions::PARAM );
  if( P0 ) Pval.assign( P0, P0+nP );
#ifdef CANON__NLPSLV_SNOPT_DEBUG
  for( int i=0; !Pvar.empty() && P0 && i<nP; i++ )
    std::cout << "  Pval[" << i << "] = " << Pval[i] << std::endl;
#endif
 
  // linear constraint coefficients and bounds -- evaluated at x = 0 in local arrays, so
  // that Xval, Fval (and the states and multipliers) are kept for a warm start
  Aval.resize( nA );
  std::vector<double> X0( nX, 0. ), F0( nF, 0. );
#ifdef CANON__NLPSLV_SNOPT_DEBUG
  auto sgA = dag.subgraph( Avar );
  dag.output(sgA);
  std::vector<FFExpr> exA = FFExpr::subgraph( &dag, sgA );
  for( auto exAi : exA ) std::cout << exAi << std::endl;
#endif
  // Include variables Xvar in the below since external operations like DAGEXT may have such dependencies
  dag.eval( dwk, nA,   Avar.data(), Aval.data(), nX, Xvar.data(), X0.data(), nP, Pvar.data(), Pval.data() );
  dag.eval( dwk, Andx, Fvar.data(), F0.data(), nX, Xvar.data(), X0.data(), nP, Pvar.data(), Pval.data() );

  ObjAdd = ( ObjRow >= 0? F0[ObjRow]: 0. );

  Flow.assign( Fl, Fl+nF );
  Fupp.assign( Fu, Fu+nF );
  for( auto const& iF : Andx ){
    if( Flow[iF] > -1 ) Flow[iF] = -F0[iF];
    if( Fupp[iF] <  1 ) Fupp[iF] = -F0[iF];
  }
#ifdef CANON__NLPSLV_SNOPT_DEBUG
  for( int i=0; i<nF; i++ )
    std::cout << "  Flow[" << i << "] = " << Flow[i]
              << "  Fupp[" << i << "] = " << Fupp[i] << std::endl;
#endif
}

inline
bool
WORKER_SNOPT::initialize
( int const nF, int const nX, double const* Xini, bool const warm_ )
{
#ifdef CANON__NLPSLV_SNOPT_TRACE
    std::cout << "  WORKER_SNOPT::initialize  " << warm_ << std::endl;
#endif

  // a warm start reuses the point, states and multipliers of the previous solve,
  // which must be of the same size
  bool const warm = warm_
    && Xval.size() == (size_t)nX && Xstate.size() == (size_t)nX && Xmul.size() == (size_t)nX
    && Fval.size() == (size_t)nF && Fstate.size() == (size_t)nF && Fmul.size() == (size_t)nF;

  // initial starting point: Xini, else the previous point if a warm start was requested
  // (also when the states can no longer be used, after a change in the number of functions)
  if( Xini ) Xval.assign( Xini, Xini+nX );
  else if( !warm_ || Xval.size() != (size_t)nX ) Xval.assign( nX, 0. );
#ifdef CANON__NLPSLV_SNOPT_DEBUG
  for( int i=0; i<nX; i++ )
    std::cout << "  Xval[" << i << "] = " << Xval[i] << std::endl;
#endif

  // other basis arrays and initialization
  if( warm ) return true;

  Xstate.assign( nX, 0 );
  Xmul.assign( nX, 0. );

  Fstate.assign( nF, 0 );
  Fval.assign( nF, 0. );
  Fmul.assign( nF, 0. );
  return false;
}
    
inline
void
WORKER_SNOPT::solve
( int& stat, int iStart, int nF, int nX, int ObjRow, int nA, int nG )
{
#ifdef CANON__NLPSLV_SNOPT_TRACE
  std::cout << "  WORKER_SNOPT::solve\n";
#endif
  // Run NLP solver
  stat = snOptA.solve( iStart, nF, nX, ObjAdd, ObjRow, WRP_CBACK_SNOPT,
    iAfun.data(), jAvar.data(), Aval.data(), nA, iGfun.data(), jGvar.data(),
    nG, Xlow.data(), Xupp.data(), Flow.data(), Fupp.data(), Xval.data(),
    Xstate.data(), Xmul.data(), Fval.data(), Fstate.data(), Fmul.data(),
    nS, nInf, sInf );
}

inline
void
WORKER_SNOPT::finalize
( int const stat, int const ObjRow, double const ObjMul, bool const feas )
{
#ifdef CANON__NLPSLV_SNOPT_TRACE
  std::cout << "  WORKER_SNOPT::finalize\n";
#endif
  solution.stat = stat;
  solution.p    = Pval;
  solution.x    = Xval;
  solution.ux   = Xmul;

  size_t nX = Xvar.size();
  size_t nF = Fvar.size();
  //size_t nA = Aval.size();
  solution.f.assign( nF, 0. );
  // The functions at the point returned. They may be undefined there -- SNOPT stops at a point where the model
  // throws, e.g. its starting point -- in which case the exception is recorded with those of the solve
  // (evalerr), not passed on, and the solution is left empty with the status of the solver, as when
  // Ipopt stops without a point
  try{
    if( nP )
      //dag.eval( op_F, dwk, Gndx, Fvar.data(), solution.f.data(), nX, Xvar.data(), solution.x.data(),
      //          nP, Pvar.data(), solution.p.data() );
      dag.eval( dwk, nF, Fvar.data(), solution.f.data(), nX, Xvar.data(), solution.x.data(),
                nP, Pvar.data(), solution.p.data() );
    else
      //dag.eval( op_F, dwk, Gndx, Fvar.data(), solution.f.data(), nX, Xvar.data(), solution.x.data() );
      dag.eval( dwk, nF, Fvar.data(), solution.f.data(), nX, Xvar.data(), solution.x.data() );
  }
  catch(...){
    evalerr.record();
    solution.reset( stat );
    return;
  }
  //for( size_t iA=0; iA<nA; iA++ )
  //  solution.f[iAfun[iA]] += Aval[iA] * solution.x[jAvar[iA]];

  solution.uf   = Fmul;
  if( ObjRow >= 0 ) solution.uf[ObjRow] = ObjMul;

  // Feasibility problem (option "Feasible point"): SNOPT ignores the objective, and its
  // multipliers are not those of any objective; zero multipliers are those of the zero
  // objective at a feasible point
  if( feas ){
    solution.ux.assign( nX, 0. );
    solution.uf.assign( nF, 0. );
  }
}

inline
void
WORKER_SNOPT::callback
( int *Status, int *neX, double *X, int *needF, int *neF, double *F,
  int *needG, int *neG, double *G, int *fdG )
{
#ifdef CANON__NLPSLV_SNOPT_TRACE
    std::cout << "  WORKER_SNOPT::callback, DAG:" << &dag << std::endl;
#endif
  if( *Status > 1 ) return; // <- Could be set as on option?

  if( wallclock() > tMAX ){
    *Status = -2;
    return;
  }
  
#ifdef CANON__NLPSLV_SNOPT_DEBUG_CALLBACK
  for( int i=0; i<*neX; i++ ){
    if( std::fabs(X[i])<1e-7 ) continue;
    std::cout << "NLPSLV::X[" << i << "] = " << X[i] << std::endl;
  }
#endif

  try{
    // Needs nonlinear function values
    if( *needF > 0 ){
      if( nP ) dag.eval( op_F, dwk, Gndx, Fvar.data(), F, *neX, Xvar.data(), X, nP, Pvar.data(), Pval.data() );
      else     dag.eval( op_F, dwk, Gndx, Fvar.data(), F, *neX, Xvar.data(), X );
#ifdef CANON__NLPSLV_SNOPT_DEBUG_CALLBACK
      for( auto const& i : Gndx )
        std::cout << "NLPSLV::F[" << i << "] = " << F[i] << std::endl;
#endif
    }
    
    // Needs nonlinear function derivatives
    if( *needG > 0 && !*fdG ){

      switch( Gmeth ){
        // Compute forward numeric derivative
        case NLPSLV_SNOPT::Options::FAD:
          FXval.resize( *neX );
          // Initialize participating variables in FADType<double>
          for( int iX=0; iX<*neX; ++iX ){
            FXval[iX] = X[iX];
            FXval[iX].diff( iX, *neX );
          }
          FFval.resize( *neF );
          if( nP ){
            FPval.resize( nP );
            // Initialize parameters in FADType<double>
            for( size_t iP=0; iP<nP; ++iP ) FPval[iP] = Pval[iP];
            dag.eval( op_F, Fwk, Gndx, Fvar.data(), FFval.data(), *neX, Xvar.data(), FXval.data(), nP, Pvar.data(), FPval.data() );
          }
          else{
            dag.eval( op_F, Fwk, Gndx, Fvar.data(), FFval.data(), *neX, Xvar.data(), FXval.data() );
          }
          // Gather derivatives
          for( int ie=0; ie<*neG; ie++ ){
#ifdef CANON__NLPSLV_SNOPT_DEBUG_CALLBACK
            std::cout << "NLPSLV::G[" << iGfun[ie] << "," << jGvar[ie] << "] = " << FFval[ iGfun[ie]-1 ].d( jGvar[ie]-1 ) << std::endl;
#endif
            G[ie] = FFval[ iGfun[ie]-1 ].d( jGvar[ie]-1 ); // SNOPT alters jGvar and iGfun
          }
          break;

        // Compute backward numeric derivative
        case NLPSLV_SNOPT::Options::BAD:
          BXval.resize( *neX );
          // Initialize participating variables in BADType<double>
          for( int iX=0; iX<*neX; ++iX ) BXval[iX] = X[iX];
          BFval.resize( *neF );
          if( nP ){
            BPval.resize( nP );
            // Initialize parameters in BADType<double>
            for( size_t iP=0; iP<nP; ++iP ) BPval[iP] = Pval[iP];
            dag.eval( op_F, Bwk, Gndx, Fvar.data(), BFval.data(), *neX, Xvar.data(), BXval.data(), nP, Pvar.data(), BPval.data() );
          }
          else{
            dag.eval( op_F, Bwk, Gndx, Fvar.data(), BFval.data(), *neX, Xvar.data(), BXval.data() );
          }
          Bwk.clear();
          for( auto const& iF : Gndx )
            BFval[iF].diff( iF, *neF );
          // Gather derivatives
          for( int ie=0; ie<*neG; ie++ ){
#ifdef CANON__NLPSLV_SNOPT_DEBUG_CALLBACK
            std::cout << "NLPSLV::G[" << iGfun[ie] << "," << jGvar[ie] << "] = " << BXval[ jGvar[ie]-1 ].d( iGfun[ie]-1 ) << std::endl;
#endif
            G[ie] = BXval[ jGvar[ie]-1 ].d( iGfun[ie]-1 ); // SNOPT alters jGvar and iGfun
          }
          break;  

        // Compute symbolic derivative
        case NLPSLV_SNOPT::Options::FSYM:
        case NLPSLV_SNOPT::Options::BSYM:
          if( nP ) dag.eval( op_G, dwk, *neG, Gvar.data(), G, *neX, Xvar.data(), X, nP, Pvar.data(), Pval.data() );
          else     dag.eval( op_G, dwk, *neG, Gvar.data(), G, *neX, Xvar.data(), X );
#ifdef CANON__NLPSLV_SNOPT_DEBUG_CALLBACK
          for( int ie=0; ie<*neG; ie++ )
            std::cout << "NLPSLV::G[" << iGfun[ie] << "," << jGvar[ie] << "] = " << G[ie] << std::endl;
#endif
          break;

        // Let SnOpt use finite differences
        case NLPSLV_SNOPT::Options::FD:
          break;

        // Other derivative method - error
        default:
          throw NLPSLV_SNOPT::Exceptions( NLPSLV_SNOPT::Exceptions::INTERN );
      }
    }
  }
  catch(...){
    evalerr.record();
    *Status = -1;
  }
}

inline
bool
WORKER_SNOPT::feasible
( double const CTRTOL, int const nP, int const nX, int const nF, int const ObjRow,
  int const nA )
{
  // No point: the model is undefined at the point that the solver returned (see finalize)
  if( solution.x.size() < (size_t)nX || ( nP && solution.p.size() < (size_t)nP ) ) return false;
  double maxinfeas = 0.;
  for( int i=0; i<nX; i++ ){
#ifdef CANON__NLPSLV_SNOPT_DEBUG
    std::cout << "X[" << i << "]: " << Xlow[i] << " <= " << solution.x[i] << " <= " << Xupp[i] << std::endl;
#endif
    maxinfeas = Xlow[i] - solution.x[i];
    if( maxinfeas > CTRTOL ) return false;
    maxinfeas = solution.x[i] - Xupp[i];
    if( maxinfeas > CTRTOL ) return false;
  }

  try{
    solution.f.assign( nF, 0. );
    if( nP ) dag.eval( op_F, dwk, Gndx, Fvar.data(), solution.f.data(), nX, Xvar.data(), solution.x.data(),
                       nP, Pvar.data(), solution.p.data() );
    else     dag.eval( op_F, dwk, Gndx, Fvar.data(), solution.f.data(), nX, Xvar.data(), solution.x.data() );  
    for( int iA=0; iA<nA; iA++ )
      solution.f[iAfun[iA]] += Aval[iA] * solution.x[jAvar[iA]];
  }
  catch(...){
    return false;
  }
  for( int i=0; i<nF; i++ ){
    if( i == ObjRow ) continue;      
#ifdef CANON__NLPSLV_SNOPT_DEBUG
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
WORKER_SNOPT::stationary
( double const GRADTOL, int const nP, int const nX, int const nF, int const nA, int const nG )
{
  Gval.resize( nG );
  try{
    switch( Gmeth ){
      // Compute symbolic derivative
      case NLPSLV_SNOPT::Options::BSYM:
      case NLPSLV_SNOPT::Options::FSYM:
        if( nP ) dag.eval( op_G, dwk, nG, Gvar.data(), Gval.data(), nX, Xvar.data(), solution.x.data(),
                           nP, Pvar.data(), solution.p.data() );
        else     dag.eval( op_G, dwk, nG, Gvar.data(), Gval.data(), nX, Xvar.data(), solution.x.data() );  
#ifdef CANON__NLPSLV_SNOPT_DEBUG
        for( int ie=0; ie<nG; ie++ )
          std::cout << "  G[" << iGfun[ie] << "," << jGvar[ie] << "] = " << Gval[ie] << std::endl;
#endif
        break;
          
      // Compute forward numeric derivative
      case NLPSLV_SNOPT::Options::FAD:
        FXval.resize( nX );
        // Initialize participating variables in FADType<double>
        for( int iX=0; iX<nX; ++iX ){
          FXval[iX] = solution.x[iX];
          FXval[iX].diff( iX, nX );
        }
        FFval.resize( nF );
        if( nP ){
          FPval.resize( nP );
          // Initialize parameters in FADType<double>
          for( int iP=0; iP<nP; ++iP ) FPval[iP] = solution.p[iP];
          dag.eval( op_F, Fwk, Gndx, Fvar.data(), FFval.data(), nX, Xvar.data(), FXval.data(),
                    nP, Pvar.data(), FPval.data() );
        }
        else{
          dag.eval( op_F, Fwk, Gndx, Fvar.data(), FFval.data(), nX, Xvar.data(), FXval.data() );
        }

        // Gather derivatives
        for( int ie=0; ie<nG; ie++ ){
#ifdef CANON__NLPSLV_SNOPT_DEBUG
          std::cout << "  G[" << iGfun[ie] << "," << jGvar[ie] << "] = "
                    << FFval[ iGfun[ie] ].d( jGvar[ie] ) << std::endl;
#endif
          Gval[ie] = FFval[ iGfun[ie] ].d( jGvar[ie] );
        }
        break;

      // Compute backward numeric derivative
      case NLPSLV_SNOPT::Options::BAD:
        BXval.resize( nX );
        // Initialize participating variables in BADType<double>
        for( int iX=0; iX<nX; ++iX )
          BXval[iX] = solution.x[iX];
        BFval.resize( nF );
        if( nP ){
          BPval.resize( nP );
          // Initialize parameters in BADType<double>
          for( int iP=0; iP<nP; ++iP ) BPval[iP] = solution.p[iP];
          dag.eval( op_F, Bwk, Gndx, Fvar.data(), BFval.data(), nX, Xvar.data(), BXval.data(),
                    nP, Pvar.data(), BPval.data() );
        }
        else{
          dag.eval( op_F, Bwk, Gndx, Fvar.data(), BFval.data(), nX, Xvar.data(), BXval.data() );
        }
        Bwk.clear();
        for( auto const& iF : Gndx )
          BFval[iF].diff( iF, nF );
        // Gather derivatives
        for( int ie=0; ie<nG; ie++ ){
#ifdef CANON__NLPSLV_SNOPT_DEBUG
          std::cout << "  G[" << iGfun[ie] << "," << jGvar[ie] << "] = "
                    << BXval[ jGvar[ie] ].d( iGfun[ie] ) << std::endl;
#endif
          Gval[ie] = BXval[ jGvar[ie] ].d( iGfun[ie] );
        }
        break;

      // Other derivative method - error
      default:
        throw typename NLPSLV_SNOPT::Exceptions( NLPSLV_SNOPT::Exceptions::INTERN );
    }
  }
  catch(...){
    return false;
  }

  std::vector<double> gradL = solution.ux;
  for( int ie=0; ie<nG; ie++ )
    gradL[jGvar[ie]] += Gval[ie] * solution.uf[iGfun[ie]];
  for( int ie=0; ie<nA; ie++ )
    gradL[jAvar[ie]] += Aval[ie] * solution.uf[iAfun[ie]];
  for( int i=0; i<nX; i++ ){
#ifdef CANON__NLPSLV_SNOPT_DEBUG
    std::cout << "  gradL[" << i << "] : " << gradL[i] << " = 0" << std::endl;
#endif
    if( std::fabs( gradL[i] ) > GRADTOL ) return false;
  }
  return true;
}

inline
double
WORKER_SNOPT::correction
( int const nP, int const nX, int const nF, int const ObjRow, int const nA )
{
  double costcorr = 0.;
  for( int i=0; i<nX; i++ ){
#ifdef CANON__NLPSLV_SNOPT_DEBUG
    std::cout << "X[" << i << "]: " << Xlow[i] << " <= " << solution.x[i] << " <= " << Xupp[i] << std::endl;
#endif
    costcorr += std::max( Xlow[i] - solution.x[i], 0. ) * solution.ux[i];
    costcorr -= std::max( solution.x[i] - Xupp[i], 0. ) * solution.ux[i];
  }

  try{
    solution.f.assign( nF, 0. );
    if( nP ) dag.eval( op_F, dwk, Gndx, Fvar.data(), solution.f.data(), nX, Xvar.data(), solution.x.data(),
                       nP, Pvar.data(), solution.p.data() );
    else     dag.eval( op_F, dwk, Gndx, Fvar.data(), solution.f.data(), nX, Xvar.data(), solution.x.data() );  
    for( int iA=0; iA<nA; iA++ )
      solution.f[iAfun[iA]] += Aval[iA] * solution.x[jAvar[iA]];
  }
  catch(...){
    return costcorr;
  }
  for( int i=0; i<nF; i++ ){
    if( i == ObjRow ) continue;      
#ifdef CANON__NLPSLV_SNOPT_DEBUG
    std::cout << "F[" << i << "]: " << Flow[i] << " <= " << solution.f[i] << " <= " << Fupp[i] << std::endl;
#endif
    costcorr += std::max( Flow[i] - solution.f[i], 0. ) * solution.uf[i];
    costcorr -= std::max( solution.f[i] - Fupp[i], 0. ) * solution.uf[i];
  }

  return costcorr;
}

/*
inline
void
NLPSLV_SNOPT::_set_gradient
()
{
#ifdef CANON__NLPSLV_SNOPT_TRACE
  std::cout << "entering: _set_gradient" << std::endl;
#endif

  // sparse linear function gradients
  _iAfun.clear(); _jAvar.clear(); _Avar.clear(); 
  for( auto const& iF : _Andx ){
    _cleanup_gradient();
    switch( options.GRADMETH ){
      default:
      case Options::FSYM: _Fgrad = _dag->SFAD( 1, &_Fvar[iF], _nX, _Xvar.data() ); break;
      case Options::BSYM: _Fgrad = _dag->SBAD( 1, &_Fvar[iF], _nX, _Xvar.data() ); break;
    }

    // Gather derivative expressions
    for( unsigned k=0; k<std::get<0>(_Fgrad); ++k ){
      _iAfun.push_back( iF );
      _jAvar.push_back( std::get<2>(_Fgrad)[k] );
      _Avar.push_back( std::get<3>(_Fgrad)[k] );
#ifdef CANON__NLPSLV_SNOPT_DEBUG
      auto sgA = _dag->subgraph( 1, &_Avar.back() );
      std::vector<FFExpr> exA = FFExpr::subgraph( _dag, sgA ); 
      std::cout << "  _Avar[" << _iAfun.back() << "," << _jAvar.back() << "] = " << _Avar.back() << " = " << exA[0] << std::endl;
#endif
    }
  }
  _nA = _Avar.size();
#ifdef CANON__NLPSLV_SNOPT_DEBUG
  std::cout << "_dag = " << _dag << std::endl;
  std::cout << "_nA = " << _nA << std::endl;
  _dag->output( _dag->subgraph( _Avar ) );
  { int dum; std::cout << "ENTER <1> TO CONTINUE"; std::cin >> dum; }
#endif

  // sparse nonlinear function gradients
  _iGfun.clear(); _jGvar.clear(); _Gvar.clear(); 
  for( auto const& iF : _Gndx ){
    _cleanup_gradient();
    switch( options.GRADMETH ){
      case Options::FSYM: _Fgrad = _dag->SFAD( 1, &_Fvar[iF], _nX, _Xvar.data() ); break;
      case Options::BSYM: _Fgrad = _dag->SBAD( 1, &_Fvar[iF], _nX, _Xvar.data() ); break;
      default: break;
    }
    // Gather derivative expressions
    for( unsigned k=0; k<std::get<0>(_Fgrad); ++k ){
      _iGfun.push_back( iF );
      _jGvar.push_back( std::get<2>(_Fgrad)[k] );
      _Gvar.push_back( std::get<3>(_Fgrad)[k] );
#ifdef CANON__NLPSLV_SNOPT_DEBUG
       std::cout << "  _Gvar[" << _iGfun.back() << "," << _jGvar.back() << "] = " << _Gvar.back() << std::endl;
#endif
    }

    // Gather derivative entries
    switch( options.GRADMETH ){
      case Options::FAD:
      case Options::BAD:
      case Options::FD:
        for( size_t iX=0; iX<_nX; ++iX ){
          if( !_Fdep[iF].dep( _Xvar[iX].id().second ).first ) continue;
          _iGfun.push_back( iF );
          _jGvar.push_back( iX );
#ifdef CANON__NLPSLV_SNOPT_DEBUG
          std::cout << "  _Gvar[" << iF << "," << iX << "]" << std::endl;
#endif
        }
        break;
      default:
        break;
    }
  }
  _nG = _jGvar.size();
  _cleanup_gradient();

#ifdef CANON__NLPSLV_SNOPT_DEBUG
  std::cout << "_dag = " << _dag << std::endl;
  std::cout << "_nG = " << _nG << std::endl;
  _dag->output( _dag->subgraph( _Gvar ) );
  { int dum; std::cout << "ENTER <1> TO CONTINUE"; std::cin >> dum; }
#endif
#ifdef CANON__NLPSLV_SNOPT_TRACE
  std::cout << "exiting: _set_gradient" << std::endl;
#endif
}
*/

inline
bool
NLPSLV_SNOPT::_set_gradient_rowwise
()
{
#ifdef CANON__NLPSLV_SNOPT_TRACE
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
#ifdef CANON__NLPSLV_SNOPT_DEBUG
      auto sgA = _dag->subgraph( 1, &_Avar.back() );
      std::vector<FFExpr> exA = FFExpr::subgraph( _dag, sgA ); 
      std::cout << "  _Avar[" << _iAfun.back() << "," << _jAvar.back() << "] = " << _Avar.back() << " = " << exA[0] << std::endl;
#endif
    }
  }
  _nA = _Avar.size();
#ifdef CANON__NLPSLV_SNOPT_DEBUG
  std::cout << "_dag = " << _dag << std::endl;
  std::cout << "_nA = " << _nA << std::endl;
  _dag->output( _dag->subgraph( _Avar ) );
  { int dum; std::cout << "ENTER <1> TO CONTINUE"; std::cin >> dum; }
#endif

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
#ifdef CANON__NLPSLV_SNOPT_DEBUG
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
#ifdef CANON__NLPSLV_SNOPT_DEBUG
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

#ifdef CANON__NLPSLV_SNOPT_DEBUG
  std::cout << "_dag = " << _dag << std::endl;
  std::cout << "_nG = " << _nG << std::endl;
  _dag->output( _dag->subgraph( _Gvar ) );
  { int dum; std::cout << "ENTER <1> TO CONTINUE"; std::cin >> dum; }
#endif
#ifdef CANON__NLPSLV_SNOPT_TRACE
  std::cout << "exiting: _set_gradient" << std::endl;
#endif
  return true;
}

inline
bool
NLPSLV_SNOPT::_set_gradient_batchwise
()
{
#ifdef CANON__NLPSLV_SNOPT_TRACE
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
#ifdef CANON__NLPSLV_SNOPT_DEBUG
  std::cout << "_dag = " << _dag << std::endl;
  std::cout << "_nA = " << _nA << std::endl;
  auto sgA = _dag->subgraph( _Avar );
  std::vector<FFExpr> exA = FFExpr::subgraph( _dag, sgA );
  for( size_t k=0; k < _nA; ++k )
    std::cout << "  _Avar[" << _iAfun[k] << "," << _jAvar[k] << "] = " << _Avar[k] << " = " << exA[k] << std::endl;
  { int dum; std::cout << "ENTER <1> TO CONTINUE"; std::cin >> dum; }
#endif

  // sparse nonllinear function gradients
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
#ifdef CANON__NLPSLV_SNOPT_DEBUG
            std::cout << "  _Gvar[" << iF << "," << iX << "]" << std::endl;
#endif
          }
        }
        _nG = _jGvar.size();
#ifdef CANON__NLPSLV_SNOPT_DEBUG
        std::cout << "_dag = " << _dag << std::endl;
        std::cout << "_nG = " << _nG << std::endl;
        { int dum; std::cout << "ENTER <1> TO CONTINUE"; std::cin >> dum; }
#endif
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

#ifdef CANON__NLPSLV_SNOPT_DEBUG
  std::cout << "_nG = " << _nG << std::endl;
  auto sgG = _dag->subgraph( _Gvar );
  std::vector<FFExpr> exG = FFExpr::subgraph( _dag, sgG );
  for( size_t k=0; k < _nG; ++k )
    std::cout << "  _Gvar[" << _iGfun[k] << "," << _jGvar[k] << "] = " << _Gvar[k] << " = " << exG[k] << std::endl;
  { int dum; std::cout << "ENTER <1> TO CONTINUE"; std::cin >> dum; }
#endif

  _cleanup_gradient();
  return true;
}

inline
bool
NLPSLV_SNOPT::_add_gradient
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
#ifdef CANON__NLPSLV_SNOPT_DEBUG
      std::cout << "  _Avar[" << ndxF << "," << _jAvar.back() << "] = " << _Avar.back() << std::endl;
#endif
    }
    _nA = _Avar.size();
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
#ifdef CANON__NLPSLV_SNOPT_DEBUG
       std::cout << "  _Gvar[" << ndxF << "," << _jGvar.back() << "] = " << _Gvar.back() << std::endl;
#endif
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
#ifdef CANON__NLPSLV_SNOPT_DEBUG
          std::cout << "  _Gvar[" << ndxF << "," << iX << "]" << std::endl;
#endif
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
NLPSLV_SNOPT::deep_copy_from
( NLPSLV_SNOPT const& src, FFGraph& dag )
{
  if( this == &src || !src._issetup ) return false;

  _cleanup_gradient();
  for( auto && th : _worker ) delete th;
  _worker.clear();

  BASE_NLP::set( src ); // shallow underlying copy
  //this->ModelReader::_varini = src.ModelReader::_varini;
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
  if( _iusr && src._iusr ) _iusr[0] = src._iusr[0];

  _issetup = true;

  //std::cout << "NLPSLV_SNOPT::deep_copy_from::_dag = " << _dag << std::endl;
  return true;
}

inline
bool
NLPSLV_SNOPT::setup
( FFGraph* dag )
{
#ifdef CANON__NLPSLV_SNOPT_DEBUG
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
#ifdef CANON__NLPSLV_SNOPT_DEBUG
  assert( static_cast<int>(_nF) == ndxF+1 );
#endif

#ifdef CANON__NLPSLV_SNOPT_DEBUG
  auto sgF = _dag->subgraph( _nF, _Fvar.data() );
  std::vector<FFExpr> exF = FFExpr::subgraph( _dag, sgF ); 
  for( size_t i=0; i<_nF; ++i )
    std::cout << "F[" << i << "] = " << exF[i] << std::endl;
#endif

  // set local DAG
  //if( _dag && _owndag ) delete _dag;
  if( dag ){
    //_owndag = false;
    _dag = dag;
    _Pvar.resize( _nP );
    _dag->insert( BASE_NLP::_dag, _nP, Pvar.data(), _Pvar.data() );
    _Xvar.resize( _nX );
    _dag->insert( BASE_NLP::_dag, _nX, Xvar.data(), _Xvar.data() );
    _Fvar.resize( _nF );
    _dag->insert( BASE_NLP::_dag, _nF, Fvar.data(), _Fvar.data() );
  }
  else{
    //_dag = new FFGraph;
    //_owndag = true;
    _dag = BASE_NLP::_dag;
    std::swap( Pvar, _Pvar );
    std::swap( Xvar, _Xvar );
    std::swap( Fvar, _Fvar );
  }

#ifdef CANON__NLPSLV_SNOPT_DEBUG
  std::cout << "_dag = " << _dag << std::endl;
  std::cout << "_nP = " << _nP << std::endl;
  std::cout << "_nX = " << _nX << std::endl;
  std::cout << "_nF = " << _nF << std::endl;
  _dag->output( _dag->subgraph( _nF, _Fvar.data() ) );
  { int dum; std::cout << "ENTER <1> TO CONTINUE"; std::cin >> dum; }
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
  
  //std::cout << "NLPSLV_SNOPT::setup::_dag = " << _dag << std::endl;
  return true;
}

inline
bool
NLPSLV_SNOPT::_record_model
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
NLPSLV_SNOPT::restore_model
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
NLPSLV_SNOPT::set_obj_lazy
( BASE_OPT::t_OBJ const& type, FFVar const& obj )
{
  if( !_issetup ) throw Exceptions( Exceptions::SETUP );

  // Keep track of original model 
  //if( _recModel && _Fvar[_ObjRow] == obj
  // && (type == BASE_OPT::MIN? _ObjDir == -1: _ObjDir == 1) ) return false;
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
NLPSLV_SNOPT::add_ctr_lazy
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
NLPSLV_SNOPT::_set_options
( WORKER_SNOPT* th )
{
  th->snOptA.setProbName ( "CANON" );

  _iusr[0] = ( options.GRADMETH == Options::FD ? 1 : 0 );
  th->snOptA.setUserI( _iusr, 1 );

  int error = 0;

  // 1. Handle File Output (If a file name is actually provided)
  if ( !options.LOGFILE.empty() ) {
    th->snOptA.setPrintFile( options.LOGFILE.c_str(), 21 );
    if( th->snOptA.setIntParameter( "Print file", 21 ) ) error++;
  } else {
    // If no file is specified, suppress file output
    if( th->snOptA.setIntParameter( "Print file", 0 ) ) error++;
  }

  // 2. Handle Screen Output based on DISPLEVEL
  // Level 0: Silent
  // Level 1: Summary on screen
  // Level 2: Detailed Print on screen (Overrides file if LOGFILE is empty)
  if ( options.DISPLEVEL <= 0 ) {
    if( th->snOptA.setIntParameter( "Summary file", 0 ) ) error++;
    if( th->snOptA.setIntParameter( "Major print level", 0 ) ) error++;
    if( th->snOptA.setIntParameter( "Minor print level", 0 ) ) error++;
  } 
  else if ( options.DISPLEVEL == 1 ) {
    if( th->snOptA.setIntParameter( "Summary file", 6 ) ) error++; // 6 is stdout
    if( th->snOptA.setIntParameter( "Major print level", 1 ) ) error++;
  } 
  else { // DISPLEVEL >= 2
    if( th->snOptA.setIntParameter( "Summary file", 0 ) ) error++; // Turn off summary to avoid clutter
    if ( options.LOGFILE.empty() ) {
      // If no file was set, route the detailed Print File to the screen
      if( th->snOptA.setIntParameter( "Print file", 6 ) ) error++; 
    }
    // Crank up verbosity (prints Jacobian info, detailed optimality, etc.)
    if( th->snOptA.setIntParameter( "Major print level", 11 ) ) error++;
    if( th->snOptA.setIntParameter( "Minor print level", 1 ) ) error++;
  }
  
  // 3. Handle Rest of the Options
  if( th->snOptA.setIntParameter ( "Major Iterations limit",       options.MAXITER>0? options.MAXITER:0 )        ) error++;
  if( th->snOptA.setIntParameter ( "Minor Iterations limit",       options.QPMAXITER>0? options.QPMAXITER: 500)  ) error++;
  if( th->snOptA.setIntParameter ( "Verify level",                 options.GRADCHECK? 3: -1 )                    ) error++;
  if( th->snOptA.setRealParameter( "Major feasibility tolerance",  options.FEASTOL<0.?   0.: options.FEASTOL )   ) error++;
  if( th->snOptA.setRealParameter( "Major optimality tolerance",   options.OPTIMTOL<0.?  0.: options.OPTIMTOL )  ) error++;
  if( th->snOptA.setRealParameter( "Minor feasibility tolerance",  options.QPFEASTOL<0.? 0.: options.QPFEASTOL ) ) error++;
  if( th->snOptA.setRealParameter( "Infinite bound",               BASE_OPT::INF )                               ) error++;
  if( th->snOptA.setIntParameter ( "Iterations limit",             options.MAXITER*options.QPMAXITER>0?
                                                                   options.MAXITER*options.QPMAXITER: 10000 )    ) error++;

  if( options.FCTPREC > 0e0 )
    if( th->snOptA.setRealParameter( "Function precision",         options.FCTPREC )                             ) error++;

  if( options.SCALING >= 0 )
    if( th->snOptA.setIntParameter ( "Scale option",               options.SCALING )                             ) error++;

  switch( options.QPMETH ){
   case Options::CHOL: if( th->snOptA.setParameter( "QPSolver Cholesky" )         ) error++; break;
   case Options::CG:   if( th->snOptA.setParameter( "QPSolver CG" )               ) error++; break;
   case Options::QN:   if( th->snOptA.setParameter( "QPSolver QN" )               ) error++; break;
  }
 
  switch( options.GRADMETH ){
   case Options::FD:   if( th->snOptA.setIntParameter( "Derivative option", 0 )   ) error++; break;
   default:            if( th->snOptA.setIntParameter( "Derivative option", 1 )   ) error++; break;
  }
 
  if( options.GRADLSEARCH ){
    if( th->snOptA.setParameter( "Derivative linesearch" ) ) error++;
  }
  else{
    if( th->snOptA.setParameter( "Nonderivative linesearch" ) ) error++;
  }
 
  if( options.FEASPB || !_ObjDir ){
    if( th->snOptA.setParameter( "Feasible point" ) ) error++;
  }
  else if( _ObjDir == -1 ){
    if( th->snOptA.setParameter( "Minimize" ) )       error++;
  }
  else{
    if( th->snOptA.setParameter( "Maximize" ) )       error++;  
  }

#ifdef CANON__NLPSLV_SNOPT_CHECK
  assert( !error );
#endif
  return error;
}

inline
void
NLPSLV_SNOPT::_set_worker
( WORKER_SNOPT* th )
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
  th->op_F.clear(); //  = th->dag.subgraph( _Gndx, th->Fvar.data() );
  th->op_G.clear(); //  = th->dag.subgraph( _Gvar.size(), th->Gvar.data() );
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
NLPSLV_SNOPT::_resize_workers
( int const noth )
{
  while( (int)_worker.size() < noth )
    _worker.push_back( new WORKER_SNOPT );
  // a new solve: the record of the evaluations that threw starts again
  for( auto && th : _worker ) th->evalerr.reset();
}

template <typename T>
inline
int
NLPSLV_SNOPT::solve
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
NLPSLV_SNOPT::solve
( double const* Xini, double const* Xlow, double const* Xupp, double const* Pval,
  bool const warm )
{
  if( !_issetup ) throw Exceptions( Exceptions::SETUP );
/*
  std::vector<double> Fval(_nF);
  _dag->output( _dag->subgraph( _nF, _Fvar.data() ) );
  _dag->eval( _nF, _Fvar.data(), Fval.data(), _nX, _Xvar.data(), Xini ); 
  std::cout << "DAG evaluation at Xini:" << std::endl;
  for( auto const& val : Fval ) std::cout << val << std::endl;

  std::vector<double> Gval(_nG);
  _dag->output( _dag->subgraph( _nG, _Gvar.data() ) );
  _dag->eval( _nG, _Gvar.data(), Gval.data(), _nX, _Xvar.data(), Xini ); 
  std::cout << "DAG gradient evaluation at Xini:" << std::endl;
  for( auto const& val : Gval ) std::cout << val << std::endl;
  { int dum; std::cout << "Paused"; std::cin >> dum; }
*/
  // Set worker
  const int th = 0, noth = 1;
  _resize_workers( noth );
  _set_worker( _worker[th] );
  _set_options( _worker[th] );
  // With FEASPB, the objective is passed to SNOPT as a free row rather than as the
  // objective row, as for a model without objective: the problem is the same for SNOPT
  // ("Feasible point" ignores the objective), and the objective is evaluated at the solution
  int const ObjRow = ( options.FEASPB? -1: _ObjRow );
  _worker[th]->update( _nF, _Flow.data(), _Fupp.data(), _nX, Xlow, Xupp, _nP, Pval, ObjRow, _nA );

/*
  _worker[th]->dag.output( _worker[th]->dag.subgraph( _nF, _worker[th]->Fvar.data() ) );
  _worker[th]->dag.eval( _nF, _worker[th]->Fvar.data(), Fval.data(), _nX, _worker[th]->Xvar.data(), Xini ); 
  std::cout << "DAG evaluation at Xini:" << std::endl;
  for( auto const& val : Fval ) std::cout << val << std::endl;
  { int dum; std::cout << "Paused"; std::cin >> dum; }
*/    
  // Run NLP solver
  int stat;
  { // the worker is registered for this scope, on top of the worker of an enclosing solve if
    // any (an NLP model whose functions hold an operation mc::FFNLPSLV)
    WORKER_SNOPT::Registration const reg( _worker[th] );
    _iStart = ( _worker[th]->initialize( _nF, _nX, !Xini && !_Xini.empty()? _Xini.data(): Xini, warm )?
                WARM: COLD );
    _worker[th]->solve( stat, _iStart, _nF, _nX, ObjRow, _nA, _nG );
    _worker[th]->finalize( stat, _ObjRow, _ObjMul, options.FEASPB || !_ObjDir );
  }
  _solution = _worker[th]->solution;
 
  return stat;
}

#ifdef CANON__USE_SOBOL
template <typename T>
inline
int
NLPSLV_SNOPT::solve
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
NLPSLV_SNOPT::solve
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
    _worker[th]->update( _nF, _Flow.data(), _Fupp.data(), _nX, Xlow, Xupp, _nP, Pval,
                         options.FEASPB? -1: _ObjRow, _nA ); // as in solve

  }
  std::vector<std::thread> vth( NOTHREADS-1 ); // Main threads also solves some NLPs

  // Initialize multistart
  if( DISP ) std::cout << "\nMULTISTART: ";
  std::vector<int> feasible( NOTHREADS, false );
  std::vector<SOLUTION_OPT> solution( NOTHREADS );
  _iStart = COLD;
  _solution.reset();

  // Run NLP solver on auxiliary threads
  for( size_t th=1; th<NOTHREADS; th++ ){
    //_worker[th]->snOptA.setIntParameter ( "Summary file ", 6 );
    vth[th-1] = std::thread( &NLPSLV_SNOPT::_mssolve, this, th, NOTHREADS, NSAM,
                             logscal, DISP, std::ref(feasible[th]), std::ref(solution[th]) );
  }

  // Run NLP solver on main thread
  //_worker[0]->snOptA.setIntParameter ( "Summary file ", 6 );
  _mssolve( 0, NOTHREADS, NSAM, logscal, DISP, feasible[0], solution[0] ); 

  // Join all the threads to the main one -- all of them, before returning: destroying
  // a joinable std::thread calls std::terminate
  for( size_t th=1; th<NOTHREADS; th++ )
    vth[th-1].join();

  // Select the best feasible solution, or the first feasible one for a feasibility problem
  bool found = false;
  for( size_t th=0; th<NOTHREADS; th++ ){
    if( !feasible[th] ) continue;
    if( !found ){
      _solution = solution[th];
      found = true;
      if( options.FEASPB || !_ObjDir ) break;
    }
    else if( _ObjDir == -1 && solution[th].f[_ObjRow] < _solution.f[_ObjRow] ){
      _solution = solution[th];
    }
    else if( _ObjDir == 1  && solution[th].f[_ObjRow] > _solution.f[_ObjRow] ){
      _solution = solution[th];
    }
  }

  if( DISP ) std::cout << std::endl;

  return _solution.stat;
}

inline
void
NLPSLV_SNOPT::_mssolve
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
#ifdef CANON__NLPSLV_SNOPT_DEBUG
  std::cout << "Thread #" << th << std::endl;
#endif
  int stat;
  WORKER_SNOPT::Registration const reg( _worker[th] );
  for( size_t k=th; k<NSAM && wallclock()<_worker[th]->tMAX; k+=NOTHREADS ){
#ifdef CANON__NLPSLV_SNOPT_DEBUG
    std::cout << "**** k = " << k << std::endl;
#endif

    // Sample variable domain
    for( size_t i=0; i<_nX; i++ ){
      vSAM[i] = gen();
      if( !logscal || !logscal[i] || _worker[th]->Xlow[i] <= 0. )
        Xini[i] = _worker[th]->Xlow[i] + ( _worker[th]->Xupp[i] - _worker[th]->Xlow[i] ) * vSAM[i];
      else
        Xini[i] = std::exp( std::log(_worker[th]->Xlow[i]) + ( std::log(_worker[th]->Xupp[i]) - std::log(_worker[th]->Xlow[i]) ) * vSAM[i] );
        //Xini[i] = std::exp( Op<T>::l(Op<T>::log(Xbnd[i])) + Op<T>::diam(Op<T>::log(Xbnd[i])) * vSAM[i] );
#ifdef CANON__NLPSLV_SNOPT_DEBUG
      std::cout << "  " << Xini[i];
#endif
    }
#ifdef CANON__NLPSLV_SNOPT_DEBUG
    std::cout << std::endl;
#endif

    // Set initial point and run NLP solver
    _worker[th]->initialize( _nF, _nX, Xini.data(), false );
    _worker[th]->solve( stat, _iStart, _nF, _nX, options.FEASPB? -1: _ObjRow, _nA, _nG );
    _worker[th]->finalize( stat, _ObjRow, _ObjMul, options.FEASPB || !_ObjDir );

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
NLPSLV_SNOPT::is_feasible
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
NLPSLV_SNOPT::is_feasible
( double const& CTRTOL )
{
  if( _solution.x.empty() ) return false;
  return is_feasible( CTRTOL, _solution.x.data(),
                      _nP && !_solution.p.empty()? _solution.p.data(): nullptr );
}

inline
bool
NLPSLV_SNOPT::is_stationary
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
      case Options::FAD:{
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
      case Options::FD:{
        // Central differences with step eps^(1/3)(1+|x|), or one-sided inwards with step
        // eps^(1/2)(1+|x|) next to a bound, so the functions are evaluated within the bounds
        double const eps = std::numeric_limits<double>::epsilon();
        std::vector<double> xp( x, x+_nX ), Fa( _nF ), Fb( _nF );
        std::vector<std::vector<size_t>> col( _nX );
        for( size_t ie=0; ie<_nG; ie++ ) col[ _jGvar[ie] ].push_back( ie );
        auto F = [&]( std::vector<double>& Fx ){
          if( _nP && p ) _dag->eval( _nF, _Fvar.data(), Fx.data(), _nX, _Xvar.data(), xp.data(), _nP, _Pvar.data(), p );
          else           _dag->eval( _nF, _Fvar.data(), Fx.data(), _nX, _Xvar.data(), xp.data() );
        };
        for( size_t i=0; i<_nX; i++ ){
          if( col[i].empty() ) continue;
          double const hc = std::cbrt( eps ) * ( 1. + std::fabs( x[i] ) );
          double const hs = std::sqrt( eps ) * ( 1. + std::fabs( x[i] ) );
          double xa = x[i] + hc, xb = x[i] - hc;
          if( xa > _Xupp[i] || xb < _Xlow[i] ){
            if     ( x[i] + hs <= _Xupp[i] ){ xa = x[i] + hs; xb = x[i]; }
            else if( x[i] - hs >= _Xlow[i] ){ xa = x[i];      xb = x[i] - hs; }
          }
          xp[i] = xa; F( Fa );
          xp[i] = xb; F( Fb );
          xp[i] = x[i];
          for( auto ie : col[i] ) Gval[ie] = ( Fa[ _iGfun[ie] ] - Fb[ _iGfun[ie] ] ) / ( xa - xb );
        }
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
NLPSLV_SNOPT::is_stationary
( double const& GRADTOL )
{
  if( _solution.x.empty() || _solution.ux.empty() || _solution.uf.empty() ) return false;
  return is_stationary( GRADTOL, _solution.x.data(), _solution.ux.data(), _solution.uf.data(),
                        _nP && !_solution.p.empty()? _solution.p.data(): nullptr );
}

inline
double
NLPSLV_SNOPT::cost_value
( double const* x, double const* p )
{
  if( !x ) return std::numeric_limits<double>::quiet_NaN();;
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
NLPSLV_SNOPT::cost_correction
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
NLPSLV_SNOPT::cost_correction
()
{
  if( _solution.x.empty() || _solution.ux.empty() || _solution.uf.empty() ) return 0.;
  return cost_correction( _solution.x.data(), _solution.ux.data(), _solution.uf.data(),
                          _nP && !_solution.p.empty()? _solution.p.data(): nullptr );
}
} // end namescape mc

#endif
