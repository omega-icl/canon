// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

/*!
\page page_MINLPSLV Local Mixed-Integer Nonlinear Optimization
\author Benoit Chachuat <tt>(b.chachuat@imperial.ac.uk)</tt>
\version 5
\date 2026
 
Consider a mixed-integer nonlinear optimization problem (MINLP) in the form:
\f{align*}
\mathcal{P}:\quad & \min_{x_1,\ldots,x_n}\ f(x_1,\ldots,x_n)\\
& {\rm s.t.}\ \ g_j(x_1,\ldots,x_n)\ \leq,=,\geq\ 0,\ \ j=1,\ldots,m\\
& \qquad x_i^L\leq x_i\leq x_i^U,\ \ i=1,\ldots,n\\
& \qquad x_i \in \mathbb{Z},\ \ i\in I
\f}
where \f$f, g_1, \ldots, g_m\f$ are factorable, potentially nonlinear, real-valued functions; and
\f$x_i,\ i=1\ldots n\f$ are either continuous (\f$i\notin I\f$) or binary/integer (\f$i\in I\f$)
decision variables. The class mc::MINLPSLV solves such problems using one of two search strategies,
selected via the option mc::MINLPSLV::Options::SEARCHALG:
 
- <b>Outer-approximation (OA)</b> — the default strategy. Alternates between solving nonlinear
  programs (NLPs) and mixed-integer linear programs (MILPs) formed from successive linearisations
  of the nonlinear functions. Follows the baseline of DICOPT
  (<A href="https://doi.org/10.1080/10556788.2019.1641498">Bernal et al., 2020</A>), itself based on
  the algorithms of <A href="http://doi.org/10.1007/BF02592064">Duran & Grossmann (1986)</A>,
  <A href="http://doi.org/10.1007/BF01581153">Fletcher & Leyffer (1994)</A>, and
  <A href="http://doi.org/10.1007/s10107-008-0280-5">Bonami et al. (2008)</A>.
  Well-suited to convex MINLPs or problems where a good initial NLP relaxation is available.
 
- <b>Branch-and-bound (BB)</b> — a spatial branch-and-bound strategy implemented via
  mc::SBBSLV. At each node the continuous relaxation is solved as an NLP; branching is
  performed on integer variables until integrality and feasibility are achieved.
  Supports parallel node evaluation via mc::MINLPSLV::Options::SBBTHREADS worker threads.
  Better suited to non-convex MINLPs where the OA master problem provides weak bounds.
 
Both strategies rely on the same local NLP solver, the same constraint-propagation
pre-processor, and the same multistart heuristic for the initial NLP relaxation.

The local NLP solver and the MIP solver of the master problem are selected at run time, among
those compiled in, through the options of mc::NLPSLV and mc::MIPSLV (see \ref page_NLPSLV and
\ref page_MIPSLV):

\code
  MINLP.options.NLPSLV.SOLVER = mc::MINLPSLV<I>::NLP::IPOPT;    // or SNOPT, SLSQP
  MINLP.options.MIPSLV.SOLVER = mc::MINLPSLV<I>::MIP::GUROBI;   // or CPLEX, HIGHS
\endcode

The NLP solver is the one selected at mc::MINLPSLV::setup, and the MIP solver the one selected
at mc::MINLPSLV::optimize: changing the former needs a new call to mc::MINLPSLV::setup, the
latter does not. Selecting a solver that is not compiled in is refused before anything is
solved, with mc::NLPSLV::Exceptions (UNAVAILABLE) thrown by mc::MINLPSLV::setup or
mc::MIPSLV::Exceptions (UNAVAILABLE) thrown by mc::MINLPSLV::optimize. A solver is only needed
where it is used: no NLP solver for a mixed-integer linear model, no MIP solver for a
continuous model or for the branch-and-bound search. The NLP solver is set up for a linear model
too where it is compiled in and can take the model, since mc::MINLPSLV::is_feasible and the callers of
mc::MINLPSLV::local_solver test and evaluate points with it. The solver-specific options are set in
the same place, e.g. <tt>options.NLPSLV.IPOPT.LINMETH</tt> or
<tt>options.MIPSLV.GUROBI.NONCONVEX</tt>. The solver types are available as
mc::MINLPSLV::NLP and mc::MINLPSLV::MIP.
 
\section sec_MINLPSLV_model Setting up an MINLP Model
 
Consider the following MINLP:
\f{align*}
  \min_{x,y}\ & -6x-y \\
  \text{s.t.} \ & 0.3(x-8)^2+0.04(y-6)^4+0.1\frac{{\rm e}^{2x}}{y^4} \leq 56 \\
                & \frac{1}{x}+\frac{1}{y}-\sqrt{x}\sqrt{y}+4 \leq 0 \\
                & 2x-5y+1 \leq 0 \\
  & 1 \leq x \leq 20\\
  & 1 \leq y \leq 20,\ y\in\mathbb{Z}
\f}
 
Instantiate an mc::MINLPSLV object (defined in the header file <tt>minlpslv_parallel.hpp</tt>)
for an interval type <tt>I</tt>. The template parameter has no default: an interval type with
outward rounding should be used, such as those interfaced in <tt>mcprofil.hpp</tt>,
<tt>mcfilib.hpp</tt> or <tt>mcboost.hpp</tt>, since the round-off errors of mc::Interval can
invalidate the bounds computed on the variables and the relaxations.
 
\code
  mc::MINLPSLV<I> MINLP;
\endcode
 
Build the DAG and set the variables, objective, and constraints:
 
\code
  mc::FFGraph DAG;
  const unsigned NP = 2; mc::FFVar P[NP];
  for( unsigned i=0; i<NP; i++ ) P[i].set( &DAG );
 
  MINLP.set_dag( &DAG );
  MINLP.add_var( P[0], 1, 20, 0 );
  MINLP.add_var( P[1], 1, 20, 1 );
  MINLP.set_obj( mc::BASE_NLP::MIN, -6*P[0]-P[1] );
  MINLP.add_ctr( mc::BASE_NLP::LE, 0.3*pow(P[0]-8,2)+0.04*pow(P[1]-6,4)+0.1*exp(2*P[0])/pow(P[1],4)-56 );
  MINLP.add_ctr( mc::BASE_NLP::LE, 1/P[0]+1/P[1]-sqrt(P[0])*sqrt(P[1])+4 );
  MINLP.add_ctr( mc::BASE_NLP::LE, 2*P[0]-5*P[1]+1 );
\endcode
 
Then call mc::MINLPSLV::setup to build the internal data structures, and
mc::MINLPSLV::optimize to run the solver:
 
\code
  MINLP.setup();
  MINLP.optimize();
\endcode
 
The return value of mc::MINLPSLV::optimize is a member of the enumeration mc::MINLPSLV::STATUS.
The incumbent solution is an instance of <a>mc::SOLUTION_OPT</a> and can be retrieved with
mc::MINLPSLV::get_incumbent. A wall-clock breakdown is available from mc::MINLPSLV::Stats; it is
that of one solve, from which mc::MINLPSLV::Options::TIMELIMIT is counted: mc::MINLPSLV::optimize
starts it anew each time, keeping the time of the setup.
 
\section sec_MINLPSLV_oa Solving with the Outer-Approximation Algorithm (default)
 
Set relevant options before calling mc::MINLPSLV::optimize:
 
\code
  MINLP.options.SEARCHALG = mc::MINLPSLV<I>::Options::OA;   // default
  MINLP.options.LINMETH   = mc::MINLPSLV<I>::Options::CVX;  // direct linearisation (convex case)
  MINLP.options.CVATOL    = 1e-5;
  MINLP.options.CVRTOL    = 1e-5;
  MINLP.options.DISPLEVEL = 1;
\endcode
 
The iteration log printed at \c DISPLEVEL>=1 has the form:
 
\verbatim
#  ITERATION     INCUMBENT    BEST BOUND    TIME
        0  r  1.000000e+30 -5.698551e+01      0s
        1  f  1.000000e+30 -5.698551e+01      0s
        2  * -5.698117e+01 -5.698551e+01      0s
        3    -5.698117e+01 -5.698117e+01      0s
 
#  TERMINATION AFTER 3 ITERATIONS: 0.029739 SEC
#  INCUMBENT VALUE: -5.698117e+01
#  INCUMBENT POINT:  7.663529e+00  1.100000e+01
\endverbatim
 
Column key: iteration index; status flag (<tt>*</tt> new incumbent, <tt>r</tt> root-node
relaxation used, <tt>f</tt> feasibility pump active, <tt>i</tt> NLP infeasible at current
integer fixing); current incumbent value; best lower bound (MIP objective); elapsed wall time.
 
\section sec_MINLPSLV_bb Solving with the Branch-and-Bound Algorithm
 
\code
  MINLP.options.SEARCHALG  = mc::MINLPSLV<I>::Options::BB;
  MINLP.options.SBBTHREADS = 2;    // enable parallel node evaluation with 2 threads
  MINLP.options.CVATOL     = 1e-5;
  MINLP.options.CVRTOL     = 1e-5;
  MINLP.options.DISPLEVEL  = 1;
\endcode
 
The node log printed at \c DISPLEVEL>=1 (via mc::SBBSLV) has the form:
 
\verbatim
    INDEX    STACK          PRIMAL            DUAL   PARENT             LBD             UBD          ACTION   WALLTIME
 
        1        1  1.000000e+30 -5.698551e+01        0  -5.698551e+01   1.000000e+30  BRANCH1       0.01s
        2        2  1.000000e+30 -5.698551e+01        1  -5.698117e+01  -5.698117e+01  BRANCH1       0.02s
        3        2 -5.698117e+01 -5.698551e+01        1      INFEASIBLE        SKIPPED  FATHOM        0.02s
        4        1 -5.698117e+01 -5.698117e+01        2      INFEASIBLE        SKIPPED  FATHOM        0.03s
        4        0 -5.698117e+01 -5.698117e+01        0                                   END        0.03s
 
#  NORMAL TERMINATION: 0.031 SEC
#  INCUMBENT VALUE:  -5.698117e+01
#  INCUMBENT POINT:   7.663529e+00  1.100000e+01
#  INCUMBENT FOUND AT NODE: 2
#  TOTAL NUMBER OF NODES:   4
#  MAXIMUM NODES IN STACK:  2
\endverbatim

The return value of mc::MINLPSLV::optimize is per the enumeration mc::MINLPSLV::STATUS. The incumbent solution may be retrieved as an instance of <a>mc::SOLUTION_OPT</a> using the method <a>mc::MINLPSLV::incumbent</a>. A computational breakdown may be obtained from the internal class <a>mc::MINLPSLV::Stats</a>.
*/

//TO DO:
// [done] Allow pure integer problems - change NLP solve to simple feasibility test
// [done] Allow tailored rounding procedure for integer variables at root node
// [done] Improve setup of feasibility lazy objective in NLP subproblem - define constants in DAG
// [done] Test class with DAG externals, e.g. log det objective in MBDOE
// - Add option to disable feasibility pump after root note
// - Add option for second-order information and MIQP master solve 

#ifndef CANON__MINLPSLV_HPP
#define CANON__MINLPSLV_HPP

#include <chrono>

#include "interval.hpp"
#include "ffdep.hpp"
#include "base_nlp.hpp"
#include "sbbslv.hpp"

// NLP and MIP solvers selected at run time among those compiled in. These are included ahead of
// reader.hpp, mipslv.hpp first: with the AMPL interface enabled (CANON__WITH_AMPL), reader.hpp
// includes the AMPL solver library header asl.h, which defines many short macros (nlc, objtype,
// Sizeof, ...) that break the headers of the solver libraries if these come after it.
// nlpslv.hpp includes reader.hpp itself, after the headers of the NLP solver libraries
#include "mipslv.hpp"
#include "nlpslv.hpp"

#include "reader.hpp"

namespace mc
{

//! @brief C++ class for local optimization of MINLP using outer-approximation
////////////////////////////////////////////////////////////////////////
//! mc::MINLPSLV is a C++ class for local optimization of MINLP using
//! outer-approximation. Linearizations of the nonlinear objective or
//! constraints are generated using MC++. Further details can be found
//! at: \ref page_MINLPSLV
////////////////////////////////////////////////////////////////////////
template< typename T >
class MINLPSLV
: protected virtual  ModelReader,
  protected          SBBSLV<T>,
  public virtual     BASE_NLP
{
public:

  //! @brief Local NLP solver, selected at run time through options.NLPSLV.SOLVER
  typedef mc::NLPSLV    NLP;
  //! @brief MIP solver of the master problem, selected at run time through options.MIPSLV.SOLVER
  typedef mc::MIPSLV<T> MIP;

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

  using BASE_NLP::set;
  using BASE_NLP::set_obj;
  using BASE_NLP::add_ctr;
  using BASE_NLP::reset_ctr;

  typedef void (*ROUND)( unsigned const, unsigned const*, double* );

protected:

  using BASE_NLP::_var;
  using BASE_NLP::_vartyp;
  using BASE_NLP::_varlb;
  using BASE_NLP::_varub;
  using BASE_NLP::_par;
  using BASE_NLP::_obj;
  using BASE_NLP::_ctr;

public:

  //! @brief MINLP solution status
  enum STATUS{
     SUCCESSFUL=0,      //!< MINLP solution found (possibly suboptimal for nonconvex MINLP)
     INFEASIBLE,        //!< MINLP appears to be infeasible (nonconvex MINLP could still be feasible)
     UNBOUNDED,         //!< MIP subproblem returns an unbounded solution
     INTERRUPTED,       //!< MINLP algorithm was interrupted prior to convergence
     FAILURE,           //!< MINLP algorithm encountered numerical difficulties
     ABORTED            //!< MINLP algorithm aborted after critical error
  };

  //! @brief MINLPSLV options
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
        SEARCHALG        = OA;
        LINMETH          = PENAL;
        FEASPUMP         = true;
        CORRINC          = true;
        ROOTCUT          = true;
        //INCCUT         = true;
        FEASTOL          = 1e-5;
        CVATOL           = 1e-3;
        CVRTOL           = 1e-3;
        MAXITER          = 20;
        CPMAX            = 10;
        CPTHRES          = 0.;
        PENSOFT          = 1e3;
        MSLOC            = 8;
        TIMELIMIT        = 6e2;
        DISPLEVEL        = 1;
        SBBTHREADS       = 1;
        SBBLAZYPRUNE     = true;
        SBBDISPFREQ      = 0.;
        NLPSLV.reset();
        POLIMG.reset();
        MIPSLV.reset();
        NLPSLV.DISPLEVEL = MIPSLV.DISPLEVEL = 0;
        NLPSLV.TIMELIMIT = MIPSLV.TIMELIMIT = TIMELIMIT;
        NLPSLV.GRADMETH  = NLP::Options::FSYM;
      }
    //! @brief Assignment operator
    Options& operator= ( Options const& options ){
        SEARCHALG     = options.SEARCHALG;
        LINMETH       = options.LINMETH;
        FEASPUMP      = options.FEASPUMP;
        CORRINC       = options.CORRINC;
        //INCCUT      = options.INCCUT;
        ROOTCUT       = options.ROOTCUT;
        FEASTOL       = options.FEASTOL;
        CVATOL        = options.CVATOL;
        CVRTOL        = options.CVRTOL;
        MAXITER       = options.MAXITER;
        CPMAX         = options.CPMAX;
        CPTHRES       = options.CPTHRES;
        PENSOFT       = options.PENSOFT;
        MSLOC         = options.MSLOC;
        TIMELIMIT     = options.TIMELIMIT;
        DISPLEVEL     = options.DISPLEVEL;
        SBBTHREADS    = options.SBBTHREADS;
        SBBLAZYPRUNE  = options.SBBLAZYPRUNE;
        SBBDISPFREQ   = options.SBBDISPFREQ;
        NLPSLV        = options.NLPSLV;
        POLIMG        = options.POLIMG;
        MIPSLV        = options.MIPSLV;
        return *this ;
      }

    //! @brief Global search strategy
    enum ALGORITHM{
      OA=0,	//!< Outer-approximation (OA) algorithm
      BB	//!< Branch-and-bound (BB) algorithm
    };

    //! @brief Linearization method in OA algorithm
    enum LINEARIZATION{
      CVX=0,   //!< Direct linearization of cost and constraints at NLP solution point (assumes convexity)
      PENAL    //!< Softening and relaxation of constraints in MIP subproblem (does not assume convexity)
    };

    //! @brief Search algorithm
    int SEARCHALG;
    //! @brief Linearization method
    int LINMETH;
    //! @brief Whether or not to apply feasibility pump strategy in OA algorithm
    bool FEASPUMP;
    //! @brief Correct the incumbent for feasibility using KKT multipliers
    bool CORRINC;
    //! @brief Whether or not to add incumbent cut in master and feasibility OA subproblems
    //bool INCCUT;
    //! @brief Whether or not to add cut from root-node relaxation in master problem
    bool ROOTCUT;
    //! @brief Feasibility tolerance 
    double FEASTOL;
    //! @brief Convergence absolute tolerance
    double CVATOL;
    //! @brief Convergence relative tolerance
    double CVRTOL;
    //! @brief Maximum number of outer-approximation iterations (0-no limit)
    unsigned MAXITER;
    //! @brief Maximum rounds of constraint propagation
    unsigned CPMAX;
    //! @brief Threshold for repeating constraint propagation (minimum relative reduction in any variable)
    double CPTHRES;
    //! @brief Weight multiplying constraint marginal in soft constraints
    double PENSOFT;
    //! @brief Number of multistart local search
    unsigned MSLOC;
    //! @brief Maximum run time (seconds)
    double TIMELIMIT;
    //! @brief Display level for solver
    int DISPLEVEL;
    //! @brief Number of asynchronous worker threads for the internal SBBSLV solve
    unsigned SBBTHREADS;
    //! @brief Whether to lazily prune nodes in the internal parallel SBBSLV solve
    bool SBBLAZYPRUNE;
    //! @brief Minimum wall-clock interval between one-line SBBSLV progress displays
    double SBBDISPFREQ;
    //! @brief NLP (nonlinear optimization) local solver options, including the solver selection NLPSLV.SOLVER
    typename NLP::Options NLPSLV;
    //! @brief Polyhedral relaxation (PolImg) options
    typename PolImg<T>::Options POLIMG;
    //! @brief MIP (mixed-integer optimization) master solver options, including the solver selection MIPSLV.SOLVER
    typename MIP::Options MIPSLV;
    //! @brief Display
    void display
      ( std::ostream&out=std::cout ) const;
  } options;

  //! @brief MINLPSLV exceptions
  class Exceptions
  {
  public:
    //! @brief Enumeration type for MINLPSLV exception handling
    enum TYPE{
      SETUP,		//!< Incomplete setup before a solve
      PARAM,	        //!< Undefined parameter values
      LINCOEF,	        //!< Linear coefficient matrix error
      SEARCHALG,	//!< Invalid search strategy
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
        return "MINLPSLV::Exceptions  Incomplete setup before a solve";
      case PARAM:
        return "MINLPSLV::Exceptions  Undefined parameter values";
      case LINCOEF:
        return "MINLPSLV::Exceptions  Linear coefficient matrix error";
      case SEARCHALG:
        return "MINLPSLV::Exceptions  Invalid search algorithm";
      case INTERN:
      default:
        return "MINLPSLV::Exceptions  Internal error";
      }
    }
  private:
    TYPE _ierr;
  };

  //! @brief MINLPSLV statistics
  struct Stats{
    //! @brief Reset statistics
    void reset()
      { walltime_all = walltime_setup = walltime_slvnlp = walltime_slvmip =
        std::chrono::microseconds(0); }
    //! @brief Display statistics
    void display
      ( std::ostream&os=std::cout )
      { os << std::fixed << std::setprecision(2) << std::right
           << std::endl
           << "#  WALL-CLOCK TIMES" << std::endl
           << "#  SETUP:     " << std::setw(10) << to_time( walltime_setup )   << " SEC" << std::endl
           << "#  NLP SOLVE: " << std::setw(10) << to_time( walltime_slvnlp )  << " SEC" << std::endl
           << "#  MIP SOLVE: " << std::setw(10) << to_time( walltime_slvmip )  << " SEC" << std::endl
           << "#  TOTAL:     " << std::setw(10) << to_time( walltime_all )     << " SEC" << std::endl
           << std::endl; }
    //! @brief Total wall-clock time (in microseconds)
    std::chrono::microseconds walltime_all;
    //! @brief Cumulated wall-clock time used for problem setup (in microseconds)
    std::chrono::microseconds walltime_setup;
    //! @brief Cumulated wall-clock time used by local NLP solver (in microseconds)
    std::chrono::microseconds walltime_slvnlp;
    //! @brief Cumulated wall-clock time used by MIP solver (in microseconds)
    std::chrono::microseconds walltime_slvmip;
    //! @brief Get current time point
    std::chrono::time_point<std::chrono::system_clock> start
      () const
      { return std::chrono::system_clock::now(); }
    //! @brief Get current time lapse with respect to start time point
    std::chrono::microseconds walltime
      ( std::chrono::time_point<std::chrono::system_clock> const& start ) const
      { return std::chrono::duration_cast<std::chrono::microseconds>( std::chrono::system_clock::now() - start ); }    
    //! @brief Convert microsecond ticks to time
    double to_time
      ( std::chrono::microseconds t ) const
      { return t.count() * 1e-6; }
  } stats;


protected:

  //! @brief Local copy of DAG (overides BASE_NLP::_dag)
  FFGraph*                  _dag;

  //! @brief Current iteration
  STATUS                    _status;

  //! @brief Pointer to rounding function
  ROUND                     _roundf;

  //! @brief Current iteration
  unsigned                  _iter;

  //! @brief Flag for a model read from a file and not set up yet: setup keeps the time of the reading
  bool                      _isread;

  //! @brief Flag for setup function
  bool                      _issetup;

  //! @brief Whether setup has set up the NLP solver: for a model with nonlinear functions, and
  //!        for a linear one where the solver is compiled in and can take the model
  bool                      _nlpsetup;

  //! @brief Wall-clock time of the setup, and of the reading before it: the statistics of each solve start from it
  std::chrono::microseconds _tsetup;

  //! @brief Flag for MIP problem
  bool                      _ismip;

  //! @brief Flag for boundedness
  bool                      _isbnd;

  //! @brief objective scaling coefficient (1: min; -1: max)
  double                    _objscal;

  //! @brief Current relaxation value
  double                    _Zrel;

  //! @brief Current incumbent value
  double                    _Zinc;

  //! @brief Current incumbent correction
  double                    _Zcor;

  //! @brief Variable values at current relaxation
  std::vector<double>       _Xrel;
  
  //! @brief subset of continuous participating variables
  std::set<unsigned>        _Xcnt;
  
  //! @brief subset of integer participating variables
  std::set<unsigned>        _Xint;
  
  //! @brief Local solver for NLP subproblem
  NLP                       _NLPSLV;

  //! @brief Global solver for MIP subproblem
  MIP                       _MIPSLV;

  //! @brief size of parameters in MINLP model
  size_t                    _nP;
  
  //! @brief Parameters in MINLP model
  std::vector<FFVar>        _Pvar;

  //! @brief Parameter dependencies
  std::vector<FFDep>        _Pdep;

  //! @brief Parameter values
  std::vector<double>       _Pval;
  
  //!@brief vector of parameter values in FADType<double> arithmetic
  std::vector<FADType<double>> _FPval;

  //!@brief vector of parameter values in BADType<double> arithmetic
  std::vector<BADType<double>> _BPval;

  //! @brief Number of decision variables (independent and dependent) in MINLP model
  size_t                    _nX;

  //! @brief Reference variables in MINLP feasibility pump
  std::vector<FFVar>        _Xref;

  //! @brief Decision variables in MINLP model
  std::vector<FFVar>        _Xvar;

  //! @brief Decision variable dependencies
  std::vector<FFDep>        _Xdep;

  //! @brief Decision variable lower bounds
  std::vector<double>       _Xlow;

  //! @brief Decision variable upper bounds
  std::vector<double>       _Xupp;

  //! @brief Decision variable types
  std::vector<unsigned>     _Xtyp;

  //! @brief Decision variable bounds
  std::vector<T>            _Xbnd;

  //! @brief Decision variable bounds with integer fixing
  std::vector<T>            _Xbndi;

  //! @brief vector of zeros for constant term calculation in functions
  std::vector<double>        _X0;

  //! @brief vector of forward derivatives for linear function gradients
  std::vector<FADType<double>> _FXval;

  //! @brief vector of backward derivatives for linear function gradients
  std::vector<BADType<double>> _BXval;

  //! @brief vector of decision variable levels
  std::vector<double>       _Xini;

  //! @brief number of functions (objective and constraints) in MINLP model
  size_t                    _nF;

  //! @brief Cost function in MINLP feasibility pump
  FFVar                     _Ffeas;

  //! @brief Functions in MINLP model
  std::vector<FFVar>        _Fvar;

  //! @brief Functions dependencies
  std::vector<FFDep>        _Fdep;

  //! @brief Function bounds
  std::vector<T>            _Fbnd;

  //! @brief Functions in MINLP model
  std::vector<unsigned>     _Ftyp;

  //! @brief index set of linear functions
  std::set<unsigned>        _Flin;

  //! @brief list of operations in linear functions
  FFSubgraph                _Flop;
  
  //! @brief index set of nonlinear functions
  std::set<unsigned>        _Fnlin;

  //! @brief list of operations in nonlinear functions
  FFSubgraph                _Fnlop;
  
  //! @brief Function values
  std::vector<double>       _Fval;

  //! @brief vector of forward derivatives for linear function gradients
  std::vector<FADType<double>> _FFval;

  //! @brief vector of backward derivatives for linear function gradients
  std::vector<BADType<double>> _BFval;

  //!@brief number of nonzero elements in the linear part of each function
  size_t                    _nA;

  //!@brief row coordinates of nonzero elements in the linear part of each function
  std::vector<int>          _iAfun;

  //!@brief column coordinates of nonzero elements in the linear part of each function
  std::vector<int>          _jAvar;

  //!@brief Expressions of nonzero elements in the linear part of each function
  std::vector<FFVar>        _Avar;

  //!@brief values of nonzero elements in the linear part of each function
  std::vector<double>       _Aval;

  //! @brief list of operations in linear function derivatives
  FFSubgraph                _Aop;

  //!@brief number of nonzero elements in the derivative of the nonlinear part of each function
  size_t                    _nG;

  //!@brief row coordinates of nonzero elements in the derivative of the nonlinear part of each function
  std::vector<int>          _iGfun;

  //!@brief column coordinates of nonzero elements in the derivative of the nonlinear part of each function
  std::vector<int>          _jGvar;

  //! @brief derivatives of the nonlinear part of each function
  std::vector<FFVar>        _Gvar;

  //! @brief derivative values of the nonlinear part of each function
  std::vector<double>       _Gval;

  //! @brief list of operations in nonlinear function derivatives
  FFSubgraph                _Gop;

  //! @brief Storage vector for DAG evaluation in double arithmetic
  std::vector<double>       _dwk;

  //! @brief Storage vector for DAG evaluation in FADType<double> arithmetic
  std::vector<FADType<double>> _Fwk;

  //! @brief Storage vector for DAG evaluation in BADType<double> arithmetic
  std::vector<BADType<double>> _Bwk;

  //! @brief Polyhedral image environment
  PolImg<T>                 _POLenv;

  //! @brief Polyhedral image decision variables
  std::vector< PolVar<T> >  _POLXvar;

  //! @brief Polyhedral image slack variables
  std::vector< PolVar<T> >  _POLSvar;

  //! @brief Cost coefficients for slack variables
  std::vector< double >     _POLScost;

  //! @brief Polyhedral image cut storage
  std::vector< PolCut<T>* > _POLcuts;

  //! @brief Structure holding NLP root relaxed solution
  SOLUTION_OPT              _rootrel;

  //! @brief Structure holding NLP intermediate solution
  SOLUTION_OPT              _solution;

  //! @brief Structure holding MINLP incumbent information
  SOLUTION_OPT              _incumbent;

  //! @brief Incumbent cut storage
  PolCut<T>*                _POLcutinc;

  //! @brief Root-node relaxation cut storage
  PolCut<T>*                _POLcutroot;

  //! @brief function sparse derivatives
  std::tuple< unsigned, unsigned const*, unsigned const*, FFVar const* > _Fgrad;

  //! @brief Set SBBSLV solver options
  void _set_options_sbbslv
    ();

  //! @brief Value given to variable <a>i</a> when it is not in the master MIP, where it is free
  //!        within its bounds: the point of its current range nearest to zero, an integer
  //!        for an integer variable
  double _free_value
    ( size_t const i )
    const
    {
      double val = std::min( std::max( 0., Op<T>::l( _Xbnd[i] ) ), Op<T>::u( _Xbnd[i] ) );
      if( _Xtyp[i] ) val = ( val > 0.? std::ceil( val ): std::floor( val ) );
      return val;
    }

  //! @brief Refuse a search that needs the master MIP solver, before anything is solved, if
  //!        the solver selected in options.MIPSLV.SOLVER is not compiled in
  void _require_mip
    ()
    const
    {
      if( !MIP::available( options.MIPSLV.SOLVER ) )
        throw typename MIP::Exceptions( MIP::Exceptions::UNAVAILABLE, MIP::name( options.MIPSLV.SOLVER ) );
    }

  //! Retrieve incumbent afte rMIP solve
  void _incumbent_mip
    ();

  //! @brief Solve linear optimization model using MIP algorithm
  int _optimize_mip
    ( double const* Xini,  T const* Xbnd, std::ostream& os );

  //! @brief Solve continuous optimization model using NLP algorithm
  int _optimize_nlp
    ( double const* Xini,  T const* Xbnd, std::ostream& os );

  //! @brief Solve optimization model using outer-approximation algorithm
  int _optimize_oa
    ( double const* Xini,  T const* Xbnd, std::ostream& os );

  //! @brief Solve optimization model using branch-and-bound algorithm
  int _optimize_bb
    ( double const* Xini,  T const* Xbnd, std::ostream& os );

  //! @brief Apply constraint propagation
  int _propagate_bounds
    ( T* Xbnd );

  //! @brief Set function gradient storage
  void _set_gradient
    ();

  //! @brief Cleanup gradient storage
  void _cleanup_gradient
    ();

  //! @brief Evaluate function gradient
  bool _eval_gradient
    ( std::vector<double> const& Xval, std::set<unsigned> const& Frow, bool const Fval,
      std::vector<int> const& Grow, std::vector<int> const& Gcol, std::vector<FFVar> const& Gvar,
      std::vector<double>& Gval, FFSubgraph& Fop, FFSubgraph& Gop );
  
  //! @brief Add outer-approximation cuts to master MIP subproblem
  bool _add_outerapproximation_cuts
    ( std::vector<double> const& Xval, std::vector<double>& Fval,
      std::vector<double>& Fmul );
    
  //! @brief Add integer cut to master MIP subproblem
 bool _add_integer_cut
   ( std::vector<double> const& Xint );

  //! @brief Set integer cut in master MIP subproblem
  bool _set_integer_cut
    ( std::vector<double> const& Xint, std::vector<PolVar<T>>& linvar,
      std::vector<double>& linwei, double& cst );
      
  //! @brief Set anti-cycling cut in master MIP subproblem
  bool _add_anticycling_cut
    ( std::vector<double> const& Xloc, std::vector<double> const& Xrel );

  //! @brief Test whether a variable vector is integer feasible
  bool _is_integer_feasible
    ( double const& feastol, double const* Xval )
    const;

  //! @brief Test whether a variable vector is integer identical as a reference vector
  bool _is_integer_equal
    ( double const* Xval, double const* Xref )
    const;

  //! @brief Test feasibility
  bool _test_feasible
    ( double const* Xval, std::ostream& os );

  //! @brief Solve local NLP subproblem
  bool _solve_local
    ( std::chrono::time_point<std::chrono::system_clock> const& tstart,
      double const* Xini, T const* Xbnd, bool const pumpfeas,
      bool const inccut, std::ostream& os=std::cout );

  //! @brief Initialize master MIP subproblem
  void _init_master
    ( T const* Xbnd );

  //! @brief Update master MIP subproblem with local NLP cuts
  bool _update_master
    ( bool const locfeas, bool const pumpfeas, bool const inccut, bool const intrel );

  //! @brief Solve master MIP subproblem
  int _solve_master
    ( std::chrono::time_point<std::chrono::system_clock> const& tstart );

  //! @brief Termination test for MINLP optimization
  bool _interrupted
    ( std::chrono::time_point<std::chrono::system_clock> const& tstart )
    const;

  //! @brief Convergence test for MINLP optimization
  bool _converged
    ()
    const;

  //! @brief Finalize optimization display and status
  int _finalize
    ( std::chrono::time_point<std::chrono::system_clock> const& tstart,
      STATUS const status, std::ostream& os=std::cout );

  //! @brief User-function to subproblems in SBB
  typename SBBSLV<T>::STATUS subproblems
    ( typename SBBSLV<T>::TASK const task, SBBNode<T>* node,
      std::vector<double>& p, double& f, double const& INC,
      typename SBBSLV<T>::WorkerContextBase* wctx, std::ostream& os )
    override;

  //! @brief Select integer branching variable with largest range and closest to integrality
  static std::set<unsigned> _branch_subset
    ( SBBNode<T> const* node );

public:

  //! @brief Constructor
  MINLPSLV()
    : _dag( nullptr ),
      _status( FAILURE ),
      _isread( false ),
      _issetup( false ),
      _nlpsetup( false ),
      _tsetup( 0 ),
      _nP( 0 ),
      _nX( 0 ),
      _nF( 0 ),
      _nA( 0 ),
      _nG( 0 ),
      _rootrel( FAILURE ),
      _solution( FAILURE ),
      _incumbent( FAILURE )
    { stats.reset(); }

  //! @brief Destructor
  virtual ~MINLPSLV()
    { _cleanup_gradient();
      delete _dag; }

  //! @brief Deep-copy prepared MINLP local state from a setup source
  bool deep_copy_from
    ( MINLPSLV<T> const& src, bool const copy_stats=true );

  //! @brief Copy constructor using deep-copy semantics
  MINLPSLV
    ( MINLPSLV<T> const& src )
    : MINLPSLV()
    { deep_copy_from( src ); }

  //! @brief Copy-assignment using deep-copy semantics
  MINLPSLV<T>& operator=
    ( MINLPSLV<T> const& src )
    { if( this != &src ) deep_copy_from( src );
      return *this; }

  //! @brief Status after last MINLP call
  STATUS get_status
    ()
    const
    { return _status; }

  //! @brief Load optimization model from file
  bool read
    ( std::string const& filename, bool const init=true );

  //! @brief Setup DAG for cost and constraint evaluation
  void setup
    ( std::ostream& os=std::cout );

  //! @brief Solve MINLP model to local optimality using outer-approximation
  int optimize
    ( double const* Xini=nullptr, T const* Xbnd=nullptr, double const* Pval=nullptr,
      ROUND const& f=nearest, std::ostream& os=std::cout );

  //! @brief Get incumbent info
  SOLUTION_OPT const& get_incumbent
    () 
    const
    { return _incumbent; }

  //! @brief Get reference to local NLP solver
  NLP& local_solver
    ()
    { return _NLPSLV; }
    
  //! @brief Get reference to master MIP solver
  MIP& master_solver
    ()
    { return _MIPSLV; }

  //! @brief Test domain boundedness
  bool is_bounded
    ( double const& maxdiam )
    { _isbnd = true;
      for( size_t i=0; _isbnd && i<_nX; i++ ){
        if( Op<T>::diam(_Xbnd[i]) < BASE_OPT::INF/10 ) continue;
        _isbnd = false;
      }
      return _isbnd; }

  //! @brief Test primal feasibility, with the NLP solver: for a mixed-integer linear model too, which needs the NLP solver compiled in for this test
  bool is_feasible
    ( double const CTRTOL, double const* x, double const* p=nullptr )
    { return x && _is_integer_feasible( CTRTOL, x ) && _NLPSLV.is_feasible( CTRTOL, x, p ) ?
             true : false; }

  //! @brief Test primal feasibility of the incumbent -- false without an incumbent (the storage
  //!        of a point that was cleared, e.g. after a search that found none, is not a point)
  bool is_feasible
    ( double const CTRTOL )
    { return !_incumbent.x.empty() && is_feasible( CTRTOL, _incumbent.x.data(), _incumbent.p.data() ); }

  //! @brief Compute cost correction of the incumbent -- zero without an incumbent
  double cost_correction
    ()
    { return _incumbent.x.empty() || _incumbent.ux.empty() || _incumbent.uf.empty()? 0.:
             _NLPSLV.cost_correction( _incumbent.x.data(),  _incumbent.ux.data(),
                                      _incumbent.uf.data(), _incumbent.p.data() ); }

  //! @brief Compute cost correction
  double cost_correction
    ( double const* x, double const* ux, double const* uf, double const* p=nullptr )
    { return x && ux && uf ? _NLPSLV.cost_correction( x, ux, uf, p ) : 0.; }

  //! @brief Round relaxed integer variables to nearest integer
  static void nearest
    ( unsigned const n, unsigned const* typ, double* val )
    { for( unsigned i=0; i<n; ++i ) if( typ[i] ) val[i] = std::round( val[i] ); }

private:

  //! @brief Interval representation of 'unbounded' variables
  static T _IINF;

  //! @brief Working array for bound propagation
  std::vector<T> _CPbnd;

  //! @brief storage for constant term in a cut
  double _auxcst;

  //! @brief storage for linear variables in a cut
  std::vector<PolVar<T>> _POLauxvar;

  //! @brief storage for linear weights in a cut
  std::vector<double> _POLauxwei;

  //! @brief maximum number of values displayed in a row
  static const unsigned int _LDISP = 4;

  //! @brief reserved space for integer variable display
  static const unsigned int _IPREC = 9;

  //! @brief reserved space for double variable display
  static const unsigned int _DPREC = 6;

  //! @brief reserved space for percentage display
  static const unsigned int _PPREC = 6;

  //! @brief stringstream for displaying results
  std::ostringstream _odisp;

  //! @brief Per-worker thread-local context for SBBSLV callbacks
  struct WorkerContext
  : public SBBSLV<T>::WorkerContextBase
  {
    std::unique_ptr< MINLPSLV<T> > solver;

    explicit WorkerContext
      ( MINLPSLV<T>& owner );
    virtual ~WorkerContext()
      {}
  };

  //! @brief Mutex for shared wall-time accounting in parallel SBBSLV mode
  mutable std::mutex _stats_mtx;

  //! @brief Thread-safe accumulation of worker-local statistics
  void _accumulate_worker_stats
    ( Stats const& before, Stats const& after );

  //! @brief Create one worker context per SBBSLV worker thread
  virtual std::unique_ptr<typename SBBSLV<T>::WorkerContextBase> make_worker_context
    ()
    override;
  
  //! @brief Time point to enable TIMELIMIT option
  std::chrono::time_point<std::chrono::system_clock> _tstart;

  //! @brief Display setup info
  void _display_setup
    ( std::ostream& os=std::cout );

  //! @brief Initialize display
  void _display_init
    ( std::ostream& os=std::cout );
    
  //! @brief Final display
  void _display_final
    ( unsigned const iter, std::chrono::microseconds const& walltime,
      std::ostream& os=std::cout );

  //! @brief Add double to display
  void _display_add
    ( const double dval );

  //! @brief Add unsigned int to display
  void _display_add
    ( const unsigned ival );

  //! @brief Add string to display
  void _display_add
    ( const std::string &sval );

  //! @brief Add time to display
  void _display_add
    ( std::chrono::time_point<std::chrono::system_clock> const& tstart );

  //! @brief Display current buffer stream and reset it
  void _display_flush
    ( std::ostream& os=std::cout );

};

template <typename T>
inline T MINLPSLV<T>::_IINF = BASE_OPT::INF * T(-1,1);

template <typename T>
inline bool
MINLPSLV<T>::read
( std::string const& filename, bool const init )
{
  // The statistics start anew with the model read: the time of the reading is kept by setup
  stats.reset();
  _isread = true;
  _tstart = stats.start();

  bool flag = this->ModelReader::read( filename, init, options.DISPLEVEL>1? true: false );

  stats.walltime_setup += stats.walltime( _tstart );
  stats.walltime_all   += stats.walltime( _tstart );

  return flag;  
}

template <typename T>
inline void
MINLPSLV<T>::setup
( std::ostream& os )
{
  // The statistics start anew, unless a model was just read: they are those of one solve, and
  // options.TIMELIMIT is counted from here, not from the earlier solves of this object
  if( !_isread ) stats.reset();
  _isread = false;
  _tstart = stats.start();

  // Not set up until this call completes, e.g. if the selected NLP solver is refused
  _issetup = false;

  assert( !std::get<0>(_obj).empty() );
  switch( std::get<0>(_obj)[0] ){
    case BASE_OPT::MIN: _objscal =  1e0; break;
    case BASE_OPT::MAX: _objscal = -1e0; break;
  }

#ifdef CANON__MINLPSLV_PREPROCESS_DEBUG
  std::cout << "Setup MIP subproblem" << std::endl;
#endif
  _MIPSLV.options = options.MIPSLV;

  // full set of parameters
  std::vector<FFVar> Pvar = _par;
  _nP = Pvar.size();

  // decision variables
  std::vector<FFVar> Xvar = _var;
  _Xlow = _varlb;
  _Xupp = _varub;
  _Xtyp = _vartyp;
  _Xint.clear();
  _Xcnt.clear();
  for( size_t i=0; i<_var.size(); i++ )
    if( _Xtyp[i] ) _Xint.insert( i );
    else           _Xcnt.insert( i );
  _ismip = !_Xint.empty();
  _Xrel.clear();
  _Xbnd.clear();
  _nX = Xvar.size();

  // full set of variable initial values from file
  _Xini = ModelReader::_varini;

  // full set of functions
  std::vector<FFVar> Fvar; Fvar.reserve( std::get<0>(_ctr).size()+1 );
  _Ftyp.clear(); _Ftyp.reserve( std::get<0>(_ctr).size()+1 );
  _Fbnd.clear(); _Fbnd.reserve( std::get<0>(_ctr).size()+1 );

  // Cost
  if( std::get<0>(_obj).size() ){
    Fvar.push_back( std::get<1>(_obj)[0] );
    _Ftyp.push_back( std::get<0>(_obj)[0] );
  }
  else{
    Fvar.push_back( 0 );
    _Ftyp.push_back( BASE_OPT::MIN );
  }
  _Fbnd.push_back( _IINF );

  // Constraints
  for( size_t i=0; i<std::get<0>(_ctr).size(); i++ ){
    Fvar.push_back( std::get<1>(_ctr)[i] );
    _Ftyp.push_back( std::get<0>(_ctr)[i] );
    switch( std::get<0>(_ctr)[i] ){
      case BASE_OPT::EQ: _Fbnd.push_back( T(0) );                break;
      case BASE_OPT::LE: _Fbnd.push_back( T(-BASE_OPT::INF,0) ); break;
      case BASE_OPT::GE: _Fbnd.push_back( T(0,BASE_OPT::INF) );  break;
    }
  }
  _nF = Fvar.size();
  assert( _Ftyp.size() == _nF );

  // local DAG copy
  if( _dag ) delete _dag;
  _dag = new FFGraph;
  _Pvar.resize( _nP );
  _dag->insert( BASE_NLP::_dag, _nP, Pvar.data(), _Pvar.data() );
  _Xvar.resize( _nX );
  _dag->insert( BASE_NLP::_dag, _nX, Xvar.data(), _Xvar.data() );
  _Fvar.resize( _nF );
  _dag->insert( BASE_NLP::_dag, _nF, Fvar.data(), _Fvar.data() );

  // Discard the operation lists and work storage of a previous setup, which refer to the
  // local DAG copy just deleted
  _Flop.clear();
  _Fnlop.clear();
  _Aop.clear();
  _Gop.clear();
  _dwk.clear();
  _Fwk.clear();
  _Bwk.clear();
  _CPbnd.clear();
  
#ifdef CANON__MINLPSLV_DEBUG
  std::cout << "_dag = " << _dag << std::endl;
  std::cout << "_nP = " << _nP << std::endl;
  std::cout << "_nX = " << _nX << std::endl;
  std::cout << "_nF = " << _nF << std::endl;
  _dag->output( _dag->subgraph( _nF, _Fvar.data() ) );
  { int dum; std::cout << "ENTER <1> TO CONTINUE"; std::cin >> dum; }
#endif

  // set dependencies
  _Pdep.assign( _nP, 0. );

  _Xdep.resize( _nX );
  for( size_t i=0; i<_nX; ++i )
    //_Xdep[i].indep( _Xvar[i].id().second );
    _Xdep[i].indep( i );

  _Fdep.resize( _nF );
  _dag->eval( _nF, _Fvar.data(), _Fdep.data(), _nX, _Xvar.data(), _Xdep.data(), _nP, _Pvar.data(), _Pdep.data() ); 

  // linear and nonlinear functions
  _Flin.clear();
  _Fnlin.clear();
  for( size_t j=0; j<_nF; j++ ){
    if( _Fdep[j].worst() > FFDep::L )
      _Fnlin.insert( j );
    else
      _Flin.insert( j );
  }
#ifdef CANON__MINLPSLV_DEBUG
  assert( _nF == _Flin.size() + _Fnlin.size() );
#endif

  // sparse function gradients
  _set_gradient();

  _Gval.resize( _nG );
  if( !_Gvar.empty() ){
    _Gop = _dag->subgraph( _nG, _Gvar.data() );
#ifdef CANON__MINLPSLV_DEBUG
    _dag->output( _Gop );
#endif
  }
  else{
    _Fnlop = _dag->subgraph( _Fnlin, _Fvar.data() );
#ifdef CANON__MINLPSLV_DEBUG
    _dag->output( _Fnlop );
#endif
  }

  _Aval.resize( _nA );
  _X0.resize( _nX, 0. );
  if( !_Avar.empty() ){
    _Aop = _dag->subgraph( _nA, _Avar.data() );
#ifdef CANON__MINLPSLV_DEBUG
    _dag->output( _Aop );
#endif
  }
  else{
    _Flop = _dag->subgraph( _Flin, _Fvar.data() );
#ifdef CANON__MINLPSLV_DEBUG
    _dag->output( _Flop );
#endif
  }

  // feasibility pump reference
  _Ffeas = 0.;
  _Xref.resize( _nX );
  for( auto i : _Xint ){
    _Xref[i].set( _dag );
    _Ffeas += sqr( _Xvar[i] - _Xref[i] );
  }
  //std::cout << "MINLPSLV<T>::setup::_dag = " << _dag << std::endl;

  // The NLP solver is needed by the search for a model with nonlinear functions. A mixed-integer
  // linear model is solved without one, but the solver is set up for it too where it can be --
  // compiled in, and able to take the model: local_solver() and is_feasible() test and evaluate
  // points with it, whatever the model (mc::MINLGO does for the points of its relaxations)
  _nlpsetup = !_Fnlin.empty();
  if( _nlpsetup ){
#ifdef CANON__MINLPSLV_DEBUG
    std::cout << "Setup NLP subproblem" << std::endl;
#endif
    _NLPSLV.options = options.NLPSLV;
    _NLPSLV.set( *this );
    _NLPSLV.setup( _dag );
  }
  else if( NLP::available( options.NLPSLV.SOLVER ) ){
    try{
      _NLPSLV.options = options.NLPSLV;
      _NLPSLV.set( *this );
      _NLPSLV.setup( _dag );
      _nlpsetup = true;
    }
    catch( NLP::Exceptions const& ){} // e.g. TORCH with general constraints: not needed to solve the model
  }
  
  stats.walltime_setup += stats.walltime( _tstart );
  stats.walltime_all   += stats.walltime( _tstart );
  _tsetup = stats.walltime_setup;
  _status = STATUS::SUCCESSFUL;
  _display_setup( os );
  _issetup = true;
}

template <typename T>
inline bool
MINLPSLV<T>::deep_copy_from
( MINLPSLV<T> const& src, bool const copy_stats )
{
  if( this == &src || !src._issetup ) return false;

  _cleanup_gradient();

  BASE_NLP::set( src );
  
  //this->ModelReader::_varini = src.ModelReader::_varini;
  options  = src.options;
  _roundf  = src._roundf;

  _status  = SUCCESSFUL;
  _iter    = 0;
  _issetup = false;

  _ismip   = src._ismip;
  _isbnd   = src._isbnd;
  _objscal = src._objscal;

  _Zrel    = 0.;
  _Zinc    = 0.;
  _Zcor    = 0.;
  _Xrel.clear();

  _Xcnt    = src._Xcnt;
  _Xint    = src._Xint;

  delete _dag;
  _dag = ( src._dag? new FFGraph: nullptr );
  if( !_dag ) return false;

  _nP      = src._nP;
  _Pdep    = src._Pdep;
  _Pval    = src._Pval;
  _FPval   = src._FPval;
  _BPval   = src._BPval;
  _Pvar.resize( _nP );
  if( _nP ) _dag->insert( src._dag, _nP, src._Pvar.data(), _Pvar.data() );

  _nX      = src._nX;
  _Xref    = src._Xref;
  _Xdep    = src._Xdep;
  _Xlow    = src._Xlow;
  _Xupp    = src._Xupp;
  _Xtyp    = src._Xtyp;
  _Xbnd    = src._Xbnd;
  _Xbndi   = src._Xbndi;
  _X0      = src._X0;
  _FXval   = src._FXval;
  _BXval   = src._BXval;
  _Xini    = src._Xini;
  _Xvar.resize( _nX );
  if( _nX ) _dag->insert( src._dag, _nX, src._Xvar.data(), _Xvar.data() );

  _nF      = src._nF;
  _Ffeas   = src._Ffeas;
  _Fdep    = src._Fdep;
  _Fbnd    = src._Fbnd;
  _Ftyp    = src._Ftyp;
  _Flin    = src._Flin;
  _Fnlin   = src._Fnlin;
  _Fval    = src._Fval;
  _FFval   = src._FFval;
  _BFval   = src._BFval;
  _Fvar.resize( _nF );
  if( _nF ) _dag->insert( src._dag, _nF, src._Fvar.data(), _Fvar.data() );

  _Flop.clear();
  _Fnlop.clear();
  _Aop.clear();
  _Gop.clear();

  _nA      = src._nA;
  _iAfun   = src._iAfun;
  _jAvar   = src._jAvar;
  _Aval    = src._Aval;
  _Avar.resize( _nA );
  if( _nA ){
    _dag->insert( src._dag, _nA, src._Avar.data(), _Avar.data() );
    _Aop = _dag->subgraph( _nA, _Avar.data() );
#ifdef CANON__MINLPSLV_DEBUG
    _dag->output( _Aop );
#endif
  }
  else{
    _Flop = _dag->subgraph( _Flin, _Fvar.data() );
#ifdef CANON__MINLPSLV_DEBUG
    _dag->output( _Flop );
#endif
  }

  _nG      = src._nG;
  _iGfun   = src._iGfun;
  _jGvar   = src._jGvar;
  _Gval    = src._Gval;
  _Gvar.resize( _nG );
  if( _nG ){
    _dag->insert( src._dag, _nG, src._Gvar.data(), _Gvar.data() );
    _Gop = _dag->subgraph( _nG, _Gvar.data() );
#ifdef CANON__MINLPSLV_DEBUG
    _dag->output( _Gop );
#endif
  }
  else{
    _Fnlop = _dag->subgraph( _Fnlin, _Fvar.data() );
#ifdef CANON__MINLPSLV_DEBUG
    _dag->output( _Fnlop );
#endif
  }

  _dwk.clear();
  _Fwk.clear();
  _Bwk.clear();

  _Ffeas = 0.;
  _Xref.resize( _nX );
  for( auto i : _Xint ){
    _Xref[i].set( _dag );
    _Ffeas += sqr( _Xvar[i] - _Xref[i] );
  }

  _MIPSLV.options = src._MIPSLV.options;
  _nlpsetup = src._nlpsetup;
  if( _nlpsetup ){
    if( !_NLPSLV.deep_copy_from( src._NLPSLV, *_dag ) ) return false;
  }
  else
    _NLPSLV.options = src._NLPSLV.options;

  _POLenv.reset();
  _POLXvar.clear();
  _POLSvar.clear();
  _POLScost.clear();
  _POLcuts.clear();
  _POLcutinc  = nullptr;
  _POLcutroot = nullptr;

  _CPbnd.clear();
  _auxcst = 0.;
  _POLauxvar.clear();
  _POLauxwei.clear();

  _rootrel.reset();
  _solution.reset();
  _incumbent.reset();

  _Fgrad = {0, nullptr, nullptr, nullptr};

  _tstart = stats.start();
  _issetup = true;

  if( copy_stats ) stats = src.stats;
  else             stats.reset();
  _isread = false;
  _tsetup = copy_stats? src._tsetup: std::chrono::microseconds(0);

  return true;
}

template <typename T>
inline void
MINLPSLV<T>::_set_gradient
()
{
  std::vector<FFVar> Xvarsel( _nX ); 
  std::vector<size_t> Xndxsel( _nX ); 

  // sparse linear function gradients
  _iAfun.clear(); _jAvar.clear(); _Avar.clear(); _Aval.clear();
  for( auto const& iF : _Flin ){
    _cleanup_gradient();

    // Select subset of participating variables
    size_t nXsel = 0;
    for( auto const& [iX,dum] : _Fdep[iF].dep() ){
      Xndxsel[nXsel]   = iX;
      Xvarsel[nXsel++] = _Xvar[iX];
    }
    
    switch( options.NLPSLV.GRADMETH ){
      case NLP::Options::FSYM: _Fgrad = _dag->SFAD( 1, &_Fvar[iF], nXsel, Xvarsel.data() ); break;
      case NLP::Options::BSYM: _Fgrad = _dag->SBAD( 1, &_Fvar[iF], nXsel, Xvarsel.data() ); break;
      default: break;
    }

    // Gather derivative expressions
    //_iAfun.reserve( _iAfun.capacity() + std::get<0>(_Fgrad) );
    //_jAvar.reserve( _jAvar.capacity() + std::get<0>(_Fgrad) );
    //_Avar.reserve( _Avar.capacity() + std::get<0>(_Fgrad) );
    for( size_t k=0; k<std::get<0>(_Fgrad); ++k ){
      _iAfun.push_back( iF );
      //_jAvar.push_back( std::get<2>(_Fgrad)[k] );
      _jAvar.push_back( Xndxsel[std::get<2>(_Fgrad)[k]] );
      _Avar.push_back( std::get<3>(_Fgrad)[k] );
#ifdef CANON__MINLPSLV_DEBUG
      std::cout << "  _Avar[" << _iAfun.back() << "," << _jAvar.back() << "] = " << _Avar.back() << std::endl;
#endif
    }

    // Gather derivative entries
    switch( options.NLPSLV.GRADMETH ){
      case NLP::Options::FAD:
      case NLP::Options::BAD:
        for( size_t iX=0; iX<_nX; ++iX ){
          if( !_Fdep[iF].dep(iX).first ) continue;
          _iAfun.push_back( iF );
          _jAvar.push_back( iX );
#ifdef CANON__MINLPSLV_DEBUG
          std::cout << "  _Avar[" << _iAfun.back() << "," << _jAvar.back() << "]" << std::endl;
#endif
        }
        break;
      default:
        break;
    }
  }
  _nA = _jAvar.size();
#ifdef CANON__MINLPSLV_DEBUG
  std::cout << "Size of linear coefficient matrix: " << _nA << std::endl;
#endif

  // sparse nonlinear function gradients
  _iGfun.clear(); _jGvar.clear(); _Gvar.clear(); 
  for( auto const& iF : _Fnlin ){
    _cleanup_gradient();

    // Select subset of participating variables
    size_t nXsel = 0;
    for( auto const& [iX,dum] : _Fdep[iF].dep() ){
      Xndxsel[nXsel]   = iX;
      Xvarsel[nXsel++] = _Xvar[iX];
    }

    switch( options.NLPSLV.GRADMETH ){
      //case NLP::Options::FSYM: _Fgrad = _dag->SFAD( 1, &_Fvar[iF], _nX, _Xvar.data() ); break;
      //case NLP::Options::BSYM: _Fgrad = _dag->SBAD( 1, &_Fvar[iF], _nX, _Xvar.data() ); break;
      case NLP::Options::FSYM: _Fgrad = _dag->SFAD( 1, &_Fvar[iF], nXsel, Xvarsel.data() ); break;
      case NLP::Options::BSYM: _Fgrad = _dag->SBAD( 1, &_Fvar[iF], nXsel, Xvarsel.data() ); break;
      default: break;
    }
    // Gather derivative expressions
    for( size_t k=0; k<std::get<0>(_Fgrad); ++k ){
      _iGfun.push_back( iF );
      //_jGvar.push_back( std::get<2>(_Fgrad)[k] );
      _jGvar.push_back( Xndxsel[std::get<2>(_Fgrad)[k]] );
      _Gvar.push_back( std::get<3>(_Fgrad)[k] );
#ifdef CANON__MINLPSLV_DEBUG
      std::cout << "  _Gvar[" << _iGfun.back() << "," << _jGvar.back() << "] = " << _Gvar.back() << std::endl;
#endif
    }

    // Gather derivative entries
    switch( options.NLPSLV.GRADMETH ){
      case NLP::Options::FAD:
      case NLP::Options::BAD:
        for( size_t iX=0; iX<_nX; ++iX ){
          if( !_Fdep[iF].dep(iX).first ) continue;
          //if( !_Fdep[iF].dep( _Xvar[iX].id().second ).first ) continue;
          _iGfun.push_back( iF );
          _jGvar.push_back( iX );
#ifdef CANON__MINLPSLV_DEBUG
          std::cout << "  _Gvar[" << iF << "," << iX << "]" << std::endl;
#endif
        }
        break;
      default:
        break;
    }
  }
  _nG = _jGvar.size();
#ifdef CANON__MINLPSLV_DEBUG
  std::cout << "Size of nonlinear derivatives: " << _nA << std::endl;
#endif
  _cleanup_gradient();
}

template <typename T>
inline void
MINLPSLV<T>::_cleanup_gradient
()
{
  std::get<0>(_Fgrad) = 0;
  delete[] std::get<1>(_Fgrad);  std::get<1>(_Fgrad) = nullptr;
  delete[] std::get<2>(_Fgrad);  std::get<2>(_Fgrad) = nullptr;
  delete[] std::get<3>(_Fgrad);  std::get<3>(_Fgrad) = nullptr;
}

template <typename T>
inline bool
MINLPSLV<T>::_eval_gradient
( std::vector<double> const& Xval, std::set<unsigned> const& Frow, bool const Fval,
  std::vector<int> const& Grow, std::vector<int> const& Gcol, std::vector<FFVar> const& Gvar, 
  std::vector<double>& Gval, FFSubgraph& Fop, FFSubgraph& Gop )
{
  size_t const nG = Grow.size();

  // Update linear constraint coefficients
  try{
    switch( options.NLPSLV.GRADMETH ){
    
      // Compute backward numeric derivative
      case NLP::Options::BAD:

        // Initialize participating variables in BADType<double>
        _BXval.resize( _nX );
        for( size_t iX=0; iX<_nX; ++iX )
          _BXval[iX] = Xval[iX];
        _BFval.resize( _nF );
        if( _nP ){
          _BPval.resize( _nP );
          // Initialize parameters in BADType<double>
          for( size_t iP=0; iP<_nP; ++iP ) _BPval[iP] = _Pval[iP];
          _dag->eval( Fop, _Bwk, Frow, _Fvar.data(), _BFval.data(), _nX, _Xvar.data(), _BXval.data(), _nP, _Pvar.data(), _BPval.data() );
        }
        else{
          _dag->eval( Fop, _Bwk, Frow, _Fvar.data(), _BFval.data(), _nX, _Xvar.data(), _BXval.data() );
        }
        _Bwk.clear();

        for( auto const& iF : Frow ){
          if( Fval ){
            _Fval[iF] = _BFval[iF].x(); // Function value
#ifdef CANON__MINLPSLV_DEBUG_EVAL_GRADIENT
            std::cout << "MINLPSLV::_Fval[" << iF << "] = " << _Fval[iF] << std::endl;
#endif
          }
          _BFval[iF].diff( iF, _nF ); // Backward derivative propagation
        }

        // Gather derivatives
        for( size_t ie=0; ie<nG; ie++ ){
          Gval[ie] = _BXval[ Gcol[ie] ].d( Grow[ie] );
#ifdef CANON__MINLPSLV_DEBUG_EVAL_GRADIENT
          std::cout << "MINLPSLV::Gval[" << Grow[ie] << "," << Gcol[ie] << "] = " << Gval[ie] << std::endl;
#endif
        }
        break;
          
      // Compute forward numeric derivative
      case NLP::Options::FAD:

        // Initialize participating variables in FADType<double>
        _FXval.resize( _nX );
        for( size_t iX=0; iX<_nX; ++iX ){
#ifdef CANON__MINLPSLV_DEBUG_EVAL_GRADIENT
          std::cout << "MINLPSLV::Xval[" << iX << "] = " << Xval[iX] << std::endl;
#endif
          _FXval[iX] = Xval[iX];
          _FXval[iX].diff( iX, _nX );
        }
        _FFval.resize( _nF );
        if( _nP ){
          _FPval.resize( _nP );
          // Initialize parameters in FADType<double>
          for( size_t iP=0; iP<_nP; ++iP ) _FPval[iP] = _Pval[iP];
          _dag->eval( Fop, _Fwk, Frow, _Fvar.data(), _FFval.data(), _nX, _Xvar.data(), _FXval.data(), _nP, _Pvar.data(), _FPval.data() );
        }
        else{
          _dag->eval( Fop, _Fwk, Frow, _Fvar.data(), _FFval.data(), _nX, _Xvar.data(), _FXval.data() );
        }

        if( Fval ){
          for( auto const& iF : Frow ){
            _Fval[iF] = _FFval[iF].x(); // Function value
#ifdef CANON__MINLPSLV_DEBUG_EVAL_GRADIENT
            std::cout << "MINLPSLV::_Fval[" << iF << "] = " << _Fval[iF] << std::endl;
#endif
          }
        }
        
        // Gather derivatives
        for( size_t ie=0; ie<nG; ie++ ){
          Gval[ie] = _FFval[ Grow[ie] ].d( Gcol[ie] );
#ifdef CANON__MINLPSLV_DEBUG_EVAL_GRADIENT
          std::cout << "MINLPSLV::Gval[" << Grow[ie] << "," << Gcol[ie] << "] = " << Gval[ie] << std::endl;
#endif
        }
        break;

      // Compute symbolic derivative
      case NLP::Options::BSYM:
      case NLP::Options::FSYM:
        if( _nP ){
          if( Fval ) _dag->eval( Fop, _dwk, Frow, _Fvar.data(), _Fval.data(), _nX, _Xvar.data(), Xval.data(), _nP, _Pvar.data(), _Pval.data() );
          _dag->eval( Gop, _dwk, nG, Gvar.data(), Gval.data(), _nX, _Xvar.data(), Xval.data(), _nP, _Pvar.data(), _Pval.data() );
        }
        else{
          if( Fval ) _dag->eval( Fop, _dwk, Frow, _Fvar.data(), _Fval.data(), _nX, _Xvar.data(), Xval.data() );
          _dag->eval( Gop, _dwk, nG, Gvar.data(), Gval.data(), _nX, _Xvar.data(), Xval.data() );
        }
#ifdef CANON__MINLPSLV_DEBUG_EVAL_GRADIENT
        for( size_t ie=0; ie<nG; ie++ )
          std::cout << "MINLPSLV::Gval[" << Grow[ie] << "," << Gcol[ie] << "] = " << Gval[ie] << std::endl;
#endif
        break;

      // Other derivative method - error
      default:
        throw Exceptions( Exceptions::INTERN );
    }
  }
  catch(...){
    return false;
  }

  return true;
}

template <typename T>
inline bool
MINLPSLV<T>::_is_integer_feasible
( double const& feastol, double const* Xval )
const
{
  for( size_t i=0; i<_var.size(); i++ ){
    if( !_Xtyp[i] ) continue;
    if( std::fabs( Xval[i] - std::round(Xval[i]) ) > feastol )
      return false;
  }
  return true;
}

template <typename T>
inline bool
MINLPSLV<T>::_is_integer_equal
( double const* Xval, double const* Xref )
const
{
  for( size_t i=0; i<_var.size(); i++ ){
    if( !_Xtyp[i] ) continue;
    if( std::fabs( Xval[i] - Xref[i] ) > options.FEASTOL )
      return false;
  }
  return true;
}

template <typename T>
inline bool
MINLPSLV<T>::_interrupted
( std::chrono::time_point<std::chrono::system_clock> const& tstart )
const
{
  if( stats.to_time( stats.walltime_all + stats.walltime( tstart ) ) > options.TIMELIMIT
   || ( options.MAXITER && _iter >= options.MAXITER ) )
    return true;
  return false;
}

template <typename T>
inline bool
MINLPSLV<T>::_converged
()
const
{
  if( std::fabs( _Zinc - _Zrel ) <= options.CVATOL 
   || std::fabs( _Zinc - _Zrel ) <= 0.5 * options.CVRTOL * std::fabs( _Zinc + _Zrel ) )
    return true;
  return false;
}

template <typename T>
inline int
MINLPSLV<T>::_finalize
( std::chrono::time_point<std::chrono::system_clock> const& tstart,
  STATUS const status, std::ostream& os )
{
  _status = status;
  stats.walltime_all += stats.walltime( tstart );
  _display_final( _iter, stats.walltime( tstart ), os );
  return _status;
}

template <typename T>
inline bool
MINLPSLV<T>::_test_feasible
( double const* Xval, std::ostream& os )
{
  // Test integer feasibility first
  if( !_is_integer_feasible( options.FEASTOL, Xval ) )
    return false;

  // Test other constraint feasibility next
  auto tNLP = stats.start();
  _NLPSLV.restore_model();
  bool flag = _NLPSLV.is_feasible( options.FEASTOL, Xval, _Pval.data() );
  _solution = _NLPSLV.solution();
  stats.walltime_slvnlp += stats.walltime( tNLP );
  return flag;
}

template <typename T>
inline bool
MINLPSLV<T>::_solve_local
( std::chrono::time_point<std::chrono::system_clock> const& tstart,
  double const* Xini, T const* Xbnd, bool const pumpfeas,
  bool const inccut, std::ostream& os )
{
  auto tNLP = stats.start();

  // Modify NLP model for feasibility pump
  double objscal = _objscal;
  if( pumpfeas ){
    for( auto i : _Xint ) _Xref[i].set( _Xrel[i] );
#ifdef CANON__MINLPSLV_DEBUG
  std::cout << "\nFeasibility pump reference: " << std::endl;
  for( auto i : _Xint )
    std::cout << "_Xref[" << i << "] = " << _Xref[i] << std::endl;
  auto sgFfeas = _dag->subgraph( 1, &_Ffeas );
  //_dag->output( sgFfeas );
  std::vector<FFExpr> exFfeas = FFExpr::subgraph( _dag, sgFfeas );
  std::cout << "_Ffeas = " << exFfeas[0] << std::endl;
#endif
    objscal = 1;
    _NLPSLV.set_obj_lazy( BASE_OPT::MIN, _Ffeas );
//    if( inccut && options.INCCUT && !_incumbent.x.empty() )
    if( inccut && !_incumbent.x.empty() )
      _NLPSLV.add_ctr_lazy( _Ftyp[0]==BASE_OPT::MIN? BASE_OPT::LE: BASE_OPT::GE, _Fvar[0] - _Zinc );
  }
  else
    _NLPSLV.restore_model();

  // Local solve from provided initial point
  _solution.reset();
  _NLPSLV.options.TIMELIMIT = options.TIMELIMIT - stats.to_time( stats.walltime_all + stats.walltime( tstart ) );
#ifdef CANON__MINLPSLV_DEBUG
  for( size_t iX=0; iX<_nX; ++iX )
    std::cout << "MINLPSLV::Xini[" << iX << "] = " << Xini[iX] << " in " << Xbnd[iX] << std::endl;
#endif
  _NLPSLV.solve( Xini, Xbnd, _Pval.data() );
  if( _NLPSLV.is_feasible( options.FEASTOL ) )
    _solution = _NLPSLV.solution();

  // Extra local solves from random starting points
  if( _isbnd && options.MSLOC > 1 ){
    _NLPSLV.options.TIMELIMIT = options.TIMELIMIT - stats.to_time( stats.walltime_all + stats.walltime( tstart ) );
    _NLPSLV.solve( options.MSLOC-1, Xbnd, _Pval.data() );
    if( _NLPSLV.is_feasible( options.FEASTOL )
     && (_solution.x.empty() || objscal*_NLPSLV.solution().f[0] < objscal*_solution.f[0]) )
      _solution = _NLPSLV.solution();
  }

  // Compute correction
  _Zcor = 0.;
  if( !_solution.x.empty() && options.CORRINC )
    _Zcor = _NLPSLV.cost_correction();

  stats.walltime_slvnlp += stats.walltime( tNLP );
  return !_solution.x.empty();
}

template <typename T>
inline void
MINLPSLV<T>::_init_master
( T const* Xbnd )
{
  auto tMIP = stats.start();

  // Reset polyhedral image and MIP solver
  _POLenv.reset();
  _POLcutinc  = nullptr;
  _POLcutroot = nullptr;
  _POLenv.options = options.POLIMG;

  // Set polyhedral main variables
  _POLXvar.clear();
  auto itX = _Xvar.begin();
  for( size_t i=0; itX!=_Xvar.end(); ++itX, i++ )
    _POLXvar.push_back( PolVar<T>( &_POLenv, *itX, Xbnd[i], (_Xtyp[i]? false: true) ) );
    //_POLXvar.push_back( PolVar<T>( &_POLenv, *itX, T(_Xlow[i],_Xupp[i]), (_Xtyp[i]? false: true) ) );

  // Set polyhedral slack variables
  _POLSvar.clear();
  _POLScost.clear();
  _POLSvar.push_back( PolVar<T>( &_POLenv, T(-BASE_OPT::INF,BASE_OPT::INF), true ) ); // cost variable
  _POLScost.push_back( 1. ); //_objscal ); // cost coefficient -> always minimize MIP
#ifdef CANON__MINLPSLV_DEBUG
  std::cout << _POLenv;
#endif

  // Reinitialize MIP solver
  _MIPSLV.options = options.MIPSLV;
  //_MIPSLV.set_cuts( &_POLenv, true );

  stats.walltime_slvnlp += stats.walltime( tMIP );
}
  
template <typename T>
inline bool
MINLPSLV<T>::_update_master
( bool const locfeas, bool const pumpfeas, bool const inccut, bool const intrel )
{
  auto tMIP = stats.start();

  // Append new outer-approximation cuts to polyhedral image
  if( locfeas ){
#ifdef CANON__MINLPSLV_DEBUG
    std::cout << "Adding outer-approximation cuts" << std::endl;
    std::cout << _solution;
#endif
    if( !_add_outerapproximation_cuts( _solution.x, _solution.f, _solution.uf ) ){
      stats.walltime_slvnlp += stats.walltime( tMIP );
      return false;
    }
  }

  // Append new integer cut
  if( !locfeas || (options.LINMETH != Options::CVX && intrel) ){
#ifdef CANON__MINLPSLV_DEBUG
    std::cout << "Adding integer cut" << std::endl;
#endif
    if( !_add_integer_cut( _Xrel ) ){
      stats.walltime_slvnlp += stats.walltime( tMIP );
      return false;
    }
  }

  // Append new anticyling cut
  if( pumpfeas ){
#ifdef CANON__MINLPSLV_DEBUG
    std::cout << "Adding anticycling cut" << std::endl;
#endif
    if( !_add_anticycling_cut( _solution.x, _Xrel )
     || (locfeas && !_set_integer_cut( _Xrel, _POLauxvar, _POLauxwei, _auxcst )) ){
      stats.walltime_slvnlp += stats.walltime( tMIP );
      return false;
    }
  }

//  // Update incumbent cut
//  if( inccut && options.INCCUT ){
//#ifdef CANON__MINLPSLV_DEBUG
//    std::cout << "Adding incumbent cut" << std::endl;
//#endif
//    if( !_add_incumbent_cut() ){
//      stats.walltime_slvnlp += stats.walltime( tMIP );
//      return false;
//    }
//  }

  // Append new root-relaxation cut
  if( _iter == 1 && options.ROOTCUT ){
#ifdef CANON__MINLPSLV_DEBUG
    std::cout << "Adding root-node cut" << std::endl;
#endif
    if( !_add_outerapproximation_cuts( _rootrel.x, _rootrel.f, _rootrel.uf ) ){
      stats.walltime_slvnlp += stats.walltime( tMIP );
      return false;
    }
//    if( !_add_rootnode_cut() ){
//      stats.walltime_slvnlp += stats.walltime( tMIP );
//      return false;
//    }
  }
  
  // Update master MIP problem 
  _MIPSLV.set_cuts( &_POLenv, true );//false );
  if( pumpfeas )
    _MIPSLV.set_objective( _POLauxvar.size(), _POLauxvar.data(), _POLauxwei.data(), BASE_OPT::MIN );    
  else
    _MIPSLV.set_objective( _POLSvar.size(), _POLSvar.data(), _POLScost.data(), BASE_OPT::MIN );
#ifdef CANON__MINLPSLV_DEBUG
    std::cout << _POLenv;
#endif

  stats.walltime_slvnlp += stats.walltime( tMIP );
  return true;
}

//template <typename T>
//inline bool
//MINLPSLV<T>::_add_rootnode_cut
//()
//{
//  double const Zrel = (_Ftyp[0]==BASE_OPT::MIN? _Zrel: -_Zrel );
//  _POLcutroot = *_POLenv.add_cut( nullptr, PolCut<T>::GE, Zrel, _POLSvar.front(), 1. );
//  return true;
//}

//template <typename T>
//inline bool
//MINLPSLV<T>::_add_incumbent_cut
//()
//{
//  double const Ztol = 0; //std::max( options.CVATOL, 0.5 * options.CVRTOL * std::fabs( _Zinc + _Zrel ) );
//  double const Zcor = (_Ftyp[0]==BASE_OPT::MIN? _Zinc-Ztol: -_Zinc+Ztol );
//  if( !_POLcutinc ) // create new incumbent cut
//    _POLcutinc = *_POLenv.add_cut( nullptr, PolCut<T>::LE, Zcor, _POLSvar.front(), 1. );
//  else              // update existing incumbent cut
//    _POLcutinc->rhs() = Zcor;
//  return true;
//}

template <typename T>
inline bool
MINLPSLV<T>::_add_outerapproximation_cuts
( std::vector<double> const& Xval, std::vector<double>& Fval, std::vector<double>& Fmul )
{
  // Initialize cuts
  _POLcuts.assign( _nF, nullptr );
  for( size_t i=0; i<_nF; i++ ){
  
    // Only add linear cuts at first iteration
    bool islin = (_Fnlin.find(i) == _Fnlin.end()? true: false);
    if( _iter > 1 && islin ) continue;

    // Define cut type: objective
    if( !i ){
      if( islin ) switch( _Ftyp[0] ){
        case BASE_OPT::MIN: _POLcuts[0] = *_POLenv.add_cut( nullptr, PolCut<T>::LE, -_Fval[0], _POLSvar.front(), -1. ); continue;
        case BASE_OPT::MAX: _POLcuts[0] = *_POLenv.add_cut( nullptr, PolCut<T>::GE, -_Fval[0], _POLSvar.front(),  1. ); continue;
        default: return false;
      }
      else switch( _Ftyp[0] ){
        case BASE_OPT::MIN: _POLcuts[0] = *_POLenv.add_cut( nullptr, PolCut<T>::LE, -Fval[0], _POLSvar.front(), -1. ); continue;
        case BASE_OPT::MAX: _POLcuts[0] = *_POLenv.add_cut( nullptr, PolCut<T>::GE, -Fval[0], _POLSvar.front(),  1. ); continue;
        default: return false;
      }
    }

    // Define cut type: linear and convex constraints
    if( islin ) switch( _Ftyp[i] ){
      case BASE_OPT::EQ: _POLcuts[i] = *_POLenv.add_cut( nullptr, PolCut<T>::EQ, -_Fval[i] ); continue;
      case BASE_OPT::LE: _POLcuts[i] = *_POLenv.add_cut( nullptr, PolCut<T>::LE, -_Fval[i] ); continue;
      case BASE_OPT::GE: _POLcuts[i] = *_POLenv.add_cut( nullptr, PolCut<T>::GE, -_Fval[i] ); continue;
      default: return false;
    }
    else if( options.LINMETH == Options::CVX ) switch( _Ftyp[i] ){
      case BASE_OPT::EQ: _POLcuts[i] = *_POLenv.add_cut( nullptr, PolCut<T>::EQ, -Fval[i] ); continue;
      case BASE_OPT::LE: _POLcuts[i] = *_POLenv.add_cut( nullptr, PolCut<T>::LE, -Fval[i] ); continue;
      case BASE_OPT::GE: _POLcuts[i] = *_POLenv.add_cut( nullptr, PolCut<T>::GE, -Fval[i] ); continue;
      default: return false;
    }

    // Define cut type: nonlinear constraints
    if( _iter > 1 ){
      switch( _Ftyp[i] ){ // Active nonlinear constraints only
        case BASE_OPT::LE: if( Fval[i] < -options.FEASTOL ) continue;
        case BASE_OPT::GE: if( Fval[i] >  options.FEASTOL ) continue;
        default: break;
      }
    }
    if( options.LINMETH == Options::PENAL ){
      _POLSvar.push_back( PolVar<T>( &_POLenv, T(0.,BASE_OPT::INF), true ) ); // slack variable
      _POLScost.push_back( options.PENSOFT * std::fabs(Fmul[i]) ); // slack cost coefficient
      switch( _Ftyp[i] ){
        case BASE_OPT::LE: _POLcuts[i] = *_POLenv.add_cut( nullptr, PolCut<T>::LE, -Fval[i], _POLSvar.back(), -1. ); continue;
        case BASE_OPT::GE: _POLcuts[i] = *_POLenv.add_cut( nullptr, PolCut<T>::GE, -Fval[i], _POLSvar.back(),  1. ); continue;
        case BASE_OPT::EQ:
          if( _objscal * Fmul[i] < 0 ) _POLcuts[i] = *_POLenv.add_cut( nullptr, PolCut<T>::LE, -Fval[i], _POLSvar.back(), -1. );
          else                         _POLcuts[i] = *_POLenv.add_cut( nullptr, PolCut<T>::GE, -Fval[i], _POLSvar.back(),  1. );
          continue;
        default: return false;
      }
    }
  }

  // Populate linear cuts
  if( _iter <= 1 ){
    for( size_t ie=0; ie<_nA; ie++ ){
      if( _Aval[ie] == 0. ) continue;
      _POLcuts[_iAfun[ie]]->append( _POLXvar[_jAvar[ie]], _Aval[ie] ).rhs();
    }
  }
  
  if( _Fnlin.empty() ){
#ifdef CANON__MINLPSLV_DEBUG
    for( size_t i=0; i<_nF; i++ )
      if( _POLcuts[i] ) std::cout << " _POLcuts[" << i << "]: " << *_POLcuts[i] << std::endl;
    int dum; std::cout << "PRESS 1 TO CONTINUE"; std::cin >> dum;
#endif
    return true;
  }


  // Update nonlinear function derivatives
  if( !_eval_gradient( Xval, _Fnlin, 0, _iGfun, _jGvar, _Gvar, _Gval, _Fnlop, _Gop ) )
    return false;

  // Populate linearized nonlinear cuts
  for( size_t ie=0; ie<_nG; ie++ ){
    if( !_POLcuts[_iGfun[ie]] || _Gval[ie] == 0. ) continue;
    _POLcuts[_iGfun[ie]]->append( _POLXvar[_jGvar[ie]], _Gval[ie] ).rhs() += _Gval[ie] * Xval[_jGvar[ie]];
  }

#ifdef CANON__MINLPSLV_DEBUG
  for( size_t i=0; i<_nF; i++ )
    if( _POLcuts[i] ) std::cout << " _POLcuts[" << i << "]: " << *_POLcuts[i] << std::endl;
  int dum; std::cout << "PRESS 1 TO CONTINUE"; std::cin >> dum;
#endif
  return true;
}

template <typename T>
inline bool
MINLPSLV<T>::_add_integer_cut
( std::vector<double> const& Xint )
{
  // Add constraints for the linear cut: \|y-\bar{y}\|_1 \geq 1
  if( !_set_integer_cut( Xint, _POLauxvar, _POLauxwei, _auxcst ) ) return false;
  _POLenv.add_cut( nullptr, PolCut<T>::GE, 1-_auxcst, _POLauxvar.size(), _POLauxvar.data(), _POLauxwei.data() );
  return true;
}

template <typename T>
inline bool
MINLPSLV<T>::_set_integer_cut
( std::vector<double> const& Xint, std::vector<PolVar<T>>& linvar,
  std::vector<double>& linwei, double& cst )
{
  // Add linear cut: \|y-\bar{y}\|_1 \geq 1
  cst = 0.;
  linvar.clear();
  linwei.clear();
  for( auto const& j: _Xint ){
    double XjL = std::ceil( Op<T>::l( _Xbnd[j] ) );
    double XjU = std::floor( Op<T>::u( _Xbnd[j] ) );
    if( Xint[j] <= XjL + options.FEASTOL ){
    //if( Xint[j] <= std::ceil(_Xlow[j]) + options.FEASTOL ){
      linvar.push_back( _POLXvar[j] );
      linwei.push_back( 1. );
      cst -= XjL; //std::ceil(_Xlow[j]);
    }
    else if( Xint[j] >= XjU - options.FEASTOL ){
    //else if( Xint[j] >= std::floor(_Xupp[j]) - options.FEASTOL ){
      linvar.push_back( _POLXvar[j] );
      linwei.push_back( -1. );
      cst += XjU; //std::ceil(_Xupp[j]);
    }
    else{
      PolVar<T> POLWvar( &_POLenv, T(0.,BASE_OPT::INF), true );
      linvar.push_back( POLWvar );
      linwei.push_back( 1. );
      _POLenv.add_cut( nullptr, PolCut<T>::GE, Xint[j], _POLXvar[j], 1., POLWvar,  1. );
      _POLenv.add_cut( nullptr, PolCut<T>::LE, Xint[j], _POLXvar[j], 1., POLWvar, -1. );
      PolVar<T> POLNvar( &_POLenv, T(0.,1.), false );
      double M1 = 2 * ( Xint[j] - XjL );
      double M2 = 2 * ( XjU - Xint[j] );
      //double M1 = 2 * ( Xint[j] - std::ceil(_Xlow[j]) );
      //double M2 = 2 * ( std::floor(_Xupp[j]) - Xint[j] );
      _POLenv.add_cut( nullptr, PolCut<T>::GE, Xint[j]-M1, _POLXvar[j], 1., POLWvar, -1., POLNvar, -M1 );
      _POLenv.add_cut( nullptr, PolCut<T>::LE, Xint[j],    _POLXvar[j], 1., POLWvar,  1., POLNvar, -M2 );
    }
  }

  return true;
}

template <typename T>
inline bool
MINLPSLV<T>::_add_anticycling_cut
( std::vector<double> const& Xval, std::vector<double> const& Xrel )
{
  // Add linear cut: [\bar{y}-\hat{y}]^T[y-\hat{y}] \geq 0
  auto ACcut = *_POLenv.add_cut( nullptr, PolCut<T>::GE, 0. );
  for( auto const& j: _Xint )
    ACcut->append( _POLXvar[j], Xval[j]-Xrel[j] ).rhs() += Xval[j]*(Xval[j]-Xrel[j]);

  return true;
}

template <typename T>
inline int
MINLPSLV<T>::_solve_master
( std::chrono::time_point<std::chrono::system_clock> const& tstart )
{
  auto tMIP = stats.start();

  // Setup and solve master MIP problem
  _MIPSLV.options.TIMELIMIT = options.TIMELIMIT - stats.to_time( stats.walltime_all + stats.walltime( tstart ) );
  _MIPSLV.solve();

  stats.walltime_slvmip += stats.walltime( tMIP );
  return _MIPSLV.get_status();
}

template <typename T>
inline int
MINLPSLV<T>::_propagate_bounds
( T* Xbnd )
{
  auto tCP = stats.start();
#ifdef CANON__MINLPSLV_DEBUG
  std::cout << "MINLPSLV<T>::_propagate_bounds::_dag = " << _dag << std::endl;
  auto sgF = _dag->subgraph( _nF-1, _Fvar.data()+1 );
  //_dag->output( sgF );
  std::vector<FFExpr> exF = FFExpr::subgraph( _dag, sgF );
  //for( auto exFi : exF ) std::cout << exFi << std::endl;
  for( size_t i=0; i<_nX; i++ )
    std::cout << "X[" << i << "] = " << _Xvar[i] << " in " << Xbnd[i] << std::endl;
  for( size_t i=1; i<_nF; i++ )
    std::cout << "F[" << i << "] = " << exF[i-1] << " in " << _Fbnd[i] << std::endl;
  std::cout << "}" << std::endl;
#endif

  // Apply constraint propagation
  int flag = 0;
  for( size_t i=0; i<_nP; i++ )
    _Pvar[i].set( _Pval[i] );
  try{
    auto Fbnd = _Fbnd; // Local copy, otherwise _Fbnd may no longer provide globally valid bounds
    flag = _dag->reval( _CPbnd, _nF-1, _Fvar.data()+1, Fbnd.data()+1, _nX, _Xvar.data(),
                        Xbnd, _IINF, options.CPMAX, options.CPTHRES );
    //flag = _dag->reval( _CPbnd, _Flin, _Fvar.data(), Fbnd.data(), _nX, _Xvar.data(),
    //                    Xbnd, _IINF, options.CPMAX, options.CPTHRES );
  }
  catch(...){ std::cout << "Exception caught\n"; }
  for( size_t i=0; i<_nP; i++ )
    _Pvar[i].unset();
#ifdef CANON__MINLPSLV_DEBUG
  std::cout << "\nVariable Domain: " << flag << std::endl;
  for( size_t i=0; i<_nX; i++ )
    std::cout << _Xvar[i] << " X[" << i << "] = " << Xbnd[i] << std::endl;
#endif

  stats.walltime_setup += stats.walltime( tCP );
  return flag;
}

template <typename T>
inline typename SBBSLV<T>::STATUS
MINLPSLV<T>::subproblems
( typename SBBSLV<T>::TASK const task, SBBNode<T>* node,
  std::vector<double>& p, double& f, double const& INC,
  typename SBBSLV<T>::WorkerContextBase* wctx, std::ostream& os )
{
  typename SBBSLV<T>::STATUS status = SBBSLV<T>::FATAL;
  WorkerContext* wctxloc = static_cast<WorkerContext*>( wctx );
  MINLPSLV<T>* wrk = wctxloc? wctxloc->solver.get(): this;
  //std::cout << "MINLPSLV<T>::subproblems::wrk = " << wrk << std::endl;
  Stats stats_before = wrk->stats;

  // Compute local solution
  if( (task == SBBSLV<T>::UPPERBD && _objscal > 0.) 
   || (task == SBBSLV<T>::LOWERBD && _objscal < 0.) ){

    if( wrk->_roundf ){
      wrk->_roundf( wrk->_Xtyp.size(), wrk->_Xtyp.data(), p.data() );
#ifdef CANON__MINLPSLV_DEBUG
      std::cout << std::scientific << std::setprecision(4);
      std::cout << "Rounded point:\n@";
      for( auto const& pi : p ) std::cout << " " << pi;
      std::cout << std::endl;
#endif
      if( wrk->_test_feasible( p.data(), os ) ){
        f = wrk->_NLPSLV.cost_value( p.data(), _Pval.data() ) + wrk->_Zcor;
        //f = wrk->_solution.f[0] + wrk->_Zcor;
        status = SBBSLV<T>::NORMAL;
#ifdef CANON__MINLPSLV_DEBUG
        std::cout << "f = " << f << std::endl;
#endif
      }
      else
        status = SBBSLV<T>::FAILURE;
    }
    else
      status = SBBSLV<T>::FAILURE;
  }

  // compute relaxed solution
  else if( (task == SBBSLV<T>::UPPERBD && _objscal < 0.) 
        || (task == SBBSLV<T>::LOWERBD && _objscal > 0.) ){

#ifdef CANON__MINLPSLV_DEBUG
    std::cout << std::scientific << std::setprecision(4);
    std::cout << "Initial point:\n@";
    for( auto const& pi : p ) std::cout << " " << pi;
    std::cout << std::endl;
    std::cout << std::scientific << std::setprecision(4);
    std::cout << "Range:\n";
    for( auto const& Xbndi : node->P() ) std::cout << " " << Xbndi << std::endl;
    std::cout << std::endl;
    { int dum; std::cout << "PAUSED --"; std::cin >> dum; } 
#endif

    if( wrk->_solve_local( _tstart, p.data(), node->P().data(), false, false, os ) ){
#ifdef CANON__MINLPSLV_DEBUG
      std::cout << "Relaxed solution:\n" << wrk->_solution;
      { int dum; std::cout << "PAUSED --"; std::cin >> dum; } 
#endif
      p = wrk->_solution.x;
      f = wrk->_solution.f[0] + wrk->_Zcor;
      status = SBBSLV<T>::NORMAL;
    }
    else //if( wrk->_NLPSLV.get_status() == NLP::STATUS::INFEASIBLE )
      status = SBBSLV<T>::INFEASIBLE;
    //else
    //  status = SBBSLV<T>::FAILURE;
  }

  // assess feasibility
  else if( task == SBBSLV<T>::FEASTEST ){
    if( wrk->_test_feasible( p.data(), os ) )
      status = SBBSLV<T>::NORMAL;
    else
      status = SBBSLV<T>::INFEASIBLE;
#ifdef CANON__MINLPSLV_DEBUG
    std::cout << "Feasibility test: " << status << std::endl;
#endif
  }

  // perform preprocessing
  else if( task == SBBSLV<T>::PREPROC ){
#ifdef CANON__MINLPSLV_DEBUG
    std::cout << std::scientific << std::setprecision(4);
    std::cout << "Original range:\n";
    for( auto const& Xbndi : node->P() ) std::cout << " " << Xbndi << std::endl;
    std::cout << std::endl;
    //{ int dum; std::cout << "PAUSED --"; std::cin >> dum; } 
#endif
    // propagate bounds
    if( wrk->options.CPMAX && wrk->_propagate_bounds( node->P().data() ) < 0 )
      status = SBBSLV<T>::INFEASIBLE;
    else{
      status = SBBSLV<T>::NORMAL;
      // round integer bounds -> this can cut-off the optimum due to rounding
      //for( auto const& i : wrk->_Xint ){
      //  if( std::ceil( Op<T>::l( node->P(i) ) ) > std::floor( Op<T>::u( node->P(i) ) ) ){
      //    status = SBBSLV<T>::INFEASIBLE;
      //    break;
      //  }
      //  node->P(i) = T( std::ceil( Op<T>::l( node->P(i) ) ), std::floor( Op<T>::u( node->P(i) ) ) );
      //}
#ifdef CANON__MINLPSLV_DEBUG
      std::cout << std::scientific << std::setprecision(4);
      std::cout << "Preprocessed range:\n";
      for( auto const& Xbndi : node->P() ) std::cout << " " << Xbndi << std::endl;
      std::cout << std::endl;
      { int dum; std::cout << "PAUSED --"; std::cin >> dum; } 
#endif
    }
  }

  // perform postprocessing
  else if( task == SBBSLV<T>::POSTPROC )
    status = SBBSLV<T>::NORMAL;

  // other
  else
    status = SBBSLV<T>::FATAL;

  if( wctxloc ) _accumulate_worker_stats( stats_before, wrk->stats );
  return status;
}

template <typename T>
inline int
MINLPSLV<T>::optimize
(  double const* Xini, T const* Xbnd, double const* Pval, ROUND const& f, std::ostream& os )
{
  if( !_issetup ) throw Exceptions( Exceptions::SETUP );

  // A solve starts here: the statistics keep the time of the setup only -- not the time of the
  // earlier solves, which options.TIMELIMIT does not count either
  stats.reset();
  stats.walltime_all = stats.walltime_setup = _tsetup;
  _tstart = stats.start();
  _roundf = f;
  _iter = 0;
  _Zinc =  _objscal * BASE_OPT::INF;
  _Zrel = -_objscal * BASE_OPT::INF;
  _incumbent.reset();

  // Update parameter values
  if( !_Pvar.empty() && !Pval ) throw Exceptions( Exceptions::PARAM );
  if( Pval ) _Pval.assign( Pval, Pval+_nP );
#ifdef CANON__MINLPSLV_DEBUG
  for( size_t i=0; !Pvar.empty() && P0 && i<_nP; i++ )
    std::cout << "  Pval[" << i << "] = " << Pval[i] << std::endl;
#endif

  // Model is NLP
  if( !_ismip && !_Fnlin.empty() )
    return _optimize_nlp( !Xini && !_Xini.empty()? _Xini.data(): Xini, Xbnd, os ); 

  // Update linear constraint coefficients
  _Fval.assign( _nF, 0. );
  if( !_eval_gradient( _X0, _Flin, 1, _iAfun, _jAvar, _Avar, _Aval, _Flop, _Aop ) )
    throw Exceptions( Exceptions::LINCOEF );

  // Model is MIP
  if( _Fnlin.empty() ){
    _require_mip();
    return _optimize_mip( !Xini && !_Xini.empty()? _Xini.data(): Xini, Xbnd, os ); 
  }

  // Search strategy
  int flag = 0;
  switch( options.SEARCHALG ){
    case Options::OA:
      _require_mip();
      flag = _optimize_oa( !Xini && !_Xini.empty()? _Xini.data(): Xini, Xbnd, os );
      break;

    case Options::BB:
      flag = _optimize_bb( !Xini && !_Xini.empty()? _Xini.data(): Xini, Xbnd, os );
      break;

    default:
      throw Exceptions( Exceptions::SEARCHALG );
  }

  return flag;
}

template <typename T>
inline void
MINLPSLV<T>::_incumbent_mip
()
{
  _Zinc = _objscal * _MIPSLV.get_variable( _POLSvar.front() );
  _incumbent.f.assign( { _Zinc } );
  _incumbent.x.resize( _nX );
  for( size_t i=0; i<_nX; i++ ){
    //std::cout << "Retrieve " << _POLXvar[i] << "(DAG: " << _POLXvar[i].var() << ")" << std::endl;
    try{
      _incumbent.x[i] = _MIPSLV.get_variable( _POLXvar[i] );
    }
    catch( typename MIP::Exceptions const& e ){
      // A variable that is in no cut is not in the master MIP, where it is free within its
      // bounds; any other error is passed on
      if( e.ierr() != MIP::Exceptions::VARIABLE ) throw;
#ifdef CANON__MINLPSLV_DEBUG
      std::cerr << "**MINLPSLV: Variable " << _POLXvar[i] << "(DAG: " << _POLXvar[i].var() << ") not in master MIP" << std::endl; 
#endif
      _incumbent.x[i] = _free_value( i );
    }
  }
}

template <typename T>
inline int
MINLPSLV<T>::_optimize_mip
(  double const* Xini, T const* Xbnd, std::ostream& os )
{
  if( !_Fnlin.empty() ) return STATUS::FAILURE;

  // Initialize and reduce variable bounds
  _Xbnd.resize( _nX );
  for( size_t i=0; i<_nX; i++ ){
    _Xbnd[i] = T( _Xlow[i], _Xupp[i] );
    if( Xbnd && !Op<T>::inter( _Xbnd[i], Xbnd[i], _Xbnd[i] ) )
      return _finalize( _tstart, STATUS::INFEASIBLE );
  }
  if( options.CPMAX && _propagate_bounds( _Xbnd.data() ) < 0 )
    return _finalize( _tstart, STATUS::INFEASIBLE );
#ifdef CANON__MINLPSLV_DEBUG
  std::cout << std::scientific << std::setprecision(4);
  std::cout << "Initial range:\n";
  for( auto const& Xbndi : _Xbnd ) std::cout << " " << Xbndi << std::endl;
  std::cout << std::endl;
  { int dum; std::cout << "PAUSED --"; std::cin >> dum; } 
#endif

  // Initialize and solve MIP problem
  _init_master( _Xbnd.data() );
  _iter = 0;
  if( !_update_master( true, false, false, false ) )
      return _finalize( _tstart, STATUS::ABORTED );

  // Solve MIP problem; the time of the solve is added to the statistics by _finalize
  int flag =  _solve_master( _tstart ); 

  switch( flag ){
    case MIP::OPTIMAL:
      _incumbent_mip();
      return _finalize( _tstart, STATUS::SUCCESSFUL );
    case MIP::TIMELIMIT:
      // no incumbent if the time limit came before a feasible point
      if( _MIPSLV.has_solution() ) _incumbent_mip();
      return _finalize( _tstart, STATUS::INTERRUPTED );
    case MIP::INFEASIBLE:
      _Zinc = _Zrel = _objscal * BASE_OPT::INF;
      return _finalize( _tstart, STATUS::INFEASIBLE );
    case MIP::UNBOUNDED:
      _Zinc = _Zrel = -_objscal * BASE_OPT::INF;
      return _finalize( _tstart, STATUS::UNBOUNDED );
    default:
      return _finalize( _tstart, STATUS::FAILURE );
  }
}

template <typename T>
inline int
MINLPSLV<T>::_optimize_nlp
(  double const* Xini, T const* Xbnd, std::ostream& os )
{
  if( _ismip ) return STATUS::FAILURE;

  // Initialize and reduce variable bounds
  _Xbnd.resize( _nX );
  for( size_t i=0; i<_nX; i++ ){
    _Xbnd[i] = T( _Xlow[i], _Xupp[i] );
    if( Xbnd && !Op<T>::inter( _Xbnd[i], Xbnd[i], _Xbnd[i] ) )
      return _finalize( _tstart, STATUS::INFEASIBLE );
  }
  if( options.CPMAX && _propagate_bounds( _Xbnd.data() ) < 0 )
    return _finalize( _tstart, STATUS::INFEASIBLE );
#ifdef CANON__MINLPSLV_DEBUG
  std::cout << std::scientific << std::setprecision(4);
  std::cout << "Initial range:\n";
  for( auto const& Xbndi : _Xbnd ) std::cout << " " << Xbndi << std::endl;
  std::cout << std::endl;
  { int dum; std::cout << "PAUSED --"; std::cin >> dum; } 
#endif

  // Solve NLP model
  is_bounded( BASE_OPT::INF/10 ); // set _isbnd flag
  bool locfeas = _solve_local( _tstart, Xini, _Xbnd.data(), false, false, os ); // time added by _finalize

  if( !locfeas ){
    _Zinc = _objscal * BASE_OPT::INF;
    return _finalize( _tstart, STATUS::INFEASIBLE );
  }
  
  _incumbent = _solution;
  _Zinc = _incumbent.f[0];
  return _finalize( _tstart, STATUS::SUCCESSFUL );
}

template <typename T>
inline int
MINLPSLV<T>::_optimize_bb
(  double const* Xini, T const* Xbnd, std::ostream& os )
{
  // Initialize and reduce variable bounds
  _Xbnd.resize( _nX );
  for( size_t i=0; i<_nX; i++ ){
    _Xbnd[i] = T( _Xlow[i], _Xupp[i] );
    if( Xbnd && !Op<T>::inter( _Xbnd[i], Xbnd[i], _Xbnd[i] ) )
      return _finalize( _tstart, STATUS::INFEASIBLE );
  }
  if( options.CPMAX && _propagate_bounds( _Xbnd.data() ) < 0 )
    return _finalize( _tstart, STATUS::INFEASIBLE );
#ifdef CANON__MINLPSLV_DEBUG
  std::cout << std::scientific << std::setprecision(4);
  std::cout << "Initial range:\n";
  for( auto const& Xbndi : _Xbnd ) std::cout << " " << Xbndi << std::endl;
  std::cout << std::endl;
  { int dum; std::cout << "PAUSED --"; std::cin >> dum; } 
#endif

  // Call B&B solver
  is_bounded( BASE_OPT::INF/10 ); // set _isbnd flag
  _set_options_sbbslv();        // setting SBBSLV solver options
  int flag = SBBSLV<T>::solve( std::get<0>(_obj)[0], _nX, _Xbnd.data(), Xini, nullptr,
                               _Xtyp.data(), _Xcnt, os );

  // Recover optimal solution value and solution point from SBBSLV incumbent
  auto inc = SBBSLV<T>::get_incumbent_copy();
  if( !inc.second.empty() ){
    _incumbent.x = std::move( inc.second );
    _Zinc = inc.first;
    _incumbent.f.assign( { _Zinc } );
  }

  // Map SBBSLV status to MINLPSLV status
  switch( flag ){
    case SBBSLV<T>::NORMAL:
      return _finalize( _tstart, _incumbent.x.empty()? STATUS::INFEASIBLE: STATUS::SUCCESSFUL, os );
    case SBBSLV<T>::INFEASIBLE:
      return _finalize( _tstart, STATUS::INFEASIBLE, os );
    case SBBSLV<T>::FAILURE:
      return _finalize( _tstart, _incumbent.x.empty()? STATUS::FAILURE: STATUS::INTERRUPTED, os );
    case SBBSLV<T>::FATAL: default:
      return _finalize( _tstart, STATUS::ABORTED, os );
  }
}

template <typename T>
inline int
MINLPSLV<T>::_optimize_oa
(  double const* Xini, T const* Xbnd, std::ostream& os )
{
  //auto tstart = stats.start();

  // Initialization
  _display_init( os );

  // Initialize and reduce variable bounds
  bool locfeas = true;
  _Xbnd.resize( _nX );
  for( size_t i=0; i<_nX; i++ ){
    _Xbnd[i] = T( _Xlow[i], _Xupp[i] );
    if( Xbnd && !Op<T>::inter( _Xbnd[i], Xbnd[i], _Xbnd[i] ) ){
      locfeas = false;
      break;
    }
  }
  int cpflag = 0;
  if( locfeas && options.CPMAX ){
    cpflag = _propagate_bounds( _Xbnd.data() );
    if( cpflag < 0 ){
      locfeas = false;
      _Zrel = _objscal * BASE_OPT::INF;
    }
  }

  // Solve relaxed MINLP model
  if( locfeas ){
    is_bounded( BASE_OPT::INF/10 ); // set _isbnd flag
    locfeas = _solve_local( _tstart, Xini, _Xbnd.data(), false, false, os );
  }
#ifdef CANON__MINLPSLV_DEBUG
  //std::cout << _solution;
  std::cout << "_Zloc = " << _solution.f[0] << std::endl;
  for( size_t i=0; i<_nX; i++ )
    if( std::fabs(_solution.x[i]) > 1e-5 )
      std::cout << "_Xloc[" << i << "] = " << _solution.x[i] << std::endl;
#endif

  // Update bounds
  bool intrel = false;
  if( locfeas ){
    _rootrel = _solution;
    _Zrel  = _solution.f[0];
    _Xrel  = _solution.x;
    _Xbndi = _Xbnd;
    if( _is_integer_feasible( options.FEASTOL, _Xrel.data() ) ){
      _incumbent = _solution;
      _Zinc = _incumbent.f[0];
      intrel = true;
    }
    else if( _roundf ){
      //SOLUTION_OPT soltmp = _solution; // temporary storage
      _roundf( _Xtyp.size(), _Xtyp.data(), _solution.x.data() );
      if( _is_integer_feasible( options.FEASTOL, _solution.x.data() ) ){
        if( _Xint.size() < _nX ){
          for( auto const& i: _Xint ) _Xbndi[i] = _solution.x[i];
          if( _solve_local( _tstart, _solution.x.data(), _Xbndi.data(), false, false, os ) ){
            _incumbent = _solution;
            _Zinc = _incumbent.f[0];
            intrel = true;
          }
        }
        else if( _test_feasible( _solution.x.data(), os ) ){
          _incumbent = _solution;
          _Zinc = _incumbent.f[0];
          intrel = true;      
        }
      }
      // Restore relaxed solution if rounding unsuccessful
      if( !intrel ){
        //_solution = soltmp;
        _solution = _rootrel; 
        _incumbent.reset();
      }
    }
  }
  else{
    _Zrel = _objscal * BASE_OPT::INF;
  }
  bool updinc = !_incumbent.x.empty();
  
  // Intermediate display
  _display_add( _iter );
  if( !locfeas )                _display_add( "i");
  else if( updinc && cpflag>0 ) _display_add( "r*");
  else if( updinc )             _display_add( "*" );
  else if( cpflag )             _display_add( "r" );
  else                          _display_add( " " );
  _display_add( _Zinc );
  _display_add( _Zrel );
  _display_add( _tstart );
  _display_flush( os );

  // Termination tests
  if( !locfeas )
    return _finalize( _tstart, STATUS::INFEASIBLE );
  if( !_ismip )
    return _finalize( _tstart, STATUS::SUCCESSFUL );
  if( _interrupted( _tstart ) )
    return _finalize( _tstart, STATUS::INTERRUPTED );
  
  // Initialize master MIP subproblem
  _init_master( _Xbnd.data() );

  // Main loop
  bool pumpfeas = false, stopiter = false;
  for( ++_iter; !stopiter && !_converged() ; ++_iter ){

    // Update master MIP subproblem
    if( !_update_master( locfeas, pumpfeas, updinc, intrel ) )
      return _finalize( _tstart, STATUS::ABORTED );

    // Solve master MIP subproblem
    switch( _solve_master( _tstart ) ){
      case MIP::OPTIMAL:
        break;
      case MIP::INFEASIBLE:
        _Zrel = _objscal * BASE_OPT::INF;
        return _finalize( _tstart, STATUS::INFEASIBLE );
      case MIP::UNBOUNDED:
        return _finalize( _tstart, STATUS::UNBOUNDED );
      case MIP::TIMELIMIT:
        return _finalize( _tstart, STATUS::INTERRUPTED );
      default:
        return _finalize( _tstart, STATUS::FAILURE );
    }

    // Retrieve MIP solution
    if( !pumpfeas )
      _Zrel = _objscal * _MIPSLV.get_variable( _POLSvar.front() );
    for( size_t i=0; i<_nX; i++ ){
      //std::cout << "Retrieve " << _POLXvar[i] << "(DAG: " << _POLXvar[i].var() << ")" << std::endl;
      try{
        _Xrel[i] = _MIPSLV.get_variable( _POLXvar[i] );
      }
      catch( typename MIP::Exceptions const& e ){
        // A variable that is in no cut is not in the master MIP, where it is free within its
        // bounds; any other error is passed on
        if( e.ierr() != MIP::Exceptions::VARIABLE ) throw;
#ifdef CANON__MINLPSLV_DEBUG
        std::cerr << "**MINLPSLV: Variable " << _POLXvar[i] << "(DAG: " << _POLXvar[i].var() << ") not in master MIP" << std::endl; 
#endif
        _Xrel[i] = _free_value( i );
      }
    }
#ifdef CANON__MINLPSLV_DEBUG
    std::cout << "_Zrel = " << _Zrel << std::endl;
    for( size_t i=0; i<_nX; i++ )
      if( std::fabs(_Xrel[i]) > 1e-5 )
        std::cout << "_Xrel[" << i << "] = " << _Xrel[i] << std::endl;
#endif
    locfeas = true; // reinitialize to not add integer cut to master MIP subproblem during feasibility pump
    intrel  = true; // reinitialize to enable integer cut to master MIP subproblem
    
    // Interrupt if master and local bounds cross each other
    if( !_incumbent.x.empty() && _objscal*_Zrel >= _objscal*_Zinc ){
      updinc   = false;
      stopiter = true;
    }
    
    // Apply feasibility pump if NLP model found infeasible at current MIP integer fixing
    else if( pumpfeas ){
      if( !_solve_local( _tstart, _Xrel.data(), _Xbnd.data(), true, !locfeas, os ) )
        return _finalize( _tstart, STATUS::FAILURE ); // may not be infeasible unless MINLP is infeasible
#ifdef CANON__MINLPSLV_DEBUG
      std::cout << _solution;
#endif

      // Interrupt feasibilitity pump and solve local NLP model
      if( _is_integer_equal( _solution.x.data(), _Xrel.data() ) ){
        pumpfeas = false;
        if( _Xint.size() < _nX ){
          for( auto const& i: _Xint ) _Xbndi[i] = _Xrel[i];
          if( !_solve_local( _tstart, _solution.x.data(), _Xbndi.data(), false, false, os ) )
            return _finalize( _tstart, STATUS::FAILURE ); // may not be infeasible after feasibility pump
        }
        else if( !_test_feasible( _solution.x.data(), os ) )
          return _finalize( _tstart, STATUS::FAILURE ); // may not be infeasible after feasibility pump
#ifdef CANON__MINLPSLV_DEBUG
        std::cout << _solution;
#endif

        // Update incumbent
        updinc = false;
        if( locfeas && _objscal*_Zinc > _objscal*_solution.f[0] ){
          updinc = true;
          _Zinc = _solution.f[0];
          _incumbent = _solution;
        }
      }
    }
    
    // Solve local NLP model at current MIP integer fixing outside feasibility pump
    else{
      if( _Xint.size() < _nX ){
        for( auto const& i: _Xint ) _Xbndi[i] = _Xrel[i];
        locfeas = _solve_local( _tstart, _Xrel.data(), _Xbndi.data(), false, false, os );
      }
      else
        locfeas = _test_feasible( _Xrel.data(), os );
#ifdef CANON__MINLPSLV_DEBUG
      //std::cout << _solution;
      std::cout << "_Zloc = " << _solution.f[0] << std::endl;
      for( size_t i=0; i<_nX; i++ )
        if( std::fabs(_solution.x[i]) > 1e-5 )
          std::cout << "_Xloc[" << i << "] = " << _solution.x[i] << std::endl;
#endif
 
      // Enable feasbility pump
      if( !locfeas && options.FEASPUMP ) pumpfeas = true;
 
      // Update incumbent
      updinc = false;
      if( locfeas && _objscal*_Zinc > _objscal*_solution.f[0] ){
        updinc = true;
        _Zinc = _solution.f[0];
        _incumbent = _solution;
      }
    }

    // Intermediate display
    _display_add( _iter );
    if( updinc )        _display_add( "*");
    else if( pumpfeas ) _display_add( "f" );
    else if( !locfeas ) _display_add( "i" );
    else                _display_add( " " );
    _display_add( _Zinc );
    _display_add( _Zrel );
    _display_add( _tstart );
    _display_flush( os );

    // Termination tests
    if( stopiter )
      break;
    if( _interrupted( _tstart ) )
      return _finalize( _tstart, STATUS::INTERRUPTED );
  }

  return _finalize( _tstart, STATUS::SUCCESSFUL );
}

template <typename T>
inline void
MINLPSLV<T>::Options::display
( std::ostream& out ) const
{
  out << std::left;
 
  // Search algorithm (always shown)
  out << std::setw(60) << "#  SEARCH ALGORITHM";
  switch( SEARCHALG ){
   case OA: out << "OA\n"; break;
   case BB: out << "BB\n"; break;
  }
 
  // Options common to both OA and BB
  out << std::setw(60) << "#  FEASIBILITY TOLERANCE"
      << std::scientific << std::setprecision(1)
      << FEASTOL << std::endl;
  out << std::setw(60) << "#  CONVERGENCE ABSOLUTE TOLERANCE"
      << std::scientific << std::setprecision(1)
      << CVATOL << std::endl;
  out << std::setw(60) << "#  CONVERGENCE RELATIVE TOLERANCE"
      << std::scientific << std::setprecision(1)
      << CVRTOL << std::endl;
  out << std::setw(60) << "#  MAXIMUM ITERATIONS (0: NO LIMIT)"
      << MAXITER << std::endl;
  out << std::setw(60) << "#  CONSTRAINT PROPAGATION ROUNDS (0: DISABLED)"
      << CPMAX << std::endl;
  if( CPMAX ){
    out << std::setw(60) << "#  CONSTRAINT PROPAGATION THRESHOLD"
        << std::scientific << std::setprecision(1)
        << CPTHRES << std::endl;
  }
  out << std::setw(60) << "#  MULTISTART LOCAL SEARCHES"
      << MSLOC << std::endl;
  out << std::setw(60) << "#  INCUMBENT CORRECTION (KKT)"
      << ( CORRINC? "Y\n": "N\n" );
  out << std::setw(60) << "#  TIME LIMIT (SEC)"
      << std::scientific << std::setprecision(1)
      << TIMELIMIT << std::endl;
  out << std::setw(60) << "#  DISPLAY LEVEL"
      << DISPLEVEL << std::endl;
  out << std::setw(60) << "#  LOCAL NLP SOLVER"
      << NLP::name( NLPSLV.SOLVER ) << ( NLP::available( NLPSLV.SOLVER )? "\n": " (NOT AVAILABLE)\n" );
 
  // OA-specific options
  if( SEARCHALG == OA ){
    out << std::setw(60) << "#  LINEARIZATION METHOD";
    switch( LINMETH ){
     case CVX:   out << "CVX\n";   break;
     case PENAL: out << "PENAL\n"; break;
    }
    if( LINMETH == PENAL ){
      out << std::setw(60) << "#  SOFT CONSTRAINT PENALTY WEIGHT"
          << std::scientific << std::setprecision(1)
          << PENSOFT << std::endl;
    }
    out << std::setw(60) << "#  FEASIBILITY PUMP"
        << ( FEASPUMP? "Y\n": "N\n" );
    out << std::setw(60) << "#  ROOT-NODE RELAXATION CUT"
        << ( ROOTCUT? "Y\n": "N\n" );
    out << std::setw(60) << "#  MASTER MIP SOLVER"
        << MIP::name( MIPSLV.SOLVER ) << ( MIP::available( MIPSLV.SOLVER )? "\n": " (NOT AVAILABLE)\n" );
  }
 
  // BB-specific options
  if( SEARCHALG == BB ){
    out << std::setw(60) << "#  SBBSLV WORKER THREADS"
        << SBBTHREADS << std::endl;
    if( SBBTHREADS > 1 ){
      out << std::setw(60) << "#  SBBSLV LAZY PRUNING"
          << ( SBBLAZYPRUNE? "Y\n": "N\n" );
    }
    out << std::setw(60) << "#  SBBSLV DISPLAY INTERVAL (SEC)";
    if( SBBDISPFREQ <= 0. ) out << "ALL\n";
    else out << std::scientific << std::setprecision(1) << SBBDISPFREQ << std::endl;
  }
}
 
template <typename T>
inline std::ostream&
operator <<
( std::ostream & out, MINLPSLV<T> const& MINLP )
{
  out << std::left << std::endl
      << std::setfill('_') << std::setw(72) << "#" << std::endl << "#" << std::endl << std::setfill(' ')
      << "#  LOCAL MIXED-INTEGER NONLINEAR OPTIMIZATION IN CANON\n"
      << std::setfill('_') << std::setw(72) << "#" << std::endl << "#" << std::endl << std::setfill(' ');

  // Display MINLPSLV Options
  MINLP.options.display( out );

  out << std::left
      << std::setfill('_') << std::setw(72) << "#" << std::endl << std::endl << std::setfill(' ');
  return out;
}

template <typename T>
inline
MINLPSLV<T>::WorkerContext::WorkerContext
( MINLPSLV<T>& owner )
  : solver( new MINLPSLV<T>( owner ) )
{
  solver->options.DISPLEVEL = 0;
  solver->options.SBBTHREADS = 1;
  solver->options.SBBLAZYPRUNE = true;
  solver->options.SBBDISPFREQ = 0.;
  solver->_set_options_sbbslv();
  solver->stats.reset();
}

template <typename T>
inline void
MINLPSLV<T>::_accumulate_worker_stats
( Stats const& before, Stats const& after )
{
  std::lock_guard<std::mutex> lk( _stats_mtx );
  stats.walltime_setup  += after.walltime_setup  - before.walltime_setup;
  stats.walltime_slvnlp += after.walltime_slvnlp - before.walltime_slvnlp;
  stats.walltime_slvmip += after.walltime_slvmip - before.walltime_slvmip;
}

template <typename T>
inline std::unique_ptr<typename SBBSLV<T>::WorkerContextBase>
MINLPSLV<T>::make_worker_context
()
{
  return std::unique_ptr<typename SBBSLV<T>::WorkerContextBase>( new WorkerContext( *this ) );
}

template <typename T>
inline void
MINLPSLV<T>::_display_setup
( std::ostream& os )
{
  if( options.DISPLEVEL < 2 ) return;
  _odisp << "#  CONTINUOUS / DISCRETE VARIABLES:  " << _nX-_Xint.size()  << " / " << _Xint.size() << std::endl
         << "#  LINEAR / NONLINEAR FUNCTIONS:     " << _Flin.size() << " / " << _Fnlin.size() << std::endl;
  _display_flush( os ); 
}

template <typename T>
inline void
MINLPSLV<T>::_display_init
( std::ostream& os)
{
  if( options.DISPLEVEL < 1 ) return;
  _odisp << std::endl
         << "#  " << std::right
  	 << std::setw(_IPREC) << "ITERATION"
  	 << std::setw(_DPREC+8) << "INCUMBENT"
  	 << std::setw(_DPREC+8) << "BEST BOUND"
  	 << std::setw(8) << "TIME";
  _display_flush( os ); 
}

template <typename T>
inline void
MINLPSLV<T>::_display_final
( unsigned const iter, std::chrono::microseconds const& walltime,
  std::ostream& os )
{
  if( options.DISPLEVEL < 1 ) return;
  _odisp << std::endl << "#  TERMINATION AFTER ";
  if( iter ) _odisp << _iter << " ITERATIONS: ";
  else       _odisp << "0 ITERATION: ";
  _odisp << std::fixed << std::setprecision(3) << walltime.count()*1e-6 << " SEC"
         << std::endl;

  // No feasible solution found
  if( _incumbent.x.empty() )
    _odisp << "#  NO FEASIBLE SOLUTION FOUND";

  // Feasible solution found
  else{
    // Incumbent
    _odisp << "#  INCUMBENT VALUE:" << std::scientific
           << std::setprecision(_DPREC) << std::setw(_DPREC+8) << _Zinc
           << std::endl;
    _odisp << "#  INCUMBENT POINT:";
    unsigned i(0);
    for( auto const& xi : _incumbent.x ){
      if( i++ == _LDISP ){
        _odisp << std::endl << std::left << std::setw(19) << "#";
        i = 1;
      }
      _odisp << std::right << std::setw(_DPREC+8) << xi;
    }
  }

  _display_flush( os );
}

template <typename T>
inline void
MINLPSLV<T>::_display_add
( std::chrono::time_point<std::chrono::system_clock> const& tstart )
{
  if( options.DISPLEVEL < 1 ) return;
  _odisp << std::right << std::fixed << std::setprecision(2)
         << std::setw(7) << stats.to_time( stats.walltime( tstart ) ) << "s";
}

template <typename T>
inline void
MINLPSLV<T>::_display_add
( const double dval )
{
  if( options.DISPLEVEL < 1 ) return;
  _odisp << std::right << std::scientific << std::setprecision(_DPREC)
         << std::setw(_DPREC+8) << dval;
}

template <typename T>
inline void
MINLPSLV<T>::_display_add
( const unsigned ival )
{
  if( options.DISPLEVEL < 1 ) return;
  _odisp << std::right << std::setw(_IPREC) << ival;
}

template <typename T>
inline void
MINLPSLV<T>::_display_add
( const std::string &sval )
{
  if( options.DISPLEVEL < 1 ) return;
  _odisp << std::right << std::setw(3) << sval;
}

template <typename T>
inline void
MINLPSLV<T>::_display_flush
( std::ostream &os )
{
  if( _odisp.str() == "" ) return;
  os << _odisp.str() << std::endl;
  _odisp.str("");
  return;
}

template <typename T>
inline std::set<unsigned>
MINLPSLV<T>::_branch_subset
( SBBNode<T> const* node )
{
  // Find maximal magnitude
  double mag = 0.;
  for( unsigned i=0; i<node->sbb()->get_variable_size(); ++i ){
    if( !node->sbb()->get_variable_type()[i] || std::round( Op<T>::diam( node->P(i) ) ) < mag ) continue;
    mag = std::round( Op<T>::diam( node->P(i) ) );
  }
#ifdef CANON__MINLPSLV_DEBUG
  std::cout << "MINLPSLV::_branch_subset: maximal range: " << mag << std::endl;
#endif
  
  // Map all variables with maximal magnitude and corresponding rounding gap
  std::multimap<double,unsigned> branchmap;
  for( unsigned i=0; i<node->sbb()->get_variable_size(); ++i ){
    if( !node->sbb()->get_variable_type()[i] || std::round( Op<T>::diam( node->P(i) ) ) < mag ) continue;
    double pi = node->sbb()->get_problem_type()==BASE_OPT::MIN? node->pLB(i): node->pUB(i);
    double dist = std::fabs( pi - std::round( pi ) );
    branchmap.insert( std::make_pair( dist, i ) );
#ifdef CANON__MINLPSLV_DEBUG
    std::cout << "MINLPSLV::_branch_subset: <var,dist>: " << i << "  " << dist << std::endl;
#endif
  }

  // Return subset of variables with maximal range and rounding gap
  auto it = branchmap.lower_bound( branchmap.rbegin()->first );
  std::set<unsigned> branchset;
#ifdef CANON__MINLPSLV_DEBUG
  std::cout << "MINLPSLV::_branch_subset: selection: {";
#endif
  for( ; it!=branchmap.cend(); ++it ){
    branchset.insert( it->second );
#ifdef CANON__MINLPSLV_DEBUG
    std::cout << " " << it->second;
#endif
  }
#ifdef CANON__MINLPSLV_DEBUG
  std::cout << " }" << std::endl;
#endif
  return branchset;
}
    
template <typename T>
inline void
MINLPSLV<T>::_set_options_sbbslv
()
{
  SBBSLV<T>::options.BRANCHING_USERFUNCTION = MINLPSLV<T>::_branch_subset;
  SBBSLV<T>::options.STOPPING_ABSTOL        = options.CVATOL;
  SBBSLV<T>::options.STOPPING_RELTOL        = options.CVRTOL;
  SBBSLV<T>::options.DISPLAY_LEVEL          = options.DISPLEVEL?2:0;
  SBBSLV<T>::options.DISPLAY_INTERVAL       = options.SBBDISPFREQ;
  SBBSLV<T>::options.MAX_NODES              = options.MAXITER;
  SBBSLV<T>::options.MAX_WALLTIME           = options.TIMELIMIT;
  SBBSLV<T>::options.MAX_THREADS            = options.SBBTHREADS;
  SBBSLV<T>::options.PARALLEL_LAZY_PRUNE    = options.SBBLAZYPRUNE;
}

} // end namescape mc

#endif
