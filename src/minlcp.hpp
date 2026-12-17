// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

/*!
\page page_MINLCP Constraint Propagation and Feasibility Analysis of Factorable MINLP Models using Complete Search
\author Benoit Chachuat <tt>(b.chachuat@imperial.ac.uk)</tt>
\date 2026
\bug No known bugs.

Consider the set of points that satisfy the constraints of a mixed-integer nonlinear model,
\f{align*}
  \mathcal{S} = \left\{ x\in X :\ g_j(x)\ \{\leq,=,\geq\}\ 0,\ j=1,\ldots,m;\ \ x_i\in\mathbb{Z},\ i\in I \right\},
\f}
where \f$g_1,\ldots,g_m\f$ are factorable functions and \f$X\f$ is a bounded box. The class mc::MINLCP in CANON encloses \f$\mathcal{S}\f$ by complete search. It partitions \f$X\f$ into boxes of three kinds with the branch-and-prune algorithm of mc::SBPSLV:
- <b>inner</b> boxes, every point of which is proven to be in \f$\mathcal{S}\f$;
- boxes proven to hold no point of \f$\mathcal{S}\f$, which are discarded;
- <b>open</b> boxes, which are undetermined and are bisected until their measure is below a tolerance.
.
The inner and open boxes together enclose \f$\mathcal{S}\f$, and the inner boxes alone are contained in it. An objective function in the model, if any, plays no part.

mc::MINLCP mirrors the branch-and-bound strategies of mc::MINLGO: the model is preprocessed (bound tightening, optional elimination of variables through invertible equality constraints, optional reformulation), then the search is run on one or several threads, each with its own copy of the bounders.

\section sec_MINLCP_assess How is a box assessed?

Each box is assessed in the following steps, which follow the legacy implementation in CRONOS (<tt>NLCP</tt>):
-# <b>Inclusion test.</b> The constraint functions are enclosed over the box by forward evaluation, in interval arithmetic and, with mc::MINLCP::Options::INCLCHEB > 0, in sparse Chebyshev model arithmetic of that order for the constraints the interval enclosures leave undecided. The box is discarded if a constraint is violated by more than mc::MINLCP::Options::FEASTOL everywhere, and it is an inner box if every constraint is satisfied with a margin mc::MINLCP::Options::FEASTOL everywhere (an equality has no margin, and holds over a box only if its enclosure is exactly zero).
-# <b>Contraction.</b> The box is contracted with mc::MINLPBND::reduce_bounds (constraint propagation and optimization-based bound tightening on the polyhedral relaxation), and the inclusion test is repeated if the box got smaller.
-# <b>Feasibility of the relaxation.</b> The relaxation of the model is solved in the contracted box. The box is discarded if the relaxation is infeasible. With the safe bounds of mc::MIPSLV (<tt>MINLPBND.MIPSLV.SAFEBND</tt>, default <tt>SAFELP</tt>), the infeasibility of an LP relaxation is proven; that of a MIP relaxation (model with integer variables) is not, and the relaxation is then solved again with <tt>SAFEALL</tt> before the box is discarded. A relaxation that fails leaves the box open.
-# <b>Inner test by relaxation.</b> With mc::MINLCP::Options::INCLRELAX, each constraint left undecided is bounded over the box with mc::MINLPBND::bound_function, i.e. by maximising or minimising its relaxation with all the constraints removed. The box is an inner box if these bounds prove every constraint. This test costs one LP per undecided constraint and stops at the first that is not proven.
.
A constraint proven over a box holds over all the boxes derived from it, and is not tested again.

The constraint ranges can be widened by mc::MINLCP::Options::CTRBACKOFF in steps 2 and 3, as a safeguard against numerical error in the contraction and the relaxations; the inclusion test of step 1 keeps the ranges as declared.

\section sec_MINLCP_reduced Reduced-space search

With mc::MINLCP::Options::REDUCE > 0 (strategy <tt>RSBP</tt>), variables are eliminated through invertible equality constraints as in the strategy <tt>RSBB</tt> of mc::MINLGO. The eliminated variables are not branched on, and their ranges in a box enclose their expressions in the other variables. An inner box is then one where every remaining constraint holds for all the values of the other variables in the box. The variables counted in the measure of a box are selected with mc::MINLCP::Options::VARMEAS.

\section sec_MINLCP_use How do I use it?

The set \f$\{ (x,y)\in[-2,2]^2 : x^2+y^2\leq 1,\ y\geq x^2-0.5 \}\f$ is enclosed as follows:

\code
  #include "minlcp.hpp"

  mc::FFGraph DAG;
  mc::FFVar X, Y;
  X.set( &DAG ); Y.set( &DAG );

  mc::MINLCP<> CP;
  CP.options.set_mip_solver( mc::MINLCP<>::MIP::HIGHS );
  CP.options.CVTOL = 1e-2;
  CP.set_dag( &DAG );
  CP.add_var( X, -2., 2. );
  CP.add_var( Y, -2., 2. );
  CP.add_ctr( mc::BASE_OPT::LE, sqr(X)+sqr(Y)-1. );
  CP.add_ctr( mc::BASE_OPT::GE, Y-sqr(X)+0.5 );
  CP.setup();
  CP.presolve();
  CP.solve();

  std::cout << "Enclosure: ";
  for( auto const& Xi : CP.hull() ) std::cout << Xi << " ";
  std::ofstream oopen( "open.out" ), oinner( "inner.out" );
  CP.output_nodes( oopen, oinner );
\endcode

With mc::MINLCP::Options::OUTERBOXES, the boxes proven to hold no point of the set are kept as well, so that the partition of the declared box can be drawn: mc::MINLCP::outer_boxes, and a third stream in mc::MINLCP::output_nodes, which then writes the outer boxes. These include the parts of the declared box removed by the presolve, which are boxes rather than nodes of the search: <tt>CP.volume( CP.outer_boxes() )</tt> is their total volume with that of the outer nodes, and it adds up with the volumes of the inner, open and unresolved nodes to the volume of the declared box. The exception is a variable that the presolve pins to a single value: the nodes then have no extent in that variable, which their volumes leave out, while the declared box has one.

The status returned by mc::MINLCP::solve is <tt>SUCCESSFUL</tt> when every open box is below the tolerance, <tt>INFEASIBLE</tt> when no box is left (the set is empty), <tt>INTERRUPTED</tt> at a time or node limit or when boxes could not be bisected further (mc::MINLCP::unresolved_boxes), and <tt>FAILED</tt> after a failure. The search can be resumed, e.g. at a tighter tolerance, with <tt>CP.solve( std::cout, true )</tt>.
*/

#ifndef CANON__MINLCP_HPP
#define CANON__MINLCP_HPP

#include <stdexcept>
#include <algorithm>
#include <mutex>
#include <vector>
#include <set>

#include "interval.hpp"
#include "reader.hpp"

#include "minlpbnd.hpp"
#include "sbpslv.hpp"

namespace mc
{

//! @brief C++ class for constraint propagation and feasibility analysis of factorable MINLP models using complete search
////////////////////////////////////////////////////////////////////////
//! mc::MINLCP is a C++ class enclosing the feasible set of a factorable
//! MINLP model by branch-and-prune search (mc::SBPSLV), with inclusion
//! tests and polyhedral relaxations (mc::MINLPBND) to classify the
//! boxes. Further details can be found at: \ref page_MINLCP
////////////////////////////////////////////////////////////////////////
template< typename T=Interval >
class MINLCP
: protected virtual  ModelReader,
  protected          SBPSLV<T>,
  public virtual     BASE_NLP
{
public:

  //! @brief MIP solver, selected at run time through options.MINLPBND.MIPSLV.SOLVER (boxes) and options.MINLPPRE.MIPSLV.SOLVER (presolve)
  typedef mc::MIPSLV<T> MIP;
  //! @brief Node of the branch-and-prune search
  typedef SBPSLVNode<T> NODE;
  //! @brief Stack of nodes
  typedef typename SBPSLV<T>::t_Nodes t_Nodes;

protected:

  using BASE_NLP::_dag; // Make sure _dag is from BASE_NLP, not ModelReader
  using BASE_NLP::_var;
  using BASE_NLP::_vartyp;
  using BASE_NLP::_varlb;
  using BASE_NLP::_varub;
  using BASE_NLP::_par;
  using BASE_NLP::_obj;
  using BASE_NLP::_ctr;

public:

  using BASE_NLP::set;
  using BASE_NLP::dag;
  using BASE_NLP::set_dag;

  using BASE_NLP::par;
  using BASE_NLP::set_par;
  using BASE_NLP::add_par;
  using BASE_NLP::reset_par;

  using BASE_NLP::var;
  using BASE_NLP::vartyp;
  using BASE_NLP::varlb;
  using BASE_NLP::varub;
  using BASE_NLP::set_var;
  using BASE_NLP::add_var;
  using BASE_NLP::reset_var;
  using BASE_NLP::update_vartyp;

  using BASE_NLP::set_obj;
  using BASE_NLP::add_ctr;

  //! @brief Status of the analysis
  enum STATUS{
     SUCCESSFUL=0,      //!< Presolve: completed; solve: every open box is below the tolerance
     INFEASIBLE,        //!< The set is proven empty
     UNBOUNDED,         //!< Some variables are unbounded after presolve: no search is possible
     INTERRUPTED,       //!< Time or node limit reached, or boxes left unresolved
     FAILED,            //!< The algorithm encountered numerical difficulties
     ABORTED            //!< Not run, or aborted after a critical error
  };

  //! @brief MINLCP options
  class Options
  {
   public:
    //! @brief Search strategies
    enum STRATEGY_TYPE{
      FSBP=0,	//!< Full-space branch-and-prune
      RSBP	//!< Reduced-space branch-and-prune, after elimination of variables
    };
    //! @brief Variables counted in the measure of a box
    enum VARMEAS_TYPE{
      ALLVARS=0,	//!< All the variables
      INDEPVARS,	//!< The variables that are not eliminated
      DEPVARS,		//!< The eliminated variables
      USERVARS		//!< The variables with indices in VARSEL
    };

    //! @brief Constructor, with the default options of search strategy <a>STRATEGY</a>
    Options
      ( int const STRATEGY = FSBP )
      { reset( STRATEGY ); }

    //! @brief Reset to the default options of search strategy <a>STRATEGY</a>: those of the bounders are set by mc::MINLPBND::Options::reset_search, as in mc::MINLGO for its strategies FSBB and RSBB
    void reset
      ( int const STRATEGY );

    //! @brief Search strategy (STRATEGY_TYPE) -- the default values of the other options depend on it: set them after a reset to another strategy
    int         STRATEGY;
    //! @brief Level of preprocessing. 0: constraint propagation only; 1: also optimization-based bound tightening
    int         PRESOLVE;
    //! @brief Level of reformulation of the model used for contraction and relaxation, as in mc::MINLGO. -1: none, the model as it is read; 0: the polynomial subexpressions written back in their monomials, with their factors kept and without auxiliary variables, so that a monomial written in several places of the model is one node of the DAG; 1 to 4: lifting of the polynomial subexpressions, with quadratization at 2 and 4 (see mc::MINLPBND::reformulate_model). Default: -1 -- the rewriting of level 0, which is the default of the branch-and-bound strategies of mc::MINLGO, takes more boxes on the continuation and bifurcation models of the notebooks
    int         REFORM;
    //! @brief Level of search-space reduction. 0: none; 1-2: elimination of variables through invertible equality constraints
    int         REDUCE;
    //! @brief Reduction constraints. 0: none; k > 0: search and append the reduction constraints of order k (products of the polynomial equality constraints by monomials of degree up to k, see mc::SRed); k < 0: of order |k|, with divisions by monomials too. Sets MINLPBND.SRED.ORDER and MINLPBND.SRED.NODIV for the search, also when set in the code
    int         REDCUTS;
    //! @brief Margin of the inclusion tests: a box is discarded if a constraint is violated by more than FEASTOL at all its points, and is an inner box if all the constraints are satisfied with margin FEASTOL at all its points
    double      FEASTOL;
    //! @brief Widening of the constraint ranges in the contraction of a box and in the feasibility test of its relaxation, as a safeguard against numerical error (0: none); the inclusion tests keep the ranges as declared
    double      CTRBACKOFF;
    //! @brief Order of the sparse Chebyshev models in the inclusion test, for the constraints the interval enclosures leave undecided (0: interval enclosures only) [Default: 2]
    unsigned    INCLCHEB;
    //! @brief Inner test by relaxation: bound the constraints left undecided over a box by their polyhedral relaxations, at the cost of one LP per constraint [Default: false]
    bool        INCLRELAX;
    //! @brief Stopping tolerance on the measure of the open boxes
    double      CVTOL;
    //! @brief Measure of a box (mc::SBPSLV::Options::METRIC)
    int         NODEMEAS;
    //! @brief Variables counted in the measure of a box (VARMEAS_TYPE) [Default: ALLVARS; INDEPVARS with strategy RSBP]
    int         VARMEAS;
    //! @brief Indices of the variables counted in the measure of a box with VARMEAS = USERVARS
    std::set<unsigned> VARSEL;
    //! @brief Branching-variable selection criterion (mc::SBPSLV::Options::CRITERION)
    int         BRANCHVAR;
    //! @brief Depth below which the branching variable of a box is selected by strong branching: the two children of each variable are assessed, and the variable with the smallest total measure of undetermined children is selected (0: no strong branching). The box is reduced to the hull of the children assessed, the parts removed being outer boxes
    unsigned    STGBCHDEPTH;
    //! @brief Maximum rounds of bound tightening in the boxes assessed for strong branching
    unsigned    STGBCHDRMAX;
    //! @brief Relative tolerance of strong branching: the variables whose measure is within STGBCHRTOL (relative) and STGBCHATOL (absolute) of the smallest one are left to BRANCHVAR; where all are, and the children are smaller than the box, strong branching is interrupted in the boxes below
    double      STGBCHRTOL;
    //! @brief Absolute tolerance of strong branching, see STGBCHRTOL; a variable whose measure is not above it is branched on at once
    double      STGBCHATOL;
    //! @brief Maximum number of boxes processed (0-no limit), cumulated when the search is resumed
    unsigned    MAXITER;
    //! @brief Maximum run time of a solve (seconds): reading and setup, then presolve and search, cumulated when the search is resumed
    double      TIMELIMIT;
    //! @brief Maximum run time for preprocessing (seconds)
    double      PRETIMELIMIT;
    //! @brief Overall display level
    int         DISPLEVEL;
    //! @brief Number of asynchronous worker threads in SBPSLV
    unsigned    SBPTHREADS;
    //! @brief Wall-clock interval (seconds) between SBPSLV one-line displays; <=0 means every box
    double      SBPDISPFREQ;
    //! @brief Width of a continuous variable, relative to its range at the root, below which SBPSLV no longer branches on it; an open box above the tolerance with no variable left to branch on is left unresolved, and the search ends with status INTERRUPTED
    double      SBPMINDIAM;
    //! @brief Whether to keep the boxes proven to hold no point of the set, including the parts of the declared box removed by the presolve (see outer_boxes), e.g. to draw the partition of the domain [Default: false]
    bool        OUTERBOXES;

    //! @brief Bounder options for the boxes, incl. the MIP solver in MINLPBND.MIPSLV.SOLVER
    typename MINLPBND<T>::Options  MINLPBND;
    //! @brief Bounder options for presolve, incl. the MIP solver in MINLPPRE.MIPSLV.SOLVER
    // mc:: qualified: the member MINLPBND above hides the class template within this class
    typename mc::MINLPBND<T>::Options  MINLPPRE;

    //! @brief Select MIP solver <a>slv</a> in every place a MIP solver is used: the bounder, the presolve bounder, and their reformulations
    void set_mip_solver
      ( typename MIP::SOLVER_TYPE const slv )
      {
        typedef MIPSLV<Interval> MIPREF; // MIP solver of the reformulations (SElim, SQuadOpt, SRed)
        MINLPBND.MIPSLV.SOLVER = MINLPPRE.MIPSLV.SOLVER = slv;
        for( auto* pOPT : { &MINLPBND, &MINLPPRE } )
          pOPT->SELIM.MIPSLV.SOLVER = pOPT->POLY.SQUAD.MIPSLV.SOLVER = pOPT->SCPOLY.SQUAD.MIPSLV.SOLVER
          = pOPT->SRED.MIPSLV.SOLVER = (MIPREF::SOLVER_TYPE)(int)slv;
      }

    //! @brief Display
    void display
      ( std::ostream& out=std::cout ) const;

    //! @brief Name of search strategy <a>STRATEGY</a>
    static std::string name
      ( int const STRATEGY )
      {
        switch( STRATEGY ){
          case FSBP:  return "FSBP";
          case RSBP:  return "RSBP";
          default:    return "UNKNOWN";
        }
      }
  } options;

  //! @brief Class managing exceptions for MINLCP
  class Exceptions
  {
  public:
    //! @brief Enumeration type for MINLCP exception handling
    enum TYPE{
      SETUP,		//!< Incomplete setup before a presolve or solve
      PARAM,	        //!< Undefined parameter values
      STRATEGY,		//!< Invalid search strategy
      OPTION,		//!< Setting of the options that is refused
      INTERN=-33	//!< Internal error
    };
    //! @brief Constructor for error <a>ierr</a>, with an optional message
    Exceptions( TYPE ierr, std::string const& msg="" ) : _ierr( ierr ), _msg( msg ){}
    //! @brief Inline function returning the error flag
    int ierr() const { return _ierr; }
    //! @brief Inline function returning the error description
    std::string what() const {
      std::string w;
      switch( _ierr ){
      case SETUP:    w = "MINLCP::Exceptions  Incomplete setup before a presolve or solve"; break;
      case PARAM:    w = "MINLCP::Exceptions  Undefined parameter values"; break;
      case STRATEGY: w = "MINLCP::Exceptions  Invalid search strategy"; break;
      case OPTION:   w = "MINLCP::Exceptions  Setting of the options that is refused"; break;
      case INTERN:
      default:       w = "MINLCP::Exceptions  Internal error"; break;
      }
      return _msg.empty()? w: w + ": " + _msg;
    }
  private:
    TYPE _ierr;
    std::string _msg;
  };

  //! @brief Structure holding solve statistics
  struct Stats{
    //! @brief Reset statistics
    void reset()
      { walltime_all = walltime_setup = walltime_preproc = walltime_incl = walltime_slvrel =
        walltime_inner = std::chrono::microseconds(0);
        threads = 1;
        reset_counts(); }
    //! @brief Reset the statistics of the solve, keeping the time of the setup
    void reset_solve()
      { auto const tsetup = walltime_setup;
        reset();
        walltime_all = walltime_setup = tsetup; }
    //! @brief Reset the counts of the search
    void reset_counts()
      { outer_incl = outer_cheb = outer_reduc = outer_relax = inner_incl = inner_cheb = inner_relax =
        undetermined = failed = lp_inner = 0; }
    //! @brief Display statistics
    void display
      ( std::ostream&os=std::cout )
      { // The times of the tests and relaxations are summed over the threads of the search
        std::string const thr = threads > 1? " SUMMED OVER " + std::to_string( threads ) + " THREADS": "";
        os << std::fixed << std::setprecision(2) << std::right
           << std::endl
           << "# WALL-CLOCK TIMES" << std::endl
           << "# SETUP:           " << std::setw(10) << to_time( walltime_setup )   << " SEC" << std::endl
           << "# PREPROCESSOR:    " << std::setw(10) << to_time( walltime_preproc ) << " SEC" << std::endl
           << "# INCLUSION TESTS: " << std::setw(10) << to_time( walltime_incl )    << " SEC" << thr << std::endl
           << "# RELAXATIONS:     " << std::setw(10) << to_time( walltime_slvrel )  << " SEC" << thr << std::endl
           << "# INNER TESTS:     " << std::setw(10) << to_time( walltime_inner )   << " SEC" << thr << ", " << lp_inner << " PROBLEMS" << std::endl
           << "# TOTAL:           " << std::setw(10) << to_time( walltime_all )     << " SEC" << std::endl
           << "# BOXES DISCARDED:  " << outer_incl+outer_cheb+outer_reduc+outer_relax
           << " (INTERVAL " << outer_incl << ", CHEBYSHEV " << outer_cheb << ", CONTRACTION " << outer_reduc
           << ", RELAXATION " << outer_relax << ")" << std::endl
           << "# INNER BOXES:      " << inner_incl+inner_cheb+inner_relax
           << " (INTERVAL " << inner_incl << ", CHEBYSHEV " << inner_cheb << ", RELAXATION " << inner_relax << ")" << std::endl
           << "# UNDETERMINED:     " << undetermined << ", FAILED: " << failed << std::endl
           << std::endl; }
    //! @brief Total wall-clock time (in microseconds)
    std::chrono::microseconds walltime_all;
    //! @brief Cumulated wall-clock time used for problem setup (in microseconds)
    std::chrono::microseconds walltime_setup;
    //! @brief Cumulated wall-clock time used by preprocessing (in microseconds)
    std::chrono::microseconds walltime_preproc;
    //! @brief Cumulated time used by the inclusion tests (in microseconds, summed over the threads)
    std::chrono::microseconds walltime_incl;
    //! @brief Cumulated time used by contraction and relaxation (in microseconds, summed over the threads)
    std::chrono::microseconds walltime_slvrel;
    //! @brief Cumulated time used by the inner tests by relaxation (in microseconds, summed over the threads)
    std::chrono::microseconds walltime_inner;
    //! @brief Boxes discarded by the interval inclusion test, by the Chebyshev one, by contraction, by the relaxation
    unsigned outer_incl, outer_cheb, outer_reduc, outer_relax;
    //! @brief Inner boxes found by the interval inclusion test, by the Chebyshev one, by relaxation
    unsigned inner_incl, inner_cheb, inner_relax;
    //! @brief Assessments that left a box undetermined, and assessments that failed
    unsigned undetermined, failed;
    //! @brief Problems solved by the inner tests by relaxation
    unsigned lp_inner;
    //! @brief Largest number of threads used by a search, over which the times of the tests and relaxations are summed
    unsigned threads = 1;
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

  //! @brief Current status
  STATUS                         _status;

  //! @brief Rounds of domain reduction
  unsigned                       _nred;

  //! @brief Flag for a model read from a file and not set up yet: setup keeps the time of the reading
  bool                           _isread;

  //! @brief Flag for setup function
  bool                           _issetup;

  //! @brief Flag for presolve function
  bool                           _ispresolved;

  //! @brief Flag for bounders reformulated by a presolve
  bool                           _isreformed;

  //! @brief Flag for a search that can be resumed
  bool                           _issolved;

  //! @brief Flag for MIP problem
  bool                           _ismip;

  //! @brief Flag for boundedness
  bool                           _isbnd;

  //! @brief Flag for the polyhedral relaxation of the inclusion bounder being initialised
  bool                           _incinit;

  //! @brief Variable bounds after presolve
  std::vector<T>                 _Xbnd;

  //! @brief size of parameters in model
  size_t                         _nP;

  //! @brief Parameters in model
  std::vector<FFVar>             _Pvar;

  //! @brief Parameter values
  std::vector<double>            _Pval;

  //! @brief Eliminated variables in reduced-space strategy
  std::set<unsigned>             _varelim;
  //! @brief Box passed to the last presolve (the declared box if none)
  std::vector<T>                 _Xpre;
  //! @brief Parts of _Xpre removed by the presolve, kept with Options::OUTERBOXES
  std::vector< std::vector<T> >  _Xcut;

  //! @brief Variables counted in the measure of a box
  std::vector<unsigned>          _varmeas;

  //! @brief Bounder for the boxes: contraction and relaxation, on the reformulated model
  MINLPBND<T>                    _MINLPBND;

  //! @brief Bounder for the inclusion tests: the model after elimination and before reformulation
  MINLPBND<T>                    _MINLPINC;

  //! @brief Presolve bounder
  MINLPBND<T>                    _MINLPPRE;

  //! @brief Time point to enable TIMELIMIT option
  std::chrono::time_point<std::chrono::system_clock> _tstart;

  //! @brief Per-worker thread-local context for SBPSLV callbacks, with deep copies of the bounders
  struct WorkerContext
  : public SBPSLV<T>::WorkerContextBase
  {
    MINLCP*                owner;
    MINLPBND<T>            minlpbnd;
    MINLPBND<T>            minlpinc;
    bool                   incinit;
    unsigned               nred;

    explicit WorkerContext
      ( MINLCP& owner_ )
      : owner( &owner_ ),
        minlpbnd( owner_._MINLPBND ),
        minlpinc( owner_._MINLPINC ),
        incinit( false ), nred( 0 )
    {
      owner->_sanitize_worker_bounder( minlpbnd );
      owner->_sanitize_worker_bounder( minlpinc );
      minlpbnd.init_polrelax();  // prime polyhedral env: deep_copy_from resets it to empty
      owner->_register_worker_context( this );
    }

    virtual ~WorkerContext()
    {
      if( owner ) owner->_unregister_worker_context( this );
    }
  };

  //! @brief Counts of one assessment, added to the statistics at its end
  struct Counts
  {
    unsigned outer_incl = 0, outer_cheb = 0, outer_reduc = 0, outer_relax = 0,
             inner_incl = 0, inner_cheb = 0, inner_relax = 0, undetermined = 0, failed = 0, lp_inner = 0;
    std::chrono::microseconds walltime_incl{0}, walltime_slvrel{0}, walltime_inner{0};
  };

  //! @brief Mutex for the shared statistics
  mutable std::mutex              _stats_mtx;

  //! @brief Mutex for registering active worker contexts
  mutable std::mutex              _workerctx_mtx;

  //! @brief Registry of active worker contexts, used for interruption
  std::vector<WorkerContext*>     _workerctx_live;

  //! @brief Create one worker context per SBPSLV worker thread
  virtual std::unique_ptr<typename SBPSLV<T>::WorkerContextBase> make_worker_context
    ()
    override
    { return std::unique_ptr<typename SBPSLV<T>::WorkerContextBase>( new WorkerContext( *this ) ); }

  //! @brief Register active worker context
  void _register_worker_context
    ( WorkerContext* wctx )
    {
      std::lock_guard<std::mutex> lk( _workerctx_mtx );
      _workerctx_live.push_back( wctx );
    }

  //! @brief Unregister active worker context
  void _unregister_worker_context
    ( WorkerContext* wctx )
    {
      std::lock_guard<std::mutex> lk( _workerctx_mtx );
      auto it = std::find( _workerctx_live.begin(), _workerctx_live.end(), wctx );
      if( it != _workerctx_live.end() ) _workerctx_live.erase( it );
    }

  //! @brief Sanitise duplicated bounder for a worker context
  void _sanitize_worker_bounder
    ( MINLPBND<T>& minlpbnd )
    {
      minlpbnd.options.DISPLEVEL        = 0;
      minlpbnd.options.MIPSLV.DISPLEVEL = 0;
      minlpbnd.options.MIPSLV.THREADS   = 1;
    }

  //! @brief Thread-safe accumulation of the counts of an assessment
  void _add_counts
    ( Counts const& c )
    {
      std::lock_guard<std::mutex> lk( _stats_mtx );
      stats.outer_incl   += c.outer_incl;   stats.outer_cheb  += c.outer_cheb;
      stats.outer_reduc  += c.outer_reduc;  stats.outer_relax += c.outer_relax;
      stats.inner_incl   += c.inner_incl;   stats.inner_cheb  += c.inner_cheb;
      stats.inner_relax  += c.inner_relax;  stats.undetermined += c.undetermined;
      stats.failed       += c.failed;       stats.lp_inner    += c.lp_inner;
      stats.walltime_incl   += c.walltime_incl;
      stats.walltime_slvrel += c.walltime_slvrel;
      stats.walltime_inner  += c.walltime_inner;
    }

  //! @brief Set up the bounders from the model
  void _setup_bounders
    ();

  //! @brief Set SBPSLV solver options
  void _set_options_sbpslv
    ();

  //! @brief Refuse the settings that the bounders refuse (MINLPBND::refused_options), in options.MINLPPRE and options.MINLPBND, before anything is solved: a node whose contraction throws would be kept as it is, and the search would go on without a word
  void _check_options
    ()
    const
    {
      for( auto const& [name,opt] : { std::make_pair( "MINLPPRE", &options.MINLPPRE ), std::make_pair( "MINLPBND", &options.MINLPBND ) } )
        if( std::string const why = MINLPBND<T>::refused_options( *opt ); !why.empty() )
          throw Exceptions( Exceptions::OPTION, std::string( "options." ) + name + ": " + why );
    }

  //! @brief Record status and wall time on leaving presolve
  int _presolved
    ( STATUS const status );

  //! @brief Time left before the time limit (seconds)
  double _timeleft
    ()
    const
    { return options.TIMELIMIT - stats.to_time( stats.walltime_all + stats.walltime( _tstart ) ); }

  //! @brief Whether variable <a>i</a> is integer
  bool _isint
    ( unsigned const i )
    const
    { return i < _vartyp.size() && _vartyp[i] > 0; }

  //! @brief Variables counted in the measure of a box, by Options::VARMEAS
  std::vector<unsigned> _measured
    ()
    const
    {
      std::vector<unsigned> varmeas;
      for( unsigned i=0; i<_var.size(); i++ ){
        switch( options.VARMEAS ){
          case Options::INDEPVARS: if(  _varelim.count( i ) ) continue; break;
          case Options::DEPVARS:   if( !_varelim.count( i ) ) continue; break;
          case Options::USERVARS:  if( !options.VARSEL.count( i ) ) continue; break;
          case Options::ALLVARS:
          default: break;
        }
        varmeas.push_back( i );
      }
      return varmeas;
    }

  //! @brief Margin of the inclusion test for a constraint held in [<a>Flow</a>,<a>Fupp</a>]: FEASTOL, none for an equality
  double _margin
    ( double const& Flow, double const& Fupp )
    const
    { return std::max( 0., std::min( options.FEASTOL, 0.5*( Fupp - Flow ) ) ); }

  //! @brief Inclusion test of a box by forward evaluation: returns INNER, OUTER or UNDETERMINED, records the constraints proven in the tags of the node (2j: upper end of constraint j, 2j+1: lower end), and updates the ranges of the eliminated variables
  typename SBPSLV<T>::STATUS _inclusion
    ( MINLPBND<T>& minlpinc, NODE* node, Counts& cnt );

  //! @brief Inner test of a box by relaxation of the constraints left undecided
  bool _inner_by_relaxation
    ( MINLPBND<T>& minlpinc, bool& incinit, NODE* node, Counts& cnt );

  //! @brief User-function to assess a box in SBPSLV
  virtual typename SBPSLV<T>::STATUS assess
    ( NODE* node, typename SBPSLV<T>::WorkerContextBase* wctx )
    override;

  //! @brief Width of variable <a>i</a> in a box, relative to the root box if <a>rel</a>. An integer variable counts its values if <a>count</a> (volume measures), its range otherwise. Returns false if the variable has a single value in the root box and is not counted
  bool _width
    ( NODE const* node, unsigned const i, bool const rel, bool const count, double& w )
    const;

  //! @brief Volume of a box over the variables counted in the measure
  virtual double _volume
    ( NODE const* node, unsigned& dim, bool rel=true )
    const
    override;

  //! @brief Mean width of a box over the variables counted in the measure (edge of the cube with the same volume)
  virtual double _meanwidth
    ( NODE const* node, bool rel=true )
    const
    override;

  //! @brief Maximum width of a box over the variables counted in the measure
  virtual double _maxwidth
    ( NODE const* node, bool rel=true )
    const
    override;

  //! @brief Subdomains of variable <a>ivar</a> in the two children of a node: bisection, at an integer value for an integer variable
  virtual std::pair<T,T> _partition_variable_domain
    ( NODE const* node, unsigned ivar )
    const
    override;

  //! @brief Whether variable <a>ip</a> can still be split in a node: an integer variable with more than one value, a continuous variable wider than options.SBPMINDIAM times its root range
  virtual bool _splittable
    ( NODE const* node, unsigned ip )
    const
    override;
  //! @brief Whether variable <a>ip</a> is integer, for the parts of a box that a contraction removes
  virtual bool _integer
    ( unsigned ip )
    const
    override
    { return _isint( ip ); }

  //! @brief Boxes of a stack of nodes
  static std::vector< std::vector<T> > _boxes
    ( t_Nodes const& nodes )
    {
      std::vector< std::vector<T> > B;
      B.reserve( nodes.size() );
      for( auto const* n : nodes ) B.push_back( n->P() );
      return B;
    }

public:

  //! @brief Constructor
  MINLCP()
    : _status      ( ABORTED ),
      _nred        ( 0 ),
      _isread      ( false ),
      _issetup     ( false ),
      _ispresolved ( false ),
      _isreformed  ( false ),
      _issolved    ( false ),
      _ismip       ( false ),
      _isbnd       ( false ),
      _incinit     ( false ),
      _nP          ( 0 )
    { stats.reset(); }

  //! @brief Destructor
  virtual ~MINLCP()
    {}

  //! @brief Status after the last call to presolve or solve (ABORTED before any)
  STATUS get_status
    ()
    const
    { return _status; }

  //! @brief Load model from file
  bool read
    ( std::string const& filename, bool const init=false, int const disp=0 );

  //! @brief Setup the model before presolve
  void setup
    ();

  //! @brief Preprocess the model within the variable bounds <a>Xbnd</a> (the declared bounds if null; tightened bounds on return) and for the parameter values <a>Pval</a> -- return value is the status: INFEASIBLE if the set is proven empty, UNBOUNDED if some variables remain unbounded
  int presolve
    (  T* Xbnd=nullptr, double const* Pval=nullptr, std::ostream& os=std::cout );

  //! @brief Run the branch-and-prune search after presolve, or resume it from the current boxes if <a>resume</a> (e.g. after a limit was reached, or with a tighter tolerance) -- return value is the status
  int solve
    ( std::ostream& os=std::cout, bool const resume=false );

  //! @brief Largest measure among the open boxes
  double open_measure
    ()
    const
    { return SBPSLV<T>::_open_measure; }

  //! @brief Measure of a node
  using SBPSLV<T>::measure;

  //! @brief Undetermined nodes below the tolerance or still to be processed
  t_Nodes const& open_nodes
    ()
    const
    { return SBPSLV<T>::open_nodes(); }

  //! @brief Nodes proven inside the set
  t_Nodes const& inner_nodes
    ()
    const
    { return SBPSLV<T>::inner_nodes(); }

  //! @brief Undetermined nodes above the tolerance with no variable left to branch on (see Options::SBPMINDIAM)
  t_Nodes const& unresolved_nodes
    ()
    const
    { return SBPSLV<T>::unresolved_nodes(); }

  //! @brief Open boxes
  std::vector< std::vector<T> > open_boxes
    ()
    const
    { return _boxes( SBPSLV<T>::open_nodes() ); }

  //! @brief Inner boxes
  std::vector< std::vector<T> > inner_boxes
    ()
    const
    { return _boxes( SBPSLV<T>::inner_nodes() ); }

  //! @brief Unresolved boxes
  std::vector< std::vector<T> > unresolved_boxes
    ()
    const
    { return _boxes( SBPSLV<T>::unresolved_nodes() ); }

  //! @brief Nodes proven to hold no point of the set, kept with Options::OUTERBOXES (empty otherwise); the parts of the declared box removed by the presolve are not nodes, see outer_boxes
  t_Nodes const& outer_nodes
    ()
    const
    { return SBPSLV<T>::outer_nodes(); }

  //! @brief Boxes proven to hold no point of the set, kept with Options::OUTERBOXES (empty otherwise): the parts of the declared box (or of the box passed to presolve) removed by the presolve, the whole box if the presolve finds the set empty, then the outer nodes of the search. With the inner, open and unresolved boxes, they partition the box
  std::vector< std::vector<T> > outer_boxes
    ()
    const
    { auto B = _Xcut;
      for( auto const* n : SBPSLV<T>::outer_nodes() ) B.push_back( n->P() );
      return B; }

  //! @brief Hull of the inner, open and unresolved boxes: an enclosure of the set (empty vector if no box is left)
  std::vector<T> hull
    ()
    const;

  //! @brief Hulls of the clusters of adjacent undetermined boxes (open and unresolved)
  std::vector< std::vector<T> > clusters
    ( double const rtol=1e-4, double const atol=1e-8 )
    const;

  //! @brief Total volume of the boxes in a stack over the variables counted in the measure, in absolute terms; an integer variable counts its values
  double volume
    ( t_Nodes const& nodes )
    const
    {
      double V = 0.; unsigned dim = 0;
      for( auto const* n : nodes ) V += _volume( n, dim, false );
      return V;
    }

  //! @brief Total volume of plain boxes, e.g. outer_boxes(), over the variables counted in the measure, in absolute terms; an integer variable counts its values. A variable with a single value in the declared box (or in the box passed to presolve) is left out, as it is for nodes with the root box of the search: the volumes of the inner, open and unresolved nodes and of the outer boxes then add up to that of the declared box, unless the presolve pins a variable to a single value -- the nodes leave that variable out and the boxes do not
  double volume
    ( std::vector< std::vector<T> > const& boxes )
    const;

  //! @brief Append the undetermined boxes (open, then unresolved) to <a>os_open</a>
  void output_nodes
    ( std::ostream& os_open, bool const proj=false, unsigned const dprec=6 )
    const
    { SBPSLV<T>::output_nodes( os_open, proj, dprec ); }

  //! @brief Append the undetermined boxes to <a>os_open</a> and the inner boxes to <a>os_inner</a>
  void output_nodes
    ( std::ostream& os_open, std::ostream& os_inner, bool const proj=false, unsigned const dprec=6 )
    const
    { SBPSLV<T>::output_nodes( os_open, os_inner, proj, dprec ); }

  //! @brief Append the undetermined boxes to <a>os_open</a>, the inner boxes to <a>os_inner</a>, and the outer boxes kept with Options::OUTERBOXES to <a>os_outer</a> (see outer_boxes); one box per line, lower then upper bound of each variable, or the corners of each box with <a>proj</a>
  void output_nodes
    ( std::ostream& os_open, std::ostream& os_inner, std::ostream& os_outer, bool const proj=false,
      unsigned const dprec=6 )
    const;

  //! @brief Append the clusters of undetermined boxes to <a>os</a>
  void output_clusters
    ( std::ostream& os, double const rtol=1e-4, double const atol=1e-8, unsigned const dprec=6 )
    const
    { SBPSLV<T>::output_clusters( os, rtol, atol, dprec ); }

  //! @brief Number of boxes processed by the search
  unsigned nodes_processed
    ()
    const
    { return SBPSLV<T>::stats.node_tot; }

  //! @brief Get the bounds of the variables after presolve
  std::vector<T> const& variable_bounds
    ()
    const
    { return _Xbnd; }

  //! @brief Get the indices of the variables eliminated in presolve
  std::set<unsigned> const& eliminated_variables
    ()
    const
    { return _varelim; }

  //! @brief Interrupt solve process
  void interrupt
    ()
    { _MINLPPRE.relax_solver()->terminate();
      _MINLPBND.relax_solver()->terminate();
      _MINLPINC.relax_solver()->terminate();
      std::lock_guard<std::mutex> lk( _workerctx_mtx );
      for( auto* wctx : _workerctx_live ){
        if( !wctx ) continue;
        wctx->minlpbnd.relax_solver()->terminate();
        wctx->minlpinc.relax_solver()->terminate();
      } }

  //! @brief Find variable of the model by name
  FFVar* find_var
    ( std::string const& name )
    const
    { return _dag->find_var( name ); }

private:
  //! @brief Private methods to block default compiler methods
  MINLCP
    ( MINLCP<T> const& ) =delete;
  MINLCP<T>& operator=
    ( MINLCP<T> const& ) =delete;
};

template <typename T>
inline void
MINLCP<T>::Options::reset
( int const STRATEGY_ )
{
  STRATEGY       = STRATEGY_;
  PRESOLVE       = 1;
  REFORM         = -1;
  REDUCE         = ( STRATEGY == RSBP? 2: 0 );
  REDCUTS        = 0;
  FEASTOL        = 1e-5;
  CTRBACKOFF     = 0.;
  INCLCHEB       = 2;
  INCLRELAX      = false;
  CVTOL          = 1e-3;
  NODEMEAS       = SBPSLV<T>::Options::RELMEANLEN;
  VARMEAS        = ( STRATEGY == RSBP? INDEPVARS: ALLVARS );
  VARSEL.clear();
  BRANCHVAR      = SBPSLV<T>::Options::RGREL;
  STGBCHDEPTH    = 0;
  STGBCHDRMAX    = 1;
  STGBCHRTOL     = 1e-2;
  STGBCHATOL     = 0.;
  MAXITER        = 0;
  TIMELIMIT      = 72e2;
  PRETIMELIMIT   = 72e2;
  DISPLEVEL      = 1;
  SBPTHREADS     = 1;
  SBPDISPFREQ    = 5.;
  SBPMINDIAM     = 1e-10;
  OUTERBOXES     = false;

  // Bounders: the defaults of mc::MINLPBND for a complete search, as in the branch-and-bound
  // strategies of mc::MINLGO
  MINLPBND.reset_search( false, STRATEGY == RSBP );
  MINLPPRE.reset_search( true,  STRATEGY == RSBP );
}

template <typename T>
inline void
MINLCP<T>::Options::display
( std::ostream& out )
const
{
  out << std::left << std::scientific << std::setprecision(1);
  out << std::setw(60) << "  SEARCH STRATEGY"                     << name( STRATEGY ) << std::endl;
  out << std::setw(60) << "  PREPROCESSING LEVEL"                 << PRESOLVE   << std::endl;
  out << std::setw(60) << "  REFORMULATION LEVEL"                 << REFORM     << std::endl;
  out << std::setw(60) << "  SEARCH-SPACE REDUCTION LEVEL"        << REDUCE     << std::endl;
  out << std::setw(60) << "  MARGIN OF THE INCLUSION TESTS"       << FEASTOL    << std::endl;
  out << std::setw(60) << "  WIDENING OF THE CONSTRAINT RANGES"   << CTRBACKOFF << std::endl;
  out << std::setw(60) << "  CHEBYSHEV MODEL ORDER IN INCLUSION TESTS";
  if( INCLCHEB ) out << INCLCHEB << std::endl; else out << "-" << std::endl;
  out << std::setw(60) << "  INNER TEST BY RELAXATION"            << (INCLRELAX?"Y":"N") << std::endl;
  out << std::setw(60) << "  STOPPING TOLERANCE"                  << CVTOL      << std::endl;
  out << std::setw(60) << "  WORKER THREADS"                      << SBPTHREADS << std::endl;
  out << std::setw(60) << "  OUTER BOXES KEPT"                    << (OUTERBOXES?"Y":"N") << std::endl;
  out << std::setw(60) << "  MAXIMUM NUMBER OF BOXES";
  if( MAXITER ) out << MAXITER << std::endl; else out << "-" << std::endl;
  out << std::setw(60) << "  MAXIMUM RUN TIME (SEC)"              << TIMELIMIT  << std::endl;
  out << std::setw(60) << "  DISPLAY LEVEL"                       << DISPLEVEL  << std::endl;
}

template <typename T>
inline bool
MINLCP<T>::read
( std::string const& filename, bool const init, int const verb )
{
  // The statistics start anew with the model read: the time of the reading is kept by setup
  stats.reset();
  _isread = true;
  _tstart = stats.start();
  bool flag = this->ModelReader::read( filename, init, verb );
  stats.walltime_setup += stats.walltime( _tstart );
  stats.walltime_all   += stats.walltime( _tstart );
  return flag;
}

template <typename T>
inline void
MINLCP<T>::_setup_bounders
()
{
  // Optimality conditions have no place in a feasibility analysis
  _MINLPBND.options = options.MINLPBND;
  _MINLPBND.options.NCOCUTS = 0;
  _MINLPBND.set( *this );
  _MINLPBND.setup();

  _MINLPPRE.options = options.MINLPPRE;
  _MINLPPRE.options.NCOCUTS = 0;
  _MINLPPRE.set( *this );
  std::ostream onul( nullptr ); // the model summary is displayed once, by the main bounder
  _MINLPPRE.setup( onul );

  _isreformed = false;
}

template <typename T>
inline void
MINLCP<T>::setup
()
{
  // The statistics start anew, unless a model was just read: they are those of one solve, and
  // options.TIMELIMIT is counted from here, not from the earlier solves of this object
  if( !_isread ) stats.reset();
  _isread = false;
  _tstart = stats.start();
  _issetup = _ispresolved = _issolved = false;
  _status = ABORTED;

  // full set of parameters
  _Pvar = _par;
  _nP = _Pvar.size();

  // mixed-integer problem?
  _ismip = false;
  for( auto const& typ : _vartyp ){
    if( !typ ) continue;
    _ismip = true;
    break;
  }

  _setup_bounders();
  _Xbnd.clear();
  _issetup = true;

  stats.walltime_setup += stats.walltime( _tstart );
  stats.walltime_all   += stats.walltime( _tstart );
}

template <typename T>
inline int
MINLCP<T>::_presolved
( STATUS const status )
{
  _status = status;
  _ispresolved = true;

  // Parts of the box removed by the presolve: the whole box if the set is empty; after a successful
  // presolve, for each variable, the slabs below and above its presolved range, with the previous
  // variables in their presolved ranges and the next ones in their full ranges
  _Xcut.clear();
  if( options.OUTERBOXES && status == STATUS::INFEASIBLE )
    _Xcut.push_back( _Xpre );
  else if( options.OUTERBOXES && status == STATUS::SUCCESSFUL && _Xbnd.size() == _Xpre.size() ){
    std::vector<T> B = _Xpre;
    for( unsigned i=0; i<_Xpre.size(); i++ ){
      double const lD = Op<T>::l( _Xpre[i] ), uD = Op<T>::u( _Xpre[i] ),
                   lR = Op<T>::l( _Xbnd[i] ), uR = Op<T>::u( _Xbnd[i] );
      // An integer variable keeps the end values of its presolved range: the slabs stop one short
      if( _isint( i ) ){
        double const lS = std::ceil( lR ) - 1., uS = std::floor( uR ) + 1.;
        if( lS >= lD ){ B[i] = T( lD, lS ); _Xcut.push_back( B ); }
        if( uS <= uD ){ B[i] = T( uS, uD ); _Xcut.push_back( B ); }
      }
      else{
        if( lR > lD ){ B[i] = T( lD, lR ); _Xcut.push_back( B ); }
        if( uR < uD ){ B[i] = T( uR, uD ); _Xcut.push_back( B ); }
      }
      B[i] = _Xbnd[i];
    }
  }

  stats.walltime_preproc += stats.walltime( _tstart );
  stats.walltime_all     += stats.walltime( _tstart );
  return _status;
}

template <typename T>
inline int
MINLCP<T>::presolve
(  T* Xbnd, double const* Pval, std::ostream& os )
{
  if( !_issetup ) throw Exceptions( Exceptions::SETUP );
  if( options.STRATEGY < Options::FSBP || options.STRATEGY > Options::RSBP )
    throw Exceptions( Exceptions::STRATEGY );
  _check_options();

  // A solve starts here: the statistics keep the time of the setup only
  stats.reset_solve();
  _tstart = stats.start();
  if( _isreformed ) _setup_bounders(); // the bounders were reformulated by an earlier presolve
  _ispresolved = _issolved = false;
  _isbnd = false;
  _varelim.clear();
  if( options.PRETIMELIMIT > options.TIMELIMIT ) options.PRETIMELIMIT = options.TIMELIMIT;
  unsigned const nX = _var.size();

  // Update parameter values
  if( !_Pvar.empty() && !Pval ) throw Exceptions( Exceptions::PARAM );
  if( Pval ) _Pval.assign( Pval, Pval+_nP );
  double const* P = _Pval.empty()? nullptr: _Pval.data();

  // User-supplied variable bounds, else the declared ones
  _Xbnd.resize( nX );
  for( unsigned i=0; i<nX; i++ )
    _Xbnd[i] = Xbnd? Xbnd[i]: T( _varlb[i], _varub[i] );
  _Xpre = _Xbnd;

  // Presolve bounder: constraint propagation, then optimization-based bound tightening
  if( options.DISPLEVEL )
    os << "# TIGHTENING VARIABLE BOUNDS" << std::endl;
  _MINLPPRE.options = options.MINLPPRE;
  _MINLPPRE.options.NCOCUTS = 0;
  if( options.CTRBACKOFF > 0. ) _MINLPPRE.widen_function_ranges( options.CTRBACKOFF );
  _isreformed = true;
  _MINLPPRE.options.TIMELIMIT = options.PRETIMELIMIT;
  if( options.PRESOLVE <= 0 ){
    if( !_MINLPPRE.propagate_bounds( _Xbnd.data(), P, nullptr, true ) )
      return _presolved( STATUS::INFEASIBLE );
    _Xbnd.assign( _MINLPPRE.variable_bounds().begin(), _MINLPPRE.variable_bounds().begin()+nX );
  }
  else{
    std::vector<T> Xbnd0 = _Xbnd;
    int flag = _MINLPPRE.reduce_bounds( _nred, _Xbnd.data(), P, nullptr, true, true );
    // The infeasibility of a MIP relaxation is not proven by the safe bounds SAFELP: verified with SAFEALL
    if( flag == MIP::INFEASIBLE && _ismip && _MINLPPRE.options.MIPSLV.SAFEBND != MIP::SAFEALL ){
      auto const SAFEBND = _MINLPPRE.options.MIPSLV.SAFEBND;
      _MINLPPRE.options.MIPSLV.SAFEBND = MIP::SAFEALL;
      try{ flag = _MINLPPRE.relax_model( Xbnd0.data(), P, nullptr, nullptr, 0, true, true, "", os ); }
      catch(...){ flag = MIP::OTHER; }
      _MINLPPRE.options.MIPSLV.SAFEBND = SAFEBND;
      if( flag != MIP::INFEASIBLE ){
        // not proven: the bounds from constraint propagation only
        if( !_MINLPPRE.propagate_bounds( Xbnd0.data(), P, nullptr, true ) )
          return _presolved( STATUS::INFEASIBLE );
        _Xbnd.assign( _MINLPPRE.variable_bounds().begin(), _MINLPPRE.variable_bounds().begin()+nX );
      }
    }
    switch( flag ){
      case MIP::INFEASIBLE: return _presolved( STATUS::INFEASIBLE );
      case MIP::TIMELIMIT:  return _presolved( STATUS::INTERRUPTED );
      default: break;
    }
  }
  for( unsigned i=0; Xbnd && i<nX; i++ )
    Xbnd[i] = _Xbnd[i];

  // Every variable must be bounded for the search
  _isbnd = true;
  for( unsigned i=0; i<nX; i++ )
    if( !( Op<T>::l( _Xbnd[i] ) > -BASE_OPT::INF/10 && Op<T>::u( _Xbnd[i] ) < BASE_OPT::INF/10 ) )
      _isbnd = false;

  // Bounder of the boxes: bound propagation and elimination
  _MINLPBND.options = options.MINLPBND;
  _MINLPBND.options.NCOCUTS = 0;
  if( options.DISPLEVEL > 1 )
    _MINLPBND.options.POLY.SQUAD.MIPSLV.DISPLEVEL =
    _MINLPBND.options.SELIM.MIPSLV.DISPLEVEL =
    _MINLPBND.options.SRED.MIPSLV.DISPLEVEL  = 1;
  _MINLPBND.options.TIMELIMIT = options.PRETIMELIMIT - stats.to_time( stats.walltime( _tstart ) );
  if( !_MINLPBND.reduce_model( options.REDUCE, _Xbnd.data(), P, os ) )
    return _presolved( STATUS::INFEASIBLE );
  for( auto const& [ndx,var] : _MINLPBND.eliminated_variables() )
    if( ndx < nX ) _varelim.insert( ndx );

  // Bounder of the inclusion tests: the model after elimination, with its constraint ranges as
  // declared and before any reformulation
  _MINLPINC = _MINLPBND;
  _MINLPINC.options.DISPLEVEL = 0;
  _incinit = false;

  // Bounder of the boxes: widening of the constraint ranges, then lifting & quadratization &
  // flattening and search for redundant constraints
  if( options.CTRBACKOFF > 0. ) _MINLPBND.widen_function_ranges( options.CTRBACKOFF );
  _MINLPBND.options.TIMELIMIT = options.PRETIMELIMIT - stats.to_time( stats.walltime( _tstart ) );
  _MINLPBND.reformulate_model( options.REFORM, options.REDCUTS, os );

  return _presolved( _isbnd? STATUS::SUCCESSFUL: STATUS::UNBOUNDED );
}

template <typename T>
inline void
MINLCP<T>::_set_options_sbpslv
()
{
  SBPSLV<T>::options.MEASURE                      = options.NODEMEAS;
  SBPSLV<T>::options.STOPPING_TOLERANCE           = options.CVTOL;
  SBPSLV<T>::options.BRANCHING_VARIABLE_CRITERION = options.BRANCHVAR;
  SBPSLV<T>::options.BRANCHING_USERFUNCTION       = nullptr;
  SBPSLV<T>::options.BRANCHING_MIN_RELDIAM        = options.SBPMINDIAM;
  SBPSLV<T>::options.STRONG_BRANCHING_MAXDEPTH    = options.STGBCHDEPTH;
  SBPSLV<T>::options.STRONG_BRANCHING_RELTOL      = options.STGBCHRTOL;
  SBPSLV<T>::options.STRONG_BRANCHING_ABSTOL      = options.STGBCHATOL;
  SBPSLV<T>::options.SCORE_BRANCHING_USE          = false;
  SBPSLV<T>::options.DISPLAY_LEVEL                = options.DISPLEVEL? 2: 0;
  SBPSLV<T>::options.DISPLAY_INTERVAL             = options.SBPDISPFREQ;
  SBPSLV<T>::options.MAX_NODES                    = options.MAXITER;
  SBPSLV<T>::options.MAX_WALLTIME                 = _timeleft();
  SBPSLV<T>::options.MAX_THREADS                  = options.SBPTHREADS;
  SBPSLV<T>::options.STORE_OUTER                  = options.OUTERBOXES;
}

template <typename T>
inline void
MINLCP<T>::output_nodes
( std::ostream& os_open, std::ostream& os_inner, std::ostream& os_outer, bool const proj,
  unsigned const dprec )
const
{
  SBPSLV<T>::output_nodes( os_open, os_inner, proj, dprec );

  // Parts of the box removed by the presolve, in the format of the nodes, then the outer nodes
  if( os_outer.good() ){
    os_outer << std::scientific << std::setprecision( dprec );
    for( auto const& B : _Xcut ){
      unsigned const n = B.size();
      if( !proj ){
        for( auto const& Bi : B )
          os_outer << std::setw(dprec+9) << Op<T>::l( Bi ) << std::setw(dprec+9) << Op<T>::u( Bi );
        os_outer << std::endl;
        continue;
      }
      for( unsigned k=0; k<=(1u<<n); k++ ){
        for( unsigned j=0; j<n; j++ )
          os_outer << std::setw(dprec+9) << ( k<(1u<<n) && (k>>j)%2? Op<T>::u( B[j] ): Op<T>::l( B[j] ) );
        os_outer << std::endl;
      }
      os_outer << std::endl;
    }
  }
  SBPSLV<T>::_output_nodes( os_outer, SBPSLV<T>::outer_nodes(), proj, dprec );
}

template <typename T>
inline int
MINLCP<T>::solve
( std::ostream& os, bool const resume )
{
  if( !_issetup || !_ispresolved ) throw Exceptions( Exceptions::SETUP );
  if( resume && !_issolved ) throw Exceptions( Exceptions::SETUP, "no search to resume" );
  _check_options();

  // Nothing to search after an infeasible, unbounded or interrupted presolve
  if( !resume && _status != STATUS::SUCCESSFUL ){
    SBPSLV<T>::_clean_stacks(); // no boxes left from an earlier search
    SBPSLV<T>::variables( 0, nullptr );
    return _status;
  }

  _tstart = stats.start();
  unsigned const nX = _var.size();
  if( !resume ){
    stats.reset_counts();

    // Variables counted in the measure of a box
    _varmeas = _measured();

    // Polyhedral relaxation of the bounder; that of the inclusion bounder is set up at its first use
    _MINLPBND.update_parameters( _Pval.data() ); // the bounder may not have seen the parameter values yet
    _MINLPBND.init_polrelax();
    _incinit = false;
    SBPSLV<T>::variables( nX, _Xbnd.data(), _varelim );
  }
  _set_options_sbpslv();
  stats.threads = std::max( { stats.threads, SBPSLV<T>::options.MAX_THREADS, 1u } );

  SBPSLV<T>::solve( os, resume );
  _issolved = true;
  stats.walltime_all += stats.walltime( _tstart );

  // Map SBPSLV outcome to MINLCP status: the set is empty if no box is left
  switch( SBPSLV<T>::termination() ){
    case SBPSLV<T>::CONVERGED:
      _status = ( SBPSLV<T>::open_nodes().empty() && SBPSLV<T>::inner_nodes().empty()
               && SBPSLV<T>::unresolved_nodes().empty() )? STATUS::INFEASIBLE: STATUS::SUCCESSFUL;
      break;
    case SBPSLV<T>::INTERRUPTED:
      _status = STATUS::INTERRUPTED;
      break;
    case SBPSLV<T>::ABORTED:
    default:
      _status = STATUS::FAILED;
      break;
  }
  if( options.DISPLEVEL > 1 ) stats.display( os );
  return _status;
}

template <typename T>
inline typename SBPSLV<T>::STATUS
MINLCP<T>::_inclusion
( MINLPBND<T>& minlpinc, NODE* node, Counts& cnt )
{
  auto const tstart = stats.start();
  std::vector<T>& P = node->P();
  double const* Pval = _Pval.empty()? nullptr: _Pval.data();
  auto const& Flow = minlpinc.function_range_lower();
  auto const& Fupp = minlpinc.function_range_upper();
  unsigned const nF = Flow.size();
  double const tol = options.FEASTOL;
  auto& tags = node->tags();

  // Classify the box from enclosures of the functions; the constraints left undecided are returned
  std::set<unsigned> undecided;
  auto classify = [&]( std::vector<T> const& F ){
    undecided.clear();
    for( unsigned j=1; j<nF && j<F.size(); j++ ){
      if( Op<T>::l( F[j] ) > Fupp[j] + tol || Op<T>::u( F[j] ) < Flow[j] - tol )
        return SBPSLV<T>::OUTER;
      double const m = _margin( Flow[j], Fupp[j] );
      bool const upp = tags.count( 2*j )   || Fupp[j] >=  0.999*BASE_OPT::INF || Op<T>::u( F[j] ) <= Fupp[j] - m;
      bool const low = tags.count( 2*j+1 ) || Flow[j] <= -0.999*BASE_OPT::INF || Op<T>::l( F[j] ) >= Flow[j] + m;
      if( upp && Fupp[j] <   0.999*BASE_OPT::INF ) tags.insert( 2*j );
      if( low && Flow[j] >  -0.999*BASE_OPT::INF ) tags.insert( 2*j+1 );
      if( !upp || !low ) undecided.insert( j );
    }
    return undecided.empty()? SBPSLV<T>::INNER: SBPSLV<T>::UNDETERMINED;
  };

  // Interval enclosures; the ranges of the eliminated variables enclose their expressions
  std::vector<T> Fenc, Xenc;
  if( !minlpinc.enclose_functions( Fenc, P.data(), Pval, 0, nullptr, &Xenc ) ){
    cnt.outer_incl++;
    cnt.walltime_incl += stats.walltime( tstart );
    return SBPSLV<T>::OUTER;
  }
  for( unsigned i=0; i<P.size() && i<Xenc.size(); i++ ) P[i] = Xenc[i];
  auto status = classify( Fenc );
  if( status == SBPSLV<T>::OUTER ) cnt.outer_incl++;
  if( status == SBPSLV<T>::INNER ) cnt.inner_incl++;

  // Sparse Chebyshev model enclosures of the constraints left undecided
  if( status == SBPSLV<T>::UNDETERMINED && options.INCLCHEB ){
    std::set<unsigned> const Fndx = undecided;
    if( minlpinc.enclose_functions( Fenc, P.data(), Pval, options.INCLCHEB, &Fndx ) ){
      status = classify( Fenc );
      if( status == SBPSLV<T>::OUTER ) cnt.outer_cheb++;
      if( status == SBPSLV<T>::INNER ) cnt.inner_cheb++;
    }
  }

  cnt.walltime_incl += stats.walltime( tstart );
  return status;
}

template <typename T>
inline bool
MINLCP<T>::_inner_by_relaxation
( MINLPBND<T>& minlpinc, bool& incinit, NODE* node, Counts& cnt )
{
  auto const tstart = stats.start();
  std::vector<T>& P = node->P();
  double const* Pval = _Pval.empty()? nullptr: _Pval.data();
  auto const& Flow = minlpinc.function_range_lower();
  auto const& Fupp = minlpinc.function_range_upper();
  unsigned const nF = Flow.size();
  auto& tags = node->tags();

  // Ends of the constraint ranges left to prove; an equality cannot be proven over a box
  std::vector< std::pair<unsigned,bool> > sides;
  for( unsigned j=1; j<nF; j++ ){
    bool const upp = Fupp[j] <  0.999*BASE_OPT::INF && !tags.count( 2*j );
    bool const low = Flow[j] > -0.999*BASE_OPT::INF && !tags.count( 2*j+1 );
    if( ( upp || low ) && !( Fupp[j] > Flow[j] ) ) return false;
    if( upp ) sides.push_back( { j, true  } );
    if( low ) sides.push_back( { j, false } );
  }

  // Bound each of them by its relaxation over the box, constraints removed; stop at the first not proven
  bool setup = true, inner = true;
  for( auto const& [j,uplo] : sides ){
    minlpinc.options.TIMELIMIT = _timeleft();
    if( minlpinc.options.TIMELIMIT <= 0. ){ inner = false; break; }
    double bnd = 0.;
    int const flag = minlpinc.bound_function( j, uplo, bnd, setup? P.data(): nullptr, Pval, setup,
                                              setup && !incinit );
    if( setup && flag != MIP::INFEASIBLE ) incinit = true;
    setup = false;
    cnt.lp_inner++;
    double const m = _margin( Flow[j], Fupp[j] );
    if( ( flag != MIP::OPTIMAL && flag != MIP::SUBOPTIMAL )
     || !( uplo? bnd <= Fupp[j] - m: bnd >= Flow[j] + m ) ){
      inner = false;
      break;
    }
    tags.insert( uplo? 2*j: 2*j+1 );
  }

  cnt.walltime_inner += stats.walltime( tstart );
  return inner;
}

template <typename T>
inline typename SBPSLV<T>::STATUS
MINLCP<T>::assess
( NODE* node, typename SBPSLV<T>::WorkerContextBase* wctx )
{
  // In serial mode (SBPTHREADS=1) wctx is nullptr and this object is used directly.
  // In parallel mode wctx points to the per-thread WorkerContext.
  WorkerContext* ctx = static_cast<WorkerContext*>( wctx );
  auto&     minlpbnd = ctx? ctx->minlpbnd: _MINLPBND;
  auto&     minlpinc = ctx? ctx->minlpinc: _MINLPINC;
  bool&     incinit  = ctx? ctx->incinit:  _incinit;
  unsigned& nred     = ctx? ctx->nred:     _nred;
  double const* Pval = _Pval.empty()? nullptr: _Pval.data();
  unsigned const nX  = _var.size();

  Counts cnt;
  auto done = [&]( typename SBPSLV<T>::STATUS const s ){
    if( s == SBPSLV<T>::UNDETERMINED ) cnt.undetermined++;
    if( s == SBPSLV<T>::FAILURE )      cnt.failed++;
    _add_counts( cnt );
    return s;
  };

  try{
    std::vector<T>& P = node->P();
    if( _timeleft() <= 0. ) return done( SBPSLV<T>::FAILURE );

    // Integer variables: integer bounds
    for( unsigned i=0; i<nX; i++ ){
      if( !_isint( i ) ) continue;
      double const xL = std::ceil( Op<T>::l( P[i] ) ), xU = std::floor( Op<T>::u( P[i] ) );
      if( xL > xU ){ cnt.outer_incl++; return done( SBPSLV<T>::OUTER ); }
      P[i] = T( xL, xU );
    }

    // 1. Inclusion test
    auto status = _inclusion( minlpinc, node, cnt );
    if( status != SBPSLV<T>::UNDETERMINED ) return done( status );

    // 2. Contraction: constraint propagation and bound tightening; the ranges of the eliminated
    //    variables are kept from the inclusion test, the bounder returning their declared bounds
    std::vector<T> const P0 = P;
    auto const tREL = stats.start();
    unsigned const OBBTMAX = minlpbnd.options.OBBTMAX;
    if( node->strongbranch() && options.STGBCHDRMAX < OBBTMAX )
      minlpbnd.options.OBBTMAX = options.STGBCHDRMAX;
    minlpbnd.options.TIMELIMIT = _timeleft();
    int flag = MIP::OTHER;
    try{ flag = minlpbnd.reduce_bounds( nred, P.data(), Pval, nullptr, true, false ); }
    catch(...){ flag = MIP::OTHER; P = P0; }
    minlpbnd.options.OBBTMAX = OBBTMAX;
    bool const contracted = ( flag != MIP::INFEASIBLE && flag != MIP::OTHER );
    if( !contracted ) P = P0;
    for( auto const i : _varelim ) P[i] = P0[i];
    bool outer = ( flag == MIP::INFEASIBLE ), byreduc = outer;

    // 3. Feasibility of the relaxation in the contracted box
    if( !outer ){
      minlpbnd.options.TIMELIMIT = _timeleft();
      try{ flag = minlpbnd.relax_model( P.data(), Pval, nullptr, nullptr, 0, !contracted, false ); }
      catch(...){ flag = MIP::OTHER; }
      outer = ( flag == MIP::INFEASIBLE );
    }

    // The infeasibility of an LP relaxation is proven with the safe bounds, that of a MIP relaxation
    // is not: the latter is solved again in the box before contraction with SAFEALL, under which its
    // integer variables are relaxed and its infeasibility proven
    if( outer && _ismip && minlpbnd.options.MIPSLV.SAFEBND != MIP::SAFEALL ){
      auto const SAFEBND = minlpbnd.options.MIPSLV.SAFEBND;
      minlpbnd.options.MIPSLV.SAFEBND = MIP::SAFEALL;
      try{ flag = minlpbnd.relax_model( P0.data(), Pval, nullptr, nullptr, 0, true, false ); }
      catch(...){ flag = MIP::OTHER; }
      minlpbnd.options.MIPSLV.SAFEBND = SAFEBND;
      if( flag != MIP::INFEASIBLE ){
        outer = false;
        P = P0; // the contraction relied on the same unproven relaxations
      }
    }
    cnt.walltime_slvrel += stats.walltime( tREL );

    if( outer ){
      if( byreduc ) cnt.outer_reduc++; else cnt.outer_relax++;
      return done( SBPSLV<T>::OUTER );
    }
    bool const failed = ( flag != MIP::OPTIMAL && flag != MIP::SUBOPTIMAL );

    // Inclusion test in the contracted box
    bool smaller = false;
    for( unsigned i=0; i<nX && !smaller; i++ )
      if( Op<T>::diam( P[i] ) < Op<T>::diam( P0[i] ) ) smaller = true;
    if( smaller ){
      status = _inclusion( minlpinc, node, cnt );
      if( status != SBPSLV<T>::UNDETERMINED ) return done( status );
    }

    // 4. Inner test by relaxation of the constraints left undecided
    if( !failed && options.INCLRELAX && !node->strongbranch()
     && _inner_by_relaxation( minlpinc, incinit, node, cnt ) ){
      cnt.inner_relax++;
      return done( SBPSLV<T>::INNER );
    }

    return done( failed? SBPSLV<T>::FAILURE: SBPSLV<T>::UNDETERMINED );
  }
  catch(...){
    return done( SBPSLV<T>::FAILURE );
  }
}

template <typename T>
inline bool
MINLCP<T>::_width
( NODE const* node, unsigned const i, bool const rel, bool const count, double& w )
const
{
  double const d  = Op<T>::diam( node->P(i) );
  double const d0 = Op<T>::diam( node->P0(i) );
  if( _isint( i ) ){
    if( count ){ // number of values
      w = rel? ( d + 1. ) / ( d0 + 1. ): d + 1.;
      return true;
    }
    if( d0 < 1. ) return false;
    w = rel? d / d0: d;
    return true;
  }
  if( !( d0 > 0. ) ) return false;
  w = rel? d / d0: d;
  return true;
}

template <typename T>
inline double
MINLCP<T>::_volume
( NODE const* node, unsigned& dim, bool rel )
const
{
  double V = 1.;
  dim = 0;
  for( auto const i : _varmeas ){
    double w = 0.;
    if( !_width( node, i, rel, true, w ) ) continue;
    V *= w;
    if( !_isint( i ) ) dim++;
  }
  return V;
}

template <typename T>
inline double
MINLCP<T>::volume
( std::vector< std::vector<T> > const& boxes )
const
{
  // Variables of the measure: those of the last search, or of the options before any
  std::vector<unsigned> const varmeas = _varmeas.empty()? _measured(): _varmeas;
  double V = 0.;
  for( auto const& B : boxes ){
    double VB = 1.;
    for( auto const i : varmeas ){
      if( i >= B.size() ) continue;
      double const d = Op<T>::diam( B[i] );
      if( _isint( i ) ){ VB *= d + 1.; continue; }
      // A variable with a single value in the declared box is not a dimension of it
      double const d0 = i < _Xpre.size()? Op<T>::diam( _Xpre[i] ): _varub[i] - _varlb[i];
      if( !( d0 > 0. ) ) continue;
      VB *= d;
    }
    V += VB;
  }
  return V;
}

template <typename T>
inline double
MINLCP<T>::_meanwidth
( NODE const* node, bool rel )
const
{
  // Edge of the cube with the same volume, over the continuous variables; the integer variables
  // enter the volume by the number of their values
  unsigned dim = 0;
  double const V = _volume( node, dim, rel );
  return dim? std::pow( V, 1./dim ): V;
}

template <typename T>
inline double
MINLCP<T>::_maxwidth
( NODE const* node, bool rel )
const
{
  double W = 0.;
  for( auto const i : _varmeas ){
    double w = 0.;
    if( _width( node, i, rel, false, w ) && w > W ) W = w;
  }
  return W;
}

template <typename T>
inline std::pair<T,T>
MINLCP<T>::_partition_variable_domain
( NODE const* node, unsigned ivar )
const
{
  if( !_isint( ivar ) ) return SBPSLV<T>::_partition_variable_domain( node, ivar );
  double const xL = Op<T>::l( node->P(ivar) ), xU = Op<T>::u( node->P(ivar) );
  double const xM = std::floor( 0.5*( xL + xU ) );
  return { T( xL, xM ), T( xM+1., xU ) };
}

template <typename T>
inline bool
MINLCP<T>::_splittable
( NODE const* node, unsigned ip )
const
{
  if( _isint( ip ) ) return Op<T>::diam( node->P(ip) ) >= 1.;
  return SBPSLV<T>::_splittable( node, ip );
}

template <typename T>
inline std::vector<T>
MINLCP<T>::hull
()
const
{
  std::vector<T> H;
  for( auto const* stack : { &SBPSLV<T>::inner_nodes(), &SBPSLV<T>::open_nodes(), &SBPSLV<T>::unresolved_nodes() } )
    for( auto const* n : *stack ){
      if( H.empty() ){ H = n->P(); continue; }
      for( unsigned i=0; i<H.size(); i++ ) H[i] = Op<T>::hull( H[i], n->P(i) );
    }
  return H;
}

template <typename T>
inline std::vector< std::vector<T> >
MINLCP<T>::clusters
( double const rtol, double const atol )
const
{
  std::vector< std::vector<T> > C;
  auto L = SBPSLV<T>::clusters( rtol, atol );
  unsigned const np = SBPSLV<T>::np();
  for( auto* cl : L ){
    C.push_back( std::vector<T>( cl, cl+np ) );
    delete[] cl;
  }
  return C;
}

} // end namescape mc

#endif
