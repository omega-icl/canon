// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

#ifndef CANON__SBBSLV_HPP
#define CANON__SBBSLV_HPP

#include <utility>
#include <vector>
#include <set>
#include <map>
#include <string>
#include <sstream>
#include <iostream>
#include <iomanip>
#include <cmath>
#include <cassert>
#include <chrono>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <memory>

#include "mcop.hpp"
#include "base_opt.hpp"

//#define CANON__SBBSLV_NODES_TO_FILE

// TO DO:
// - DOCUMENTATION

namespace mc
{

template <typename T> class SBBNode;
template <typename T> struct lt_SBBNode;

//! @brief Pure virtual base class for spatial branch-and-bound search
////////////////////////////////////////////////////////////////////////
//! mc::SBBSLV<T> is a pure virutal base C++ class implementing the
//! spatial branch-and-bound (a.k.a. branch-and-reduce) algorithm
//! for nonconvex, continuous optimization problems.
//!
//! REFERENCES:
//! - Horst, R., and H. Tuy, <A href="http://books.google.com/books?id=usFjGFvuBDEC&lpg=PA39&ots=DmNqBtTNOQ&dq=global%20optimization%20horst%20tuy&pg=PP1#v=onepage&q&f=false"><i>Global Optimization</i></A>, Springer-Verlag, Berlin, 1996.
//! - Ryoo, H.S., and N.V. Sahinidis, <A href="http://dx.doi.org/10.1016/0098-1354(94)00097-8">Global optimization of nonconvex NLPs and MINLPs with application in process design</A>, <i>Computers & Chemical Engineering</i>, <b>19</b>(5):551--566, 1995.
//! - Tawarmalani, M., and N. V. Sahinidis, <A HREF="http://books.google.com/books?id=MjueCVdGZfoC&lpg=PP1&ots=bgaQ0uqGU_&dq=tawarmalani%20sahinidis&pg=PP1#v=onepage&q&f=false">Convexification and Global Optimization in Continuous and Mixed-Integer Nonlinear Programming: Theory, Algorithms, Software, and Applications</A>, Kluwer Academic Publishers, Dordrecht, Vol. 65 in the series <i>Nonconvex Optimization And Its Applications</i>, 2002.
//! .
////////////////////////////////////////////////////////////////////////
template <typename T>
class SBBSLV
: public virtual BASE_OPT
////////////////////////////////////////////////////////////////////////
{
  template <typename U> friend class SBBNode;

public:  
  typedef std::multiset< SBBNode<T>*, lt_SBBNode<T> > t_Nodes;
  typedef typename t_Nodes::iterator it_Nodes;
  template <typename U> friend std::ostream& operator<<
    ( std::ostream&, const SBBNode<U>& );

  //! @brief Status of subproblems
  enum STATUS{
    NORMAL=0,	//!< Normal termination
    INFEASIBLE,	//!< Termination w/ indication of infeasibility
    FAILURE,	//!< Termination after failure
    FATAL	//!< Termination after fatal error
  };

  //! @brief Task for subproblems
  enum TASK{
    LOWERBD=0,	//!< Solve lower bounding subproblem
    POSTPROC,	//!< Postprocess node (e.g. domain reduction)
    PREPROC,	//!< Preprocess node (e.g. constraint propagation)
    UPPERBD,	//!< Solve upper bounding subproblem
    FEASTEST	//!< Test feasibility of upper bounding subproblem
  };

  //! @brief Thread-local worker context base class
  struct WorkerContextBase
  {
    virtual ~WorkerContextBase()
      {}
  };

  //! @brief Factory for creating one worker context per solver thread
  virtual std::unique_ptr<WorkerContextBase> make_worker_context()
    { return std::unique_ptr<WorkerContextBase>(); }

  //! @brief Prototype for user-supplied function
  virtual STATUS subproblems
    ( TASK const,		// task
      SBBNode<T>*,		// pointer to node
      std::vector<double>&,	// optimal solution point - initial guess on entry
      double&, 			// optimal solution value
      double const&,		// current incumbent
      WorkerContextBase*,      // thread-local worker context
      std::ostream& os          // output stream
    )
    = 0;

  //! @brief Public constructor
  SBBSLV
    ()
    : options(),
      _f_inc( INF ),
      _f_fathom( INF ),
      _f_unres( INF ),
      _n_unres( 0 ),
      _aborted( false ),
      _np( 0 ),
      _next_dispatch( 0 ),
      _next_node_count( 0 )
    {}

  //! @brief Class destructor
  virtual ~SBBSLV
    ()
    { _clean_stack(); }

  //! @brief SBBSLV options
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
        STOPPING_ABSTOL               = 1e-3;
        STOPPING_RELTOL               = 1e-3;
        TREE_UPDATE                   = true;
        PARALLEL_LAZY_PRUNE           = true;
        BRANCHING_STRATEGY            = OMEGA;
        BRANCHING_BOUND_THRESHOLD     = 5e-2; 
        BRANCHING_VARIABLE_CRITERION  = RGREL;
        BRANCHING_USERFUNCTION        = 0;
        BACKOFF_BRANCHING_INTEGER     = 0.1;
        BRANCHING_MIN_RELDIAM         = 1e-8;
        STRONG_BRANCHING_MAXDEPTH     = 0;
        STRONG_BRANCHING_MAXSIZE      = 0;
        STRONG_BRANCHING_WEIGHT       = 1./6.;
        STRONG_BRANCHING_RELTOL       = 1e-6;
        STRONG_BRANCHING_ABSTOL       = 1e-9;
        STRONG_BRANCHING_LOOKAHEAD    = 4;
        STRONG_BRANCHING_SCORE        = WEIGHTED;
        PSEUDOCOST_RELIABILITY        = 0;
        SCORE_BRANCHING_USE           = false;
        SCORE_BRANCHING_RELTOL        = 1e-1;
        SCORE_BRANCHING_ABSTOL        = 1e-2;
        SCORE_BRANCHING_MAXSIZE       = 0;
        DISPLAY_LEVEL                 = 2;
        DISPLAY_INTERVAL              = 0.;
        MAX_WALLTIME                  = 6e2;
        MAX_NODES                     = 0;
        MAX_THREADS                   = 1;
      }
      
    //! @brief Display
    void display
      ( std::ostream& os )
      const;
      
    //! @brief Branching strategy
    enum STRATEGY{
      MIDPOINT=0,	//!< Bisection at mid-point
      OMEGA		//!< Bisection at (i) incumbent location if inside current bounds; otherwise (ii) at lower-bounding-problem solution if not at bound; otherwise (iii) at mid-point
    };
    
    //! @brief Branching variable criterion
    enum CRITERION{
      RGREL=0,	//!< Relative variable range diameter
      RGABS	//!< Absolute variable range diameter
    };

    //! @brief Score of a branching variable from the bound gains of its two children
    enum SCORE{
      WEIGHTED=0,	//!< Weighted sum of the smaller and larger gains, the larger weighted by STRONG_BRANCHING_WEIGHT
      PRODUCT	//!< Product of the gains, each at least 1e-6
    };
    
    //! @brief Branching selection user-function
    typedef std::set<unsigned> (*SELECTION)( const SBBNode<T>* );
    //! @brief Absolute stopping tolerance
    double STOPPING_ABSTOL;
    //! @brief Relative stopping tolerance
    double STOPPING_RELTOL;
    //! @brief Whether the entire B&B tree is to be updated after every incumbent update
    bool TREE_UPDATE;
    //! @brief Whether to lazily prune stale nodes in parallel mode
    bool PARALLEL_LAZY_PRUNE;
    //! @brief Branching strategy
    int BRANCHING_STRATEGY;
    //! @brief Relative tolerance within which a variable is considered to be at one of its bounds, i.e. excluded from branching variable selection
    double BRANCHING_BOUND_THRESHOLD;
    //! @brief Variable selection criterion
    int BRANCHING_VARIABLE_CRITERION;
    //! @brief Branching variable selection user-function
    SELECTION BRANCHING_USERFUNCTION;
    //! @brief Backoff applied to bisection point of integer variables when it matches an integer
    double BACKOFF_BRANCHING_INTEGER;
    //! @brief Width of a continuous variable, relative to its root range, below which it is not branched on; a node with no variable left to branch on is left unresolved (see unresolved_nodes) [Default: 1e-8]
    double BRANCHING_MIN_RELDIAM;
    //! @brief Depth below which the branching variable is selected by strong branching: the two children of each candidate variable are bounded, and the variable of best score selected, where the score is the weighted sum of the bounds of the children; 0 for no strong branching [Default: 0]
    unsigned STRONG_BRANCHING_MAXDEPTH;
    //! @brief Maximal number of candidate variables in strong branching: those of best score where the node has scores (SBBNode::scores), then the first ones under BRANCHING_VARIABLE_CRITERION; 0 for every branching variable [Default: 0]
    unsigned STRONG_BRANCHING_MAXSIZE;
    //! @brief Weight (between 0 and 1) of the better of the two child bounds in the score of strong branching, the worse one having the complement to 1 [Default: 1/6]
    double STRONG_BRANCHING_WEIGHT;
    //! @brief Relative tolerance on the scores of strong branching: the variables whose score is within max(STRONG_BRANCHING_ABSTOL, STRONG_BRANCHING_RELTOL x |best score|) of the best one are left to BRANCHING_VARIABLE_CRITERION [Default: 1e-6]
    double STRONG_BRANCHING_RELTOL;
    //! @brief Absolute tolerance on the scores of strong branching, see STRONG_BRANCHING_RELTOL [Default: 1e-9]
    double STRONG_BRANCHING_ABSTOL;
    //! @brief Number of candidates in a row bounded by strong branching in reliability branching without improving the best score, after which strong branching stops at a node; 0 for no limit [Default: 4]
    unsigned STRONG_BRANCHING_LOOKAHEAD;
    //! @brief Score of a variable in strong and reliability branching, from the bound gains of its two children (SCORE) [Default: WEIGHTED]
    int STRONG_BRANCHING_SCORE;
    //! @brief Reliability branching: the branching variable is selected at every node from the pseudocosts of the candidates -- the mean bound gains of their left and right children per unit of relative width removed --, the candidates with fewer than this number of observations in either direction being bounded by strong branching first, at most STRONG_BRANCHING_MAXSIZE of them and until STRONG_BRANCHING_LOOKAHEAD of them in a row do not improve the best score; 0 for no reliability branching, STRONG_BRANCHING_MAXDEPTH then applying [Default: 0]
    unsigned PSEUDOCOST_RELIABILITY;
    //! @brief Whether to restrict the branching variables to those of best score, when the subproblems set the scores of a node (SBBNode::scores) [Default: false]
    bool SCORE_BRANCHING_USE;
    //! @brief Relative tolerance on the scores: the variables whose score is below the best one by more than SCORE_BRANCHING_RELTOL x |best score| + SCORE_BRANCHING_ABSTOL are not branched on; the variables without score are kept [Default: 1e-1]
    double SCORE_BRANCHING_RELTOL;
    //! @brief Absolute tolerance on the scores, see SCORE_BRANCHING_RELTOL [Default: 1e-2]
    double SCORE_BRANCHING_ABSTOL;
    //! @brief Maximal number of variables kept on their score, those of best score; 0 for no limit [Default: 0]
    unsigned SCORE_BRANCHING_MAXSIZE;
    //! @brief Display option: 0, none; 1, the final results; 2, also one row per node processed -- its index
    //! (the nodes dispatched so far), the nodes open when it was dispatched (STACK: those in the stack, this
    //! one and those being processed by other threads), the incumbent value (PRIMAL), the bound of the node
    //! (DUAL), its parent, its lower and upper bounds and the action taken -- at most one row per
    //! DISPLAY_INTERVAL, the first node and the improvements of the incumbent aside, and a last row (END) with
    //! the nodes processed, the nodes left open and the best bound; 3 and more, also the stack in serial mode
    int DISPLAY_LEVEL;
    //! @brief Minimum wall-clock interval between one-line progress displays (sec; <=0 means every iteration)
    double DISPLAY_INTERVAL;
    //! @brief Maximum CPU time limit
    double MAX_WALLTIME;
    //! @brief Maximum number of nodes (0 for no limit)
    unsigned MAX_NODES;
    //! @brief Number of worker threads (1 for sequential mode on main thread)
    unsigned MAX_THREADS;
  } options;

  //! @brief SBBSLV exceptions
  class Exceptions
  {
  public:
    //! @brief Enumeration type for SBBSLV exception handling
    enum TYPE{
      BRANCH = 0,	//!< Error due to an empty set of branching variables 
      INTERN = -3,	//!< SBBSLV internal error
      UNDEF  = -33	//!< Error due to calling a function/feature not yet implemented in SBBSLV
    };
    //! @brief Constructor for error <a>ierr</a>
    Exceptions( TYPE ierr ) : _ierr( ierr ){}
    //! @brief Inline function returning the error flag
    int ierr()
      { return _ierr; }
    std::string what()
      {
        switch( _ierr ){
        case BRANCH:
          return "SBBSLV Error: empty set of branching variables";
        case INTERN:
          return "SBBSLV Internal Error";
        case UNDEF: default:
          return "SBBSLV Error: calling a feature not yet implemented";
        }
      }
  private:
    TYPE _ierr;
  };

  //! @brief Structure holding solve statistics
  struct Stats
  {
    //! @brief Constructor: statistics of no search yet
    Stats()
      { reset(); }
    //! @brief Reset statistics
    void reset()
      { walltime_all = walltime_ubd = walltime_lbd = std::chrono::microseconds(0);
        node_inc = node_tot = node_max = node_probe = pscost_obs = 0; }
    //! @brief Display statistics
    //void display
    //  ( std::ostream&os=std::cout )
    //  { os << std::fixed << std::setprecision(2) << std::right
    //       << std::endl
    //       << "# WALL-CLOCK TIMES" << std::endl
    //       << "# UBD:   " << std::setw(10) << to_time( walltime_ubd )  << " SEC" << std::endl
    //       << "# LBD:   " << std::setw(10) << to_time( walltime_lbd )  << " SEC" << std::endl
    //       << "# TOTAL: " << std::setw(10) << to_time( walltime_all )  << " SEC" << std::endl
    //       << std::endl; }
    //! @brief Node where current incumbent was found
    unsigned node_inc;
    //! @brief Total number of nodes explored
    unsigned node_tot;
    //! @brief Maximal number of nodes in stack
    unsigned node_max;
    //! @brief Total number of child nodes bounded for strong branching
    unsigned node_probe;
    //! @brief Total number of observations recorded in the pseudocosts
    unsigned pscost_obs;
    //! @brief Total wall-clock time (in microseconds)
    std::chrono::microseconds walltime_all;
    //! @brief Cumulated time used for upper bounding (in microseconds, summed over the threads)
    std::chrono::microseconds walltime_ubd;
    //! @brief Cumulated time used for lower bounding (in microseconds, summed over the threads)
    std::chrono::microseconds walltime_lbd;
    //! @brief Get current time point
    std::chrono::time_point<std::chrono::system_clock> now
      ()
      const
      { return std::chrono::system_clock::now(); }
    //! @brief Get current time lapse with respect to start time point
    std::chrono::microseconds walltime
      ( std::chrono::time_point<std::chrono::system_clock> const& start )
      const
      { return std::chrono::duration_cast<std::chrono::microseconds>( std::chrono::system_clock::now() - start ); }    
    //! @brief Convert microsecond ticks to time
    double to_time
      ( std::chrono::microseconds t )
      const
      { return t.count() * 1e-6; }
  } stats;

  //! @brief Apply branch-and-bound search
  STATUS solve
    ( t_OBJ const pb, unsigned const np, T const* P, double const* p0=nullptr, double const* f0=nullptr,
      const unsigned* ptyp=nullptr, std::set<unsigned> const& exclude=std::set<unsigned>(),
      std::ostream& os=std::cout );

  t_OBJ get_problem_type
    ()
    const
    { return _pb; }

  STATUS get_status
    ()
    const
    { return _status; }

  unsigned get_variable_size
    ()
    const
    { return _np; }

  unsigned const* get_variable_type
    ()
    const
    { return _P_type.data(); }
    
  
  std::pair<double, double const*> get_incumbent
    ()
    const
    { return std::make_pair( _f_inc, !_p_inc? 0: _p_inc->data() ); }

  std::pair<double, std::vector<double>> get_incumbent_copy
    ()
    const
    { return std::make_pair( _f_inc, _p_inc? *_p_inc: std::vector<double>() ); }

  //! @brief Best bound on the optimum after a search: the weakest bound among the open nodes, the
  //!        nodes fathomed by value (within the stopping tolerances) and the unresolved nodes, and
  //!        the incumbent value; a lower bound for a minimization, an upper bound for a
  //!        maximization (+/-INF if the search proved the problem infeasible)
  double get_best_bound
    ()
    const;

  //! @brief Number of nodes left unresolved by the last search: not fathomed, with no variable left
  //!        to branch on (see Options::BRANCHING_MIN_RELDIAM)
  unsigned unresolved_nodes
    ()
    const
    { return _n_unres; }

  //! @brief Pseudocost of variable <a>ip</a> in the direction <a>side</a> (0: left child, 1: right
  //!        child): mean bound gain of the children per unit of relative width removed, 0 without
  //!        observation; their number in <a>count</a>
  double pseudocost
    ( unsigned const ip, unsigned const side, unsigned* count=nullptr )
    const;

protected:  

  //! @brief Problem type 
  t_OBJ                _pb;
  //! @brief Exclusion set for branching variables (e.g. linear variables)
  std::set<unsigned>   _exclude_vars;
  //! @brief SBBSLV status
  STATUS               _status;
  //! @brief Variable values at current incumbent
  std::shared_ptr<const std::vector<double>>  _p_inc;
  //! @brief Current incumbent value
  double               _f_inc;
  //! @brief Weakest bound among the nodes fathomed by value dominance
  mutable double       _f_fathom;
  //! @brief Weakest bound among the unresolved nodes
  mutable double       _f_unres;
  //! @brief Number of unresolved nodes
  mutable unsigned     _n_unres;
  //! @brief Whether the processing of a node was aborted
  bool                 _aborted;
  //! @brief Mutex for the records of fathomed and unresolved nodes
  mutable std::mutex   _rec_mtx;

  //! @brief Bound of a node: its own bound once computed, or else the bound inherited from its parent
  double _node_bound
    ( SBBNode<T> const* pNode )
    const;
  //! @brief Status at the end of a search: FATAL if a node aborted, FAILURE if nodes are left open
  //!        or unresolved, otherwise INFEASIBLE without incumbent and NORMAL with one
  STATUS _final_status
    ()
    const
    { return _aborted? FATAL: ( !_Nodes.empty() || _n_unres? FAILURE: ( !_p_inc? INFEASIBLE: NORMAL ) ); }
  //! @brief Record the bound of a node fathomed by value dominance (thread-safe)
  void _record_fathomed
    ( double const& f )
    const;
  //! @brief Record the bound of an unresolved node (thread-safe)
  void _record_unresolved
    ( double const& f )
    const;
  //! @brief Whether variable <a>ip</a> can still be split in node <a>pNode</a>
  bool _splittable
    ( SBBNode<T> const* pNode, unsigned const ip )
    const;

  //! @brief Status of bounding problems
  enum NODESTAT
  {
    FATHOM      = 0,    //!< Node should be fathomed
    NOTUPDATED,		//!< Incumbent for node has NOT been updated
    UPDATED,		//!< Incumbent for node HAS been updated
    ABORT		//!< Execution should be aborted
  };

  //! @brief Node type
  enum NODETYPE
  {
    ROOT  =  0,	//!< Root node
    LEFT  = -1,	//!< Left child node
    RIGHT =  1	//!< Right child node
  };

  //! @brief Display field in parallel mode
  struct DisplayField
  {
    bool         is_set;
    bool         is_numeric;
    double       dval;
    std::string  sval;

    DisplayField
      ()
      : is_set( false ),
        is_numeric( false ),
        dval( 0. ),
        sval()
      {}
  };
  
  //! @brief Display record in parallel mode
  struct DisplayRecord
  {
    bool          enabled;
    unsigned      index;
    unsigned      stack;
    double        primal;
    double        dual;
    unsigned      parent;
    DisplayField  first;
    DisplayField  second;
    std::string   action;

    DisplayRecord
      ()
      : enabled( false ),
        index( 0 ),
        stack( 0 ),
        primal( 0. ),
        dual( 0. ),
        parent( 0 ),
        first(),
        second(),
        action()
      {}
  };

  //! @brief Incumbent record in parallel mode
  struct IncumbentSnapshot
  {
    double                                        f;
    std::shared_ptr<const std::vector<double>>    x_ptr;  //!< O(1) copy under dispatch lock
    unsigned                                      version;

    IncumbentSnapshot
      ()
      : f( 0. ),
        version( 0 )
      {}
  };

  struct NodeResult
  {
    NODESTAT stat;
    bool                       abort;
    unsigned                   dispatch_index;
    unsigned                   branch_var;
    bool                       branched;
    bool                       incumbent_candidate;
    double                     f_candidate;
    std::vector<double>        x_candidate;
    std::vector<SBBNode<T>*>   children;
    std::chrono::microseconds  walltime_lbd;
    std::chrono::microseconds  walltime_ubd;
    std::string                action;
    DisplayRecord disp;
    NodeResult
      ()
      : stat( NOTUPDATED ),
        abort( false ),
        dispatch_index( 0 ),
        branch_var( 0 ),
        branched( false ),
        incumbent_candidate( false ),
        f_candidate( 0. ),
        walltime_lbd( std::chrono::microseconds(0) ),
        walltime_ubd( std::chrono::microseconds(0) ),
        action(),
        disp()
      {}
  };

  struct ParallelState{
    std::mutex               mtx;
    std::condition_variable  cv;
    bool                     stop;
    unsigned                 active_workers;
    unsigned                 incumbent_version;

    ParallelState
      ()
      : stop( false ),
        active_workers( 0 ),
        incumbent_version( 0 )
      {}
  };

  //! @brief Number of variables in optimization problem
  unsigned               _np;
  //! @brief Variable types
  std::vector<unsigned>  _P_type;
  //! @brief Variable bounds at root node
  std::vector<T>         _P_root;

  //! @brief Current node index
  unsigned               _node_index;
  //! @brief Current node count
  unsigned               _node_count;
  //! @brief Set of nodes
  t_Nodes                _Nodes;
  //! @brief Parallel runtime state
  ParallelState          _par;
  //! @brief Mutex protecting display buffer/output in parallel mode
  std::mutex             _disp_mtx;
  //! @brief Next node-dispatch index in parallel mode
  alignas(64) std::atomic<unsigned>  _next_dispatch;
  //! @brief Next node identifier in parallel mode
  alignas(64) std::atomic<unsigned>  _next_node_count;

  //! @brief Time point to enable TIMELIMIT option
  std::chrono::time_point<std::chrono::system_clock>  _tstart;
  //! @brief Time point of last one-line progress display
  std::chrono::time_point<std::chrono::system_clock>  _tlastdisp;

  //! @brief maximum number of values displayed in a row
  static const unsigned  _LDISP = 4;
  //! @brief reserved space for integer variable display
  static const unsigned  _IPREC = 9;
  //! @brief reserved space for double variable display
  static const unsigned  _DPREC = 6;
  //! @brief stringstream for displaying results
  std::ostringstream     _odisp;
    
  //! @brief Set variables
  bool _variables
    ( unsigned const np, T const* P, unsigned const* ptyp, std::set<unsigned> const& exclude );
  //! @brief Erase stored nodes
  void _clean_stack
    ();
  //! @brief Reinitialize variables, incumbent, counters, time, etc.
  void _restart
    ( double const* p0, double const* f0 );
  //! @brief Termination test for piecewise-linear relaxation approach 
  bool _interrupted
    ()
    const;

  //! @brief Internal sequential solve path
  STATUS _solve_serial
    ( t_OBJ const pb, unsigned const np, T const* P, double const* p0, double const* f0,
      const unsigned* ptyp, std::set<unsigned> const& exclude, std::ostream& os );
  //! @brief Internal parallel solve path
  STATUS _solve_parallel
    ( t_OBJ const pb, unsigned const np, T const* P, double const* p0, double const* f0,
      const unsigned* ptyp, std::set<unsigned> const& exclude, std::ostream& os );

  //! @brief Lower bound given node; updates f_local/x_local if incumbent improves
  NODESTAT _lower_bound
    ( SBBNode<T>* pNode, bool const relaxed, bool const strongbranching,
      double& f_local, std::vector<double>& x_local,
      WorkerContextBase* wctx, std::ostream& os, DisplayRecord* disp=nullptr );
  //! @brief Upper bound given node; updates f_local/x_local if incumbent improves
  NODESTAT _upper_bound
    ( SBBNode<T>* pNode, bool const relaxed, bool const strongbranching,
      double& f_local, std::vector<double>& x_local,
      WorkerContextBase* wctx, std::ostream& os, DisplayRecord* disp=nullptr );

  //! @brief Determines whether the relaxation solution point is feasible
  STATUS _feasible_relax
    ( SBBNode<T>* pNode, double const& f_local,
      WorkerContextBase* wctx, std::ostream& os );
  //! @brief Determines whether given node can be fathomed by value dominance
  bool _fathom_by_dominance
    ( SBBNode<T>* pNode );
  //! @brief Determines whether given node can be fathomed by value dominance for a supplied incumbent; the bound of a node fathomed is recorded for the final bound, unless <a>record</a> is false (child bounded for strong branching, which is not a node)
  bool _fathom_by_dominance
    ( SBBNode<T>* pNode, double const& f_inc, bool const record=true )
    const;
  //! @brief Compare incumbent candidates
  bool _better
    ( double const& fNEW, double const& fCUR )
    const;
  //! @brief Try and update incumbent
  bool _update_incumbent
    ( const double& fINC, std::vector<double> const& pINC );

  //! @brief Apply preprocessing to given node
  NODESTAT _preprocess
    ( SBBNode<T>* pNode, WorkerContextBase* wctx, std::ostream& os );
  //! @brief Apply postprocessing to given node
  NODESTAT _postprocess
    ( SBBNode<T>* pNode, WorkerContextBase* wctx, std::ostream& os );
  //! @brief Pseudocost of a variable: sums and numbers of the unit gains of its left and right children
  struct Pseudocost
  {
    double   sum[2]   = { 0., 0. };
    unsigned count[2] = { 0, 0 };
  };
  //! @brief Pseudocosts of the variables, shared by the worker threads
  std::vector<Pseudocost> _pscost;
  //! @brief Mutex of the pseudocosts
  mutable std::mutex _pc_mtx;
  //! @brief Relative width of the range of variable <a>ip</a> removed by a child of range <a>Pchild</a> from <a>Pparent</a>
  double _pscost_delta
    ( unsigned const ip, T const& Pparent, T const& Pchild )
    const;
  //! @brief Record the gain <a>fchild</a> - <a>fparent</a> of a child (in the sense of a minimisation) per unit <a>delta</a>; nothing for an infeasible child or an infinite bound
  void _record_pscost
    ( unsigned const ip, unsigned const side, double const fparent, double const fchild, double const delta );
  //! @brief Score of a variable from the bound gains of its two children (Options::STRONG_BRANCHING_SCORE)
  double _score_gains
    ( double const gL, double const gR )
    const;

  //! @brief Outcome of strong branching for the variable selected
  struct ProbeResult
  {
    //! @brief Whether the variable was selected by strong branching
    bool            valid = false;
    //! @brief Whether the bounding of a child aborted
    bool            abort = false;
    //! @brief Partition of the variable domain used for the children
    std::pair<T,T>  partition;
    //! @brief Bounds of the left and right children, in the sense of a minimization (INF: infeasible)
    double          fCHILD[2] = { 0., 0. };
  };
  //! @brief Bound the two children of variable <a>ivar</a> for strong branching, with the partition given, in the subnode <a>pSubnode</a>: their bounds in <a>fCHILD</a> (sense of a minimisation; INF if infeasible), their observations recorded in the pseudocosts; false if a bounding aborted
  bool _probe_variable
    ( SBBNode<T>* pNode, SBBNode<T>* pSubnode, unsigned const ivar, std::pair<T,T> const& partition,
      double const fNODE, double* fCHILD, double& f_local, std::vector<double>& x_local,
      WorkerContextBase* wctx, std::ostream& os );
  //! @brief Apply reliability branching for branching variable selection
  std::pair<unsigned, double> _reliability_branching
    ( SBBNode<T>* pNode, std::set<unsigned> const& set_branch,
      double& f_local, std::vector<double>& x_local, ProbeResult& probe,
      WorkerContextBase* wctx, std::ostream& os );
  //! @brief Apply strong branching for branching variable selection
  std::pair<unsigned, double> _strong_branching
    ( SBBNode<T>* pNode, std::set<unsigned> const& set_branch,
      double& f_local, std::vector<double>& x_local, ProbeResult& probe,
      WorkerContextBase* wctx, std::ostream& os );
  //! @brief Select the branching variable on the variable ranges (BRANCHING_VARIABLE_CRITERION)
  std::pair<unsigned, double> _range_branching
    ( SBBNode<T> const* pNode, std::set<unsigned> const& set_branch )
    const;
  //! @brief Set of branching variables: those selected, not excluded and that can be split, restricted on their scores
  void _branching_variable_set
    ( SBBNode<T> const* pNode, std::set<unsigned>& branch_set )
    const;
  //! @brief Subset of branching variables based on scores
  void _branching_score_subset
    ( SBBNode<T> const* pNode, std::set<unsigned>& branch_set )
    const;
  //! @brief Selects the branching variable for given node using a local branching set
  std::pair<unsigned, double> _select_branching_variable
    ( SBBNode<T>* pNode, std::set<unsigned> const& branch_set,
      double& f_local, std::vector<double>& x_local, ProbeResult& probe,
      WorkerContextBase* wctx, std::ostream& os );
  //! @brief Partition branching variable domain for given node using a supplied incumbent
  std::pair<const T, const T> _partition_variable_domain
    ( SBBNode<T>*pNode, const unsigned ip, const std::vector<double>& p_inc ) const;
  //! @brief Process one node: preprocess, relax, tighten, postprocess, branch.
  //! f_local/x_local are the incumbent snapshot on entry and are updated on improvement.
  //! disp_init carries the pre-filled index/stack/primal/dual fields; dispatch_index is
  //! stored in res.dispatch_index so callers never need to patch NodeResult after the call.
  //! Children are returned in res.children; the global incumbent is NOT written here.
  NodeResult _process_node
    ( SBBNode<T>* pNode,
      double& f_local, std::vector<double>& x_local,
      WorkerContextBase* wctx,
      DisplayRecord const& disp_init,
      unsigned const dispatch_index = 0 );
  //! @brief Worker loop in parallel mode
  void _worker_parallel
    ( WorkerContextBase* wctx, std::ostream& os );

  //! @brief Test entire SBB tree for fathoming by value dominance
  void _update_tree
    ();
  //! @brief Apply postprocessing to entire SBB tree
  NODESTAT _postprocess_tree
    ( WorkerContextBase* wctx, std::ostream& os );

  //! @brief Initialize display record
  void _display_record_init
    ( DisplayRecord& disp, unsigned const index, unsigned const stack,
      double const& primal, double const& dual, unsigned const parent )
    const;
  //! @brief Set bound field in display record
  void _display_record_bound
    ( DisplayRecord& disp, bool const first, double const& dval ) const;
  void _display_record_bound
    ( DisplayRecord& disp, bool const first, std::string const& sval ) const;
  //! @brief Emit one display record
  void _display_record_emit
    ( DisplayRecord const& disp, std::ostream& os, bool force=false );

  //! @brief Add information for display
  void _display_add
    ( double const& dval );
  void _display_add
    ( unsigned const ival );
  void _display_add
    ( std::string const& sval );

  //! @brief Initialize display
  void _display_init
    ();
  //! @brief Final display
  void _display_final
    ( std::chrono::microseconds const& walltime );
  //! @brief Last row of the node display: nodes processed, nodes left open, incumbent value and best bound
  void _display_last
    ( std::ostream& os );

  //! @brief Add walltime to display
  void _display_time
    ();
  //! @brief Add current time to buffer, display current buffer stream and reset it
  void _display_line
    ( std::ostream& os );
  //! @brief Display current buffer stream and reset it
  void _display
    ( std::ostream& os );
  //! @brief Display current nodes in tree
  void _display_tree
    ( std::ostream& os );
  //! @brief Display current box (only 2 and 3 parameters)
  void _display_box
    ( SBBNode<T> const* pNode, std::ostream& os )
    const;
};

//! @brief C++ base class for branch-and-bound nodes
////////////////////////////////////////////////////////////////////////
//! mc::SBBNode<T> is a C++ base class for defining nodes in the spatial
//! branch-and-bound algorithm.
////////////////////////////////////////////////////////////////////////
template <typename T>
class SBBNode
////////////////////////////////////////////////////////////////////////
{
  template <typename U> friend class SBBSLV;
  template <typename U> friend struct lt_SBBNode;
  template <typename U> friend std::ostream& operator<<
    ( std::ostream&, const SBBNode<U>& );

public:  
  //! @brief Const pointer to underlying branch-and-bound tree
  SBBSLV<T> const* sbb
    ()
    const
    { return _pSBB; };
  //! @brief Retreive node strength (based on parent bound)
  double strength
    () 
    const
    { return _strength; }
  //! @brief Retreive node index
  unsigned index
    ()
    const
    { return _index; }
  //! @brief Retreive node depth
  unsigned depth
    ()
    const
    { return _depth; }
  //! @brief Retreive node iteration
  unsigned iter
    ()
    const
    { return _iter; }
  //! @brief Retreive/set pointer to user data
  void*& data
    ()
    { return _data; }
  //! @brief Retreive/set node dependent variables
  std::set<unsigned>& depend
    ()
    { return _depend; }
  //! @brief Retreive node dependent variables
  std::set<unsigned> const& depend
    ()
    const
    { return _depend; }
  //! @brief Retreive/set node branching scores
  std::map<unsigned,double>& scores
    ()
    { return _scores; }
  //! @brief Retreive node branching scores
  std::map<unsigned,double> const& scores
    ()
    const
    { return _scores; }

  //! @brief Retreive current lower bound point
  double pLB
    ( unsigned const ip )
    const
    { assert( ip < _pSBB->_np ); return _LB_var[ip]; }
  //! @brief Retreive current upper bound point
  std::vector<double> const& pLB
    ()
    const
    { return _LB_var; }
  //! @brief Retreive current lower bound value
  double& fLB
    ()
    { return _LB_obj; }
  double fLB
    ()
    const
    { return _LB_obj; }
  //! @brief Retreive current upper bound point
  double pUB
    ( const unsigned ip )
    const
    { assert( ip < _pSBB->_np ); return _UB_var[ip]; }
  //! @brief Retreive current upper bound point
  std::vector<double> const& pUB
    ()
    const
    { return _UB_var; }
  //! @brief Retreive current upper bound value
  double& fUB
    ()
    { return _UB_obj; }
  double fUB
    ()
    const
    { return _UB_obj; }

  //! @brief Retreive current variable bounds
  T const& P
    ( unsigned const ip ) const
    { assert( ip < _pSBB->_np ); return _P[ip]; }
  //! @brief Retreive/set bound for variable <a>ip</a> 
  T& P
    ( unsigned const ip )
    { assert( ip < _pSBB->_np ); return _P[ip]; }
  //! @brief Retreive pointer to variable bounds
  std::vector<T> const& P
    ()
    const
    { return _P; }
  //! @brief Retreive/set pointer to variable bounds
  std::vector<T>& P
    ()
    { return _P; }

  //! @brief Retreive/set node type (ROOT/LEFT/RIGHT)
  typename SBBSLV<T>::NODETYPE& type
    ()
    { return _type; }
  //! @brief Retreive/set parent branching variable and range
  std::pair<unsigned,T>& parent
    ()
    { return _parent; }
  //! @brief Retreive/set strong branch status
  bool& strongbranch
    ()
    { return _strongbranch; }
  //! @brief Retreive/set the status of the last relaxation of the node
  typename SBBSLV<T>::STATUS& relax_status
    ()
    { return _relaxstat; }
  //! @brief Retreive/set the bound of the parent, in the sense of a minimisation, for the pseudocosts
  double& pscost_parent
    ()
    { return _pc_parent; }
  //! @brief Retreive/set the relative width removed from the variable branched on, for the pseudocosts
  double& pscost_delta
    ()
    { return _pc_delta; }
  //! @brief Retreive/set whether to record the bound gain of the node in the pseudocosts
  bool& pscost_record
    ()
    { return _pc_record; }

  //! @brief Public constructor (for root node)
  SBBNode
    ( SBBSLV<T>* pSBB, std::vector<T> const & P, double const* p0=nullptr,
      unsigned const index=1, unsigned const iter=0 );

  //! @brief Public constructor (for regular node)
  template <typename U> SBBNode
    ( SBBSLV<T>* pSBB, std::vector<T> const& P, double const& strength,
      unsigned const index, unsigned const depth, unsigned const iter,
      typename SBBSLV<T>::NODETYPE const type, std::pair<unsigned,T> const& parent,
      std::set<unsigned> const& depend, U* data );

  //! @brief Destructor
  ~SBBNode
    ();

  //! @brief Lower bounding
  typename SBBSLV<T>::STATUS lower_bound
    ( std::vector<double> const& var, double const& inc,
      typename SBBSLV<T>::WorkerContextBase* wctx, std::ostream& os );

  //! @brief Preprocessing
  typename SBBSLV<T>::STATUS preprocess
    ( std::vector<double>& var, double& obj, double const& inc,
      typename SBBSLV<T>::WorkerContextBase* wctx, std::ostream& os );

  //! @brief Postprocessing
  typename SBBSLV<T>::STATUS postprocess
    ( std::vector<double>& var, double& obj, double const& inc,
      typename SBBSLV<T>::WorkerContextBase* wctx, std::ostream& os );

  //! @brief Upper bounding
  typename SBBSLV<T>::STATUS upper_bound
    ( std::vector<double> const& var, double const& inc,
      typename SBBSLV<T>::WorkerContextBase* wctx, std::ostream& os );

  //! @brief Feasibility test at <a>var</a>
  typename SBBSLV<T>::STATUS test_feasibility
    ( std::vector<double>& var, double& obj, double const& inc,
      typename SBBSLV<T>::WorkerContextBase* wctx, std::ostream& os );

  //! @brief Check if the point <a>val</a> is at a bound
  bool at_bound
    ( double const& val, unsigned const ip, double const& rtol )
    const;

private:
  //! @brief Private default constructor
  SBBNode
    ()
    {};

  //! @brief Pointer to underlying branch-and-bound tree
  SBBSLV<T>*                    _pSBB;
  //! @breif Strength of parent node
  double                        _strength;
  //! @brief Depth in SBB tree
  unsigned                      _depth;
  //! @brief Index in SBB tree
  unsigned                      _index;
  //! @brief Iteration when created in SBB tree
  unsigned                      _iter;
  //! @brief Node type (ROOT/LEFT/RIGHT)
  typename SBBSLV<T>::NODETYPE  _type;

  //! @brief Subset of dependent variables in node
  std::set<unsigned>            _depend;
  //! @brief Map of variables with scores for branching variable selection
  std::map<unsigned,double>     _scores;
  //! @brief Parent node branching variable and range
  std::pair<unsigned,T>         _parent;
  //! @brief Whether or not strong branching has been applied
  bool                          _strongbranch;
  //! @brief Status of the last relaxation
  typename SBBSLV<T>::STATUS    _relaxstat;
  //! @brief Bound of the parent, in the sense of a minimisation
  double                        _pc_parent;
  //! @brief Relative width removed from the variable branched on
  double                        _pc_delta;
  //! @brief Whether to record the bound gain in the pseudocosts
  bool                          _pc_record;
  //! @brief Pointer to user data
  void*                         _data;

  //! @brief Variable bounds
  std::vector<T>                _P;
  //! @brief Backup variable bounds (for domain reduction)
  std::vector<T>                _P0;

  //! @brief Upper bound value
  double                        _UB_obj;
  //! @brief upper bound point
  std::vector<double>           _UB_var;

  //! @brief Lower bound value
  double                        _LB_obj;
  //! @brief Lower bound point
  std::vector<double>           _LB_var;
};

//! @brief C++ structure for comparing SBB Nodes
////////////////////////////////////////////////////////////////////////
//! mc::lt_SBBNode is a C++ structure for comparing nodes in branch-and-
//! bound tree based on their lower bound values.
////////////////////////////////////////////////////////////////////////
template <typename T>
struct lt_SBBNode
{
  bool operator()
    ( SBBNode<T> const* Node1, SBBNode<T> const* Node2 )
    const
    { return( Node1->strength() < Node2->strength() ); }
};

///////////////////////////////   SBBSLV   ////////////////////////////////

template <typename T>
inline bool
SBBSLV<T>::_variables
( unsigned const np, T const* P, unsigned const* type, std::set<unsigned> const& exclude )
{
  if( !np || !P ){
    _np = 0;
    _P_root.clear();
    _P_type.clear();
    return false;
  }
  
  _np = np;
  _P_root.assign( P, P+_np );
  {
    std::lock_guard<std::mutex> lock( _pc_mtx );
    _pscost.assign( _np, Pseudocost() );
  }

  if( !type )
    _P_type.assign( _np, 0 );
  else
    _P_type.assign( type, type+_np );
  for( unsigned i=0; i<_np; ++i ){
    if( !_P_type[i] ) continue;
    if( std::ceil( Op<T>::l( _P_root[i] ) ) > std::floor( Op<T>::u( _P_root[i] ) ) ) return false;
    _P_root[i] = T( std::ceil( Op<T>::l( _P_root[i] ) ), std::floor( Op<T>::u( _P_root[i] ) ) );
  }

  if( &exclude == &_exclude_vars ) return true;
  _exclude_vars = exclude;

  return true;
}

template <typename T>
inline bool
SBBSLV<T>::_interrupted
()
const
{
  if( stats.to_time( stats.walltime_all + stats.walltime( _tstart ) ) > options.MAX_WALLTIME
   || ( options.MAX_NODES && _node_index > options.MAX_NODES ) )
    return true;
  return false;
}

template <typename T>
inline typename SBBSLV<T>::STATUS
SBBSLV<T>::solve
( BASE_OPT::t_OBJ const pb, unsigned const np, T const* P, double const* p0, double const* f0,
  unsigned const* ptyp, std::set<unsigned> const& exclude, std::ostream& os )
{
  if( options.MAX_THREADS <= 1 )
    return _solve_serial( pb, np, P, p0, f0, ptyp, exclude, os );
  return _solve_parallel( pb, np, P, p0, f0, ptyp, exclude, os );
}

template <typename T>
inline typename SBBSLV<T>::STATUS
SBBSLV<T>::_solve_serial
( BASE_OPT::t_OBJ const pb, unsigned const np, T const* P, double const* p0, double const* f0,
  unsigned const* ptyp, std::set<unsigned> const& exclude, std::ostream& os )
{
  // Create and add root node to set _Nodes
  if( !_variables( np, P, ptyp, exclude ) ) return INFEASIBLE;
  _pb = pb;
  _restart( p0, f0 );
  _display_init();
  _display( os );
  _Nodes.insert( new SBBNode<T>( this, _P_root, p0 ) );

#ifdef CANON__SBBSLV_NODES_TO_FILE
  std::ofstream osbbtree( "sbb_tree.out", std::ios_base::out );
#endif

  // keep branch-and-bound going until set _Nodes is empty
  for( _node_index = 1; !_Nodes.empty() && !_interrupted(); ++_node_index ){

    SBBNode<T>* pNode = *_Nodes.begin();
    DisplayRecord disp;
    _display_record_init( disp, _node_index, (unsigned)_Nodes.size(), _f_inc,
      ( _pb==MIN? pNode->strength(): -pNode->strength() ), pNode->iter() );

    // intermediate display of active tree in serial mode only
    _display_tree( os );

    // get pointer to next node and remove it from set _Nodes
    _Nodes.erase( _Nodes.begin() );

#ifdef CANON__SBBSLV_NODES_TO_FILE
    _display_box( pNode, osbbtree );
#endif

    // Process node (preprocess, relax, tighten, postprocess, branch)
    double f_local = _f_inc;
    std::vector<double> x_local = _p_inc? *_p_inc: std::vector<double>();
    NodeResult res = _process_node( pNode, f_local, x_local, nullptr, disp, _node_index );
    // A node whose processing aborted is kept open: the search is incomplete
    if( res.abort ){ _aborted = true; _Nodes.insert( pNode ); }
    else delete pNode;

    // Update global incumbent if a better candidate was found
    if( res.incumbent_candidate )
      _update_incumbent( res.f_candidate, res.x_candidate );

    // Insert child nodes produced by branching
    for( auto* child : res.children ){
      _node_count = child->index();
      _Nodes.insert( child );
    }

    // Prune entire tree if incumbent improved
    if( res.incumbent_candidate ){
      _update_tree();
      if( _postprocess_tree( nullptr, os ) == ABORT ){
        res.disp.action = "ABORT";
        _display_record_emit( res.disp, os, /*force=*/true );
        break;
      }
    }

    if( res.abort ){
      _display_record_emit( res.disp, os, /*force=*/true );
      break;
    }

    // keep track of the maximum nodes in memory
    if( _Nodes.size() > stats.node_max ) stats.node_max = _Nodes.size();

    // Always print root node and any iteration where the incumbent improved.
    bool const force_emit = ( _node_index == 1 ) || res.incumbent_candidate;
    _display_record_emit( res.disp, os, force_emit );
  }

#ifdef CANON__SBBSLV_NODES_TO_FILE
  osbbtree.close();
#endif

  stats.node_tot     = _node_index-1;
  stats.walltime_all = stats.walltime( _tstart );
  _display_last( os );
  _status = _final_status();
  _display_final( stats.walltime_all );
  _display( os );
  return _status;
}

template <typename T>
inline void
SBBSLV<T>::_restart
( double const* p0, double const* f0 )
{
  _clean_stack();
  _p_inc.reset();
  if( p0 && f0 ){
    _f_inc = *f0;
    _p_inc = std::make_shared<std::vector<double>>( p0, p0+_np );
  }
  else{
    _f_inc = ( _pb==MIN? INF: -INF );
  }
  _f_fathom = _f_unres = ( _pb==MIN? INF: -INF );
  _n_unres  = 0;
  _aborted  = false;
  _node_index = _node_count = 0;
  _next_dispatch.store( 0 );
  _next_node_count.store( 0 );
  _par.stop = false;
  _par.active_workers = 0;
  _par.incumbent_version = 0;
  _tstart = stats.now();
  _tlastdisp = _tstart;
  stats.reset();
}

template <typename T>
inline void
SBBSLV<T>::_clean_stack
()
{
  it_Nodes it = _Nodes.begin();
  for( ; it != _Nodes.end(); it++ ) delete *it;
  _Nodes.clear();
}

template <typename T>
inline typename SBBSLV<T>::NODESTAT
SBBSLV<T>::_lower_bound
( SBBNode<T>* pNode, bool const relaxed, bool const strongbranching,
  double& f_local, std::vector<double>& x_local,
  WorkerContextBase* wctx, std::ostream& os, DisplayRecord* disp )
{
  auto tstart = stats.now();
  NODESTAT stat;
  STATUS const bnd_stat = pNode->lower_bound( pNode->pUB(), f_local, wctx, os );
  if( relaxed ) pNode->relax_status() = bnd_stat;
  switch( bnd_stat ){

    case INFEASIBLE:
      if( disp && !strongbranching )
        _display_record_bound( *disp, ( _pb==MIN && relaxed ), std::string("INFEASIBLE") );
      if( relaxed ) pNode->fLB() = INF;
      stat = FATHOM; break;
      
    case NORMAL:{
      // Enforce nondecreasing lower-bound sequence: child LB >= parent LB (= strength)
      if( relaxed )
        pNode->fLB() = std::max( pNode->fLB(), pNode->strength() );
      if( disp && !strongbranching )
        _display_record_bound( *disp, ( _pb==MIN && relaxed ), pNode->fLB() );
      if( relaxed ){
        // fathom by value dominance?
        if( _fathom_by_dominance( pNode, f_local, !strongbranching ) )
          { stat = FATHOM; break; }
        // try and update local incumbent w/ relaxation solution point if applicable
        if( _feasible_relax( pNode, f_local, wctx, os ) == NORMAL
         && _better( pNode->fUB(), f_local ) ){
          f_local = pNode->fUB();
          x_local = pNode->pLB();
          stat = UPDATED; break;
        }
      }
      else{
        // try and update local incumbent
        if( _better( pNode->fLB(), f_local ) ){
          f_local = pNode->fLB();
          x_local = pNode->pLB();
          stat = UPDATED; break;
        }
      }
      stat = NOTUPDATED; break;
    }

    case FAILURE:
      if( disp && !strongbranching )
        _display_record_bound( *disp, ( _pb==MIN && relaxed ), std::string("FAILURE") );
      // Relaxation failed: fall back to inherited bound (valid lower bound from parent)
      // Tightening failed: set to -INF to retain node without asserting a bound
      pNode->fLB() = ( relaxed? pNode->strength(): -INF );
      stat = NOTUPDATED; break;

    case FATAL: default:
      if( disp && !strongbranching )
        _display_record_bound( *disp, ( _pb==MIN && relaxed ), std::string("FATAL") );
      stat = ABORT; break;
  }
  { // several workers account their time here
    std::lock_guard<std::mutex> lock( _rec_mtx );
    stats.walltime_lbd += stats.walltime( tstart );
  }
  return stat;
}

template <typename T>
inline typename SBBSLV<T>::NODESTAT
SBBSLV<T>::_upper_bound
( SBBNode<T>* pNode, bool const relaxed, bool const strongbranching,
  double& f_local, std::vector<double>& x_local,
  WorkerContextBase* wctx, std::ostream& os, DisplayRecord* disp )
{
  auto tstart = stats.now();
  NODESTAT stat;
  STATUS const bnd_stat = pNode->upper_bound( pNode->pLB(), f_local, wctx, os );
  if( relaxed ) pNode->relax_status() = bnd_stat;
  switch( bnd_stat ){

    case INFEASIBLE:
      if( disp && !strongbranching )
        _display_record_bound( *disp, ( _pb==MAX && relaxed ), std::string("INFEASIBLE") );
      if( relaxed ) pNode->fUB() = -INF;
      stat = FATHOM; break;
      
    case NORMAL:{
      // Enforce nonincreasing upper-bound sequence: child UB <= parent UB (= -strength)
      if( relaxed )
        pNode->fUB() = std::min( pNode->fUB(), -pNode->strength() );
      if( disp && !strongbranching )
        _display_record_bound( *disp, ( _pb==MAX && relaxed ), pNode->fUB() );
      if( relaxed ){
        // fathom by value dominance?
        if( _fathom_by_dominance( pNode, f_local, !strongbranching ) )
          { stat = FATHOM; break; }
        // try and update local incumbent w/ relaxation solution point if applicable
        if( _feasible_relax( pNode, f_local, wctx, os ) == NORMAL
         && _better( pNode->fLB(), f_local ) ){
          f_local = pNode->fLB();
          x_local = pNode->pUB();
          stat = UPDATED; break;
        }
      }
      else{
        // try and update local incumbent
        if( _better( pNode->fUB(), f_local ) ){
          f_local = pNode->fUB();
          x_local = pNode->pUB();
          stat = UPDATED; break;
        }
      }
      stat = NOTUPDATED; break;
    }

    case FAILURE:
      if( disp && !strongbranching )
        _display_record_bound( *disp, ( _pb==MAX && relaxed ), std::string("FAILURE") );
      // Relaxation failed: fall back to inherited bound (valid upper bound from parent)
      // Tightening failed: set to +INF to retain node without asserting a bound
      pNode->fUB() = ( relaxed? -pNode->strength(): INF );
      stat = NOTUPDATED; break;

    case FATAL: default:
      if( disp && !strongbranching )
        _display_record_bound( *disp, ( _pb==MAX && relaxed ), std::string("FATAL") );
      stat = ABORT; break;
  }
  { // several workers account their time here
    std::lock_guard<std::mutex> lock( _rec_mtx );
    stats.walltime_ubd += stats.walltime( tstart );
  }
  return stat;
}

template <typename T>
inline typename SBBSLV<T>::STATUS
SBBSLV<T>::_feasible_relax
( SBBNode<T>* pNode, double const& f_local,
  WorkerContextBase* wctx, std::ostream& os )
{
  switch( _pb ){
  case MIN:
    return pNode->test_feasibility( pNode->_LB_var, pNode->_UB_obj, f_local, wctx, os );
  case MAX: default:
    return pNode->test_feasibility( pNode->_UB_var, pNode->_LB_obj, f_local, wctx, os );
  }
}

template <typename T>
inline bool
SBBSLV<T>::_fathom_by_dominance
( SBBNode<T>* pNode )
{
  return _fathom_by_dominance( pNode, _f_inc );
}

template <typename T>
inline bool
SBBSLV<T>::_fathom_by_dominance
( SBBNode<T>* pNode, double const& f_inc, bool const record )
const
{
  // The bound of a node not processed yet is that inherited from its parent (strength)
  double f_eff = f_inc;
  double const f_node = _node_bound( pNode );
  bool fathom = false;
  switch( _pb ){

  case MIN:
    f_eff -= std::max( options.STOPPING_ABSTOL, std::fabs(f_inc)*options.STOPPING_RELTOL );
    fathom = ( f_node > f_eff );
    break;

  case MAX: default:
    f_eff += std::max( options.STOPPING_ABSTOL, std::fabs(f_inc)*options.STOPPING_RELTOL );
    fathom = ( f_node < f_eff );
    break;
  }

  // The bound of a fathomed node may be weaker than the incumbent value, by the tolerances
  if( fathom && record ) _record_fathomed( f_node );
  return fathom;
}

template <typename T>
inline double
SBBSLV<T>::_node_bound
( SBBNode<T> const* pNode )
const
{
  switch( _pb ){
  case MIN:          return std::max( pNode->fLB(),  pNode->strength() );
  case MAX: default: return std::min( pNode->fUB(), -pNode->strength() );
  }
}

template <typename T>
inline void
SBBSLV<T>::_record_fathomed
( double const& f )
const
{
  std::lock_guard<std::mutex> lock( _rec_mtx );
  if( _better( f, _f_fathom ) ) _f_fathom = f; // weakest bound: the lowest for a minimization
}

template <typename T>
inline void
SBBSLV<T>::_record_unresolved
( double const& f )
const
{
  std::lock_guard<std::mutex> lock( _rec_mtx );
  if( _better( f, _f_unres ) ) _f_unres = f;
  ++_n_unres;
}

template <typename T>
inline bool
SBBSLV<T>::_splittable
( SBBNode<T> const* pNode, unsigned const ip )
const
{
  T const& P = pNode->P(ip);
  if( _P_type[ip] )
    return std::floor( Op<T>::u(P) ) - std::ceil( Op<T>::l(P) ) >= 1.;
  double const dP = Op<T>::diam( P ), dP0 = Op<T>::diam( _P_root[ip] );
  return dP > 0. && dP > options.BRANCHING_MIN_RELDIAM * dP0;
}

template <typename T>
inline double
SBBSLV<T>::get_best_bound
()
const
{
  // Weakest among the open nodes, the fathomed and unresolved nodes, and the incumbent value
  double f = _f_inc;
  if( !_Nodes.empty() && _better( _node_bound( *_Nodes.begin() ), f ) )
    f = _node_bound( *_Nodes.begin() );
  if( _better( _f_fathom, f ) ) f = _f_fathom;
  if( _better( _f_unres, f ) )  f = _f_unres;
  return f;
}

template <typename T>
inline bool
SBBSLV<T>::_better
( double const& fNEW, double const& fCUR )
const
{
  switch( _pb ){
  case MIN: return fNEW < fCUR;
  case MAX: default: return fNEW > fCUR;
  }
}

template <typename T>
inline bool
SBBSLV<T>::_update_incumbent
( double const& fINC, std::vector<double> const& pINC )
{
  // test incumbent w.r.t current solution point
  if( !_better( fINC, _f_inc ) ) return false;

  _f_inc = fINC;
  _p_inc = std::make_shared<std::vector<double>>( pINC );
  stats.node_inc = _node_index;
  return true;
}

template <typename T>
inline double
SBBSLV<T>::_pscost_delta
( unsigned const ip, T const& Pparent, T const& Pchild )
const
{
  double const d0 = Op<T>::diam( _P_root[ip] ), dp = Op<T>::diam( Pparent ), dc = Op<T>::diam( Pchild );
  if( !( d0 > 0. ) || !std::isfinite( d0 ) || !std::isfinite( dp ) || !std::isfinite( dc ) ) return 0.;
  return std::max( 0., dp - dc ) / d0;
}

template <typename T>
inline void
SBBSLV<T>::_record_pscost
( unsigned const ip, unsigned const side, double const fparent, double const fchild, double const delta )
{
  if( ip >= _np || side > 1 || !( delta > 0. ) || !std::isfinite( fparent ) || !std::isfinite( fchild )
   || fchild >= INF || fparent <= -INF ) return;
  double const unit = std::max( 0., fchild - fparent ) / delta;
  std::lock_guard<std::mutex> lock( _pc_mtx );
  if( ip >= _pscost.size() ) return;
  _pscost[ip].sum[side] += unit;
  _pscost[ip].count[side]++;
  stats.pscost_obs++;
}

template <typename T>
inline double
SBBSLV<T>::pseudocost
( unsigned const ip, unsigned const side, unsigned* count )
const
{
  std::lock_guard<std::mutex> lock( _pc_mtx );
  if( ip >= _pscost.size() || side > 1 ){ if( count ) *count = 0; return 0.; }
  if( count ) *count = _pscost[ip].count[side];
  return _pscost[ip].count[side]? _pscost[ip].sum[side] / _pscost[ip].count[side]: 0.;
}

template <typename T>
inline double
SBBSLV<T>::_score_gains
( double const gL, double const gR )
const
{
  switch( options.STRONG_BRANCHING_SCORE ){
  case Options::PRODUCT:
    return std::max( gL, 1e-6 ) * std::max( gR, 1e-6 );
  case Options::WEIGHTED: default:
    return (1-options.STRONG_BRANCHING_WEIGHT) * std::min( gL, gR )
           + options.STRONG_BRANCHING_WEIGHT   * std::max( gL, gR );
  }
}

template <typename T>
inline bool
SBBSLV<T>::_probe_variable
( SBBNode<T>* pNode, SBBNode<T>* pSubnode, unsigned const ivar, std::pair<T,T> const& partition,
  double const fNODE, double* fCHILD, double& f_local, std::vector<double>& x_local,
  WorkerContextBase* wctx, std::ostream& os )
{
  unsigned nprobe = 0;
  bool ok = true;
  for( unsigned side=0; ok && side<2; side++ ){

    // A child starts from the bounds of the node: the bounding may reduce those of the subnode
    pSubnode->P()      = pNode->P();
    pSubnode->P(ivar)  = ( side? partition.second: partition.first );
    pSubnode->type()   = ( side? RIGHT: LEFT );
    pSubnode->parent() = std::make_pair( ivar, pNode->P(ivar) );
    double const delta = _pscost_delta( ivar, pNode->P(ivar), pSubnode->P(ivar) );

    // A point of the child that improves the local incumbent is kept
    NODESTAT sb_stat;
    switch( _pb ){
    case MIN:
      sb_stat = _lower_bound( pSubnode, true, true, f_local, x_local, wctx, os );
      fCHILD[side] = pSubnode->fLB(); break;
    case MAX: default:
      sb_stat = _upper_bound( pSubnode, true, true, f_local, x_local, wctx, os );
      fCHILD[side] = -pSubnode->fUB(); break;
    }
    ++nprobe;
    if( sb_stat == ABORT ){ ok = false; break; }
    if( pSubnode->relax_status() == NORMAL )
      _record_pscost( ivar, side, fNODE, fCHILD[side], delta );
  }
  std::lock_guard<std::mutex> lock( _rec_mtx );
  stats.node_probe += nprobe;
  return ok;
}

template <typename T>
inline std::pair<unsigned, double>
SBBSLV<T>::_strong_branching
( SBBNode<T>*pNode, const std::set<unsigned>&set_branch,
  double& f_local, std::vector<double>& x_local, ProbeResult& probe,
  WorkerContextBase* wctx, std::ostream& os )
{
  // Child subnode, with the bound of the node as its inherited bound
  double const fNODE = ( _pb==MIN? pNode->fLB(): -pNode->fUB() );
  std::unique_ptr<SBBNode<T>> pSubnode( new SBBNode<T>( this, pNode->P(), fNODE, pNode->index(),
    pNode->depth()+1, pNode->iter(), LEFT, std::make_pair(0,pNode->P(0)), pNode->depend(),
    pNode->data() ) );
  pSubnode->strongbranch() = true;

  // Candidate variables: the branching set, or its variables of best score where the node has
  // scores, then the first ones under the range criterion
  std::set<unsigned> set_cand;
  if( options.STRONG_BRANCHING_MAXSIZE && set_branch.size() > options.STRONG_BRANCHING_MAXSIZE ){
    std::set<unsigned> set_left = set_branch;
    while( set_cand.size() < options.STRONG_BRANCHING_MAXSIZE ){
      std::set<unsigned> set_top;
      double smax = -INF;
      for( unsigned const ip : set_left ){
        auto its = pNode->scores().find( ip );
        if( its == pNode->scores().end() || its->second < smax ) continue;
        if( its->second > smax ){ smax = its->second; set_top.clear(); }
        set_top.insert( ip );
      }
      unsigned const ip = _range_branching( pNode, set_top.empty()? set_left: set_top ).first;
      set_cand.insert( ip );
      set_left.erase( ip );
    }
  }
  else
    set_cand = set_branch;

  // Bound both children of every candidate variable; the partition, with the local incumbent which
  // a child may improve, is kept for the children of the variable selected
  struct Candidate{ unsigned var; double score; std::pair<T,T> partition; double fCHILD[2]; };
  std::vector<Candidate> candidates;
  candidates.reserve( set_cand.size() );
  for( auto it = set_cand.begin(); it != set_cand.end(); ++it ){
    Candidate cand{ *it, -INF, _partition_variable_domain( pNode, *it, x_local ), { 0., 0. } };
    if( !_probe_variable( pNode, pSubnode.get(), *it, cand.partition, fNODE, cand.fCHILD, f_local, x_local, wctx, os ) ){
      probe.abort = true;
      return std::make_pair( _np, -INF );
    }
    // the weighted score of the bounds of the children ranks the variables as that of their gains,
    // the tolerances applying relative to the bounds
    cand.score = ( options.STRONG_BRANCHING_SCORE == Options::PRODUCT?
                   _score_gains( cand.fCHILD[0] - fNODE, cand.fCHILD[1] - fNODE ):
                   _score_gains( cand.fCHILD[0], cand.fCHILD[1] ) );
    candidates.push_back( cand );
  }
#ifdef CANON__SBBSLV_SHOW_STRONGBRANCHING
  std::cout << "*** SCORES";
  for( auto const& cand : candidates )
    std::cout << "   " << cand.var << ": " << cand.score
              << " (" << cand.fCHILD[0] << "," << cand.fCHILD[1] << ")";
  std::cout << std::endl;
#endif

  // The variables whose score is within tolerance of the best one are left to the range criterion
  double fBEST = -INF;
  for( auto const& cand : candidates )
    if( cand.score > fBEST ) fBEST = cand.score;
  double const fTOL = std::max( options.STRONG_BRANCHING_ABSTOL,
                                options.STRONG_BRANCHING_RELTOL * std::fabs( fBEST ) );
  std::set<unsigned> set_best;
  for( auto const& cand : candidates )
    if( !( cand.score < fBEST - fTOL ) ) set_best.insert( cand.var ); // a score that is not a number is kept
  std::pair<unsigned, double> branchsel = _range_branching( pNode, set_best );
  for( auto const& cand : candidates ){
    if( cand.var != branchsel.first ) continue;
    branchsel.second   = cand.score;
    probe.valid        = true;
    probe.partition    = cand.partition;
    probe.fCHILD[0]    = cand.fCHILD[0];
    probe.fCHILD[1]    = cand.fCHILD[1];
    break;
  }
  return branchsel;
}

template <typename T>
inline std::pair<unsigned, double>
SBBSLV<T>::_reliability_branching
( SBBNode<T>*pNode, const std::set<unsigned>&set_branch,
  double& f_local, std::vector<double>& x_local, ProbeResult& probe,
  WorkerContextBase* wctx, std::ostream& os )
{
  double const fNODE = ( _pb==MIN? pNode->fLB(): -pNode->fUB() );
  unsigned const ETA = options.PSEUDOCOST_RELIABILITY;

  // Predicted gains of the candidates, from their pseudocosts or, in a direction without
  // observation, from the mean pseudocost of the variables observed in that direction (1 if none)
  struct Candidate{
    unsigned var; std::pair<T,T> partition; double delta[2]; double gain[2]; bool reliable;
    bool probed; double fCHILD[2]; double score; double vscore; };
  std::vector<Candidate> candidates;
  candidates.reserve( set_branch.size() );
  {
    std::lock_guard<std::mutex> lock( _pc_mtx );
    double avg[2] = { 0., 0. }; unsigned navg[2] = { 0, 0 };
    for( auto const& pc : _pscost )
      for( unsigned side=0; side<2; side++ )
        if( pc.count[side] ){ avg[side] += pc.sum[side] / pc.count[side]; navg[side]++; }
    for( unsigned side=0; side<2; side++ ) avg[side] = navg[side]? avg[side] / navg[side]: 1.;
    for( unsigned const ip : set_branch ){
      Candidate cand{ ip, _partition_variable_domain( pNode, ip, x_local ), { 0., 0. }, { 0., 0. }, true,
                      false, { 0., 0. }, -INF, -INF };
      for( unsigned side=0; side<2; side++ ){
        cand.delta[side] = _pscost_delta( ip, pNode->P(ip), side? cand.partition.second: cand.partition.first );
        Pseudocost const& pc = _pscost[ip];
        double const psi = pc.count[side]? pc.sum[side] / pc.count[side]: avg[side];
        cand.gain[side]  = psi * cand.delta[side];
        if( pc.count[side] < ETA ) cand.reliable = false;
      }
      auto its = pNode->scores().find( ip );
      if( its != pNode->scores().end() ) cand.vscore = its->second;
      candidates.push_back( cand );
    }
  }
  for( auto& cand : candidates ) cand.score = _score_gains( cand.gain[0], cand.gain[1] );

  // Unreliable candidates bounded by strong branching, by decreasing score of the node (violation),
  // then by decreasing predicted score, at most STRONG_BRANCHING_MAXSIZE of them, until
  // STRONG_BRANCHING_LOOKAHEAD in a row do not improve the best score
  std::vector<size_t> order;
  for( size_t k=0; k<candidates.size(); k++ )
    if( !candidates[k].reliable ) order.push_back( k );
  std::stable_sort( order.begin(), order.end(), [&]( size_t const a, size_t const b ){
    if( candidates[a].vscore != candidates[b].vscore ) return candidates[a].vscore > candidates[b].vscore;
    return candidates[a].score > candidates[b].score; } );
  double fBEST = -INF;
  for( auto const& cand : candidates )
    if( cand.reliable && cand.score > fBEST ) fBEST = cand.score;
  std::unique_ptr<SBBNode<T>> pSubnode;
  unsigned nprobed = 0, nlook = 0;
  for( size_t const k : order ){
    if( options.STRONG_BRANCHING_MAXSIZE && nprobed >= options.STRONG_BRANCHING_MAXSIZE ) break;
    if( options.STRONG_BRANCHING_LOOKAHEAD && nlook >= options.STRONG_BRANCHING_LOOKAHEAD ) break;
    if( !pSubnode ){
      pSubnode.reset( new SBBNode<T>( this, pNode->P(), fNODE, pNode->index(), pNode->depth()+1,
        pNode->iter(), LEFT, std::make_pair(0,pNode->P(0)), pNode->depend(), pNode->data() ) );
      pSubnode->strongbranch() = true;
    }
    Candidate& cand = candidates[k];
    if( !_probe_variable( pNode, pSubnode.get(), cand.var, cand.partition, fNODE, cand.fCHILD, f_local, x_local, wctx, os ) ){
      probe.abort = true;
      return std::make_pair( _np, -INF );
    }
    cand.probed = true;
    cand.score  = _score_gains( cand.fCHILD[0] - fNODE, cand.fCHILD[1] - fNODE );
    ++nprobed;
    double const fTOL = std::max( options.STRONG_BRANCHING_ABSTOL, options.STRONG_BRANCHING_RELTOL * std::fabs( fBEST ) );
    if( cand.score > fBEST + fTOL || !std::isfinite( fBEST ) ){ fBEST = std::max( fBEST, cand.score ); nlook = 0; }
    else ++nlook;
  }

  // The variables whose score is within tolerance of the best one are left to the range criterion
  fBEST = -INF;
  for( auto const& cand : candidates )
    if( cand.score > fBEST ) fBEST = cand.score;
  double const fTOL = std::max( options.STRONG_BRANCHING_ABSTOL,
                                options.STRONG_BRANCHING_RELTOL * std::fabs( fBEST ) );
  std::set<unsigned> set_best;
  for( auto const& cand : candidates )
    if( !( cand.score < fBEST - fTOL ) ) set_best.insert( cand.var );
  std::pair<unsigned, double> branchsel = _range_branching( pNode, set_best );
  for( auto const& cand : candidates ){
    if( cand.var != branchsel.first ) continue;
    branchsel.second = cand.score;
    if( !cand.probed ) break;
    probe.valid      = true;
    probe.partition  = cand.partition;
    probe.fCHILD[0]  = cand.fCHILD[0];
    probe.fCHILD[1]  = cand.fCHILD[1];
    break;
  }
  return branchsel;
}

template <typename T>
inline typename SBBSLV<T>::NODESTAT
SBBSLV<T>::_preprocess
( SBBNode<T>*pNode, WorkerContextBase* wctx, std::ostream& os )
{
  switch( _pb==MIN?
          pNode->preprocess( pNode->_LB_var, pNode->_LB_obj, _f_inc, wctx, os ):
          pNode->preprocess( pNode->_UB_var, pNode->_UB_obj, _f_inc, wctx, os ) ){
  case INFEASIBLE:
    return FATHOM;
  case NORMAL: case FAILURE: default:
    return NOTUPDATED;
  }
}

template <typename T>
inline typename SBBSLV<T>::NODESTAT
SBBSLV<T>::_postprocess
( SBBNode<T>*pNode, WorkerContextBase* wctx, std::ostream& os )
{
  if( _fathom_by_dominance( pNode ) ) return FATHOM;
  
  switch( _pb==MIN?
          pNode->postprocess( pNode->_LB_var, pNode->_LB_obj, _f_inc, wctx, os ):
          pNode->postprocess( pNode->_UB_var, pNode->_UB_obj, _f_inc, wctx, os ) ){
  case INFEASIBLE:
    return FATHOM;
  case NORMAL: case FAILURE:
    return NOTUPDATED;
  case FATAL: default:
    return ABORT;
  }
}

template <typename T>
inline void
SBBSLV<T>::_update_tree
()
{
  // try and reduce all nodes in B&B tree
  for( it_Nodes it = _Nodes.begin(); it != _Nodes.end(); ){
    if( _fathom_by_dominance( *it ) ){
      delete *it;
      it = _Nodes.erase( it );
    }
    else ++it;
  }
  return;
}

template <typename T>
inline typename SBBSLV<T>::NODESTAT
SBBSLV<T>::_postprocess_tree
( WorkerContextBase* wctx, std::ostream& os )
{
  if( !options.TREE_UPDATE ) return NOTUPDATED;

  // try and reduce all nodes in B&B tree
  for( it_Nodes it = _Nodes.begin(); it != _Nodes.end(); ){
    typename SBBSLV<T>::NODESTAT POST_stat = _postprocess( *it, wctx, os );
    if( POST_stat == ABORT ) return ABORT;
    else if( POST_stat == FATHOM ){
      delete *it;
      it = _Nodes.erase( it );
    }
    else ++it;
  }
  return UPDATED;
}

template <typename T>
inline void
SBBSLV<T>::_branching_variable_set
( SBBNode<T> const* pNode, std::set<unsigned>& branch_set )
const
{
  branch_set.clear();
  typename Options::SELECTION psel = options.BRANCHING_USERFUNCTION;
  std::set<unsigned> ssel;
  if( psel ) ssel = psel( pNode );
  
  for( unsigned ip=0; ip<_np; ip++ ){
    // Allow branching on var #ip if part of the user selection (if any)
    if( psel && ssel.find(ip) == ssel.end() ) continue;

    // Allow branching on var #ip if not excluded (_exclude_vars)
    // or not a dependent in current node (_pNode->depend())
    if( _exclude_vars.find(ip) != _exclude_vars.end()
     || pNode->depend().find(ip) != pNode->depend().end() )
      continue;

    // Allow branching on var #ip if its range can still be split
    if( !_splittable( pNode, ip ) ) continue;

    // Add variable index to branching set
    branch_set.insert( ip );
  }

  // Preselect variables based on scores
  _branching_score_subset( pNode, branch_set );
}

template <typename T>
inline void
SBBSLV<T>::_branching_score_subset
( SBBNode<T> const* pNode, std::set<unsigned>& branch_set )
const
{
  if( !options.SCORE_BRANCHING_USE || pNode->scores().empty() ) return;

  // Create map of scores
  struct lt_scores{
    bool operator()
      ( const std::pair<unsigned,double>&el1, const std::pair<unsigned,double>el2 )
      const
      { return el1.second < el2.second; }
  };
  std::multiset< std::pair<unsigned,double>, lt_scores > allscores;
  for( auto it = branch_set.begin(); it != branch_set.end(); ++it ){
    auto its = pNode->scores().find( *it );
    if( its == pNode->scores().end() ) continue;
    allscores.insert( *its );
#ifdef CANON__SBBSLV_DEBUG_SCOREBRANCHING
    std::cout << "Score variable #" << its->first << ": " << its->second << std::endl;
    //{ int dum; std::cout << "PAUSED"; std::cin >> dum; }
#endif
  }

  if( allscores.empty() ) return;

  // Keep the candidates whose score is within tolerance of the best one, and no more of them than
  // the maximal size; the variables without score are kept
  double const best = allscores.rbegin()->second;
  double const threshold = best - std::fabs( best ) * options.SCORE_BRANCHING_RELTOL
                         - options.SCORE_BRANCHING_ABSTOL;
  size_t nkept = allscores.size();
  for( auto it=allscores.begin(); it!=allscores.end(); ++it, --nkept ){
    if( !( it->second < threshold )
     && ( !options.SCORE_BRANCHING_MAXSIZE
       || nkept <= options.SCORE_BRANCHING_MAXSIZE ) ) break;
    branch_set.erase( it->first );
  }
#ifdef CANON__SBBSLV_SHOW_SCOREBRANCHING
  std::cout << "Branching variable score subset: {";
  for( auto it = branch_set.begin(); it != branch_set.end(); ++it )
    std::cout << " " << *it << " ";
  std:: cout << "}\n";
  { int dum; std::cout << "PAUSED"; std::cin >> dum; }
#endif
}

template <typename T>
inline std::pair<unsigned, double>
SBBSLV<T>::_select_branching_variable
( SBBNode<T>* pNode, const std::set<unsigned>& branch_set,
  double& f_local, std::vector<double>& x_local, ProbeResult& probe,
  WorkerContextBase* wctx, std::ostream& os )
{
  // Reliability branching at every node, if selected
  if( options.PSEUDOCOST_RELIABILITY > 0 && branch_set.size() > 1 )
    return _reliability_branching( pNode, branch_set, f_local, x_local, probe, wctx, os );

  // Strong branching strategy, in both serial and parallel modes
  if( options.STRONG_BRANCHING_MAXDEPTH > 0
   && pNode->depth() < options.STRONG_BRANCHING_MAXDEPTH
   && branch_set.size() > 1 )
    return _strong_branching( pNode, branch_set, f_local, x_local, probe, wctx, os );

  return _range_branching( pNode, branch_set );
}

template <typename T>
inline std::pair<unsigned, double>
SBBSLV<T>::_range_branching
( SBBNode<T> const* pNode, const std::set<unsigned>& branch_set )
const
{
  std::pair<unsigned, double> branchsel( _np, -1. ); // <- Can be any negative number
  switch( options.BRANCHING_VARIABLE_CRITERION ){

   // Branching based on relative range diameter
   case Options::RGREL:
    for( auto it = branch_set.begin(); it != branch_set.end(); ++it ){
      double score = Op<T>::diam( pNode->P(*it) ) / Op<T>::diam( _P_root[*it] );
      if( score > branchsel.second ) branchsel = std::make_pair( *it, score );
    }
    break;

   // Branching based on absolute range diameter
   case Options::RGABS:
    for( auto it = branch_set.begin(); it != branch_set.end(); ++it ){
      double score = Op<T>::diam( pNode->P(*it) );
      if( score > branchsel.second ) branchsel = std::make_pair( *it, score );
    }
    break;
  }

  return branchsel;
}

template <typename T>
inline std::pair<const T, const T>
SBBSLV<T>::_partition_variable_domain
( SBBNode<T>* pNode, unsigned const var_branch, const std::vector<double>& p_inc )
const
{
  std::pair<T,T> partition;

  switch( options.BRANCHING_STRATEGY ){
  case Options::OMEGA:
    if( !p_inc.empty()
     && !pNode->at_bound(p_inc[var_branch], var_branch, options.BRANCHING_BOUND_THRESHOLD) ){
      partition.first = mc::Op<T>::l(pNode->P(var_branch)) + Op<T>::zeroone()
        *( p_inc[var_branch] - mc::Op<T>::l(pNode->P(var_branch)) );
      partition.second = mc::Op<T>::u(pNode->P(var_branch)) + Op<T>::zeroone()
        *( p_inc[var_branch] - mc::Op<T>::u(pNode->P(var_branch)) );
      break;
    }
    if( _pb == MIN && pNode->fLB() > -INF
     && !pNode->at_bound(pNode->pLB(var_branch), var_branch, options.BRANCHING_BOUND_THRESHOLD) ){
      partition.first = mc::Op<T>::l(pNode->P(var_branch)) + Op<T>::zeroone()
        *( pNode->pLB(var_branch) - mc::Op<T>::l(pNode->P(var_branch)) );
      partition.second = mc::Op<T>::u(pNode->P(var_branch)) + Op<T>::zeroone()
        *( pNode->pLB(var_branch) - mc::Op<T>::u(pNode->P(var_branch)) );
      break;
    }
    else if( _pb == MAX && pNode->fUB() < INF
     && !pNode->at_bound(pNode->pUB(var_branch), var_branch, options.BRANCHING_BOUND_THRESHOLD) ){
      partition.first = mc::Op<T>::l(pNode->P(var_branch)) + Op<T>::zeroone()
        *( pNode->pUB(var_branch) - mc::Op<T>::l(pNode->P(var_branch)) );
      partition.second = mc::Op<T>::u(pNode->P(var_branch)) + Op<T>::zeroone()
        *( pNode->pUB(var_branch) - mc::Op<T>::u(pNode->P(var_branch)) );
      break;
    }

  case Options::MIDPOINT: default:
    partition.first = mc::Op<T>::l(pNode->P(var_branch)) + Op<T>::zeroone()
      *Op<T>::diam(pNode->P(var_branch))/2.;
    partition.second = mc::Op<T>::u(pNode->P(var_branch)) - Op<T>::zeroone()
      *Op<T>::diam(pNode->P(var_branch))/2.;
    break;
  }

  // Ensure integer variables are not duplicated in subpartition
  if( _P_type[var_branch] ){
    // shift bisection point if integer
    if( Op<T>::u(partition.first) == std::round( Op<T>::u(partition.first) ) ){
      partition.first  = Op<T>::min( partition.first,  Op<T>::u(partition.first)-options.BACKOFF_BRANCHING_INTEGER );
      partition.second = Op<T>::hull( partition.second, Op<T>::l(partition.second)-options.BACKOFF_BRANCHING_INTEGER );
    }
    if( Op<T>::l( partition.first ) > std::floor( Op<T>::u(partition.first) )
     || std::ceil( Op<T>::l( partition.second ) ) > Op<T>::u(partition.second) )
      throw Exceptions( Exceptions::BRANCH );
    double const TOL = 1e3*DBL_EPSILON;
    partition.first  = T( Op<T>::l( partition.first ), std::floor( Op<T>::u(partition.first) ) + TOL );
    partition.second = T( std::ceil( Op<T>::l( partition.second ) ) - TOL, Op<T>::u(partition.second) );
  }

  return partition;
}

template <typename T>
inline typename SBBSLV<T>::NodeResult
SBBSLV<T>::_process_node
( SBBNode<T>* pNode,
  double& f_local, std::vector<double>& x_local,
  WorkerContextBase* wctx,
  DisplayRecord const& disp_init,
  unsigned const dispatch_index )
{
  NodeResult res;
  res.disp           = disp_init;      // carry pre-filled index/stack/primal/dual
  res.dispatch_index = dispatch_index; // needed for stats.node_inc in parallel path
  std::ostringstream los;  // local stream; worker threads must not share os

  // Preprocessing
  try{
    switch( _pb==MIN?
            pNode->preprocess( pNode->_LB_var, pNode->_LB_obj, f_local, wctx, los ):
            pNode->preprocess( pNode->_UB_var, pNode->_UB_obj, f_local, wctx, los ) ){
    case INFEASIBLE:
      _display_record_bound( res.disp, true,  std::string("SKIPPED") );
      _display_record_bound( res.disp, false, std::string("SKIPPED") );
      res.stat         = FATHOM;
      res.action       = "FATHOM";
      res.disp.action  = res.action;
      return res;
    case FATAL:
      _display_record_bound( res.disp, true,  std::string("SKIPPED") );
      _display_record_bound( res.disp, false, std::string("SKIPPED") );
      res.stat         = ABORT;
      res.abort        = true;
      res.action       = "ABORT";
      res.disp.action  = res.action;
      return res;
    case NORMAL: case FAILURE: default:
      break;
    }
  }
  catch( ... ){
    _display_record_bound( res.disp, true,  std::string("SKIPPED") );
    _display_record_bound( res.disp, false, std::string("SKIPPED") );
    res.stat        = ABORT;
    res.abort       = true;
    res.action      = "ABORT";
    res.disp.action = res.action;
    return res;
  }

  // Relaxation
  try{
    NODESTAT REL_stat;
    switch( _pb ){
    case MIN:
      REL_stat = _lower_bound( pNode, true, false, f_local, x_local, wctx, los, &res.disp ); break;
    case MAX: default:
      REL_stat = _upper_bound( pNode, true, false, f_local, x_local, wctx, los, &res.disp ); break;
    }
    // Pseudocost observation of a child, unless strong branching recorded it
    if( pNode->depth() && pNode->pscost_record() && pNode->relax_status() == NORMAL )
      _record_pscost( pNode->parent().first, pNode->type() == RIGHT? 1: 0, pNode->pscost_parent(),
                      _pb==MIN? pNode->fLB(): -pNode->fUB(), pNode->pscost_delta() );
    switch( REL_stat ){
    case FATHOM:
      _display_record_bound( res.disp, false, std::string("SKIPPED") );
      res.stat        = FATHOM;
      res.action      = "FATHOM";
      res.disp.action = res.action;
      return res;
    case ABORT:
      _display_record_bound( res.disp, false, std::string("SKIPPED") );
      res.stat        = ABORT;
      res.abort       = true;
      res.action      = "ABORT";
      res.disp.action = res.action;
      return res;
    case UPDATED:
      // f_local/x_local updated inside _lower_bound/_upper_bound — track as candidate
      res.incumbent_candidate = true;
      res.f_candidate         = f_local;
      res.x_candidate         = x_local;
      break;
    default:
      break;
    }
  }
  catch( ... ){
    _display_record_bound( res.disp, false, std::string("SKIPPED") );
    res.stat        = ABORT;
    res.abort       = true;
    res.action      = "ABORT";
    res.disp.action = res.action;
    return res;
  }

  // Tightening
  try{
    NODESTAT ORI_stat;
    switch( _pb ){
    case MIN:
      ORI_stat = _upper_bound( pNode, false, false, f_local, x_local, wctx, los, &res.disp ); break;
    case MAX: default:
      ORI_stat = _lower_bound( pNode, false, false, f_local, x_local, wctx, los, &res.disp ); break;
    }
    switch( ORI_stat ){
    case FATHOM:
      res.stat        = FATHOM;
      res.action      = "FATHOM";
      res.disp.action = res.action;
      return res;
    case ABORT:
      res.stat        = ABORT;
      res.abort       = true;
      res.action      = "ABORT";
      res.disp.action = res.action;
      return res;
    case UPDATED:
      res.incumbent_candidate = true;
      res.f_candidate         = f_local;
      res.x_candidate         = x_local;
      break;
    default:
      break;
    }
  }
  catch( ... ){
    res.stat        = ABORT;
    res.abort       = true;
    res.action      = "ABORT";
    res.disp.action = res.action;
    return res;
  }

  // Postprocessing
  if( _fathom_by_dominance( pNode, f_local ) ){
    res.stat        = FATHOM;
    res.action      = "FATHOM";
    res.disp.action = res.action;
    return res;
  }

  try{
    switch( _pb==MIN?
            pNode->postprocess( pNode->_LB_var, pNode->_LB_obj, f_local, wctx, los ):
            pNode->postprocess( pNode->_UB_var, pNode->_UB_obj, f_local, wctx, los ) ){
    case INFEASIBLE:
      res.stat        = FATHOM;
      res.action      = "FATHOM";
      res.disp.action = res.action;
      return res;
    case FATAL:
      res.stat        = ABORT;
      res.abort       = true;
      res.action      = "ABORT";
      res.disp.action = res.action;
      return res;
    case NORMAL: case FAILURE: default:
      break;
    }
  }
  catch( ... ){
    res.stat        = ABORT;
    res.abort       = true;
    res.action      = "ABORT";
    res.disp.action = res.action;
    return res;
  }

  // Branching on a variable that can still be split; if none, the node is left unresolved, with its
  // bound kept for the final bound
  try{
    std::set<unsigned> branch_set;
    _branching_variable_set( pNode, branch_set );
    if( branch_set.empty() ){
      _record_unresolved( _node_bound( pNode ) );
      res.stat        = FATHOM;
      res.action      = "UNRESOLVED";
      res.disp.action = res.action;
      return res;
    }

    // Strong branching may improve the local incumbent, and abort
    ProbeResult probe;
    double const f_before = f_local;
    res.branch_var = _select_branching_variable( pNode, branch_set, f_local, x_local, probe, wctx, los ).first;
    if( _better( f_local, f_before ) ){
      res.incumbent_candidate = true;
      res.f_candidate         = f_local;
      res.x_candidate         = x_local;
    }
    if( probe.abort || res.branch_var >= _np ){
      res.stat        = ABORT;
      res.abort       = true;
      res.action      = "ABORT";
      res.disp.action = res.action;
      return res;
    }

    // A child inherits the bound of the node, or its own bound from strong branching if stronger;
    // a child that strong branching proved infeasible or dominated is not created
    std::pair<T, T> const partition = ( probe.valid? probe.partition:
      std::pair<T, T>( _partition_variable_domain( pNode, res.branch_var, x_local ) ) );
    double const fNODE = ( _pb==MIN? pNode->fLB(): -pNode->fUB() );
    std::vector<T> Ptmp = pNode->P();
    for( unsigned side=0; side<2; side++ ){
      double const strength = ( probe.valid? std::max( fNODE, probe.fCHILD[side] ): fNODE );
      if( probe.valid && strength >= INF ) continue;
      Ptmp[res.branch_var] = ( side? partition.second: partition.first );
      std::unique_ptr<SBBNode<T>> child( new SBBNode<T>( this, Ptmp, strength, ++_next_node_count,
        pNode->depth()+1, res.dispatch_index, ( side? RIGHT: LEFT ), std::make_pair(res.branch_var,
        pNode->P(res.branch_var)), pNode->depend(), pNode->data() ) );
      // the bound gain of the child is recorded in the pseudocosts after its relaxation, unless
      // strong branching recorded it already
      child->pscost_parent() = fNODE;
      child->pscost_delta()  = _pscost_delta( res.branch_var, pNode->P(res.branch_var), Ptmp[res.branch_var] );
      child->pscost_record() = !probe.valid;
      if( probe.valid && _fathom_by_dominance( child.get(), f_local ) ) continue;
      res.children.push_back( child.release() );
    }

    res.branched        = true;
    res.stat            = UPDATED;
    std::ostringstream omsg;
    omsg << "BRANCH" << res.branch_var;
    res.action          = omsg.str();
    res.disp.action     = res.action;
  }
  catch( ... ){
    res.stat        = ABORT;
    res.abort       = true;
    res.action      = "ABORT";
    res.disp.action = res.action;
    return res;
  }

  return res;
}

template <typename T>
inline void
SBBSLV<T>::_worker_parallel
( WorkerContextBase* wctx, std::ostream& os )
{
  for( ;; ){
    SBBNode<T>* pNode = 0;
    unsigned dispatch_index = 0;
    IncumbentSnapshot inc;
    DisplayRecord disp;

    {
      std::unique_lock<std::mutex> lock( _par.mtx );
      _par.cv.wait( lock, [this]{
        return _par.stop || !_Nodes.empty() || !_par.active_workers;
      } );

      if( _par.stop ) return;

      if( _Nodes.empty() ){
        if( !_par.active_workers ){
          _par.stop = true;
          _par.cv.notify_all();
        }
        return;
      }

      if( options.MAX_NODES && _next_dispatch.load() >= options.MAX_NODES ){
        _par.stop = true;
        _par.cv.notify_all();
        return;
      }

      if( stats.to_time( stats.walltime( _tstart ) ) > options.MAX_WALLTIME ){
        _par.stop = true;
        _par.cv.notify_all();
        return;
      }

      // Nodes open: those in the stack, this one included, and those being processed by the other threads,
      // whose children are not yet in the stack
      const unsigned stack_size = (unsigned)_Nodes.size() + _par.active_workers;
      pNode = *_Nodes.begin();
      _Nodes.erase( _Nodes.begin() );
      ++_par.active_workers;

      inc.f = _f_inc;
      inc.x_ptr = _p_inc;
      inc.version = _par.incumbent_version;
      dispatch_index = ++_next_dispatch;
      _display_record_init( disp, dispatch_index, stack_size, inc.f,
        ( _pb==MIN? pNode->strength(): -pNode->strength() ), pNode->iter() );
    }

    NodeResult res;

    if( options.PARALLEL_LAZY_PRUNE && _fathom_by_dominance( pNode, inc.f ) ){
      res.disp = disp;
      res.dispatch_index = dispatch_index;
      _display_record_bound( res.disp, true,  std::string("SKIPPED") );
      _display_record_bound( res.disp, false, std::string("SKIPPED") );
      res.stat        = FATHOM;
      res.action      = "FATHOM";
      res.disp.action = res.action;
    }
    else{
      double f_local = inc.f;
      auto   x_local = inc.x_ptr? *inc.x_ptr: std::vector<double>();
      res = _process_node( pNode, f_local, x_local, wctx, disp, dispatch_index );
    }

    {
      std::unique_lock<std::mutex> lock( _par.mtx );
      --_par.active_workers;

      // (the bounding times are accounted in _lower_bound and _upper_bound, under _rec_mtx)
      bool incumbent_accepted = false;
      if( res.incumbent_candidate && _better( res.f_candidate, _f_inc ) ){
        _f_inc = res.f_candidate;
        _p_inc = std::make_shared<std::vector<double>>( std::move(res.x_candidate) );
        stats.node_inc = res.dispatch_index;
        ++_par.incumbent_version;
        incumbent_accepted = true;
      }

      unsigned n_inserted = 0;
      for( auto child : res.children ){
        if( options.PARALLEL_LAZY_PRUNE && _fathom_by_dominance( child, _f_inc ) )
          delete child;
        else{
          _Nodes.insert( child );
          ++n_inserted;
        }
      }

      // Nodes open, as in the display: those in the stack and those being processed by the other threads
      unsigned const nopen = (unsigned)_Nodes.size() + _par.active_workers;
      if( nopen > stats.node_max ) stats.node_max = nopen;

      // A node whose processing aborted is kept open: the search is incomplete
      if( res.abort ){ _aborted = true; _Nodes.insert( pNode ); }
      else delete pNode;

      if( res.abort ) _par.stop = true;
      if( _Nodes.empty() && !_par.active_workers ) _par.stop = true;

      // Wake exactly one thread per newly available node to avoid thundering herd.
      // When stopping, notify_all() is required so every waiting thread sees _par.stop.
      if( _par.stop )
        _par.cv.notify_all();
      else
        for( unsigned i=0; i<n_inserted; ++i )
          _par.cv.notify_one();

      // Always print root node and any iteration where the incumbent improved.
      bool const force_emit = ( dispatch_index == 1 ) || incumbent_accepted;
      _display_record_emit( res.disp, os, force_emit );
    }
  }
}

template <typename T>
inline typename SBBSLV<T>::STATUS
SBBSLV<T>::_solve_parallel
( BASE_OPT::t_OBJ const pb, unsigned const np, T const* P, double const* p0, double const* f0,
  unsigned const* ptyp, std::set<unsigned> const& exclude, std::ostream& os )
{
  if( !_variables( np, P, ptyp, exclude ) ) return INFEASIBLE;
  _pb = pb;
  _restart( p0, f0 );

  _display_init();
  _display( os );

  _next_node_count.store( 1 );
  _Nodes.insert( new SBBNode<T>( this, _P_root, p0, 1, 0 ) );

  std::vector< std::unique_ptr<WorkerContextBase> > contexts;
  std::vector<std::thread> workers;
  const unsigned nthreads = options.MAX_THREADS? options.MAX_THREADS: 1;
  contexts.reserve( nthreads );
  workers.reserve( nthreads );
  for( unsigned ithread=0; ithread<nthreads; ++ithread )
    contexts.push_back( make_worker_context() );
  for( unsigned ithread=0; ithread<nthreads; ++ithread )
    workers.push_back( std::thread( &SBBSLV<T>::_worker_parallel, this, contexts[ithread].get(), std::ref(os) ) );
  for( auto& worker: workers ) worker.join();

  _node_index = _next_dispatch.load();
  stats.node_tot = _node_index;
  stats.walltime_all = stats.walltime( _tstart );
  _display_last( os );
  _status = _final_status();
  _display_final( stats.walltime_all );
  _display( os );
  return _status;
}

template <typename T>
inline void
SBBSLV<T>::_display_tree
( std::ostream& os )
{
  if( options.DISPLAY_LEVEL <= 2 ) return;

  // Show current node
  if( options.DISPLAY_LEVEL == 3 ){
    os << *(*_Nodes.begin());
    return;
  }

  // Show all nodes in stack
  it_Nodes it = _Nodes.begin();
  for( unsigned id=1; it != _Nodes.end(); ++it, id++ ){
    os << "Node " << id << ":" << std::scientific << std::setprecision(_DPREC)
       << std::setw(_DPREC+8) << (*it)->strength() << *(*it);
  }
  return;
}

template <typename T>
inline void
SBBSLV<T>::_display_record_init
( DisplayRecord& disp, const unsigned index, const unsigned stack,
  double const& primal, double const& dual, const unsigned parent )
const
{
  disp.enabled = ( options.DISPLAY_LEVEL > 1 );
  disp.index = index;
  disp.stack = stack;
  disp.primal = primal;
  disp.dual = dual;
  disp.parent = parent;
  disp.first = DisplayField();
  disp.second = DisplayField();
  disp.action.clear();
}

template <typename T>
inline void
SBBSLV<T>::_display_record_bound
( DisplayRecord& disp, const bool first, double const& dval )
const
{
  DisplayField& fld = ( first? disp.first: disp.second );
  fld.is_set = true;
  fld.is_numeric = true;
  fld.dval = dval;
  fld.sval.clear();
}

template <typename T>
inline void
SBBSLV<T>::_display_record_bound
( DisplayRecord& disp, bool const first, std::string const& sval )
const
{
  DisplayField& fld = ( first? disp.first: disp.second );
  fld.is_set = true;
  fld.is_numeric = false;
  fld.sval = sval;
}

template <typename T>
inline void
SBBSLV<T>::_display_record_emit
( DisplayRecord const& disp, std::ostream& os, bool force )
{
  if( !disp.enabled || options.DISPLAY_LEVEL <= 1 ) return;

  // Format the line into a thread-local buffer — no lock needed for formatting.
  std::ostringstream line;
  line << std::right
       << std::setw(_IPREC) << disp.index
       << std::setw(_IPREC) << disp.stack
       << std::scientific << std::setprecision(_DPREC)
       << std::setw(_DPREC+8) << disp.primal
       << std::setw(_DPREC+8) << disp.dual
       << std::right << std::setw(_IPREC) << disp.parent;
  if( disp.first.is_set ){
    if( disp.first.is_numeric )
      line << std::scientific << std::setprecision(_DPREC) << std::setw(_DPREC+8) << disp.first.dval;
    else
      line << std::right << std::setw(_DPREC+8) << disp.first.sval;
  }
  else line << std::right << std::setw(_DPREC+8) << " ";
  if( disp.second.is_set ){
    if( disp.second.is_numeric )
      line << std::scientific << std::setprecision(_DPREC) << std::setw(_DPREC+8) << disp.second.dval;
    else
      line << std::right << std::setw(_DPREC+8) << disp.second.sval;
  }
  else line << std::right << std::setw(_DPREC+8) << " ";
  line << std::right << std::setw(_DPREC+8) << disp.action;

  // Lock only for the interval check, walltime stamp, and the single write.
  std::lock_guard<std::mutex> lock( _disp_mtx );
  if( !force && options.DISPLAY_INTERVAL > 0. ){
    auto const tnow = stats.now();
    auto const dt   = std::chrono::duration_cast<std::chrono::microseconds>( tnow - _tlastdisp );
    if( stats.to_time( dt ) < options.DISPLAY_INTERVAL ) return;
    _tlastdisp = tnow;
  }
  line << std::right << std::fixed << std::setprecision(2) << std::setw(9)
       << stats.to_time( stats.walltime( _tstart ) ) << "s";
  os << line.str() << std::endl;
}

template <typename T>
inline void
SBBSLV<T>::_display_init
()
{
  _odisp.str("");
  if( options.DISPLAY_LEVEL <= 1 ) return;
  _odisp << std::endl << std::right
  	 << "#" << std::setw(_IPREC-1) << "INDEX"
  	 << std::setw(_IPREC) << "STACK"
  	 << std::setw(_DPREC+8) << "PRIMAL   "
  	 << std::setw(_DPREC+8) << "DUAL   "
  	 << std::setw(_IPREC) << "PARENT"
  	 << std::setw(_DPREC+8) << ( _pb==MIN? "LBD   ": "UBD   " )
  	 << std::setw(_DPREC+8) << ( _pb==MIN? "UBD   ": "LBD   " )
  	 << std::setw(_DPREC+8) << "ACTION"
  	 << std::setw(10) << "WALLTIME";
}

template <typename T>
inline void
SBBSLV<T>::_display_add
( double const& dval )
{
  if( options.DISPLAY_LEVEL <= 1 ) return;
  _odisp << std::right << std::scientific << std::setprecision(_DPREC)
         << std::setw(_DPREC+8) << dval;
}

template <typename T>
inline void
SBBSLV<T>::_display_add
( unsigned const ival )
{
  if( options.DISPLAY_LEVEL <= 1 ) return;
  _odisp << std::right << std::setw(_IPREC) << ival;
}

template <typename T>
inline void
SBBSLV<T>::_display_add
( std::string const& sval )
{
  if( options.DISPLAY_LEVEL <= 1 ) return;
  _odisp << std::right << std::setw(_DPREC+8) << sval;
}

template <typename T>
inline void
SBBSLV<T>::_display_time
()
{
  if( options.DISPLAY_LEVEL <= 1 ) return;
  _odisp << std::right << std::fixed << std::setprecision(2) << std::setw(9) 
         << stats.to_time( stats.walltime( _tstart ) ) << "s";
}

template <typename T>
inline void
SBBSLV<T>::_display_last
( std::ostream& os )
{
  // The nodes processed, the nodes left open -- none unless the search stopped at a limit or aborted --,
  // the incumbent value and the best bound (see get_best_bound), whatever the display interval
  DisplayRecord disp;
  _display_record_init( disp, (unsigned)stats.node_tot, (unsigned)_Nodes.size(), _f_inc, get_best_bound(), 0 );
  disp.action = "END";
  _display_record_emit( disp, os, /*force=*/true );
}

template <typename T>
inline void
SBBSLV<T>::_display_final
( std::chrono::microseconds const& walltime )
{
  if( options.DISPLAY_LEVEL <= 0 ) return;
  // Solution found within allowed time?
  if( !_interrupted() )
    _odisp << std::endl << "#  NORMAL TERMINATION: ";
  else
    _odisp << std::endl << "#  EXECUTION STOPPED: ";
  _odisp << std::fixed << std::setprecision(3) << walltime.count()*1e-6 << " SEC" << std::endl;

  // No feasible solution found
  if( !_p_inc )
    _odisp << "#  NO FEASIBLE SOLUTION FOUND" << std::endl;

  // Feasible solution found
  else{
    // Incumbent
    _odisp << "#  INCUMBENT VALUE:" << std::scientific
           << std::setprecision(_DPREC) << std::setw(_DPREC+8) << _f_inc
           << std::endl;
    _odisp << "#  INCUMBENT POINT:";
    for( unsigned ip=0, id=0; ip<_np; ip++, id++ ){
      if( id == _LDISP ){
        _odisp << std::endl << std::left << std::setw(19) << "#";
        id = 0;
      }
      _odisp << std::right << std::setw(_DPREC+8) << (*_p_inc)[ip];
    }
    _odisp << std::endl
           << "#  INCUMBENT FOUND AT NODE: " << stats.node_inc << std::endl;
  }

  _odisp << "#  TOTAL NUMBER OF NODES:   " << stats.node_tot << std::endl
         << "#  MAXIMUM NODES IN STACK:  " << stats.node_max << std::endl;
  if( _n_unres )
    _odisp << "#  UNRESOLVED NODES:        " << _n_unres << std::endl;
  if( _aborted )
    _odisp << "#  SEARCH ABORTED IN A NODE" << std::endl;
}

template <typename T>
inline void
SBBSLV<T>::_display
( std::ostream& os )
{
  if( _odisp.str() == "" ) return;
  //if( options.DISPLAY_LEVEL > 0 ){
  os << _odisp.str() << std::endl;
  //}
  _odisp.str("");
  return;
}

template <typename T>
inline void
SBBSLV<T>::_display_line
( std::ostream& os )
{
  if( _odisp.str() == "" ) return;
  if( options.DISPLAY_LEVEL <= 1 )
    { _odisp.str(""); return; }

  if( options.DISPLAY_INTERVAL > 0. ){
    auto const tnow = stats.now();
    auto const dt = std::chrono::duration_cast<std::chrono::microseconds>( tnow - _tlastdisp );
    if( stats.to_time( dt ) < options.DISPLAY_INTERVAL )
      { _odisp.str(""); return; }
    _tlastdisp = tnow;
  }

  _display_time();
  os << _odisp.str() << std::endl;
  _odisp.str("");
  return;
}

template <typename T>
inline void
SBBSLV<T>::Options::display
( std::ostream& os )
const
{
  // Display SBBSLV Options
  os << std::setw(60) << "  ABSOLUTE CONVERGENCE TOLERANCE"
     << std::scientific << std::setprecision(1)
     << STOPPING_ABSTOL << std::endl;
  os << std::setw(60) << "  RELATIVE CONVERGENCE TOLERANCE"
     << std::scientific << std::setprecision(1)
     << STOPPING_RELTOL << std::endl;
  os << std::setw(60) << "  BRANCHING STRATEGY FOR NODE PARTITIONING";
  switch( BRANCHING_STRATEGY ){
  case MIDPOINT: os << "MIDPOINT\n"; break;
  case OMEGA:    os << "OMEGA\n";    break;
  }
  os << std::setw(60) << "  BRANCHING TOLERANCE FOR VARIABLE AT BOUND"
     << std::scientific << std::setprecision(2)
     << BRANCHING_BOUND_THRESHOLD << std::endl;
  os << std::setw(60) << "  BRANCHING STRATEGY FOR VARIABLE SELECTION";
  switch( BRANCHING_VARIABLE_CRITERION ){
  case RGREL:  os << "RGREL\n";  break;
  case RGABS:  os << "RGABS\n";  break;
  }
  os << std::setw(60) << "  USE SCORE BRANCHING";
  if( !SCORE_BRANCHING_USE )
    os << "N\n";
  else{
    os << "Y\n";
    os << std::setw(60) << "  RELATIVE TOLERANCE FOR SCORE BRANCHING"
       << std::scientific << std::setprecision(1)
       << SCORE_BRANCHING_RELTOL << std::endl;
    os << std::setw(60) << "  ABSOLUTE TOLERANCE FOR SCORE BRANCHING"
       << std::scientific << std::setprecision(1)
       << SCORE_BRANCHING_ABSTOL << std::endl;
  }
  os << std::setw(60) << "  MAXIMUM DEPTH FOR STRONG BRANCHING";
  switch( STRONG_BRANCHING_MAXDEPTH ){
   case 0:  os << "-\n"; break;
   default: os << STRONG_BRANCHING_MAXDEPTH << std::endl;
            os << std::setw(60) << "  MAXIMUM CANDIDATE VARIABLES FOR STRONG BRANCHING";
            if( STRONG_BRANCHING_MAXSIZE ) os << STRONG_BRANCHING_MAXSIZE << std::endl;
            else                           os << "-\n";
            os << std::setw(60) << "  CHILDREN NODE WEIGHT FOR STRONG BRANCHING"
               << std::scientific << std::setprecision(1)
               << STRONG_BRANCHING_WEIGHT << std::endl;
            os << std::setw(60) << "  RELATIVE TOLERANCE FOR STRONG BRANCHING"
               << std::scientific << std::setprecision(1)
               << STRONG_BRANCHING_RELTOL << std::endl;
            os << std::setw(60) << "  ABSOLUTE TOLERANCE FOR STRONG BRANCHING"
               << std::scientific << std::setprecision(1)
               << STRONG_BRANCHING_ABSTOL << std::endl; break;
  }
  os << std::setw(60) << "  RELIABILITY OF THE PSEUDOCOSTS";
  switch( PSEUDOCOST_RELIABILITY ){
   case 0:  os << "-\n"; break;
   default: os << PSEUDOCOST_RELIABILITY << std::endl;
            os << std::setw(60) << "  LOOKAHEAD OF STRONG BRANCHING";
            if( STRONG_BRANCHING_LOOKAHEAD ) os << STRONG_BRANCHING_LOOKAHEAD << std::endl;
            else                             os << "-\n";
            os << std::setw(60) << "  MAXIMUM CANDIDATE VARIABLES FOR STRONG BRANCHING";
            if( STRONG_BRANCHING_MAXSIZE ) os << STRONG_BRANCHING_MAXSIZE << std::endl;
            else                           os << "-\n";
            break;
  }
  os << std::setw(60) << "  SCORE OF A BRANCHING VARIABLE"
     << ( STRONG_BRANCHING_SCORE == PRODUCT? "PRODUCT\n": "WEIGHTED\n" );
  os << std::setw(60) << "  MINIMUM RELATIVE WIDTH OF A BRANCHING VARIABLE"
     << std::scientific << std::setprecision(1)
     << BRANCHING_MIN_RELDIAM << std::endl;
  os << std::setw(60) << "  UPDATE ENTIRE TREE AFTER AN INCUMBENT IMPROVEMENT?"
     << (TREE_UPDATE?"Y\n":"N\n");
  os << std::setw(60) << "  MAXIMUM ITERATION COUNT";
  switch( MAX_NODES ){
   case 0:  os << "NO LIMIT\n"; break;
   default: os << MAX_NODES << std::endl; break;
  }
  os << std::setw(60) << "  MAXIMUM CPU TIME (SEC)"
     << std::scientific << std::setprecision(1)
     << MAX_WALLTIME << std::endl;
  os << std::setw(60) << "  NUMBER OF THREADS"
     << MAX_THREADS << std::endl;
  os << std::setw(60) << "  PARALLEL LAZY PRUNING"
     << (PARALLEL_LAZY_PRUNE?"Y\n":"N\n");
  os << std::setw(60) << "  DISPLAY LEVEL"
     << DISPLAY_LEVEL << std::endl;
  os << std::setw(60) << "  ONE-LINE DISPLAY INTERVAL (SEC)";
  if( DISPLAY_INTERVAL <= 0. ) os << "EVERY ITERATION";
  else os << std::scientific << std::setprecision(1) << DISPLAY_INTERVAL << std::endl;
}

template <typename T>
inline void
SBBSLV<T>::_display_box
( const SBBNode<T>*pNode, std::ostream&os ) const
{
  switch( _np ){
  case 2:
    os << Op<T>::l(pNode->P(0)) << "  " << Op<T>::l(pNode->P(1)) << std::endl
       << Op<T>::l(pNode->P(0)) << "  " << Op<T>::u(pNode->P(1)) << std::endl
       << std::endl;
    os << Op<T>::l(pNode->P(0)) << "  " << Op<T>::l(pNode->P(1)) << std::endl
       << Op<T>::u(pNode->P(0)) << "  " << Op<T>::l(pNode->P(1)) << std::endl
       << std::endl;
    os << Op<T>::u(pNode->P(0)) << "  " << Op<T>::u(pNode->P(1)) << std::endl
       << Op<T>::l(pNode->P(0)) << "  " << Op<T>::u(pNode->P(1)) << std::endl
       << std::endl;
    os << Op<T>::u(pNode->P(0)) << "  " << Op<T>::u(pNode->P(1)) << std::endl
       << Op<T>::u(pNode->P(0)) << "  " << Op<T>::l(pNode->P(1)) << std::endl
       << std::endl;
    break;

  case 3:
    os << Op<T>::l(pNode->P(0)) << "  " << Op<T>::l(pNode->P(1))
       << "  " << Op<T>::l(pNode->P(2)) << std::endl
       << Op<T>::l(pNode->P(0)) << "  " << Op<T>::u(pNode->P(1))
       << "  " << Op<T>::l(pNode->P(2)) << std::endl
       << std::endl << std::endl;
    os << Op<T>::l(pNode->P(0)) << "  " << Op<T>::l(pNode->P(1))
       << "  " << Op<T>::l(pNode->P(2)) << std::endl
       << Op<T>::u(pNode->P(0)) << "  " << Op<T>::l(pNode->P(1))
       << "  " << Op<T>::l(pNode->P(2)) << std::endl
       << std::endl << std::endl;
    os << Op<T>::u(pNode->P(0)) << "  " << Op<T>::u(pNode->P(1))
       << "  " << Op<T>::l(pNode->P(2)) << std::endl
       << Op<T>::l(pNode->P(0)) << "  " << Op<T>::u(pNode->P(1))
       << "  " << Op<T>::l(pNode->P(2)) << std::endl
       << std::endl << std::endl;
    os << Op<T>::u(pNode->P(0)) << "  " << Op<T>::u(pNode->P(1))
       << "  " << Op<T>::l(pNode->P(2)) << std::endl
       << Op<T>::u(pNode->P(0)) << "  " << Op<T>::l(pNode->P(1))
       << "  " << Op<T>::l(pNode->P(2)) << std::endl
       << std::endl << std::endl;

    os << Op<T>::l(pNode->P(0)) << "  " << Op<T>::l(pNode->P(1))
       << "  " << Op<T>::u(pNode->P(2)) << std::endl
       << Op<T>::l(pNode->P(0)) << "  " << Op<T>::u(pNode->P(1))
       << "  " << Op<T>::u(pNode->P(2)) << std::endl
       << std::endl << std::endl;
    os << Op<T>::l(pNode->P(0)) << "  " << Op<T>::l(pNode->P(1))
       << "  " << Op<T>::u(pNode->P(2)) << std::endl
       << Op<T>::u(pNode->P(0)) << "  " << Op<T>::l(pNode->P(1))
       << "  " << Op<T>::u(pNode->P(2)) << std::endl
       << std::endl << std::endl;
    os << Op<T>::u(pNode->P(0)) << "  " << Op<T>::u(pNode->P(1))
       << "  " << Op<T>::u(pNode->P(2)) << std::endl
       << Op<T>::l(pNode->P(0)) << "  " << Op<T>::u(pNode->P(1))
       << "  " << Op<T>::u(pNode->P(2)) << std::endl
       << std::endl << std::endl;
    os << Op<T>::u(pNode->P(0)) << "  " << Op<T>::u(pNode->P(1))
       << "  " << Op<T>::u(pNode->P(2)) << std::endl
       << Op<T>::u(pNode->P(0)) << "  " << Op<T>::l(pNode->P(1))
       << "  " << Op<T>::u(pNode->P(2)) << std::endl
       << std::endl << std::endl;

    os << Op<T>::l(pNode->P(0)) << "  " << Op<T>::l(pNode->P(1))
       << "  " << Op<T>::l(pNode->P(2)) << std::endl
       << Op<T>::l(pNode->P(0)) << "  " << Op<T>::l(pNode->P(1))
       << "  " << Op<T>::u(pNode->P(2)) << std::endl
       << std::endl << std::endl;
    os << Op<T>::u(pNode->P(0)) << "  " << Op<T>::l(pNode->P(1))
       << "  " << Op<T>::l(pNode->P(2)) << std::endl
       << Op<T>::u(pNode->P(0)) << "  " << Op<T>::l(pNode->P(1))
       << "  " << Op<T>::u(pNode->P(2)) << std::endl
       << std::endl << std::endl;
    os << Op<T>::l(pNode->P(0)) << "  " << Op<T>::u(pNode->P(1))
       << "  " << Op<T>::l(pNode->P(2)) << std::endl
       << Op<T>::l(pNode->P(0)) << "  " << Op<T>::u(pNode->P(1))
       << "  " << Op<T>::u(pNode->P(2)) << std::endl
       << std::endl << std::endl;
    os << Op<T>::u(pNode->P(0)) << "  " << Op<T>::u(pNode->P(1))
       << "  " << Op<T>::l(pNode->P(2)) << std::endl
       << Op<T>::u(pNode->P(0)) << "  " << Op<T>::u(pNode->P(1))
       << "  " << Op<T>::u(pNode->P(2)) << std::endl
       << std::endl << std::endl;
    break;

  default:
    break;
  }
}

/////////////////////////////// SBBNode ///////////////////////////////

template <typename T>
inline
SBBNode<T>::SBBNode
( SBBSLV<T>* pSBB, std::vector<T> const& P, double const* p0,
  unsigned const index, unsigned const iter )
: _pSBB( pSBB ),
  _strength( -_pSBB->INF ),
  _depth( 0 ),
  _index( index ),
  _iter( iter ),
  _type( SBBSLV<T>::ROOT ),
  _parent( 0, T(0.) ),
  _strongbranch( false ),
  _relaxstat( SBBSLV<T>::FAILURE ),
  _pc_parent( 0. ),
  _pc_delta( 0. ),
  _pc_record( false ),
  _data( 0 ),
  _P( P ),
  _UB_obj( _pSBB->INF ),
  _UB_var( _pSBB->_np ),
  _LB_obj( -_pSBB->INF ),
  _LB_var( _pSBB->_np ) 
{
  // Default initial points
  for( unsigned i=0; i<_pSBB->_np; i++ )
    _LB_var[i] = _UB_var[i] = ( p0? p0[i]: mc::Op<T>::mid( P[i] ) );
}

template <typename T> template <typename U>
inline
SBBNode<T>::SBBNode
( SBBSLV<T>* pSBB, std::vector<T> const& P, double const& strength,
  unsigned const index, unsigned const depth, unsigned const iter,
  typename SBBSLV<T>::NODETYPE const type, std::pair<unsigned,T> const& parent,
  std::set<unsigned> const& depend, U* data )
: _pSBB( pSBB ),
  _strength( strength ),
  _depth( depth ),
  _index( index ),
  _iter( iter ),
  _type( type ),
  _parent( parent ),
  _strongbranch( false ),
  _relaxstat( SBBSLV<T>::FAILURE ),
  _pc_parent( 0. ),
  _pc_delta( 0. ),
  _pc_record( false ),
  _data( data ),
  _P( P ),
  _UB_obj( _pSBB->INF ),
  _UB_var( _pSBB->_np ),
  _LB_obj( -_pSBB->INF ),
  _LB_var( _pSBB->_np )
{
  // Default initial points
  for( unsigned i=0; i<_pSBB->_np; i++ )
    _LB_var[i] = _UB_var[i] = Op<T>::mid( P[i] );
}

template <typename T>
inline
SBBNode<T>::~SBBNode()
{}

template <typename T>
inline typename SBBSLV<T>::STATUS
SBBNode<T>::lower_bound
( std::vector<double> const& var, double const& inc,
  typename SBBSLV<T>::WorkerContextBase* wctx, std::ostream& os )
{
  _P0 = _P;
  if( var.size() >= _pSBB->_np ) _LB_var = var; // initial guess
  return _pSBB->subproblems( SBBSLV<T>::LOWERBD, this, _LB_var, _LB_obj, inc, wctx, os );
}

template <typename T>
inline typename SBBSLV<T>::STATUS
SBBNode<T>::preprocess
( std::vector<double>& var, double& obj, double const& inc,
  typename SBBSLV<T>::WorkerContextBase* wctx, std::ostream& os )
{
  _P0 = _P;
  return _pSBB->subproblems( SBBSLV<T>::PREPROC, this, var, obj, inc, wctx, os );
}

template <typename T>
inline typename SBBSLV<T>::STATUS
SBBNode<T>::postprocess
( std::vector<double>& var, double& obj, double const& inc,
  typename SBBSLV<T>::WorkerContextBase* wctx, std::ostream& os )
{
  _P0 = _P;
  return _pSBB->subproblems( SBBSLV<T>::POSTPROC, this, var, obj, inc, wctx, os );
}

template <typename T>
inline typename SBBSLV<T>::STATUS
SBBNode<T>::upper_bound
( std::vector<double> const& var, double const& inc,
  typename SBBSLV<T>::WorkerContextBase* wctx, std::ostream& os )
{
  _P0 = _P;
  if( var.size() >= _pSBB->_np ) _UB_var = var; // initial guess
  return _pSBB->subproblems( SBBSLV<T>::UPPERBD, this, _UB_var, _UB_obj, inc, wctx, os );
}

template <typename T>
inline typename SBBSLV<T>::STATUS
SBBNode<T>::test_feasibility
( std::vector<double>& var, double& obj, double const& inc,
  typename SBBSLV<T>::WorkerContextBase* wctx, std::ostream& os )
{
  return _pSBB->subproblems( SBBSLV<T>::FEASTEST, this, var, obj, inc, wctx, os );
}

template <typename T>
inline bool
SBBNode<T>::at_bound
( double const& val, unsigned const ip, double const& rtol )
const
{
  assert( ip < _pSBB->_np );
  const double margin = Op<T>::diam(_P[ip]) * rtol;
  return( val < Op<T>::l(_P[ip]) + margin
       || val > Op<T>::u(_P[ip]) - margin );
}

template <typename T>
inline std::ostream&
operator<<
( std::ostream& os, SBBNode<T> const& CV )
{
  //std::set<unsigned>::iterator ivar = CV._pSBB->_branch_set.begin();
  //for( unsigned i=0; ivar != CV._pSBB->_branch_set.end(); ++ivar, i++ )
  //  os << "  " << CV._P[i];
  for( unsigned ip=0; ip < CV._pSBB->_np; ip++ )
    os << "  " << CV._P[ip];
  os << std::endl;
  return os;
}

} // namespace mc

#endif
