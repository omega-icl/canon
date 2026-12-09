// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

#ifndef CANON__SBPSLV_HPP
#define CANON__SBPSLV_HPP

#include <utility>
#include <list>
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
#include <vector>
#include <numeric>

#include "mcop.hpp"
#include <armadillo>

namespace mc
{

template <typename T> class SBPSLVNode;
template <typename T> struct lt_SBPSLV;

//! @brief Pure virtual base class for parallel branch-and-prune
////////////////////////////////////////////////////////////////////////
//! mc::SBPSLV is a virtual base C++ class implementing a (possibly
//! asynchronous parallel) branch-and-prune algorithm for set inversion
//! and constraint projection over nonlinear mappings.  The interface
//! mirrors mc::SBBSLV: users override the single virtual method
//! assess(), supply an optional WorkerContextBase factory via
//! make_worker_context(), and call solve().
//!
//! The open nodes, together with the unresolved ones, cover the part of
//! the root domain that is neither proven inside nor outside the set.
//! A node whose assessment or branching aborts is kept open. A node
//! above the stopping tolerance with no variable left to split (see
//! Options::BRANCHING_MIN_RELDIAM) is set aside as unresolved. The
//! nodes proven outside the set are discarded, or kept with
//! Options::STORE_OUTER, e.g. to draw the partition of the domain. The
//! outcome of the search is given by termination().
//!
//! REFERENCES:
//! - Jaulin, L., and E. Walter, Set inversion via interval analysis,
//!   Automatica 29(4):1053-1064, 1993.
//! - Lin, Y., and M. A. Stadtherr, Guaranteed state and parameter
//!   estimation for nonlinear continuous-time systems, Ind. Eng. Chem.
//!   Res. 46:7198-7207, 2007.
//! - Paulen, R., Villanueva, M. E., and B. Chachuat, Guaranteed
//!   parameter estimation of non-linear dynamic systems using high-
//!   order bounding techniques with domain and CPU-time reduction
//!   strategies, IMA J Math Contr Inf 33 (3), 563-587, 2016.
////////////////////////////////////////////////////////////////////////
template < typename T, typename NODE=SBPSLVNode<T>, typename LT_NODE=lt_SBPSLV<T> >
class SBPSLV
////////////////////////////////////////////////////////////////////////
{
public:
  typedef std::multiset< NODE*, LT_NODE > t_Nodes;
  typedef typename t_Nodes::iterator      it_Nodes;
  typedef typename t_Nodes::const_iterator cit_Nodes;

  //! @brief Assessment outcome for a node
  enum STATUS {
    INNER       = 0,  //!< Node is entirely inside the set
    OUTER,            //!< Node is entirely outside the set
    UNDETERMINED,     //!< Node cannot yet be classified
    FAILURE,          //!< Assessment failed (node retained as undetermined)
    ABORT             //!< Fatal error — algorithm must stop
  };

  //! @brief Node type
  enum NODETYPE {
    ROOT  =  0,
    LEFT  = -1,
    RIGHT =  1
  };

  //! @brief Outcome of the search
  enum TERMINATION {
    CONVERGED = 0,    //!< Every open node is below the stopping tolerance, none is unresolved
    INTERRUPTED,      //!< Time or node limit reached, or nodes left unresolved
    ABORTED           //!< The assessment or the branching of a node aborted
  };

  // ── Worker context ──────────────────────────────────────────────────
  //! @brief Thread-local worker context base class
  struct WorkerContextBase {
    virtual ~WorkerContextBase() {}
  };

  //! @brief Factory: override to supply a thread-local context per worker thread.
  //!        Return an empty unique_ptr for the default (serial / no context) case.
  virtual std::unique_ptr<WorkerContextBase> make_worker_context()
    { return std::unique_ptr<WorkerContextBase>(); }

  // ── User callback ───────────────────────────────────────────────────
  //! @brief Classify the node pNode.  May tighten pNode->P() via constraint
  //!        propagation.  wctx is the thread-local worker context (nullptr in
  //!        serial mode).
  virtual STATUS assess
    ( NODE*              pNode,
      WorkerContextBase* wctx )
    = 0;

  // ── Constructor / destructor ────────────────────────────────────────
  SBPSLV()
    : options(), _open_measure(0.), _termination(CONVERGED), _np(0),
      _node_index(1), _node_count(0)
    {}

  virtual ~SBPSLV()
    { _clean_stacks(); }

  // ── Options ─────────────────────────────────────────────────────────
  struct Options
  {
    //! @brief Partition measure
    enum METRIC {
      ABSMAXLEN  = 0,
      RELMAXLEN,
      ABSMEANLEN,
      RELMEANLEN,
      ABSVOLUME,
      RELVOLUME
    };
    //! @brief Branching variable criterion
    enum CRITERION {
      RGREL = 0,  //!< Relative range diameter w.r.t. root
      RGABS       //!< Absolute range diameter
    };
    //! @brief Branching variable selection user-function
    typedef std::set<unsigned> (*SELECTION)( const NODE* );

    Options()
      : MEASURE( RELMAXLEN ),
        STOPPING_TOLERANCE( 1e-5 ),
        BRANCHING_VARIABLE_CRITERION( RGREL ),
        BRANCHING_USERFUNCTION( nullptr ),
        BRANCHING_MIN_RELDIAM( 1e-10 ),
        STRONG_BRANCHING_MAXDEPTH( 0 ),
        STRONG_BRANCHING_RELTOL( 1e-3 ),
        STRONG_BRANCHING_ABSTOL( 1e-3 ),
        SCORE_BRANCHING_USE( false ),
        SCORE_BRANCHING_RELTOL( 1e-10 ),
        SCORE_BRANCHING_ABSTOL( 1e-10 ),
        SCORE_BRANCHING_MAXSIZE( 0 ),
        DISPLAY_LEVEL( 2 ),
        DISPLAY_INTERVAL( 0. ),
        OUTPUT_ROTATED( false ),
        MAX_WALLTIME( 1e6 ),
        MAX_NODES( 0 ),
        MAX_THREADS( 1 ),
        STORE_OUTER( false )
      {}

    void display( std::ostream& os ) const;

    int        MEASURE;
    double     STOPPING_TOLERANCE;
    int        BRANCHING_VARIABLE_CRITERION;
    SELECTION  BRANCHING_USERFUNCTION;
    double     BRANCHING_MIN_RELDIAM; //!< Width of a variable, relative to its root range, below which it is no longer split
    unsigned   STRONG_BRANCHING_MAXDEPTH;
    double     STRONG_BRANCHING_RELTOL;
    double     STRONG_BRANCHING_ABSTOL;
    bool       SCORE_BRANCHING_USE;
    double     SCORE_BRANCHING_RELTOL;
    double     SCORE_BRANCHING_ABSTOL;
    unsigned   SCORE_BRANCHING_MAXSIZE;
    int        DISPLAY_LEVEL;       //!< 0=silent, 1=summary only, 2=per-node
    double     DISPLAY_INTERVAL;    //!< Min wall-clock seconds between lines (<=0: every node)
    bool       OUTPUT_ROTATED;
    double     MAX_WALLTIME;
    unsigned   MAX_NODES;
    unsigned   MAX_THREADS;         //!< 1 = serial on calling thread
    bool       STORE_OUTER;         //!< Whether to keep the nodes proven outside the set (outer_nodes), instead of discarding them
  } options;

  // ── Exceptions ──────────────────────────────────────────────────────
  class Exceptions {
  public:
    enum TYPE { BRANCH=0, SCORE, INTERN=-3, UNDEF=-33 };
    Exceptions( TYPE ierr ) : _ierr(ierr) {}
    int ierr() { return _ierr; }
    std::string what() {
      switch(_ierr){
        case BRANCH: return "SBPSLV Error: empty branching variable set";
        case SCORE:  return "SBPSLV Error: missing branching scores";
        case INTERN: return "SBPSLV Internal Error";
        default:     return "SBPSLV Error: feature not implemented";
      }
    }
  private:
    TYPE _ierr;
  };

  // ── Statistics ───────────────────────────────────────────────────────
  struct Stats {
    void reset() {
      walltime_all = walltime_assess = std::chrono::microseconds(0);
      node_tot = node_max = 0;
    }
    std::chrono::time_point<std::chrono::system_clock> now() const
      { return std::chrono::system_clock::now(); }
    std::chrono::microseconds walltime(
        std::chrono::time_point<std::chrono::system_clock> const& t ) const
      { return std::chrono::duration_cast<std::chrono::microseconds>(
          std::chrono::system_clock::now() - t ); }
    double to_time( std::chrono::microseconds t ) const
      { return t.count() * 1e-6; }

    std::chrono::microseconds walltime_all;    //!< Wall-clock time of the search
    std::chrono::microseconds walltime_assess; //!< Time spent assessing nodes, summed over the threads
    unsigned node_tot;
    unsigned node_max;
  } stats;

  // ── Public interface ─────────────────────────────────────────────────
  //! @brief Set variables; call before solve().
  void variables
    ( unsigned np, T const* P,
      std::set<unsigned> const& exclude = std::set<unsigned>() );

  unsigned np() const { return _np; }

  T const& P_root( unsigned ip ) const
    { assert(ip<_np); return _P_root[ip]; }

  //! @brief Run branch-and-prune.  resume=true continues from the current stacks, with the
  //!        clock restarted and the node count carried on.  Returns the largest measure among
  //!        the open nodes.
  double solve
    ( std::ostream& os = std::cout, bool resume = false );

  //! @brief Outcome of the last call to solve
  TERMINATION termination() const { return _termination; }

  //! @brief Run branch-and-prune starting from a given node stack.
  double solve
    ( t_Nodes const& stack, std::ostream& os = std::cout );

  //! @brief Partition measure for a node
  double measure( NODE const* pNode ) const {
    unsigned dim(0);
    switch( options.MEASURE ){
      case Options::ABSVOLUME:          return _volume( pNode, dim, false );
      case Options::RELVOLUME:          return _volume( pNode, dim, true  );
      case Options::ABSMEANLEN:         return _meanwidth( pNode, false );
      case Options::RELMEANLEN:         return _meanwidth( pNode, true  );
      case Options::ABSMAXLEN:          return _maxwidth( pNode, false );
      case Options::RELMAXLEN: default: return _maxwidth( pNode, true  );
    }
  }

  //! @brief Undetermined nodes still to be processed
  t_Nodes const& open_nodes()  const { return _open_nodes;  }
  //! @brief Nodes proven inside the set
  t_Nodes const& inner_nodes() const { return _inner_nodes; }
  //! @brief Undetermined nodes above the stopping tolerance with no variable left to split
  t_Nodes const& unresolved_nodes() const { return _unres_nodes; }
  //! @brief Nodes proven outside the set, kept with Options::STORE_OUTER (empty otherwise)
  t_Nodes const& outer_nodes() const { return _outer_nodes; }

  //! @brief Append the undetermined nodes (open, then unresolved) to os_open
  void output_nodes
    ( std::ostream& os_open, bool proj=false, unsigned dprec=6 ) const
    { _output_nodes( os_open, _open_nodes,  proj, dprec );
      _output_nodes( os_open, _unres_nodes, proj, dprec ); }

  //! @brief Append the undetermined nodes to os_open and the inner nodes to os_inner
  void output_nodes
    ( std::ostream& os_open, std::ostream& os_inner,
      bool proj=false, unsigned dprec=6 ) const
    { _output_nodes( os_open,  _open_nodes,  proj, dprec );
      _output_nodes( os_open,  _unres_nodes, proj, dprec );
      _output_nodes( os_inner, _inner_nodes, proj, dprec ); }

  //! @brief Append the undetermined nodes to os_open, the inner nodes to os_inner, and the outer
  //!        nodes kept with Options::STORE_OUTER to os_outer
  void output_nodes
    ( std::ostream& os_open, std::ostream& os_inner, std::ostream& os_outer,
      bool proj=false, unsigned dprec=6 ) const
    { output_nodes( os_open, os_inner, proj, dprec );
      _output_nodes( os_outer, _outer_nodes, proj, dprec ); }

  //! @brief Append the clusters of undetermined nodes to os
  void output_clusters
    ( std::ostream& os, double rtol=1e-4, double atol=1e-8,
      unsigned dprec=6 ) const;

  //! @brief Hulls of the clusters of adjacent undetermined nodes (open and unresolved); the
  //!        caller owns the arrays returned, of size np() each
  std::list<T*> clusters
    ( double rtol=1e-4, double atol=1e-8,
      std::ostream& os=std::cout ) const;

protected:

  std::set<unsigned>  _exclude_vars;
  t_Nodes             _open_nodes;
  t_Nodes             _inner_nodes;
  t_Nodes             _unres_nodes;
  t_Nodes             _outer_nodes;
  double              _open_measure;
  std::vector<T>      _P_root;
  TERMINATION         _termination;

  //! @brief Delete the nodes of all the stacks
  void _clean_stacks();
  //! @brief Append the domains of the nodes in a stack to os
  void _output_nodes
    ( std::ostream& os, t_Nodes const& nodes, bool proj, unsigned dprec ) const;

  // ── Branching hooks ──────────────────────────────────────────────────
  //! @brief Subdomains of variable ivar in the two children of a node (default: bisection)
  virtual std::pair<T,T> _partition_variable_domain
    ( NODE const* pNode, unsigned ivar ) const;

  //! @brief Whether variable ip takes integer values only (default: none); the parts of a box removed
  //!        by a contraction are then the slabs of the integer values removed
  virtual bool _integer
    ( unsigned ip ) const { return false; }

  //! @brief Whether variable ip can still be split in a node (default: wider than
  //!        Options::BRANCHING_MIN_RELDIAM times its root range)
  virtual bool _splittable
    ( NODE const* pNode, unsigned ip ) const {
    double const d = Op<T>::diam( pNode->P(ip) );
    return d > 0. && d > options.BRANCHING_MIN_RELDIAM * Op<T>::diam( _P_root[ip] );
  }

  // ── Geometry helpers ─────────────────────────────────────────────────
  virtual double _volume
    ( NODE const* p, unsigned& dim, bool rel=true ) const {
    double V=1.; dim=_np;
    for( unsigned i=0; i<dim; i++ ){
      double s = rel? Op<T>::diam(p->P0(i)): 1.;
      V *= Op<T>::diam(p->P(i)) / s;
    }
    return V;
  }
  virtual double _meanwidth( NODE const* p, bool rel=true ) const {
    unsigned dim=0;
    double V = _volume(p,dim,rel);
    return std::pow(V, 1./dim);
  }
  virtual double _maxwidth( NODE const* p, bool rel=true ) const {
    double W=0.;
    for( unsigned i=0; i<_np; i++ ){
      double s = rel? Op<T>::diam(p->P0(i)): 1.;
      double w = Op<T>::diam(p->P(i)) / s;
      if( w > W ) W = w;
    }
    return W;
  }

  template <typename U>
  U _rotate( unsigned i, U const* y, arma::mat const& A ) const {
    U xi = 0.;
    for( unsigned j=0; j<_np; j++ ) xi += A(i,j)*y[j];
    return xi;
  }
  template <typename U>
  U _rotate( unsigned i, std::vector<U> const& y, arma::mat const& A ) const {
    U xi = 0.;
    for( unsigned j=0; j<_np; j++ ) xi += A(i,j)*y[j];
    return xi;
  }

private:

  // ── Private state ─────────────────────────────────────────────────────
  unsigned              _np;
  unsigned              _node_index;   //!< Index of the next node to process (1-based)
  std::atomic<unsigned> _node_count;   //!< Number of nodes created

  std::chrono::time_point<std::chrono::system_clock> _tstart;
  std::chrono::time_point<std::chrono::system_clock> _tlastdisp;
  bool                  _dispfirst;    //!< Whether no node line was displayed yet in the current solve

  // ── Display constants ────────────────────────────────────────────────
  static const unsigned _LDISP = 4;
  static const unsigned _IPREC = 9;
  static const unsigned _DPREC = 6;
  std::ostringstream _odisp;

  // ── Parallel state ───────────────────────────────────────────────────
  struct ParallelState {
    std::mutex              mtx;
    std::condition_variable cv;
    bool     stop;
    unsigned active_workers;

    ParallelState() : stop(false), active_workers(0) {}
  } _par;

  std::mutex             _disp_mtx;
  std::atomic<unsigned>  _next_dispatch;

  // Result produced by _process_node for one node
  struct NodeResult {
    bool                   abort;
    bool                   unresolved;
    unsigned               dispatch_index;
    unsigned               branch_var;
    std::vector<NODE*>     inner_children;
    std::vector<NODE*>     open_children;
    std::vector<NODE*>     outer_children;
    std::chrono::microseconds walltime_assess;
    std::string            action;
    // fields needed to emit the display line
    double   node_measure;
    unsigned stack_size;
    unsigned parent_iter;

    NodeResult()
      : abort(false), unresolved(false), dispatch_index(0), branch_var(0),
        walltime_assess(std::chrono::microseconds(0)),
        node_measure(0.), stack_size(0), parent_iter(0)
      {}
  };

  // ── Core helpers ─────────────────────────────────────────────────────
  void _restart();
  bool _terminate() const;
  bool _interrupted( unsigned node_index ) const;
  void _solve_init ( bool restart );
  double _solve_final( std::ostream& os );
  // Assess a node and refresh its measure
  //! @brief Assess a node; with Options::STORE_OUTER and <a>cut</a>, the parts of its domain removed
  //!        by a contraction in the assessment are appended to <a>cut</a> as outer nodes
  STATUS _assess_node( NODE* pNode, WorkerContextBase* wctx, std::vector<NODE*>* cut=nullptr );
  // Store the outcome of a processed node in the stacks
  void _collect( NODE* pNode, NodeResult& res );
  //! @brief Discard a node proven outside the set, or keep it with Options::STORE_OUTER
  void _discard( NODE* pNode )
    { if( options.STORE_OUTER ) _outer_nodes.insert( pNode ); else delete pNode; }
  //! @brief Outer node of domain P, with its measure
  NODE* _outer_node( std::vector<T> const& P )
    { NODE* pNode = new NODE( this, P );
      pNode->_status = OUTER; pNode->_measure = measure( pNode ); return pNode; }

  // Serial solve loop
  double _solve_serial ( std::ostream& os );
  // Parallel solve
  double _solve_parallel( std::ostream& os );
  // Worker thread body
  void   _worker_parallel( WorkerContextBase* wctx, std::ostream& os );
  // Process one node (branch + assess children): called by both serial and workers
  NodeResult _process_node
    ( NODE* pNode, unsigned dispatch_index, WorkerContextBase* wctx );

  // Branching: no shared state, these run in several threads
  std::set<unsigned> _branching_variable_set( NODE const* pNode ) const;
  void _branching_score_subset( NODE const* pNode, std::set<unsigned>& branch_set ) const;
  std::pair<NODE*,NODE*> _branch_node( NODE* pNode, unsigned ivar, unsigned iter );
  std::pair<unsigned,double> _select_branching_variable
    ( NODE* pNode, std::set<unsigned> const& branch_set, unsigned iter,
      WorkerContextBase* wctx, std::chrono::microseconds& walltime_assess,
      std::vector<NODE*>* cut = nullptr );
  std::pair<unsigned,double> _strong_branching
    ( NODE* pNode, std::set<unsigned> const& branch_set, unsigned iter,
      WorkerContextBase* wctx, std::chrono::microseconds& walltime_assess,
      std::vector<NODE*>* cut );
  std::pair<unsigned,double> _range_branching
    ( NODE const* pNode, std::set<unsigned> const& branch_set ) const;
  // Outer nodes for the parts of domain P0 outside its contraction P
  void _outer_slabs
    ( std::vector<T> const& P0, std::vector<T> const& P, std::vector<NODE*>& cut );

  // Display
  void _display_init ();
  void _display_final( std::chrono::microseconds walltime );
  void _display_add  ( double dval );
  void _display_add  ( unsigned ival );
  void _display_add  ( std::string const& sval );
  void _display      ( std::ostream& os );
  void _display_node ( std::ostream& os, bool force );
  void _display_open ( std::ostream& os ) const;

  // Utility
  bool _adjacent
    ( NODE const* n1, NODE const* n2, double rtol, double atol ) const;
};

//! @brief Node class for SBPSLV
template <typename T>
class SBPSLVNode
{
  template <typename U, typename N, typename L> friend class SBPSLV;
  template <typename U> friend struct lt_SBPSLV;

public:
  double   measure() const { return _measure; }
  unsigned index()   const { return _index;   }
  unsigned depth()   const { return _depth;   }
  unsigned iter()    const { return _iter;     }

  void*&                 data()       { return _data;    }
  std::set<unsigned>&    depend()     { return _depend;  }
  std::set<unsigned>const& depend()   const { return _depend; }
  //! @brief User tags of the node, inherited by its children (e.g. properties proven on the node's domain, which hold on any subdomain)
  std::set<unsigned>&      tags()           { return _tags; }
  std::set<unsigned>const& tags()     const { return _tags; }
  std::map<unsigned,double>&       scores()       { return _scores; }
  std::map<unsigned,double>const&  scores() const { return _scores; }

  T const& P0( unsigned ip ) const { assert(ip<_pSBP->np()); return _pSBP->P_root(ip); }
  T const& P ( unsigned ip ) const { assert(ip<_pSBP->np()); return _P[ip]; }
  T&       P ( unsigned ip )       { assert(ip<_pSBP->np()); return _P[ip]; }
  std::vector<T> const& P() const  { return _P; }
  std::vector<T>&       P()        { return _P; }

  typename SBPSLV<T>::NODETYPE& type()       { return _type; }
  typename SBPSLV<T>::STATUS    status()const{ return _status; }
  std::pair<unsigned,T>&        parent()     { return _parent; }
  //! @brief Whether the node is assessed for strong branching
  bool&                         strongbranch(){ return _strongbranch; }
  //! @brief Whether the measure of the node is below the stopping tolerance
  bool&                         converged()   { return _converged;    }
  //! @brief Whether strong branching is interrupted in the node, as in its parent: its candidates
  //!        were found not to discriminate
  bool&                         nostrongbranch(){ return _nostrongbranch; }

  arma::mat const& A() const { return _A; }
  arma::mat&       A()       { return _A; }

  //! @brief Root node constructor
  SBPSLVNode
    ( SBPSLV<T>* pSBP, std::vector<T> const& P,
      unsigned index=1, unsigned iter=0 );

  //! @brief Child node constructor
  template <typename U>
  SBPSLVNode
    ( SBPSLV<T>* pSBP, std::vector<T> const& P,
      arma::mat const& A,
      unsigned index, unsigned depth, unsigned iter,
      std::set<unsigned> const& depend,
      typename SBPSLV<T>::NODETYPE type,
      std::pair<unsigned,T> const& parent,
      bool nostrongbranch, U* data );

  virtual ~SBPSLVNode() {}

  void output( std::ostream& os, bool use=false ) const;

private:
  SBPSLVNode() {}

  SBPSLV<T>*                    _pSBP;
  double                         _measure;
  unsigned                       _depth;
  unsigned                       _index;
  unsigned                       _iter;
  typename SBPSLV<T>::NODETYPE   _type;
  typename SBPSLV<T>::STATUS     _status;
  std::set<unsigned>             _depend;
  std::set<unsigned>             _tags;
  std::map<unsigned,double>      _scores;
  std::pair<unsigned,T>          _parent;
  bool                           _strongbranch;
  bool                           _converged;
  bool                           _nostrongbranch;
  void*                          _data;
  arma::mat                _A;
  std::vector<T>                 _P;
};

//! @brief Comparator: larger measure = higher priority (processed first)
template <typename T>
struct lt_SBPSLV {
  bool operator()( SBPSLVNode<T> const* n1, SBPSLVNode<T> const* n2 ) const {
    if( n1->measure() > n2->measure() ) return true;
    if( n1->measure() < n2->measure() ) return false;
    return n1->depth() < n2->depth();
  }
};

// ════════════════════════════════════════════════════════════════════════
//   SBPSLV implementation
// ════════════════════════════════════════════════════════════════════════

template <typename T, typename NODE, typename LT_NODE>
inline void
SBPSLV<T,NODE,LT_NODE>::variables
( unsigned np, T const* P, std::set<unsigned> const& exclude )
{
  if( !np || !P ){
    _np = 0; _P_root.clear(); return;
  }
  if( _np != np ){
    _np = np; _P_root.resize(_np);
  }
  for( unsigned i=0; i<_np; i++ ) _P_root[i] = P[i];
  if( &exclude != &_exclude_vars ) _exclude_vars = exclude;
}

template <typename T, typename NODE, typename LT_NODE>
inline void
SBPSLV<T,NODE,LT_NODE>::_clean_stacks()
{
  for( auto it=_open_nodes.begin();  it!=_open_nodes.end();  ++it ) delete *it;
  for( auto it=_inner_nodes.begin(); it!=_inner_nodes.end(); ++it ) delete *it;
  for( auto it=_unres_nodes.begin(); it!=_unres_nodes.end(); ++it ) delete *it;
  for( auto it=_outer_nodes.begin(); it!=_outer_nodes.end(); ++it ) delete *it;
  _open_nodes.clear();
  _inner_nodes.clear();
  _unres_nodes.clear();
  _outer_nodes.clear();
  _open_measure = 0.;
}

template <typename T, typename NODE, typename LT_NODE>
inline void
SBPSLV<T,NODE,LT_NODE>::_restart()
{
  _clean_stacks();
  _open_measure = 0.;
  _node_index   = 1;
  _node_count.store(0);
  _next_dispatch.store(0);
  stats.reset();
}

template <typename T, typename NODE, typename LT_NODE>
inline bool
SBPSLV<T,NODE,LT_NODE>::_terminate() const
{ return _open_measure < options.STOPPING_TOLERANCE; }

template <typename T, typename NODE, typename LT_NODE>
inline bool
SBPSLV<T,NODE,LT_NODE>::_interrupted( unsigned node_index ) const
{
  return stats.to_time( stats.walltime(_tstart) ) > options.MAX_WALLTIME
      || ( options.MAX_NODES && node_index > options.MAX_NODES );
}

// ── Public solve entry ────────────────────────────────────────────────

template <typename T, typename NODE, typename LT_NODE>
inline typename SBPSLV<T,NODE,LT_NODE>::STATUS
SBPSLV<T,NODE,LT_NODE>::_assess_node
( NODE* pNode, WorkerContextBase* wctx, std::vector<NODE*>* cut )
{
  // Domain before a contraction, for the outer nodes it leaves
  std::vector<T> P0;
  if( options.STORE_OUTER && cut ) P0 = pNode->P();

  // An exception must not leave a worker thread: the node assessment aborts instead
  STATUS s = ABORT;
  try{ s = assess( pNode, wctx ); }
  catch(...){ s = ABORT; }

  // Parts removed by a contraction: for each variable, the slabs below and above its contracted
  // range, with the previous variables in their contracted ranges and the next ones in their
  // ranges before contraction
  if( options.STORE_OUTER && cut && s != ABORT && P0.size() == pNode->P().size() )
    _outer_slabs( P0, pNode->P(), *cut );

  // The assessment may have contracted the node: its measure is that of the contracted domain
  pNode->_status  = s;
  pNode->_measure = measure( pNode );
  if( pNode->_measure < options.STOPPING_TOLERANCE ) pNode->_converged = true;
  return s;
}

template <typename T, typename NODE, typename LT_NODE>
inline void
SBPSLV<T,NODE,LT_NODE>::_outer_slabs
( std::vector<T> const& P0, std::vector<T> const& P, std::vector<NODE*>& cut )
{
  std::vector<T> B = P0;
  for( unsigned i=0; i<P0.size(); i++ ){
    double const l0 = Op<T>::l( P0[i] ), u0 = Op<T>::u( P0[i] ),
                 l1 = Op<T>::l( P[i] ),  u1 = Op<T>::u( P[i] );
    // An integer variable keeps the end values of its contracted range: the slabs stop one short
    if( _integer( i ) ){
      double const lS = std::ceil( l1 ) - 1., uS = std::floor( u1 ) + 1.;
      if( lS >= l0 ){ B[i] = T( l0, lS ); cut.push_back( _outer_node( B ) ); }
      if( uS <= u0 ){ B[i] = T( uS, u0 ); cut.push_back( _outer_node( B ) ); }
    }
    else{
      if( l1 > l0 ){ B[i] = T( l0, l1 ); cut.push_back( _outer_node( B ) ); }
      if( u1 < u0 ){ B[i] = T( u1, u0 ); cut.push_back( _outer_node( B ) ); }
    }
    B[i] = P[i];
  }
}

template <typename T, typename NODE, typename LT_NODE>
inline void
SBPSLV<T,NODE,LT_NODE>::_solve_init
( bool const restart )
{
  if( restart ) _restart();
  _termination = CONVERGED;
  _par.stop = false;
  _par.active_workers = 0;
  _tstart    = stats.now();
  _tlastdisp = _tstart;
  _dispfirst = true;
}

template <typename T, typename NODE, typename LT_NODE>
inline double
SBPSLV<T,NODE,LT_NODE>::_solve_final
( std::ostream& os )
{
  // Converged only if no node is left above the tolerance or unresolved
  _open_measure = _open_nodes.empty()? 0.: (*_open_nodes.begin())->measure();
  if( _termination == CONVERGED && ( !_terminate() || !_unres_nodes.empty() ) )
    _termination = INTERRUPTED;

  stats.walltime_all += stats.walltime( _tstart );
  stats.node_tot      = _node_index - 1;
  _display_final( stats.walltime_all );
  _display( os );
  return _open_measure;
}

template <typename T, typename NODE, typename LT_NODE>
inline double
SBPSLV<T,NODE,LT_NODE>::solve
( std::ostream& os, bool resume )
{
  _display_init();
  _display(os);
  _solve_init( !resume );

  if( !resume ){
    NODE* root = new NODE( this, _P_root );
    auto tA = stats.now();
    std::vector<NODE*> cut;
    STATUS s = _assess_node( root, nullptr, &cut );
    stats.walltime_assess += stats.walltime(tA);
    for( auto* c : cut ) _discard( c );
    switch(s){
      case OUTER: _discard( root );          break;
      case INNER: _inner_nodes.insert(root); break;
      case ABORT: _open_nodes.insert(root); _termination = ABORTED; break;
      default:    _open_nodes.insert(root);  break;
    }
    if( s == ABORT ) return _solve_final( os );
  }

  return options.MAX_THREADS <= 1? _solve_serial(os): _solve_parallel(os);
}

template <typename T, typename NODE, typename LT_NODE>
inline double
SBPSLV<T,NODE,LT_NODE>::solve
( t_Nodes const& stack, std::ostream& os )
{
  // Copy the domains first: the stack may be one of this object's own, which a restart clears
  std::vector< std::vector<T> > domains;
  domains.reserve( stack.size() );
  for( auto const pSrc : stack ) domains.push_back( pSrc->P() );

  _display_init();
  _display(os);
  _solve_init( true );

  for( auto const& P : domains ){
    NODE* root = new NODE( this, P );
    if( _termination == ABORTED ){ _open_nodes.insert(root); continue; } // keep the domains not assessed
    auto tA = stats.now();
    std::vector<NODE*> cut;
    STATUS s = _assess_node( root, nullptr, &cut );
    stats.walltime_assess += stats.walltime(tA);
    for( auto* c : cut ) _discard( c );
    switch(s){
      case OUTER: _discard( root );          break;
      case INNER: _inner_nodes.insert(root); break;
      case ABORT: _open_nodes.insert(root); _termination = ABORTED; break;
      default:    _open_nodes.insert(root);  break;
    }
  }
  if( _termination == ABORTED ) return _solve_final( os );

  return options.MAX_THREADS <= 1? _solve_serial(os): _solve_parallel(os);
}

// ── Serial solve ──────────────────────────────────────────────────────

template <typename T, typename NODE, typename LT_NODE>
inline double
SBPSLV<T,NODE,LT_NODE>::_solve_serial
( std::ostream& os )
{
  while( !_open_nodes.empty() ){
    if( _interrupted( _node_index ) ){ _termination = INTERRUPTED; break; }
    NODE* pNode = *_open_nodes.begin();
    _open_measure = pNode->measure();
    if( _terminate() ) break;
    _open_nodes.erase( _open_nodes.begin() );
    unsigned const parent_iter = pNode->iter();

    NodeResult res = _process_node( pNode, _node_index, nullptr );
    stats.walltime_assess += res.walltime_assess;
    _collect( pNode, res );

    _display_add( _node_index );
    _display_add( _open_measure );
    _display_add( (unsigned)_open_nodes.size() );
    _display_add( parent_iter );
    _display_add( stats.to_time( stats.walltime(_tstart) ) );
    _display_add( res.action );
    _display_node( os, res.abort );

    if( res.abort ){ _termination = ABORTED; break; }
    ++_node_index;
  }

  return _solve_final( os );
}

template <typename T, typename NODE, typename LT_NODE>
inline void
SBPSLV<T,NODE,LT_NODE>::_collect
( NODE* pNode, NodeResult& res )
{
  // An aborted node stays open, so that the open nodes still cover the undetermined part of the
  // domain; a node with no variable left to split is set aside as unresolved
  if( res.abort ){
    pNode->_measure = measure( pNode );
    _open_nodes.insert( pNode );
  }
  else if( res.unresolved )
    _unres_nodes.insert( pNode );
  else
    delete pNode;

  for( auto* c : res.inner_children ) _inner_nodes.insert(c);
  for( auto* c : res.open_children  ) _open_nodes.insert(c);
  for( auto* c : res.outer_children ) _discard(c);
  res.inner_children.clear();
  res.open_children.clear();
  res.outer_children.clear();

  _open_measure = _open_nodes.empty()? 0.: (*_open_nodes.begin())->measure();
  if( _open_nodes.size() > stats.node_max )
    stats.node_max = (unsigned)_open_nodes.size();
}

// ── Parallel solve ────────────────────────────────────────────────────

template <typename T, typename NODE, typename LT_NODE>
inline double
SBPSLV<T,NODE,LT_NODE>::_solve_parallel
( std::ostream& os )
{
  _next_dispatch.store( _node_index - 1 );

  const unsigned nthreads = options.MAX_THREADS? options.MAX_THREADS: 1;
  std::vector< std::unique_ptr<WorkerContextBase> > contexts;
  std::vector<std::thread> workers;
  contexts.reserve(nthreads);
  workers.reserve(nthreads);
  for( unsigned i=0; i<nthreads; ++i )
    contexts.push_back( make_worker_context() );
  for( unsigned i=0; i<nthreads; ++i )
    workers.push_back( std::thread(
      &SBPSLV<T,NODE,LT_NODE>::_worker_parallel, this,
      contexts[i].get(), std::ref(os) ) );
  for( auto& w : workers ) w.join();

  _node_index = _next_dispatch.load() + 1;
  return _solve_final( os );
}

template <typename T, typename NODE, typename LT_NODE>
inline void
SBPSLV<T,NODE,LT_NODE>::_worker_parallel
( WorkerContextBase* wctx, std::ostream& os )
{
  for(;;){
    NODE*    pNode         = nullptr;
    unsigned dispatch_idx  = 0;
    unsigned snap_stack    = 0;
    unsigned snap_iter     = 0;

    {
      // Wait for a node above the tolerance, or for the other workers to finish: the nodes they
      // hold may still give children above the tolerance
      std::unique_lock<std::mutex> lk(_par.mtx);
      _par.cv.wait( lk, [this]{
        return _par.stop || !_par.active_workers
            || ( !_open_nodes.empty()
              && !( (*_open_nodes.begin())->measure() < options.STOPPING_TOLERANCE ) );
      });
      if( _par.stop ) return;

      if( _open_nodes.empty()
       || (*_open_nodes.begin())->measure() < options.STOPPING_TOLERANCE ){
        // nothing left to process, and no active worker
        _par.stop = true;
        _par.cv.notify_all();
        return;
      }

      if( _interrupted( _next_dispatch.load() + 1 ) ){
        if( _termination == CONVERGED ) _termination = INTERRUPTED;
        _par.stop = true;
        _par.cv.notify_all();
        return;
      }

      pNode        = *_open_nodes.begin();
      snap_stack   = (unsigned)_open_nodes.size();
      snap_iter    = pNode->iter();
      _open_nodes.erase( _open_nodes.begin() );
      dispatch_idx = ++_next_dispatch;
      ++_par.active_workers;
    }

    // Process node outside the lock
    NodeResult res = _process_node( pNode, dispatch_idx, wctx );
    double snap_measure = 0.;

    {
      std::unique_lock<std::mutex> lk(_par.mtx);
      --_par.active_workers;

      stats.walltime_assess += res.walltime_assess;
      _collect( pNode, res );
      snap_measure = _open_measure;

      if( res.abort ){
        _termination = ABORTED;
        _par.stop = true;
      }
      _par.cv.notify_all();
    }

    // Display outside lock
    if( options.DISPLAY_LEVEL >= 2 ){
      std::lock_guard<std::mutex> dlk(_disp_mtx);
      _display_add( dispatch_idx );
      _display_add( snap_measure );
      _display_add( snap_stack   );
      _display_add( snap_iter    );
      _display_add( stats.to_time( stats.walltime(_tstart) ) );
      _display_add( res.action );
      _display_node( os, res.abort );
    }
  }
}

// ── Core node processing (serial + parallel share this) ───────────────

template <typename T, typename NODE, typename LT_NODE>
inline typename SBPSLV<T,NODE,LT_NODE>::NodeResult
SBPSLV<T,NODE,LT_NODE>::_process_node
( NODE* pNode, unsigned dispatch_index, WorkerContextBase* wctx )
{
  NodeResult res;
  res.dispatch_index = dispatch_index;
  res.node_measure   = pNode->measure();

  std::ostringstream obranch;

  // Branching variable: all the data of this step is local, the method runs in several threads
  unsigned branch_var = _np;
  try {
    std::set<unsigned> const branch_set = _branching_variable_set( pNode );
    if( branch_set.empty() ){
      res.unresolved = true;
      res.action     = "UNRESOLVED";
      return res;
    }
    branch_var = _select_branching_variable( pNode, branch_set, dispatch_index, wctx,
                                             res.walltime_assess, &res.outer_children ).first;

    // Strong branching may have reduced the domain of the node: a variable that cannot be split
    // any more is not branched on
    if( branch_var < _np && !_splittable( pNode, branch_var ) ){
      std::set<unsigned> const reduced_set = _branching_variable_set( pNode );
      if( reduced_set.empty() ){
        res.unresolved = true;
        res.action     = "UNRESOLVED";
        return res;
      }
      branch_var = _range_branching( pNode, reduced_set ).first;
    }
  }
  catch( Exceptions& e ){
    obranch << "ABORT:" << e.what();
    res.abort  = true;
    res.action = obranch.str();
    return res;
  }
  catch(...){
    branch_var = _np;
  }

  if( branch_var >= _np ){
    obranch << "ABORT:branch";
    res.abort  = true;
    res.action = obranch.str();
    return res;
  }

  std::pair<NODE*,NODE*> children = _branch_node( pNode, branch_var, dispatch_index );
  obranch << "BRANCH:" << branch_var;
  res.branch_var = branch_var;

  // Assess both children; if either aborts, both are dropped and the parent is kept by the caller
  NODE* child[2] = { children.first, children.second };
  char const* side[2] = { " L:", " R:" };
  for( unsigned k=0; k<2; ++k ){
    auto tA = stats.now();
    STATUS s = _assess_node( child[k], wctx, &res.outer_children );
    res.walltime_assess += stats.walltime(tA);

    switch(s){
      case OUTER:
        res.outer_children.push_back( child[k] ); child[k] = nullptr;
        obranch << side[k] << "OUT";
        break;
      case INNER:
        res.inner_children.push_back( child[k] );
        obranch << side[k] << "INN";
        break;
      case UNDETERMINED:
      case FAILURE:
        res.open_children.push_back( child[k] );
        if( child[k]->converged() ){ obranch << side[k] << "CVG"; break; }
        obranch << side[k] << (s==UNDETERMINED?"UND(":"ERR(")
                << std::scientific << std::setprecision(3)
                << child[k]->measure() << ")";
        break;
      case ABORT:
      default:
        for( auto* c : res.open_children  ) delete c;
        for( auto* c : res.inner_children ) delete c;
        for( auto* c : res.outer_children ) delete c;
        res.open_children.clear();
        res.inner_children.clear();
        res.outer_children.clear();
        delete child[k];
        if( k == 0 ) delete child[1];
        obranch << side[k] << "FATAL";
        res.abort  = true;
        res.action = obranch.str();
        return res;
    }
  }

  res.action = obranch.str();
  return res;
}

// ── Branching ─────────────────────────────────────────────────────────

template <typename T, typename NODE, typename LT_NODE>
inline std::pair<NODE*,NODE*>
SBPSLV<T,NODE,LT_NODE>::_branch_node
( NODE* pNode, unsigned ivar, unsigned iter )
{
  auto part = _partition_variable_domain(pNode, ivar);
  std::vector<T> Ptmp = pNode->P();

  Ptmp[ivar] = part.first;
  NODE* pL = new NODE( this, Ptmp, pNode->A(), ++_node_count,
    pNode->depth()+1, iter, pNode->depend(), LEFT,
    std::make_pair(ivar, pNode->P(ivar)), pNode->nostrongbranch(), pNode->data() );

  Ptmp[ivar] = part.second;
  NODE* pR = new NODE( this, Ptmp, pNode->A(), ++_node_count,
    pNode->depth()+1, iter, pNode->depend(), RIGHT,
    std::make_pair(ivar, pNode->P(ivar)), pNode->nostrongbranch(), pNode->data() );

  pL->tags() = pNode->tags();
  pR->tags() = pNode->tags();
  return {pL, pR};
}

template <typename T, typename NODE, typename LT_NODE>
inline std::pair<T,T>
SBPSLV<T,NODE,LT_NODE>::_partition_variable_domain
( NODE const* pNode, unsigned ivar ) const
{
  return { Op<T>::l(pNode->P(ivar)) + Op<T>::zeroone()*Op<T>::diam(pNode->P(ivar))/2.,
           Op<T>::u(pNode->P(ivar)) - Op<T>::zeroone()*Op<T>::diam(pNode->P(ivar))/2. };
}

template <typename T, typename NODE, typename LT_NODE>
inline std::set<unsigned>
SBPSLV<T,NODE,LT_NODE>::_branching_variable_set( NODE const* pNode ) const
{
  std::set<unsigned> branch_set;
  auto psel = options.BRANCHING_USERFUNCTION;
  std::set<unsigned> ssel;
  if( psel ) ssel = psel(pNode);
  for( unsigned ip=0; ip<_np; ip++ ){
    if( (psel && ssel.find(ip)==ssel.end())
     || _exclude_vars.find(ip) != _exclude_vars.end()
     || pNode->depend().find(ip) != pNode->depend().end()
     || !_splittable( pNode, ip ) )
      continue;
    branch_set.insert(ip);
  }
  _branching_score_subset( pNode, branch_set );
  return branch_set;
}

template <typename T, typename NODE, typename LT_NODE>
inline void
SBPSLV<T,NODE,LT_NODE>::_branching_score_subset
( NODE const* pNode, std::set<unsigned>& branch_set ) const
{
  if( !options.SCORE_BRANCHING_USE || pNode->scores().empty() ) return;
  struct lt_sc {
    bool operator()( std::pair<unsigned,double> const& a,
                     std::pair<unsigned,double> const& b ) const
      { return a.second < b.second; }
  };
  std::multiset< std::pair<unsigned,double>, lt_sc > all;
  for( auto v : branch_set ){
    auto its = pNode->scores().find(v);
    if( its == pNode->scores().end() ) throw Exceptions(Exceptions::SCORE);
    all.insert(*its);
  }
  if( all.empty() ) return;

  // Keep the variables whose score is within tolerance of the best one, and no more of them than
  // the maximal size
  double const best = all.rbegin()->second;
  double const threshold = best - std::fabs( best ) * options.SCORE_BRANCHING_RELTOL
                         - options.SCORE_BRANCHING_ABSTOL;
  size_t nkept = all.size();
  for( auto it=all.begin(); it!=all.end(); ++it, --nkept ){
    if( !( it->second < threshold )
     && (!options.SCORE_BRANCHING_MAXSIZE
       || nkept <= options.SCORE_BRANCHING_MAXSIZE) ) break;
    branch_set.erase(it->first);
  }
}

template <typename T, typename NODE, typename LT_NODE>
inline std::pair<unsigned,double>
SBPSLV<T,NODE,LT_NODE>::_select_branching_variable
( NODE* pNode, std::set<unsigned> const& branch_set, unsigned iter,
  WorkerContextBase* wctx, std::chrono::microseconds& walltime_assess,
  std::vector<NODE*>* cut )
{
  if( pNode->depth() < options.STRONG_BRANCHING_MAXDEPTH
   && !pNode->nostrongbranch() && branch_set.size() > 1 )
    return _strong_branching( pNode, branch_set, iter, wctx, walltime_assess, cut );

  return _range_branching( pNode, branch_set );
}

template <typename T, typename NODE, typename LT_NODE>
inline std::pair<unsigned,double>
SBPSLV<T,NODE,LT_NODE>::_range_branching
( NODE const* pNode, std::set<unsigned> const& branch_set ) const
{
  std::pair<unsigned,double> sel(_np, -1.);
  switch( options.BRANCHING_VARIABLE_CRITERION ){
    case Options::RGREL:
      for( auto v : branch_set ){
        double sc = Op<T>::diam(pNode->P(v))
                  / Op<T>::diam(_rotate(v, _P_root, pNode->A()));
        if( sc > sel.second ) sel = {v, sc};
      }
      break;
    case Options::RGABS:
      for( auto v : branch_set ){
        double sc = Op<T>::diam(pNode->P(v));
        if( sc > sel.second ) sel = {v, sc};
      }
      break;
    default:
      sel.first = _np;  // signals ABORT to caller
      break;
  }
  return sel;
}

template <typename T, typename NODE, typename LT_NODE>
inline std::pair<unsigned,double>
SBPSLV<T,NODE,LT_NODE>::_strong_branching
( NODE* pNode, std::set<unsigned> const& branch_set, unsigned iter,
  WorkerContextBase* wctx, std::chrono::microseconds& walltime_assess,
  std::vector<NODE*>* cut )
{
  double min_branch = 0./0., max_branch = 0./0.;
  std::vector<T> P_upd = pNode->P();
  std::vector<std::pair<unsigned,double>> candidates;
  candidates.reserve( branch_set.size() );

  for( auto v : branch_set ){
    auto ch = _branch_node( pNode, v, iter );
    if( !ch.first || !ch.second ) return {_np, 0./0.};
    ch.first->strongbranch()  = true;
    ch.second->strongbranch() = true;
    double meas = 0.;

    auto tA = stats.now();
    STATUS sL = _assess_node( ch.first,  wctx );
    STATUS sR = sL == ABORT? ABORT: _assess_node( ch.second, wctx );
    walltime_assess += stats.walltime(tA);

    if( sL==ABORT || sR==ABORT ){
      delete ch.first; delete ch.second;
      return {_np, 0./0.};
    }
    if( sL==UNDETERMINED || sL==FAILURE ) meas += ch.first->measure();
    if( sR==UNDETERMINED || sR==FAILURE ) meas += ch.second->measure();

    // Update domain hull for non-dependent variables: a child found outside holds no point of
    // the set, and does not enter the hull
    for( unsigned ip=0; ip<_np; ip++ ){
      if( ch.first->depend().count(ip) || ch.second->depend().count(ip) ) continue;
      T hull, inter;
      if( sL == OUTER && sR == OUTER ) continue;
      else if( sL == OUTER ) hull = ch.second->P(ip);
      else if( sR == OUTER ) hull = ch.first->P(ip);
      else                   hull = Op<T>::hull(ch.first->P(ip), ch.second->P(ip));
      if( Op<T>::inter(inter, P_upd[ip], hull) ) P_upd[ip] = inter;
    }
    candidates.push_back( { v, meas } );
    if( !(meas >= min_branch) ) min_branch = meas;
    if( !(meas <= max_branch) ) max_branch = meas;
    delete ch.first; delete ch.second;

    // A variable whose children are settled is branched on at once, in the domain of the node
    if( !(min_branch > options.STRONG_BRANCHING_ABSTOL) )
      return {v, min_branch};
  }

  // Update node domain; the parts removed hold no point of the set: they are outer nodes
  std::vector<T> const P0 = pNode->P();
  for( unsigned ip=0; ip<_np; ip++ ){
    if( pNode->depend().count(ip) ) continue;
    T inter;
    if( Op<T>::inter(inter, pNode->P(ip), P_upd[ip]) ) pNode->P(ip) = inter;
  }
  if( options.STORE_OUTER && cut ) _outer_slabs( P0, pNode->P(), *cut );

  double const tol_branch = min_branch*(1.+options.STRONG_BRANCHING_RELTOL)
                          + options.STRONG_BRANCHING_ABSTOL;
  if( max_branch < pNode->measure() && max_branch < tol_branch )
    pNode->nostrongbranch() = true;

  // The variables whose measure is within tolerance of the best one, and that can still be split
  // in the reduced domain, are left to the range criterion
  std::set<unsigned> set_best;
  for( auto const& [v,meas] : candidates )
    if( !( meas > tol_branch ) && _splittable( pNode, v ) ) set_best.insert( v );
  if( set_best.empty() )
    for( auto const& [v,meas] : candidates )
      if( !( meas > min_branch ) ) return {v, min_branch}; // the caller checks that v can be split
  return { _range_branching( pNode, set_best ).first, min_branch };
}

// ── Display ───────────────────────────────────────────────────────────

template <typename T, typename NODE, typename LT_NODE>
inline void
SBPSLV<T,NODE,LT_NODE>::_display_init()
{
  _odisp.str("");
  if( options.DISPLAY_LEVEL <= 1 ) return;
  _odisp << std::endl << std::right
         << std::setw(_IPREC) << "#   INDEX"
         << std::setw(_DPREC+8) << "MEASURE  "
         << std::setw(_IPREC)   << "STACK"
         << std::setw(_IPREC)   << "PARENT"
         << std::setw(_DPREC+8) << "WALL TIME"
         << std::setw(_DPREC+8) << "STATUS";
}

template <typename T, typename NODE, typename LT_NODE>
inline void
SBPSLV<T,NODE,LT_NODE>::_display_final
( std::chrono::microseconds walltime )
{
  if( options.DISPLAY_LEVEL <= 0 ) return;
  _odisp << std::endl
         << ( _termination == CONVERGED?   "#  NORMAL TERMINATION:      ":
              _termination == INTERRUPTED? "#  EXECUTION STOPPED:       ":
                                           "#  EXECUTION ABORTED:       " )
         << std::fixed << std::setprecision(6)
         << stats.to_time(walltime) << " SEC" << std::endl;
  _odisp << "#  PARTITION MEASURE:    "
         << std::scientific << std::setprecision(_DPREC)
         << std::setw(_DPREC+6) << _open_measure
         << " (" << _open_nodes.size() << " NODES)" << std::endl;
  if( !_unres_nodes.empty() )
    _odisp << "#  UNRESOLVED NODES:        " << _unres_nodes.size() << std::endl;
  _odisp << "#  INNER NODES:             " << _inner_nodes.size() << std::endl;
  _odisp << "#  TOTAL NUMBER OF NODES:   " << _node_index-1 << std::endl
         << "#  MAX OPEN NODES IN STACK: " << stats.node_max << std::endl;
}

template <typename T, typename NODE, typename LT_NODE>
inline void
SBPSLV<T,NODE,LT_NODE>::_display_add( double dval )
{
  if( options.DISPLAY_LEVEL <= 1 ) return;
  _odisp << std::right << std::scientific
         << std::setprecision(_DPREC) << std::setw(_DPREC+8) << dval;
}

template <typename T, typename NODE, typename LT_NODE>
inline void
SBPSLV<T,NODE,LT_NODE>::_display_add( unsigned ival )
{
  if( options.DISPLAY_LEVEL <= 1 ) return;
  _odisp << std::right << std::setw(_IPREC) << ival;
}

template <typename T, typename NODE, typename LT_NODE>
inline void
SBPSLV<T,NODE,LT_NODE>::_display_add( std::string const& sval )
{
  if( options.DISPLAY_LEVEL <= 1 ) return;
  _odisp << "  " << std::left << sval;
}

template <typename T, typename NODE, typename LT_NODE>
inline void
SBPSLV<T,NODE,LT_NODE>::_display( std::ostream& os )
{
  if( _odisp.str().empty() ) return;
  os << _odisp.str() << std::endl;
  _odisp.str("");
}

template <typename T, typename NODE, typename LT_NODE>
inline void
SBPSLV<T,NODE,LT_NODE>::_display_node( std::ostream& os, bool force )
{
  // One line per node, at most every DISPLAY_INTERVAL seconds; the first node is always displayed
  if( !force && !_dispfirst && options.DISPLAY_INTERVAL > 0.
   && stats.to_time( stats.walltime(_tlastdisp) ) < options.DISPLAY_INTERVAL ){
    _odisp.str("");
    return;
  }
  _tlastdisp = stats.now();
  _dispfirst = false;
  _display( os );
}

template <typename T, typename NODE, typename LT_NODE>
inline void
SBPSLV<T,NODE,LT_NODE>::_display_open( std::ostream& os ) const
{
  if( options.DISPLAY_LEVEL <= 2 ) return;
  cit_Nodes cit = _open_nodes.begin();
  for( unsigned id=1; cit!=_open_nodes.end(); ++cit, id++ ){
    os << "Node " << id << ":" << std::scientific << std::setprecision(_DPREC)
       << std::setw(_DPREC+8) << (*cit)->measure();
    for( unsigned v=0; v<_np; v++ ) os << (*cit)->P(v) << "  ";
    os << std::endl;
  }
}

// ── Options display ───────────────────────────────────────────────────

template <typename T, typename NODE, typename LT_NODE>
inline void
SBPSLV<T,NODE,LT_NODE>::Options::display( std::ostream& os ) const
{
  os << std::left;
  os << std::setw(60) << "  STOPPING TOLERANCE"
     << std::scientific << std::setprecision(1)
     << STOPPING_TOLERANCE << std::endl;
  os << std::setw(60) << "  PARTITION MEASURE CRITERION";
  switch(MEASURE){
    case ABSMAXLEN:  os<<"ABSMAXLEN\n";  break;
    case RELMAXLEN:  os<<"RELMAXLEN\n";  break;
    case ABSMEANLEN: os<<"ABSMEANLEN\n"; break;
    case RELMEANLEN: os<<"RELMEANLEN\n"; break;
    case ABSVOLUME:  os<<"ABSVOLUME\n";  break;
    case RELVOLUME:  os<<"RELVOLUME\n";  break;
  }
  os << std::setw(60) << "  BRANCHING VARIABLE CRITERION";
  switch(BRANCHING_VARIABLE_CRITERION){
    case RGREL: os<<"RGREL\n"; break;
    case RGABS: os<<"RGABS\n"; break;
  }
  os << std::setw(60) << "  SCORE BRANCHING"
     << (SCORE_BRANCHING_USE?"Y":"N") << std::endl;
  if( SCORE_BRANCHING_USE ){
    os << std::setw(60) << "  SCORE BRANCHING RELTOL"
       << std::scientific << std::setprecision(1)
       << SCORE_BRANCHING_RELTOL << std::endl;
    os << std::setw(60) << "  SCORE BRANCHING ABSTOL"
       << std::scientific << std::setprecision(1)
       << SCORE_BRANCHING_ABSTOL << std::endl;
  }
  os << std::setw(60) << "  STRONG BRANCHING MAX DEPTH";
  if( !STRONG_BRANCHING_MAXDEPTH ) os << "-\n";
  else{
    os << STRONG_BRANCHING_MAXDEPTH << std::endl;
    os << std::setw(60) << "  STRONG BRANCHING RELTOL"
       << std::scientific << std::setprecision(1)
       << STRONG_BRANCHING_RELTOL << std::endl;
    os << std::setw(60) << "  STRONG BRANCHING ABSTOL"
       << std::scientific << std::setprecision(1)
       << STRONG_BRANCHING_ABSTOL << std::endl;
  }
  os << std::setw(60) << "  WORKER THREADS"
     << MAX_THREADS << std::endl;
  os << std::setw(60) << "  STORE OUTER NODES"
     << (STORE_OUTER? "Y\n": "N\n");
  os << std::setw(60) << "  MAX NODES";
  if(!MAX_NODES) os<<"-\n"; else os<<MAX_NODES<<std::endl;
  os << std::setw(60) << "  MAX WALL TIME (SEC)"
     << std::scientific << std::setprecision(1)
     << MAX_WALLTIME << std::endl;
  os << std::setw(60) << "  DISPLAY LEVEL"
     << DISPLAY_LEVEL << std::endl;
}

// ── Output / clustering ───────────────────────────────────────────────

template <typename T, typename NODE, typename LT_NODE>
inline void
SBPSLV<T,NODE,LT_NODE>::_output_nodes
( std::ostream& os, t_Nodes const& nodes, bool proj, unsigned dprec ) const
{
  if( !os.good() ) return;
  os << std::scientific << std::setprecision(dprec);
  for( auto cit=nodes.begin(); cit!=nodes.end(); ++cit ){
    if( proj ){
      std::vector<double> p(_np);
      for( int i=0; i<mc::pow(2,_np); i++ ){
        for( unsigned j=0; j<_np; j++ )
          p[j] = i/mc::pow(2,j)%2? Op<T>::u((*cit)->P(j)): Op<T>::l((*cit)->P(j));
        for( unsigned j=0; j<_np; j++ )
          os << std::setw(dprec+9) << _rotate(j, p, arma::trans((*cit)->A()));
        os << std::endl;
      }
      for( unsigned j=0; j<_np; j++ ) p[j]=Op<T>::l((*cit)->P(j));
      for( unsigned j=0; j<_np; j++ )
        os << std::setw(dprec+9) << _rotate(j, p, arma::trans((*cit)->A()));
      os << std::endl << std::endl;
    }
    else{
      for( unsigned ip=0; ip<_np; ip++ )
        os << std::setw(dprec+9) << Op<T>::l((*cit)->P(ip))
           << std::setw(dprec+9) << Op<T>::u((*cit)->P(ip));
      if( options.OUTPUT_ROTATED ){
        for( unsigned ip=0; ip<_np; ip++ )
          for( unsigned jp=0; jp<_np; jp++ )
            os << std::setw(dprec+9) << (*cit)->A()(ip,jp);
        for( unsigned ip=0; ip<_np; ip++ )
          os << std::setw(dprec+9)
             << Op<T>::l(_rotate(ip,(*cit)->P(),arma::trans((*cit)->A())))
             << std::setw(dprec+9)
             << Op<T>::u(_rotate(ip,(*cit)->P(),arma::trans((*cit)->A())));
      }
      os << std::endl;
    }
  }
}

template <typename T, typename NODE, typename LT_NODE>
inline bool
SBPSLV<T,NODE,LT_NODE>::_adjacent
( NODE const* n1, NODE const* n2, double rtol, double atol ) const
{
  for( unsigned k=0; k<_np; k++ ){
    T P1k = _rotate(k, n1->P(), n1->A());
    T P2k = _rotate(k, n2->P(), n2->A());
    if( 2.*std::fabs(Op<T>::mid(P1k)-Op<T>::mid(P2k))
        > (Op<T>::diam(P1k)+Op<T>::diam(P2k))*(1.+rtol)+atol )
      return false;
  }
  return true;
}

template <typename T, typename NODE, typename LT_NODE>
inline std::list<T*>
SBPSLV<T,NODE,LT_NODE>::clusters
( double rtol, double atol, std::ostream& ) const
{
  // Undetermined nodes: open and unresolved
  std::vector<NODE const*> nodes( _open_nodes.begin(), _open_nodes.end() );
  nodes.insert( nodes.end(), _unres_nodes.begin(), _unres_nodes.end() );
  const size_t N = nodes.size();

  // Connected components of the adjacency graph, by union-find
  std::vector<size_t> parent( N );
  std::iota( parent.begin(), parent.end(), 0 );
  auto find = [&parent]( size_t i ){
    while( parent[i] != i ){ parent[i] = parent[parent[i]]; i = parent[i]; }
    return i;
  };
  for( size_t i=0; i<N; i++ )
    for( size_t j=i+1; j<N; j++ ){
      size_t const ri = find(i), rj = find(j);
      if( ri != rj && _adjacent( nodes[i], nodes[j], rtol, atol ) )
        parent[ rj < ri? ri: rj ] = ( rj < ri? rj: ri );
    }

  // Hull of each component, in the order of its first node
  std::map<size_t,T*> hull;
  std::list<T*> L;
  for( size_t i=0; i<N; i++ ){
    size_t const r = find(i);
    auto it = hull.find( r );
    if( it == hull.end() ){
      T* cl = new T[_np];
      for( unsigned ip=0; ip<_np; ip++ ) cl[ip] = nodes[i]->P(ip);
      hull[r] = cl;
      L.push_back( cl );
    }
    else
      for( unsigned ip=0; ip<_np; ip++ )
        it->second[ip] = Op<T>::hull( it->second[ip], nodes[i]->P(ip) );
  }
  return L;
}

template <typename T, typename NODE, typename LT_NODE>
inline void
SBPSLV<T,NODE,LT_NODE>::output_clusters
( std::ostream& os, double rtol, double atol, unsigned dprec ) const
{
  auto L = clusters(rtol, atol);
  if( os.good() ){
    os << std::scientific << std::setprecision(dprec);
    for( auto const cl : L ){
      for( unsigned ip=0; ip<_np; ip++ )
        os << std::setw(dprec+9) << Op<T>::l(cl[ip])
           << std::setw(dprec+9) << Op<T>::u(cl[ip]);
      os << std::endl;
    }
  }
  for( auto cl : L ) delete[] cl;
}

// ════════════════════════════════════════════════════════════════════════
//   SBPSLVNode implementation
// ════════════════════════════════════════════════════════════════════════

template <typename T>
inline
SBPSLVNode<T>::SBPSLVNode
( SBPSLV<T>* pSBP, std::vector<T> const& P,
  unsigned index, unsigned iter )
: _pSBP(pSBP), _depth(0), _index(index), _iter(iter),
  _type(SBPSLV<T>::ROOT),
  _strongbranch(false), _converged(false), _nostrongbranch(false), _data(nullptr),
  _P(P)
{
  _A = arma::eye<arma::mat>(_pSBP->np(), _pSBP->np());
  _measure = _pSBP->measure(this);
  _status  = SBPSLV<T>::UNDETERMINED;
}

template <typename T>
template <typename U>
inline
SBPSLVNode<T>::SBPSLVNode
( SBPSLV<T>* pSBP, std::vector<T> const& P,
  arma::mat const& A,
  unsigned index, unsigned depth, unsigned iter,
  std::set<unsigned> const& depend,
  typename SBPSLV<T>::NODETYPE type,
  std::pair<unsigned,T> const& parent,
  bool nostrongbranch, U* data )
: _pSBP(pSBP), _depth(depth), _index(index), _iter(iter),
  _type(type), _depend(depend),
  _parent(parent), _strongbranch(false), _converged(false), _nostrongbranch(nostrongbranch),
  _data(data), _A(A), _P(P)
{
  _measure = _pSBP->measure(this);
  _status  = SBPSLV<T>::UNDETERMINED;
}

template <typename T>
inline void
SBPSLVNode<T>::output( std::ostream& os, bool use ) const
{
  if( use )
    for( unsigned i=0; i<_pSBP->np(); ++i )
      os << "I(" << mc::Op<T>::l(_P[i]) << "," << mc::Op<T>::u(_P[i]) << "), ";
  else
    for( unsigned i=0; i<_pSBP->np(); ++i )
      os << mc::Op<T>::l(_P[i]) << "\t" << mc::Op<T>::u(_P[i]) << "\t";
  os << "Node #" << _index << "\n";
}

} // namespace mc

#endif
