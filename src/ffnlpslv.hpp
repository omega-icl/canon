// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

/*!
\page page_FFNLPSLV Local Solution of Nonlinear Programs as External DAG Operations
\author Benoit Chachuat <tt>(b.chachuat@imperial.ac.uk)</tt>
\version 4.2
\date 2026

The class mc::FFNLPSLV defines the local solution of a parametric nonlinear program, computed by
mc::NLPSLV, as an external operation in a DAG of MC++, in the same way as mc::FFANN does for a
neural network. Its operands are the values of the parameters \f$p\f$ of the NLP model, in the
order of mc::BASE_NLP::par, optionally followed by an initial point for the variables, and its
\f$1+2n_x+n_g\f$ results are, in this order:
- the optimal value \f$f^\star(p)\f$ [1 result, at position mc::NLPMAP::pos_f];
- the solution point \f$x^\star(p)\f$ [\f$n_x\f$ results, from position mc::NLPMAP::pos_x];
- the multipliers \f$u^g(p)\f$ of the constraints that are not flagged as redundant
  [\f$n_g\f$ results, from position mc::NLPMAP::pos_uf];
- the multipliers \f$u^x(p)\f$ of the variable bounds [\f$n_x\f$ results, from position
  mc::NLPMAP::pos_ux].

\code
  mc::FFGraph DAG;                                   // inner model
  std::vector<mc::FFVar> X = DAG.add_vars( 2 ), C = DAG.add_vars( 1 );
  mc::NLPSLV NLP;
  NLP.set_dag( &DAG );
  NLP.add_par( C[0] );
  NLP.add_var( X[0], 0., 6. );
  NLP.add_var( X[1], 0., 4. );
  NLP.set_obj( mc::BASE_OPT::MAX, X[0]+X[1] );
  NLP.add_ctr( mc::BASE_OPT::LE, X[0]*X[1]-C[0] );
  NLP.set_varini( { 5., 1. } );                      // initial point of every solve
  NLP.options.DISPLEVEL = 0;
  NLP.setup();

  mc::FFGraph OUT;                                   // outer DAG (may also be the same DAG)
  mc::FFVar Q = OUT.add_var();
  mc::FFNLPSLV OpNLP;
  std::vector<mc::FFVar> Y = OpNLP( { sqr(Q) }, &NLP );   // f*, x1*, x2*, uf, ux1, ux2 at c = q^2
  mc::FFVar F = Y[0] - 2*Q;

  double q = 2., f;
  OUT.eval( 1, &F, &f, 1, &Q, &q );                  // solves the NLP for c = 4
  OpNLP.NLP().options.TANGENT = true;                // the copy of the solver held by OUT
  mc::FFVar const* dFdQ = OUT.FAD( 1, &F, 1, &Q );   // derivative, as another operation

  std::vector<mc::FFVar> Y0 = OpNLP( { sqr(Q) }, { 6., Q/2 }, &NLP );   // with an initial point
\endcode

\section sec_FFNLPSLV_eval How is the operation evaluated?

The operation is evaluated in double arithmetic by solving the NLP for the parameter values
with the solver and options of the mc::NLPSLV object. Its first-order derivatives are those of
mc::NLPSENS (see \ref page_NLPSENS): the active set of the solution is identified, the solution
is refined by Newton iterations on its KKT conditions, and the derivatives follow from the
implicit function theorem. The results of the operation are those of the refined solution, so
that values and derivatives are consistent to machine precision rather than to the tolerances
of the solver. Derivatives are available:
- in forward and backward numerical AD (<tt>FADType<double></tt>, <tt>BADType<double></tt>);
- symbolically, in forward and backward mode (mc::FFGraph::FAD, mc::FFGraph::BAD,
  mc::FFGraph::SFAD, mc::FFGraph::SBAD, mc::FFGraph::DFAD, mc::FFGraph::DBAD, ...), as other
  operations in the DAG (see below).

The evaluation throws mc::NLPMAP::Exceptions where the solver does not return a solution
(SOLVE), and the derivatives where mc::NLPSENS refuses the point (SENS): degenerate solution,
linearly dependent active constraints, solution that is not a strict local optimizer, or
solution that is not accurate enough. The solution of an NLP is not differentiable at such
points, and no generalized derivative is returned in their place; its values are still
returned there, as the solver computed them. The outcome of the latest solve, with the reason
for a refusal, is in mc::FFNLPSLV::last. Bounds and relaxations of the operation (interval,
McCormick, polyhedral) are not available and are refused (UNDEF).

\section sec_FFNLPSLV_order How are the derivatives organized?

The symbolic differentiation of the operation inserts one of three kinds of operations, which
all have the operands of the operation and share its solutions:
- <b>the Jacobian</b>: the operation of order 1 (mc::FFNLPSLV::order), with
  \f$(1+2n_x+n_g)\,n_p\f$ results, the derivative of result \f$k\f$ in parameter \f$i\f$ at
  position \f$k\,n_p+i\f$. It takes \f$\min(n_p, n_x+n_g)\f$ linear solves with the factors of
  the sensitivity system -- one per parameter, or one transposed solve per variable and
  constraint -- and the differentiation then forms the products of its results with the
  tangents or adjoints, in each sweep;
- with mc::NLPSLV::Options::TANGENT, in forward mode (FAD, SFAD, DFAD), <b>the directional
  derivative</b> along the tangents of the parameter values (mc::FFNLPSLV::TANGENT kind), with
  \f$1+2n_x+n_g\f$ results: one linear solve per sweep;
- with mc::NLPSLV::Options::ADJOINT, in backward mode (BAD, SBAD, DBAD), <b>the adjoint</b> of
  the parameter values for the adjoints of the results (mc::FFNLPSLV::ADJOINT kind), with
  \f$n_p\f$ results: one transposed linear solve per sweep.

The directional derivative and the adjoint are used where they take no more linear solves than
the Jacobian, that is where the number of sweeps through the operation -- as many as the
independents it depends on in forward mode, or the dependents computed from it in backward
mode, and one for DFAD or DBAD -- is no more than \f$\min(n_p, n_x+n_g)\f$; the Jacobian is
used otherwise. The factors of the sensitivity system are kept with each solution, so that a
sweep takes one solve with them and nothing more: the Jacobian is only computed if an operation
of order 1 is evaluated (mc::NLPMAP::Result::jac_ready). In numerical AD, the forward mode
(<tt>FADType<double></tt>) follows the same rule, with one linear solve per direction under
mc::NLPSLV::Options::TANGENT; the backward mode (<tt>BADType<double></tt>) uses the Jacobian,
the adjoints of the results being only known after the evaluation.

Only the first order is implemented (mc::NLPMAP::MAXORDER = 1): the differentiation of the
operations of order 1, and of the directional derivatives and adjoints, is refused (UNDEF). The
evaluation and differentiation of the operations of order \f$m\f$ are written for any order, so
that a higher order only takes its derivatives in mc::NLPSENS and mc::NLPMAP::Result. For now, a
solver that needs the Hessian of a model with this operation (e.g. IPOPT with HESSMETH=EXACT)
cannot be set up; and the model of the NLP may itself hold an mc::FFNLPSLV operation on its
parameters, but not on its variables, since the sensitivity analysis needs the second-order
derivatives of the model in its variables.

\section sec_FFNLPSLV_init Where do the solves start from?

As a function of its parameters, a local solution is only defined once the solver always
converges to the same solution branch. Every solve therefore starts from the same point by
default: the initial point of the mc::NLPSLV object (mc::NLPSLV::set_varini, or read with the
model), or that of the solver without one. Otherwise:
- An initial point may be given as operands, after the parameter values: values, variables or
  expressions of the DAG, for all the variables. The results have no derivative in these
  operands -- the solution does not depend on where the solver started from, as long as it
  converges to the same solution branch -- and no dependence on them is reported. Where the
  NLP has several local solutions, the results are however discontinuous in these operands, so
  that they are best kept for initial points that are data, rather than functions of the
  variables of an outer optimization.
- With mc::NLPSLV::Options::WARMSTART, a solve that is given no initial point starts from the
  previous solution, which is faster along a path of parameter values but makes the result
  depend on that path where the NLP has several local solutions.
- With mc::NLPSLV::Options::NSAM, the result is the best local solution of a multistart search
  from that many points within the variable bounds (mc::NLPSLV::solve with a number of
  samples), whatever the initial point. The points are the same in every search, so that the
  result remains a function of the parameters; but the best local solution may change from one
  branch to another as the parameters vary, where the result is discontinuous.

\section sec_FFNLPSLV_copy How are the solver, its copies and its options managed?

The solver has one home per DAG (see mc::FFHOME), as the network of mc::FFANN does: the solver
that the DAG uses, and a cache of the latest solutions, shared by every operation on that
solver in that DAG -- on whichever operands, and the operations that differentiation makes --
so that the value and the derivatives at the same parameter values (and initial point) need one
solve. The copy policy is that of mc::FFANN:
- COPY (default): the DAG holds a copy of the solver, as it is set up when the operation is
  defined (mc::NLPSLV::deep_copy_from, in a DAG of its own), with its initial point and its
  options: one copy per DAG, made on the first insertion of the solver there. The mc::NLPSLV
  object and its DAG are not used afterwards. The operation may be evaluated from several
  threads at once: each concurrent evaluation works on a copy of its own of that solver, made
  the first time it is needed. The solver is found again in the DAG by its stamp
  (mc::NLPSLV::uid): a solver set up again, or given another initial point, is another
  operation.
- SHALLOW: the mc::NLPSLV object itself is used, and must outlive the DAG. Concurrent
  evaluations are run one at a time.
- TRANSFER: the mc::NLPSLV object is held by the DAG and deleted with it; as for COPY,
  concurrent evaluations work on copies of it.

The options of the operations are those of the solver that the DAG holds, returned by
mc::FFNLPSLV::NLP after the operation is defined -- <tt>OpNLP.NLP().options</tt> -- and they may
be changed there after the insertion: mc::NLPSLV::Options::TANGENT and ADJOINT at the next
differentiation; the options of the solves (NSAM, WARMSTART, CACHESIZE, SENS and those of the
solver: tolerances, iteration and time limits, display, ...) at the next solve. A solution in the
cache is reused for the same parameter values only where the options give the same solutions
(mc::NLPSLV::Options::same_solution): the options of the solves but those of display (DISPLEVEL,
LOGFILE) and of the operations (TANGENT, ADJOINT, CACHESIZE). After a change of a tolerance, say,
the parameter values are solved again; mc::FFNLPSLV::reset empties the cache and resets the
counters. Options read by mc::NLPSLV::setup -- mc::NLPSLV::Options::SOLVER and GRADMETH -- take
effect after a new setup, which throws until then. A new mc::NLPSLV::setup of that solver -- to change the solver, say -- is
followed by the operations of the DAG, whose solver copies and sensitivity analysis are made
again. Under COPY, changes made to the original solver after the insertion are not seen.

A copy of the DAG (mc::FFGraph::insert from it) has homes of its own, with copies of the solvers
and of their options at the time of the copy, and caches of its own -- as does the DAG of a
solver whose model holds the operation, in the solver copies made by mc::NLPSLV::setup and
mc::NLPSLV::deep_copy_from. mc::FFNLPSLV::stats counts the solves of the operations of one DAG;
mc::FFNLPSLV::stats_all adds those of the operations made from them in other DAGs.

The sensitivity analysis needs Eigen (include directory only; sparse LU and QR factorizations,
in the parts of Eigen under the MPL2 license).
*/

#ifndef CANON__FFNLPSLV_HPP
#define CANON__FFNLPSLV_HPP

#include <string>
#include <sstream>
#include <iomanip>
#include <algorithm>
#include <vector>
#include <list>
#include <memory>
#include <mutex>
#include <thread>
#include <atomic>
#include <map>
#include <condition_variable>
#include <limits>
#include <typeinfo>
#include <cstdlib>
#if defined(__GNUG__)
  #include <cxxabi.h>
#endif

#include "nlpslv.hpp"
#include "nlpsens.hpp"

#include "ffhome.hpp"
#include "mcfadbad.hpp"
#include "ffdep.hpp"
#include "ffinv.hpp"
#include "ffexpr.hpp"

namespace mc
{

////////////////////////////////////////////////////////////////////////
//! @brief C++ class for the solution map of a parametric nonlinear program
////////////////////////////////////////////////////////////////////////
//! mc::NLPMAP is a C++ class computing the local solution of a
//! nonlinear program and its first-order derivatives as functions of
//! the parameters of the program, with mc::NLPSLV and mc::NLPSENS:
//! all of them, in a direction of the parameters, or their adjoint. It
//! is the object that the operations mc::FFNLPSLV on a solver share in
//! a DAG, and can be evaluated from several threads. It reads the
//! options of its solver (mc::NLPSLV::Options: NSAM, WARMSTART,
//! CACHESIZE, SENS and those of the solves) at each solve. Further
//! details can be found at: \ref page_FFNLPSLV
////////////////////////////////////////////////////////////////////////
class NLPMAP
{
public:

  //! @brief Use of the mc::NLPSLV object
  enum POLICY_TYPE{
    SHALLOW=0,    //!< The mc::NLPSLV object is used (without ownership)
    COPY=1,       //!< A copy of the mc::NLPSLV object is made, and copies of that copy are used
    TRANSFER=-1,  //!< The mc::NLPSLV object is used (with ownership)
    PROTOTYPE=2   //!< Copies of the mc::NLPSLV object are used, which is not run itself (without ownership)
  };

  //! @brief NLPMAP exceptions
  class Exceptions
  {
  public:
    //! @brief Enumeration type for NLPMAP exceptions
    enum TYPE{
      SETUP=0,     //!< NLP solver not set up, or NLP model without parameter, variable or objective
      SIZE,        //!< Wrong number of operands, results or initial values
      SOLVE,       //!< The NLP solver did not return a solution
      SENS,        //!< The solution is not differentiable, or not accurate enough
      UNDEF,       //!< Feature not available: second-order derivatives, bounds and relaxations, multistart search in this build
      INTERN=-33   //!< Internal error
    };
    //! @brief Constructor for error <a>ierr</a>, with an optional message
    Exceptions( TYPE ierr, std::string const& msg="" ) : _ierr( ierr ), _msg( msg ){}
    //! @brief Error flag
    int ierr() const { return _ierr; }
    //! @brief Error description
    std::string what() const {
      std::string w;
      switch( _ierr ){
        case SETUP: w = "NLPMAP::Exceptions  NLP solver or model not set up"; break;
        case SIZE:  w = "NLPMAP::Exceptions  Inconsistent size"; break;
        case SOLVE: w = "NLPMAP::Exceptions  No solution of the NLP"; break;
        case SENS:  w = "NLPMAP::Exceptions  No derivative of the NLP solution"; break;
        case UNDEF: w = "NLPMAP::Exceptions  Feature not available"; break;
        case INTERN:
        default:    w = "NLPMAP::Exceptions  Internal error"; break;
      }
      return _msg.empty()? w: w + ": " + _msg;
    }
  private:
    TYPE        _ierr;
    std::string _msg;
  };

  //! @brief Solution of the NLP for given parameter values
  struct Result
  {
    //! @brief Parameter values
    std::vector<double> p;
    //! @brief Initial point given with the parameter values (empty if none)
    std::vector<double> x0;
    //! @brief Status of the solver
    NLPSLV::STATUS stat;
    //! @brief Status of the sensitivity analysis (ABORTED if the solver returned no solution)
    NLPSENS::STATUS sens;
    //! @brief Description of the outcome, where either status is not SUCCESSFUL
    std::string msg;
    //! @brief Optimal value, solution point, constraint multipliers and bound multipliers: those
    //!        of the refined solution if sens is SUCCESSFUL, those of the solver otherwise;
    //!        empty if the solver returned no solution
    std::vector<double> val;
    //! @brief Linearization of the solution, with the factors of the sensitivity system: the
    //!        derivatives in any direction, and their adjoint; null unless sens is SUCCESSFUL
    std::shared_ptr<NLPSENS::Linearization const> lin;
    //! @brief Options of the solve: multistart, warm start, sensitivity analysis
    unsigned nsam;
    bool warm;
    NLPSENS_OPTIONS sensopt;
    //! @brief Options of the solver at the solve: a solution is reused for the options that give
    //!        the same solutions (mc::NLPSLV::Options::same_solution)
    std::shared_ptr<NLPSLV::Options const> opts;
    //! @brief Stamp of the solver at the solve
    size_t gen;

    //! @brief Derivatives, that of result k in parameter i at position k*np+i; empty unless sens
    //!        is SUCCESSFUL. Computed on the first call, from the linearization
    std::vector<double> const& jac
      ()
      const
      {
        std::call_once( _jflag, [this](){
          if( !lin ) return;
          std::vector<double> J( lin->nout()*lin->np() );
          if( lin->jacobian( J.data() ) ) _jac.swap( J );
          _jready = true;
        });
        return _jac;
      }
    //! @brief Whether jac() has been computed
    bool jac_ready
      ()
      const
      { return _jready.load(); }
    //! @brief Derivatives of a given order: val for 0, jac() for 1, and that of entry r of order
    //!        m in parameter i at position r*np+i of order m+1
    std::vector<double> const& der
      ( unsigned const order )
      const
      { return order == 0? val: order == 1? jac(): higher.at( order-2 ); }
    //! @brief Derivatives of orders 2 and above (none for now: see MAXORDER)
    std::vector<std::vector<double>> higher;

    Result() : stat( NLPSLV::ABORTED ), sens( NLPSENS::ABORTED ), nsam( 0 ), warm( false ), gen( 0 ) {}

  private:
    mutable std::once_flag _jflag;
    mutable std::vector<double> _jac;
    mutable std::atomic<bool> _jready{ false };
  };

  //! @brief Highest order of the derivatives that are implemented
  static constexpr unsigned MAXORDER = 1;

  //! @brief Counters
  struct Stats
  {
    //! @brief Number of NLP solves
    size_t nsolve;
    //! @brief Number of evaluations answered from the cache
    size_t nhit;
    //! @brief Number of solver copies made for concurrent evaluations
    size_t ncopy;
    //! @brief Number of directional derivatives and adjoints computed (one linear solve each)
    size_t ntan, nadj;
  };

  //! @brief Counters shared by solution maps: see stats_all
  struct Tally
  {
    std::mutex mtx;
    Stats stats{ 0, 0, 0, 0, 0 };
  };

  //! @brief Constructor for the solver nlp, which must be set up, with the policy policy
  NLPMAP
    ( NLPSLV* nlp, int const policy=COPY );

  //! @brief Destructor
  ~NLPMAP
    ();

  NLPMAP( NLPMAP const& ) = delete;
  NLPMAP& operator=( NLPMAP const& ) = delete;

  //! @brief Solver whose model and options are used: the copy (COPY), or the solver given
  NLPSLV& model
    ()
    const
    { return *_model; }

  //! @brief Number of parameters
  size_t np() const { return _nP; }
  //! @brief Number of variables
  size_t nx() const { return _nX; }
  //! @brief Number of constraints (not counting those flagged as redundant)
  size_t ng() const { return _nG; }
  //! @brief Number of results: optimal value, solution point, constraint and bound multipliers
  size_t nout() const { return 1 + 2*_nX + _nG; }
  //! @brief Number of derivatives of a given order of the results: nout*np^order
  size_t nder( unsigned const order ) const { size_t n = nout(); for( unsigned m=0; m<order; m++ ) n *= _nP; return n; }
  //! @brief Number of linear solves that the derivatives in all the parameters take
  size_t nsolve_jac() const { return std::min( _nP, _nX+_nG ); }

  //! @brief Position of the optimal value in the results
  size_t pos_f() const { return 0; }
  //! @brief Position of variable j in the results
  size_t pos_x( size_t const j=0 ) const { return 1 + j; }
  //! @brief Position of the multiplier of constraint i in the results
  size_t pos_uf( size_t const i=0 ) const { return 1 + _nX + i; }
  //! @brief Position of the multiplier of the bounds of variable j in the results
  size_t pos_ux( size_t const j=0 ) const { return 1 + _nX + _nG + j; }

  //! @brief Number of results for the solver nlp
  static size_t nout
    ( BASE_NLP const& nlp )
    {
      size_t nG = 0;
      for( bool const red : std::get<3>( nlp.ctr() ) ) nG += !red;
      return 1 + 2*nlp.var().size() + nG;
    }

  //! @brief Solution for the parameter values p (size np), from the cache or by solving the NLP
  //!        from the point x0 (size nx) if given. Does not throw for a solve or a sensitivity
  //!        analysis that is not successful
  std::shared_ptr<Result const> solve
    ( double const* p, double const* x0=nullptr );

  //! @brief Results val (size nout) for the parameter values p -- throws SOLVE
  void eval
    ( double const* p, double* val, double const* x0=nullptr )
    { der( p, 0, val, x0 ); }

  //! @brief Derivatives jac (size nout*np, that of result k in parameter i at position k*np+i)
  //!        for the parameter values p -- throws SOLVE or SENS
  void grad
    ( double const* p, double* jac, double const* x0=nullptr )
    { der( p, 1, jac, x0 ); }

  //! @brief Derivatives out (size nout) of the results in the direction d (size np) of the
  //!        parameters at the parameter values p: one linear solve -- throws SOLVE or SENS
  void tang
    ( double const* p, double const* d, double* out, double const* x0=nullptr );

  //! @brief Adjoint out (size np) of the parameters for the weights w (size nout) of the
  //!        results at the parameter values p: one transposed linear solve -- throws SOLVE or SENS
  void adj
    ( double const* p, double const* w, double* out, double const* x0=nullptr );

  //! @brief Derivatives of a given order (size nder(order); the results for order 0) for the
  //!        parameter values p -- throws SOLVE, SENS, or UNDEF above MAXORDER
  void der
    ( double const* p, unsigned const order, double* out, double const* x0=nullptr );

  //! @brief Solution for the parameter values p, differentiable if order is not zero -- throws
  //!        SOLVE, SENS if derivatives are needed, or UNDEF above MAXORDER
  std::shared_ptr<Result const> get
    ( double const* p, unsigned const order, double const* x0=nullptr );

  //! @brief Latest solution computed (null before any)
  std::shared_ptr<Result const> last
    ()
    const
    { std::lock_guard<std::mutex> lock( _mtx ); return _last; }

  //! @brief Counters
  Stats stats
    ()
    const
    { std::lock_guard<std::mutex> lock( _mtx ); return _stats; }

  //! @brief Counters summed over this solution map and those that share its tally: in
  //!        mc::FFNLPSLV, the maps of the operations made from it in other DAGs -- copies of the
  //!        DAG, and solver copies whose model holds the operation -- and of their copies in turn.
  //!        Not reset by reset
  Stats stats_all
    ()
    const
    { std::lock_guard<std::mutex> lock( _tally->mtx ); return _tally->stats; }

  //! @brief Tally of the counters of this solution map
  std::shared_ptr<Tally> const& tally
    ()
    const
    { return _tally; }

  //! @brief Count in the tally tally from now on, with the counts so far
  void join_tally
    ( std::shared_ptr<Tally> const& tally )
    {
      std::lock_guard<std::mutex> lock( _mtx );
      if( !tally || tally == _tally ) return;
      std::lock_guard<std::mutex> lockt( tally->mtx );
      tally->stats.nsolve += _stats.nsolve; tally->stats.nhit += _stats.nhit; tally->stats.ncopy += _stats.ncopy;
      tally->stats.ntan += _stats.ntan; tally->stats.nadj += _stats.nadj;
      _tally = tally;
    }

  //! @brief Reset the counters and empty the cache
  void reset
    ()
    {
      std::lock_guard<std::mutex> lock( _mtx );
      _stats = Stats{ 0, 0, _stats.ncopy, 0, 0 };
      _cache.clear(); _recent.clear(); _last.reset();
    }

  //! @brief Name of a solver status
  static std::string name
    ( NLPSLV::STATUS const stat )
    {
      switch( stat ){
        case NLPSLV::SUCCESSFUL:  return "SUCCESSFUL";
        case NLPSLV::INFEASIBLE:  return "INFEASIBLE";
        case NLPSLV::UNBOUNDED:   return "UNBOUNDED";
        case NLPSLV::INTERRUPTED: return "INTERRUPTED";
        case NLPSLV::FAILURE:     return "FAILURE";
        default:                  return "ABORTED";
      }
    }

  //! @brief Name of a sensitivity analysis status
  static std::string name
    ( NLPSENS::STATUS const stat )
    {
      switch( stat ){
        case NLPSENS::SUCCESSFUL: return "SUCCESSFUL";
        case NLPSENS::NOTKKT:     return "NOTKKT";
        case NLPSENS::DEGENERATE: return "DEGENERATE";
        case NLPSENS::SINGULAR:   return "SINGULAR";
        case NLPSENS::NOTSTRICT:  return "NOTSTRICT";
        default:                  return "ABORTED";
      }
    }

private:

  //! @brief Solver with its sensitivity analysis, used by one evaluation at a time
  struct Worker
  {
    //! @brief DAG of the solver copy (null where the solver given is used)
    std::unique_ptr<FFGraph> dag;
    //! @brief Solver copy (null where the solver given is used)
    std::unique_ptr<NLPSLV> copy;
    //! @brief Solver
    NLPSLV* nlp;
    //! @brief Sensitivity analysis
    NLPSENS sens;
    //! @brief Previous solution point
    std::vector<double> xlast;
    //! @brief Whether an evaluation is using it
    bool busy;
    //! @brief Stamp of the solver it was made for, and its sensitivity analysis set up for
    size_t gen;

    Worker() : nlp( nullptr ), busy( false ), gen( 0 ) {}
    // the solver copy goes before its DAG
    ~Worker() { copy.reset(); dag.reset(); }
  };

  //! @brief Sizes
  size_t _nP, _nX, _nG;
  //! @brief Whether the solver given is deleted with this object
  bool _own;
  //! @brief Solver given (deleted with this object if _own)
  NLPSLV* _given;
  //! @brief Copy of the solver given (COPY)
  std::unique_ptr<FFGraph> _copydag;
  std::unique_ptr<NLPSLV> _copy;
  //! @brief Solver whose model and options are used: _copy (COPY), or the solver given
  NLPSLV* _model;
  //! @brief Whether that solver is run itself (SHALLOW, TRANSFER), or copies of it (COPY, PROTOTYPE)
  bool _single;
  //! @brief Sensitivity analysis that those of the solver copies are copied from (COPY, PROTOTYPE)
  NLPSENS _protosens;
  //! @brief Stamp of the model the analysis was set up for
  size_t _gen;

  //! @brief Workers, cache, latest solution and counters, under _mtx
  mutable std::mutex _mtx;
  std::condition_variable _cv;
  std::vector<std::unique_ptr<Worker>> _workers;
  std::list<std::shared_ptr<Result const>> _cache;
  //! @brief Latest solution used by each thread: kept whatever the other threads solve meanwhile
  std::map<std::thread::id, std::shared_ptr<Result const>> _recent;
  std::shared_ptr<Result const> _last;
  //! @brief Options of the solver at the latest solve or lookup, shared by the solutions computed
  //!        with them
  std::shared_ptr<NLPSLV::Options const> _opts;
  Stats _stats;
  std::shared_ptr<Tally> _tally;

  //! @brief Count an event in member m of the counters and of the tally, with _mtx held
  void _count
    ( size_t Stats::* m )
    {
      ++( _stats.*m );
      std::lock_guard<std::mutex> lock( _tally->mtx );
      ++( _tally->stats.*m );
    }

  //! @brief Set up the sensitivity analysis sens for the solver nlp, and record its sizes
  void _setup
    ( NLPSENS& sens, NLPSLV const& nlp );

  //! @brief Follow a new setup of the model, with _mtx held: analysis set up again, solver
  //!        copies and solutions of the previous model dropped
  void _refresh
    ();

  //! @brief Worker reserved for the caller, with _mtx held through lock
  Worker* _acquire
    ( std::unique_lock<std::mutex>& lock );

  //! @brief Give back worker w, with _mtx held
  void _release
    ( Worker* w );

  //! @brief Solve and analyse with worker w, without _mtx
  std::shared_ptr<Result> _run
    ( Worker& w, double const* p, double const* x0, NLPSLV::Options const& opt )
    const;

  //! @brief Whether a solution is for the parameter values p, the initial point x0 and the
  //!        options opt, with the current model
  bool _same
    ( Result const& res, double const* p, double const* x0, NLPSLV::Options const& opt )
    const
    {
      return res.gen == _gen
          && ( res.opts == _opts || ( res.opts && res.opts->same_solution( opt ) ) )
          && std::equal( p, p+_nP, res.p.begin() )
          && ( x0? res.x0.size() == _nX && std::equal( x0, x0+_nX, res.x0.begin() ): res.x0.empty() );
    }

  //! @brief Differentiable solution for the parameter values p (throws SOLVE or SENS)
  std::shared_ptr<Result const> _differentiable
    ( double const* p, double const* x0 );

  //! @brief Parameter values as text
  std::string _ptext
    ( double const* p )
    const
    {
      std::ostringstream os;
      os << std::setprecision(8) << "p = (";
      for( size_t i=0; i<_nP; i++ ) os << ( i? ", ": "" ) << p[i];
      os << ")";
      return os.str();
    }
};

//! @brief The message of mc::NLPMAP::Exceptions in the record of the evaluations that fail inside an NLP solver
//! (mc::NLPEVALERR): an FFNLPSLV operation in the model of an NLP throws it where its NLP has no solution
inline bool const NLPMAP_EVALERR_TRANSLATOR = NLPEVALERR::add_translator<NLPMAP::Exceptions>();

inline
NLPMAP::NLPMAP
( NLPSLV* nlp, int const policy )
: _nP( 0 ), _nX( 0 ), _nG( 0 ), _own( false ), _given( nlp ), _model( nlp ), _single( policy <= 0 ), _gen( 0 ),
  _stats{ 0, 0, 0, 0, 0 }, _tally( std::make_shared<Tally>() )
{
  if( !nlp ) throw Exceptions( Exceptions::SETUP, "no NLP solver" );

  if( policy == COPY ){
    _copydag = std::make_unique<FFGraph>();
    _copy    = std::make_unique<NLPSLV>();
    bool ok = false;
    try{ ok = _copy->deep_copy_from( *nlp, *_copydag ); }
    catch( NLPSLV::Exceptions const& e ){ throw Exceptions( Exceptions::SETUP, e.what() ); }
    if( !ok ) throw Exceptions( Exceptions::SETUP, "the NLP solver is not set up: call its setup() before defining the operation" );
    _model = _copy.get();
  }
  else if( policy != PROTOTYPE && policy != SHALLOW && policy != TRANSFER )
    throw Exceptions( Exceptions::SETUP, "unknown policy " + std::to_string( policy ) );

  if( _single ){
    _workers.push_back( std::make_unique<Worker>() );
    _workers.back()->nlp = _model;
    _setup( _workers.back()->sens, *_model );
    _workers.back()->gen = _model->uid();
  }
  else
    _setup( _protosens, *_model );
  _gen = _model->uid();
  _own = ( policy == TRANSFER );
}

inline
NLPMAP::~NLPMAP
()
{
  _workers.clear();
  _copy.reset();
  _copydag.reset();
  if( _own ) delete _given;
}

inline void
NLPMAP::_setup
( NLPSENS& sens, NLPSLV const& nlp )
{
  sens.options = nlp.options.SENS;
  if( !sens.setup( nlp ) )
    throw Exceptions( Exceptions::SETUP, "the NLP model has no variable or no objective" );
  if( !sens.np() ) throw Exceptions( Exceptions::SETUP, "the NLP model has no parameter" );
  if( _gen && ( sens.np() != _nP || sens.nx() != _nX || sens.ng() != _nG ) )
    throw Exceptions( Exceptions::SIZE, "the NLP model set up again has other sizes: "
      + std::to_string( sens.np() ) + " parameters, " + std::to_string( sens.nx() ) + " variables and "
      + std::to_string( sens.ng() ) + " constraints, for " + std::to_string( _nP ) + ", " + std::to_string( _nX )
      + " and " + std::to_string( _nG ) );
  _nP = sens.np();
  _nX = sens.nx();
  _nG = sens.ng();
}

inline void
NLPMAP::_refresh
()
{
  size_t const uid = _model->uid();
  if( uid == _gen ) return;
  // the solver copies of the previous model go once they are idle, and its solutions now
  if( !_single ){
    _setup( _protosens, *_model );
    _workers.erase( std::remove_if( _workers.begin(), _workers.end(),
      [uid]( std::unique_ptr<Worker> const& w ){ return !w->busy && w->gen != uid; } ), _workers.end() );
  }
  _gen = uid;
  _cache.clear();
  _recent.clear();
}

inline NLPMAP::Worker*
NLPMAP::_acquire
( std::unique_lock<std::mutex>& lock )
{
  for(;;){
    for( auto& w : _workers ){
      if( w->busy ) continue;
      if( _single && w->gen != _gen ){ // the solver given, set up again
        _setup( w->sens, *w->nlp );
        w->gen = _gen;
      }
      if( w->gen != _gen ) continue;
      w->busy = true;
      return w.get();
    }
    // every worker is busy: one more copy, or wait for the solver given
    if( !_single ) break;
    _cv.wait( lock );
  }

  auto w = std::make_unique<Worker>();
  w->dag  = std::make_unique<FFGraph>();
  w->copy = std::make_unique<NLPSLV>();
  bool ok = false;
  try{ ok = w->copy->deep_copy_from( *_model, *w->dag ) && w->sens.setup( _protosens ); }
  catch( NLPSLV::Exceptions const& e ){ throw Exceptions( Exceptions::INTERN, e.what() ); }
  if( !ok ) throw Exceptions( Exceptions::SETUP, "copy of the NLP solver: it is not set up" );
  w->nlp  = w->copy.get();
  w->busy = true;
  w->gen  = _gen;
  _workers.push_back( std::move( w ) );
  _count( &Stats::ncopy );
  return _workers.back().get();
}

inline void
NLPMAP::_release
( Worker* w )
{
  w->busy = false;
  if( w->gen != _gen && !_single )
    _workers.erase( std::remove_if( _workers.begin(), _workers.end(),
      [w]( std::unique_ptr<Worker> const& v ){ return v.get() == w; } ), _workers.end() );
}

inline std::shared_ptr<NLPMAP::Result>
NLPMAP::_run
( Worker& w, double const* p, double const* x0, NLPSLV::Options const& opt )
const
{
  auto res = std::make_shared<Result>();
  res->p.assign( p, p+_nP );
  if( x0 ) res->x0.assign( x0, x0+_nX );
  res->stat    = NLPSLV::ABORTED;
  res->sens    = NLPSENS::ABORTED;
  res->nsam    = opt.NSAM;
  res->warm    = opt.WARMSTART;
  res->sensopt = opt.SENS;
  res->gen     = w.gen;

  // A solver copy takes the options of the model at each solve
  if( w.nlp != _model ) w.nlp->options = opt;

  // Initial point: the given one, else the previous solution of this solver copy for a warm
  // start, else that of the solver (mc::NLPSLV::set_varini) -- unless multistart
  bool const warm = ( !opt.NSAM && !x0 && opt.WARMSTART && w.xlast.size() == _nX );
  if( warm ) x0 = w.xlast.data();

  try{
    if( opt.NSAM ) w.nlp->solve( (size_t)opt.NSAM, (double const*)nullptr, (double const*)nullptr, p );
    else           w.nlp->solve( x0, nullptr, nullptr, p, warm );
    res->stat = w.nlp->get_status();
  }
  catch( NLPSLV::Exceptions const& e ){
    switch( e.ierr() ){
      case NLPSLV::Exceptions::SETUP:       throw Exceptions( Exceptions::SETUP, e.what() );
      case NLPSLV::Exceptions::UNAVAILABLE:
      case NLPSLV::Exceptions::UNSUPPORTED: throw Exceptions( Exceptions::UNDEF, e.what() );
      default:                              throw Exceptions( Exceptions::SOLVE, e.what() );
    }
  }
  SOLUTION_OPT const& sol = w.nlp->solution();
  if( res->stat != NLPSLV::SUCCESSFUL || sol.x.size() != _nX || sol.f.empty() ){
    if( res->stat == NLPSLV::SUCCESSFUL ) res->stat = NLPSLV::FAILURE;
    res->msg = "the solver " + NLPSLV::name( w.nlp->solver() ) + " returned the status " + name( res->stat )
             + " for " + _ptext( p );
    w.xlast.clear();
    return res;
  }
  w.xlast = sol.x;

  // Sensitivity analysis, with refinement of the solution: the factors of the sensitivity
  // system are kept with the solution, and the derivatives computed from them on demand
  w.sens.options = opt.SENS;
  w.sens.options.JACOBIAN = false;
  res->sens = w.sens.analyze( sol );
  size_t const nout = this->nout();
  res->val.assign( nout, std::numeric_limits<double>::quiet_NaN() );
  if( res->sens != NLPSENS::SUCCESSFUL ){
    res->msg = "sensitivity analysis " + name( res->sens ) + " for " + _ptext( p ) + ": " + w.sens.message();
    res->val[0] = sol.f[0];
    for( size_t j=0; j<_nX; j++ ) res->val[pos_x(j)] = sol.x[j];
    if( sol.uf.size() == 1+_nG ) for( size_t i=0; i<_nG; i++ ) res->val[pos_uf(i)] = sol.uf[1+i];
    if( sol.ux.size() == _nX )   for( size_t j=0; j<_nX; j++ ) res->val[pos_ux(j)] = sol.ux[j];
    return res;
  }

  res->val[0] = w.sens.f();
  for( size_t j=0; j<_nX; j++ ) res->val[pos_x(j)]  = w.sens.x()[j];
  for( size_t i=0; i<_nG; i++ ) res->val[pos_uf(i)] = w.sens.uf()[i];
  for( size_t j=0; j<_nX; j++ ) res->val[pos_ux(j)] = w.sens.ux()[j];
  res->lin = w.sens.linearization();
  return res;
}

inline std::shared_ptr<NLPMAP::Result const>
NLPMAP::solve
( double const* p, double const* x0 )
{
  if( !p ) throw Exceptions( Exceptions::SIZE, "no parameter values" );

  std::unique_lock<std::mutex> lock( _mtx );
  _refresh();
  NLPSLV::Options const opt = _model->options;
  // the options of the solver, shared with the solutions of the previous solves where they give
  // the same solutions: a change of a tolerance, say, makes those solutions stale
  if( !_opts || !_opts->same_solution( opt ) ) _opts = std::make_shared<NLPSLV::Options const>( opt );
  std::shared_ptr<NLPSLV::Options const> const opts = _opts;
  std::thread::id const tid = std::this_thread::get_id();
  auto const recent = _recent.find( tid );
  if( recent != _recent.end() && _same( *recent->second, p, x0, opt ) ){
    _count( &Stats::nhit );
    return recent->second;
  }
  for( auto it=_cache.begin(); it!=_cache.end(); ++it ){
    if( !_same( **it, p, x0, opt ) ) continue;
    _cache.splice( _cache.begin(), _cache, it );
    _recent[tid] = _cache.front();
    _count( &Stats::nhit );
    return _cache.front();
  }
  Worker* w = _acquire( lock );
  lock.unlock();

  // The worker goes back whatever happens in the solve
  std::shared_ptr<Result const> res;
  try{
    auto r = _run( *w, p, x0, opt );
    r->opts = opts;
    res = r;
  }
  catch(...){
    lock.lock();
    _release( w );
    lock.unlock();
    _cv.notify_one();
    throw;
  }

  lock.lock();
  _release( w );
  _count( &Stats::nsolve );
  _last = res;
  if( opt.CACHESIZE ){
    _cache.push_front( res );
    while( _cache.size() > opt.CACHESIZE ) _cache.pop_back();
    if( _recent.size() >= 256 ) _recent.clear(); // threads that are gone
    _recent[tid] = res;
  }
  else{
    _cache.clear();
    _recent.clear();
  }
  lock.unlock();
  _cv.notify_one();
  return res;
}

inline std::shared_ptr<NLPMAP::Result const>
NLPMAP::get
( double const* p, unsigned const order, double const* x0 )
{
  if( order > MAXORDER )
    throw Exceptions( Exceptions::UNDEF, "derivatives of order " + std::to_string( order )
                      + " of the solution of an NLP are not implemented" );
  if( order ) return _differentiable( p, x0 );
  std::shared_ptr<Result const> res = solve( p, x0 );
  if( res->stat != NLPSLV::SUCCESSFUL ) throw Exceptions( Exceptions::SOLVE, res->msg );
  return res;
}

inline std::shared_ptr<NLPMAP::Result const>
NLPMAP::_differentiable
( double const* p, double const* x0 )
{
  std::shared_ptr<Result const> res = solve( p, x0 );
  if( res->stat != NLPSLV::SUCCESSFUL ) throw Exceptions( Exceptions::SOLVE, res->msg );
  if( res->sens != NLPSENS::SUCCESSFUL || !res->lin ) throw Exceptions( Exceptions::SENS, res->msg );
  return res;
}

inline void
NLPMAP::der
( double const* p, unsigned const order, double* out, double const* x0 )
{
  std::shared_ptr<Result const> res = get( p, order, x0 );
  std::vector<double> const& d = res->der( order );
  if( d.size() != nder( order ) )
    throw Exceptions( Exceptions::SENS, "the sensitivity system could not be solved for " + _ptext( p ) );
  std::copy( d.begin(), d.end(), out );
}

inline void
NLPMAP::tang
( double const* p, double const* d, double* out, double const* x0 )
{
  std::shared_ptr<Result const> res = _differentiable( p, x0 );
  if( !res->lin->tangent( d, out ) )
    throw Exceptions( Exceptions::SENS, "the sensitivity system could not be solved for " + _ptext( p ) );
  std::lock_guard<std::mutex> lock( _mtx );
  _count( &Stats::ntan );
}

inline void
NLPMAP::adj
( double const* p, double const* w, double* out, double const* x0 )
{
  std::shared_ptr<Result const> res = _differentiable( p, x0 );
  if( !res->lin->adjoint( w, out ) )
    throw Exceptions( Exceptions::SENS, "the sensitivity system could not be solved for " + _ptext( p ) );
  std::lock_guard<std::mutex> lock( _mtx );
  _count( &Stats::nadj );
}

//! @brief Copy of a solver for a DAG (mc::FFHOME, policy COPY): a deep copy, with a DAG of its own
template <>
struct ffhome_traits<NLPSLV>
{
  static std::shared_ptr<NLPSLV>
  copy( NLPSLV const& src )
  {
    struct Copy{ FFGraph dag; NLPSLV nlp; }; // the solver goes before its DAG
    auto c = std::make_shared<Copy>();
    bool ok = false;
    try{ ok = c->nlp.deep_copy_from( src, c->dag ); }
    catch( NLPSLV::Exceptions const& e ){ throw NLPMAP::Exceptions( NLPMAP::Exceptions::SETUP, e.what() ); }
    if( !ok )
      throw NLPMAP::Exceptions( NLPMAP::Exceptions::SETUP, "the NLP solver is not set up: call its setup() before defining the operation" );
    return std::shared_ptr<NLPSLV>( c, &c->nlp );
  }
};

////////////////////////////////////////////////////////////////////////
//! @brief C++ class defining the local solution of a nonlinear program and its derivatives as external DAG operations in MC++
////////////////////////////////////////////////////////////////////////
//! mc::FFNLPSLV is a C++ class for the local solution of a parametric
//! nonlinear program, computed by mc::NLPSLV, and for its derivatives
//! in the parameters, as external DAG operations in MC++. An operation
//! has a kind and an order of differentiation: the operation of order
//! 0, which the call operators define, is the solution itself; the
//! operation of order m+1 holds the derivatives of the results of the
//! operation of order m, that of result r in parameter i as its result
//! r*np+i; the operations of kind TANGENT and ADJOINT hold the
//! directional derivative of the solution and its adjoint. The
//! operations on a solver have one home in a DAG, which holds the
//! solver and its solutions (see mc::FFHOME). Further details can be
//! found at: \ref page_FFNLPSLV
////////////////////////////////////////////////////////////////////////
class FFNLPSLV
: public FFHOME<NLPSLV>
{
public:

  //! @brief Kinds of operations
  enum KIND{
    SOLUTION=0,  //!< The solution, or its derivatives of order order() in the parameters
    TANGENT,     //!< The derivatives of the solution in a direction of the parameters
    ADJOINT      //!< The adjoint of the parameters for weights of the results of the solution
  };

  //! @brief Copy policy of the mc::NLPSLV object
  enum POLICY_TYPE{
    SHALLOW  = 0,   //!< The DAG refers to the mc::NLPSLV object, which it does not own
    COPY     = 1,   //!< The DAG holds a copy of the mc::NLPSLV object: one per DAG
    TRANSFER = -1   //!< The DAG holds the mc::NLPSLV object, and deletes it in the end
  };

protected:

  typedef FFHOME<NLPSLV> t_Base;
  // The options of the operations are those of the solver
  using t_Base::options;
  using t_Base::home_options;
  using t_Base::share_options;

  //! @brief Kind of the operation
  KIND _kind;
  //! @brief Order of differentiation (kind SOLUTION)
  unsigned _order;
  //! @brief Whether the operands include an initial point, after the parameter values
  bool _hasx0;

  //! @brief What a home keeps for its operations: the solution map, made on its first use, and
  //!        the tally of the map of the home it was made from in another DAG, if any
  struct Aux
  {
    std::shared_ptr<NLPMAP> map;
    std::shared_ptr<NLPMAP::Tally> tally;
  };

  //! @brief What the home home keeps for its operations, with _mutex() held
  static Aux& _aux
    ( Home& home )
    {
      if( !home.aux ) home.aux = std::make_shared<Aux>();
      return *std::static_pointer_cast<Aux>( home.aux );
    }

  //! @brief Solution map of the home: made on its first use there
  std::shared_ptr<NLPMAP> _map
    ()
    const
    {
      if( !_home )
        throw NLPMAP::Exceptions( NLPMAP::Exceptions::INTERN, "FFNLPSLV: operation without NLP solver" );
      std::lock_guard<std::recursive_mutex> lock( _mutex() );
      Aux& aux = _aux( *_home );
      if( aux.map ) return aux.map;
      // a solver held by the home (COPY, TRANSFER) is a prototype of the solvers that are run;
      // a solver referred to (SHALLOW) is run itself, by one solution map whichever the DAG --
      // the copies of a DAG included -- so that its evaluations are one at a time
      std::shared_ptr<NLPMAP> map;
      if( _home->hold )
        map = std::make_shared<NLPMAP>( _home->obj, NLPMAP::PROTOTYPE );
      else{
        static auto* shared = new std::map<NLPSLV const*, std::weak_ptr<NLPMAP>>;
        for( auto it = shared->begin(); it != shared->end(); )
          it = ( it->second.expired()? shared->erase( it ): std::next( it ) );
        std::weak_ptr<NLPMAP>& wmap = (*shared)[_home->obj];
        map = wmap.lock();
        if( !map ){
          map  = std::make_shared<NLPMAP>( _home->obj, NLPMAP::SHALLOW );
          wmap = map;
        }
      }
      if( aux.tally ) map->join_tally( aux.tally );
      aux.map = map;
      return map;
    }

  //! @brief Home of the solver in the DAG dag of the operands, other than that of this
  //!        operation: its solution map counts in the tally of this one (see stats_all). The
  //!        home is returned, for it to be kept until an operation is inserted there
  std::shared_ptr<Home> _image
    ( FFBase const* dag )
    const
    {
      std::shared_ptr<NLPMAP> map = _map();
      std::lock_guard<std::recursive_mutex> lock( _mutex() );
      std::shared_ptr<Home> image = _home_image( _home, dag );
      Aux& aux = _aux( *image );
      if( aux.map ) aux.map->join_tally( map->tally() );
      else if( !aux.tally ) aux.tally = map->tally();
      return image;
    }

  //! @brief Number of results
  size_t _nres
    ( NLPMAP const& map )
    const
    { return _kind == TANGENT? map.nout(): _kind == ADJOINT? map.np(): map.nder( _order ); }

  //! @brief Number of operands
  size_t _nopd
    ( NLPMAP const& map )
    const
    {
      size_t const n = map.np() + ( _hasx0? map.nx(): 0 );
      return _kind == TANGENT? n + map.np(): _kind == ADJOINT? n + map.nout(): n;
    }

  //! @brief Insert an operation on the solver of parent, of kind kind and order order, with the
  //!        operands pVar
  static FFVar** _derived
    ( FFNLPSLV const& parent, KIND const kind, unsigned const order, size_t const nVar, FFVar const* pVar )
    {
      if( kind == SOLUTION && order > NLPMAP::MAXORDER )
        throw NLPMAP::Exceptions( NLPMAP::Exceptions::UNDEF, "FFNLPSLV: derivatives of order "
          + std::to_string( order ) + " of the solution of an NLP are not implemented" );
      FFNLPSLV op;
      op._join( parent );
      op._kind  = kind;
      op._order = order;
      op._hasx0 = parent._hasx0;
      op.owndata = false;
      op.sparse  = ( kind == SOLUTION && parent._hasx0 );
      std::shared_ptr<NLPMAP> map = op._map();
      return op.insert_external_operation( op, op._nres( *map ), nVar, pVar );
    }

  //! @brief Check the operation and its sizes
  NLPMAP& _check
    ( size_t const nRes, size_t const nVar )
    const
    {
      NLPMAP& map = *_map();
      if( nVar != _nopd( map ) || nRes != _nres( map ) )
        throw NLPMAP::Exceptions( NLPMAP::Exceptions::SIZE, "FFNLPSLV: " + std::to_string( nVar ) + " operands and "
          + std::to_string( nRes ) + " results for " + std::to_string( _nopd( map ) ) + " operands and "
          + std::to_string( _nres( map ) ) + " results" );
      return map;
    }

  //! @brief Attach to the home of the solver pNLP in the DAG of the operands and insert the
  //!        operation in that DAG, with the parameter values pP and, if nX0 is not zero, the
  //!        initial point pX0 as operands
  FFVar** _define
    ( size_t const nP, FFVar const* pP, size_t const nX0, FFVar const* pX0, NLPSLV* pNLP, int const policy )
    {
      std::vector<FFVar> vVar( pP, pP+nP );
      if( nX0 ) vVar.insert( vVar.end(), pX0, pX0+nX0 );
      if( !pNLP ) throw NLPMAP::Exceptions( NLPMAP::Exceptions::SETUP, "FFNLPSLV: no NLP solver" );
      if( vVar.empty() )
        throw NLPMAP::Exceptions( NLPMAP::Exceptions::SIZE, "FFNLPSLV: no parameter value" );
      FFBase* dag = _dag_of( vVar.size(), vVar.data() );
      if( !dag )
        throw NLPMAP::Exceptions( NLPMAP::Exceptions::SIZE, "FFNLPSLV: no operand in a DAG" );
      _attach( dag, pNLP, policy );
      _kind  = SOLUTION;
      _order = 0;
      _hasx0 = ( nX0 > 0 );
      std::shared_ptr<NLPMAP> map = _map();
      if( nP != map->np() )
        throw NLPMAP::Exceptions( NLPMAP::Exceptions::SIZE, "FFNLPSLV: " + std::to_string( nP ) + " parameter values for "
                                  + std::to_string( map->np() ) + " parameters in the NLP model" );
      if( nX0 && nX0 != map->nx() )
        throw NLPMAP::Exceptions( NLPMAP::Exceptions::SIZE, "FFNLPSLV: initial point of " + std::to_string( nX0 )
                                  + " values for " + std::to_string( map->nx() ) + " variables in the NLP model" );
      owndata = false;
      sparse  = _hasx0;
      return insert_external_operation( *this, map->nder( 0 ), vVar.size(), vVar.data() );
    }

  //! @brief Result idep of the operation
  FFVar& _result
    ( FFVar** ppRes, size_t const idep )
    const
    {
      if( idep >= _map()->nout() )
        throw NLPMAP::Exceptions( NLPMAP::Exceptions::SIZE, "FFNLPSLV: result " + std::to_string( idep ) + " of "
                                  + std::to_string( _map()->nout() ) );
      return *ppRes[idep];
    }

  //! @brief Results of the operation
  std::vector<FFVar> _results
    ( FFVar** ppRes )
    const
    {
      std::vector<FFVar> vRes( _map()->nout() );
      for( size_t k=0; k<vRes.size(); k++ ) vRes[k] = *ppRes[k];
      return vRes;
    }

  //! @brief Initial point among the operands, if any
  template <typename U>
  U const* _x0
    ( NLPMAP const& map, U const* vVar )
    const
    { return _hasx0? vVar + map.np(): nullptr; }

  //! @brief Directions or weights among the operands (kinds TANGENT and ADJOINT)
  template <typename U>
  U const* _dir
    ( NLPMAP const& map, U const* vVar )
    const
    { return vVar + map.np() + ( _hasx0? map.nx(): 0 ); }

  //! @brief Refusal of the derivatives of a directional derivative or an adjoint
  void _nosecond
    ()
    const
    {
      throw NLPMAP::Exceptions( NLPMAP::Exceptions::UNDEF, "FFNLPSLV: derivatives of the "
        + std::string( _kind == TANGENT? "directional derivative": "adjoint" )
        + " of the solution of an NLP, of order 2, are not implemented" );
    }

  //! @brief Readable name of a type
  static std::string _typename
    ( std::type_info const& id )
    {
#if defined(__GNUG__)
      int status = 0;
      char* dem = abi::__cxa_demangle( id.name(), nullptr, nullptr, &status );
      std::string const name = ( status == 0 && dem? dem: id.name() );
      std::free( dem );
      return name;
#else
      return id.name();
#endif
    }

public:

  //! @brief Default constructor
  FFNLPSLV
    ()
    : t_Base(), _kind( SOLUTION ), _order( 0 ), _hasx0( false )
    {}

  //! @brief Destructor
  virtual ~FFNLPSLV
    ()
    {}

  //! @brief Copy constructor: the copy shares the home of the solver
  FFNLPSLV
    ( FFNLPSLV const& Op )
    : t_Base( Op ), _kind( Op._kind ), _order( Op._order ), _hasx0( Op._hasx0 )
    {}

  //! @brief Define the operation for the solver pNLP, which must be set up, at the parameter
  //!        values vP: optimal value, solution point, constraint and bound multipliers. Every
  //!        solve starts from the initial point of the solver (mc::NLPSLV::set_varini)
  std::vector<FFVar> operator()
    ( std::vector<FFVar> const& vP, NLPSLV* pNLP, int const policy=COPY )
    { return _results( _define( vP.size(), vP.data(), 0, nullptr, pNLP, policy ) ); }

  //! @brief Define the operation at the parameter values vP, with every solve starting from
  //!        the point vX0
  std::vector<FFVar> operator()
    ( std::vector<FFVar> const& vP, std::vector<FFVar> const& vX0, NLPSLV* pNLP, int const policy=COPY )
    { return _results( _define( vP.size(), vP.data(), vX0.size(), vX0.data(), pNLP, policy ) ); }

  //! @brief Define the operation and return its result idep
  FFVar& operator()
    ( size_t const idep, std::vector<FFVar> const& vP, NLPSLV* pNLP, int const policy=COPY )
    { return _result( _define( vP.size(), vP.data(), 0, nullptr, pNLP, policy ), idep ); }

  //! @brief Define the operation with every solve starting from the point vX0, and return its
  //!        result idep
  FFVar& operator()
    ( size_t const idep, std::vector<FFVar> const& vP, std::vector<FFVar> const& vX0, NLPSLV* pNLP,
      int const policy=COPY )
    { return _result( _define( vP.size(), vP.data(), vX0.size(), vX0.data(), pNLP, policy ), idep ); }

  //! @brief Define the operation and return its results
  FFVar** operator()
    ( size_t const nP, FFVar const* pP, NLPSLV* pNLP, int const policy=COPY )
    { return _define( nP, pP, 0, nullptr, pNLP, policy ); }

  //! @brief Define the operation with every solve starting from the point pX0, and return its
  //!        results
  FFVar** operator()
    ( size_t const nP, FFVar const* pP, size_t const nX0, FFVar const* pX0, NLPSLV* pNLP, int const policy=COPY )
    { return _define( nP, pP, nX0, pX0, pNLP, policy ); }

  //! @brief Define the operation and return its result idep
  FFVar& operator()
    ( size_t const idep, size_t const nP, FFVar const* pP, NLPSLV* pNLP, int const policy=COPY )
    { return _result( _define( nP, pP, 0, nullptr, pNLP, policy ), idep ); }

  //! @brief Define the operation with every solve starting from the point pX0, and return its
  //!        result idep
  FFVar& operator()
    ( size_t const idep, size_t const nP, FFVar const* pP, size_t const nX0, FFVar const* pX0, NLPSLV* pNLP,
      int const policy=COPY )
    { return _result( _define( nP, pP, nX0, pX0, pNLP, policy ), idep ); }

  //! @brief Solver of the DAG: after an insertion, the copy that the DAG holds (policy COPY or
  //!        TRANSFER) or the solver given (SHALLOW), shared by every operation on that solver in
  //!        that DAG -- whose options are those of the operations. Throws before any insertion
  NLPSLV& NLP
    ()
    const
    { return object(); }

  //! @brief Counters of the solves of the operations on the solver of NLP()
  NLPMAP::Stats stats
    ()
    const
    { return _map()->stats(); }

  //! @brief Counters of the solves of the operations on the solver of NLP(), summed with those of
  //!        the operations made from them in other DAGs: copies of the DAG, and solver copies
  //!        whose model holds the operation (see mc::NLPMAP::stats_all)
  NLPMAP::Stats stats_all
    ()
    const
    { return _map()->stats_all(); }

  //! @brief Latest solution computed by the operations on the solver of NLP() (null before any)
  std::shared_ptr<NLPMAP::Result const> last
    ()
    const
    { return _map()->last(); }

  //! @brief Empty the cache of the solutions of the operations on the solver of NLP(), and
  //!        reset the counters. (Not needed after a change of options: a solution is reused
  //!        only for options that give the same solutions)
  void reset
    ()
    { _map()->reset(); }

  //! @brief Solution map of the operations on the solver of NLP()
  NLPMAP& map
    ()
    const
    { return *_map(); }

  //! @brief Kind of the operation
  KIND kind
    ()
    const
    { return _kind; }

  //! @brief Order of differentiation of the operation (kind SOLUTION)
  unsigned order
    ()
    const
    { return _order; }

  // Forward evaluation overloads
  virtual void feval
    ( std::type_info const& idU, unsigned const nRes, void* vRes, unsigned const nVar,
      void const* vVar, unsigned const* mVar ) const
    {
      if( mc::same_type( idU, typeid( FFVar ) ) )
        return eval( nRes, static_cast<FFVar*>( vRes ), nVar, static_cast<FFVar const*>( vVar ), mVar );
      else if( mc::same_type( idU, typeid( FADType<FFVar> ) ) )
        return eval( nRes, static_cast<FADType<FFVar>*>( vRes ), nVar, static_cast<FADType<FFVar> const*>( vVar ), mVar );
      else if( mc::same_type( idU, typeid( FFDep ) ) )
        return eval( nRes, static_cast<FFDep*>( vRes ), nVar, static_cast<FFDep const*>( vVar ), mVar );
      else if( mc::same_type( idU, typeid( FFInv ) ) )
        return eval( nRes, static_cast<FFInv*>( vRes ), nVar, static_cast<FFInv const*>( vVar ), mVar );
      else if( mc::same_type( idU, typeid( double ) ) )
        return eval( nRes, static_cast<double*>( vRes ), nVar, static_cast<double const*>( vVar ), mVar );
      else if( mc::same_type( idU, typeid( FADType<double> ) ) )
        return eval( nRes, static_cast<FADType<double>*>( vRes ), nVar, static_cast<FADType<double> const*>( vVar ), mVar );
      else if( mc::same_type( idU, typeid( BADType<double> ) ) )
        return eval( nRes, static_cast<BADType<double>*>( vRes ), nVar, static_cast<BADType<double> const*>( vVar ), mVar );
      else if( mc::same_type( idU, typeid( FFExpr ) ) )
        return eval( nRes, static_cast<FFExpr*>( vRes ), nVar, static_cast<FFExpr const*>( vVar ), mVar );

      throw NLPMAP::Exceptions( NLPMAP::Exceptions::UNDEF, "FFNLPSLV: no evaluation in type " + _typename( idU )
        + " (bounds and relaxations of the solution of an NLP are not available)" );
    }

  void eval
    ( unsigned const nRes, double* vRes, unsigned const nVar, double const* vVar, unsigned const* mVar ) const;
  void eval
    ( unsigned const nRes, FADType<double>* vRes, unsigned const nVar, FADType<double> const* vVar, unsigned const* mVar ) const;
  void eval
    ( unsigned const nRes, BADType<double>* vRes, unsigned const nVar, BADType<double> const* vVar, unsigned const* mVar ) const;
  void eval
    ( unsigned const nRes, FFVar* vRes, unsigned const nVar, FFVar const* vVar, unsigned const* mVar ) const;
  // for the forward symbolic differentiation of MC++ built with MC__DAG_FADIFF; otherwise, and in
  // backward mode, the symbolic differentiation calls deriv, tangent or adjoint
  void eval
    ( unsigned const nRes, FADType<FFVar>* vRes, unsigned const nVar, FADType<FFVar> const* vVar, unsigned const* mVar ) const;
  void eval
    ( unsigned const nRes, FFDep* vRes, unsigned const nVar, FFDep const* vVar, unsigned const* mVar ) const;
  void eval
    ( unsigned const nRes, FFInv* vRes, unsigned const nVar, FFInv const* vVar, unsigned const* mVar ) const;
  void eval
    ( unsigned const nRes, FFExpr* vRes, unsigned const nVar, FFExpr const* vVar, unsigned const* mVar ) const;

  // Derivatives: the operation of the next order, in every operand (parameter values only)
  void deriv
    ( unsigned const nRes, FFVar const* vRes, unsigned const nVar, FFVar const* vVar, FFVar** vDer ) const;
  // and in the parameter values only (operation with an initial point as operands)
  void deriv
    ( unsigned const nRes, FFVar const* vRes, unsigned const nVar, FFVar const* vVar, FFVar** vDer,
      size_t* nnz, size_t** colnz ) const;

  //! @brief Whether the forward symbolic differentiation inserts the directional derivative of
  //!        the solution (kind TANGENT) in place of its Jacobian: with
  //!        mc::NLPSLV::Options::TANGENT, for no more sweeps than the linear solves of the Jacobian
  bool has_tangent
    ( unsigned const nSweep )
    const
    {
      return _home && _kind == SOLUTION && _order == 0 && _home->obj->options.TANGENT
          && nSweep <= _map()->nsolve_jac();
    }
  //! @brief Directional derivative of the solution along the tangents of the parameter values,
  //!        as an operation of kind TANGENT: the tangents of the initial point, if any, play no
  //!        part
  void tangent
    ( unsigned const nRes, FFVar const* vRes, unsigned const nVar, FFVar const* vVar,
      FFVar const* const* vTan, FFVar* vResTan ) const;

  //! @brief Whether the backward symbolic differentiation inserts the adjoint of the parameter
  //!        values (kind ADJOINT) in place of the Jacobian: with mc::NLPSLV::Options::ADJOINT, for
  //!        no more sweeps than the linear solves of the Jacobian
  bool has_adjoint
    ( unsigned const nSweep )
    const
    {
      return _home && _kind == SOLUTION && _order == 0 && _home->obj->options.ADJOINT
          && nSweep <= _map()->nsolve_jac();
    }
  //! @brief Adjoint of the parameter values for the adjoints of the results, as an operation of
  //!        kind ADJOINT: none for the initial point, if any
  void adjoint
    ( unsigned const nRes, FFVar const* vRes, unsigned const nVar, FFVar const* vVar,
      FFVar const* const* vResAdj, FFVar* vVarAdj ) const;

  // Ordering: by solver home (see mc::FFHOME), then kind and order
  bool lt
    ( FFOp const* op )
    const
    {
      FFNLPSLV const* other = static_cast<FFNLPSLV const*>( op );
      if( !_home || _home != other->_home ) return t_Base::lt( op );
      if( _kind != other->_kind ) return _kind < other->_kind;
      return _order < other->_order;
    }

  // Properties
  std::string name
    ()
    const
    {
      std::ostringstream oss;
      if( _kind == TANGENT )      oss << "Tan";
      else if( _kind == ADJOINT ) oss << "Adj";
      else if( _order )           oss << "D" << _order;
      oss << "NLPSLV[" << data << "]";
      return oss.str();
    }

  //! @brief Return whether or not operation is commutative
  bool commutative
    ()
    const
    { return false; }
};

//
// mc::FFNLPSLV: evaluation. With np parameters, the operands are the np parameter values, then
// the initial point if any, then the direction (kind TANGENT) or the weights (kind ADJOINT); the
// results of kind SOLUTION are the derivatives of order _order, and their own derivatives in the
// parameter values are the derivatives of the next order: that of result r in parameter i at
// position r*np+i
//

inline void
FFNLPSLV::eval
( unsigned const nRes, double* vRes, unsigned const nVar, double const* vVar, unsigned const* mVar )
const
{
  NLPMAP& map = _check( nRes, nVar );
  switch( _kind ){
    case TANGENT: map.tang( vVar, _dir( map, vVar ), vRes, _x0( map, vVar ) ); return;
    case ADJOINT: map.adj( vVar, _dir( map, vVar ), vRes, _x0( map, vVar ) ); return;
    default:      map.der( vVar, _order, vRes, _x0( map, vVar ) ); return;
  }
}

inline void
FFNLPSLV::eval
( unsigned const nRes, FADType<double>* vRes, unsigned const nVar, FADType<double> const* vVar, unsigned const* mVar )
const
{
  NLPMAP& map = _check( nRes, nVar );
  unsigned const nP = map.np();
  std::vector<double> v( nVar );
  unsigned nDir = 0;
  for( unsigned i=0; i<nVar; i++ ){
    v[i] = vVar[i].val();
    if( vVar[i].size() > nDir ) nDir = vVar[i].size();
  }
  if( _kind != SOLUTION ){
    if( nDir ) _nosecond();
    std::vector<double> r( nRes );
    eval( nRes, r.data(), nVar, v.data(), mVar );
    for( unsigned k=0; k<nRes; k++ ) vRes[k] = r[k];
    return;
  }
  // With mc::NLPSLV::Options::TANGENT, one directional derivative per direction, where that
  // takes no more linear solves than the Jacobian
  if( nDir && _order == 0 && _home->obj->options.TANGENT && nDir <= map.nsolve_jac() ){
    double const* x0 = _x0( map, v.data() );
    std::shared_ptr<NLPMAP::Result const> res = map.get( v.data(), 0, x0 );
    std::vector<double> d( nP ), out( nRes );
    for( unsigned r=0; r<nRes; r++ ){
      vRes[r] = res->val[r];
      for( unsigned i=0; i<nVar; i++ )
        if( vVar[i].size() ) vRes[r].setDepend( vVar[i] );
    }
    for( unsigned j=0; j<nDir; j++ ){
      for( unsigned i=0; i<nP; i++ ) d[i] = ( j < vVar[i].size()? vVar[i][j]: 0. );
      map.tang( v.data(), d.data(), out.data(), x0 );
      for( unsigned r=0; r<nRes; r++ ) vRes[r][j] = out[r];
    }
    return;
  }

  std::shared_ptr<NLPMAP::Result const> res = map.get( v.data(), _order + ( nDir > 0 ), _x0( map, v.data() ) );
  std::vector<double> const& val = res->der( _order );
  std::vector<double> const* jac = nullptr;
  if( nDir ){
    jac = &res->der( _order+1 );
    if( jac->size() != map.nder( _order+1 ) )
      throw NLPMAP::Exceptions( NLPMAP::Exceptions::SENS, "FFNLPSLV: the sensitivity system could not be solved" );
  }

  // Chain rule over the directions carried by the operands; none through the initial point
  for( unsigned r=0; r<nRes; r++ ){
    vRes[r] = val[r];
    if( !nDir ) continue;
    for( unsigned i=0; i<nVar; i++ )
      if( vVar[i].size() ) vRes[r].setDepend( vVar[i] );
    for( unsigned j=0; j<nDir; j++ ){
      double d = 0.;
      for( unsigned i=0; i<nP; i++ )
        if( j < vVar[i].size() ) d += (*jac)[r*nP+i] * vVar[i][j];
      vRes[r][j] = d;
    }
  }
}

inline void
FFNLPSLV::eval
( unsigned const nRes, BADType<double>* vRes, unsigned const nVar, BADType<double> const* vVar, unsigned const* mVar )
const
{
  NLPMAP& map = _check( nRes, nVar );
  if( _kind != SOLUTION ) _nosecond();
  unsigned const nP = map.np();
  std::vector<double> v( nVar );
  for( unsigned i=0; i<nVar; i++ ) v[i] = vVar[i].val();
  std::shared_ptr<NLPMAP::Result const> res = map.get( v.data(), _order+1, _x0( map, v.data() ) );
  std::vector<double> const& val = res->der( _order ), jac = res->der( _order+1 );
  if( jac.size() != map.nder( _order+1 ) )
    throw NLPMAP::Exceptions( NLPMAP::Exceptions::SENS, "FFNLPSLV: the sensitivity system could not be solved" );

  // Linearization at the parameter values: same value, and the derivatives as adjoint weights
  for( unsigned r=0; r<nRes; r++ ){
    vRes[r] = val[r];
    for( unsigned i=0; i<nP; i++ ){
      double const& d = jac[r*nP+i];
      if( d != 0. ) vRes[r] = vRes[r] + d * ( vVar[i] - v[i] );
    }
  }
}

inline void
FFNLPSLV::eval
( unsigned const nRes, FFVar* vRes, unsigned const nVar, FFVar const* vVar, unsigned const* mVar )
const
{
  _check( nRes, nVar );
  // in the DAG of the operands, with the home of the solver there
  FFBase const* dag = _dag_of( nVar, vVar );
  std::shared_ptr<Home> image;
  if( dag && dag != _home->dag ) image = _image( dag );
  FFVar** ppRes = _reinsert( *this, nRes, nVar, vVar );
  for( unsigned r=0; r<nRes; r++ ) vRes[r] = *ppRes[r];
}

inline void
FFNLPSLV::eval
( unsigned const nRes, FADType<FFVar>* vRes, unsigned const nVar, FADType<FFVar> const* vVar, unsigned const* mVar )
const
{
  NLPMAP& map = _check( nRes, nVar );
  if( _kind != SOLUTION ) _nosecond();
  unsigned const nP = map.np();
  std::vector<FFVar> vVarVal( nVar );
  for( unsigned i=0; i<nVar; i++ ) vVarVal[i] = vVar[i].val();
  FFVar const* const* vResVal = insert_external_operation( *this, nRes, nVar, vVarVal.data() );
  FFVar const* const* vResDer = _derived( *this, SOLUTION, _order+1, nVar, vVarVal.data() );

  for( unsigned r=0; r<nRes; r++ ){
    vRes[r] = *vResVal[r];
    for( unsigned i=0; i<nVar; i++ )
      if( vVar[i].size() ) vRes[r].setDepend( vVar[i] );
    for( unsigned j=0; j<vRes[r].size(); j++ ){
      vRes[r][j] = 0.;
      for( unsigned i=0; i<nP; i++ ){
        if( j >= vVar[i].size() || ( vVar[i][j].cst() && vVar[i][j].num().val() == 0. ) ) continue;
        vRes[r][j] += *vResDer[r*nP+i] * vVar[i][j];
      }
    }
  }
}

inline void
FFNLPSLV::eval
( unsigned const nRes, FFDep* vRes, unsigned const nVar, FFDep const* vVar, unsigned const* mVar )
const
{
  // Every result depends nonlinearly on every parameter value, and on no value of the initial
  // point: its derivatives in the latter are zero. A directional derivative is linear in its
  // direction, and an adjoint in its weights
  unsigned nP = nVar, nX0 = 0;
  if( _home ){
    NLPMAP const& map = *_map();
    nP  = std::min( (unsigned)map.np(), nVar );
    nX0 = ( _hasx0? map.nx(): 0 );
  }
  vRes[0] = 0;
  for( unsigned i=0; i<nP; i++ ) vRes[0] += vVar[i];
  vRes[0].update( FFDep::TYPE::N );
  if( _kind != SOLUTION )
    for( unsigned i=nP+nX0; i<nVar; i++ ) vRes[0] += vVar[i];
  for( unsigned r=1; r<nRes; r++ ) vRes[r] = vRes[0];
}

inline void
FFNLPSLV::eval
( unsigned const nRes, FFInv* vRes, unsigned const nVar, FFInv const* vVar, unsigned const* mVar )
const
{
  // Not a candidate for inversion
  vRes[0] = 0;
  for( unsigned i=0; i<nVar; i++ ) vRes[0] += vVar[i];
  vRes[0].update( FFInv::TYPE::U );
  for( unsigned r=1; r<nRes; r++ ) vRes[r] = vRes[0];
}

inline void
FFNLPSLV::eval
( unsigned const nRes, FFExpr* vRes, unsigned const nVar, FFExpr const* vVar, unsigned const* mVar )
const
{
  if( FFExpr::options.LANG != FFExpr::Options::DAG )
    throw FFExpr::Exceptions( FFExpr::Exceptions::UNDEF );
  for( unsigned r=0; r<nRes; r++ ){
    std::ostringstream os;
    os << name() << "[" << r << "]";
    vRes[r] = FFExpr::compose( os.str(), nVar, vVar );
  }
}

inline void
FFNLPSLV::deriv
( unsigned const nRes, FFVar const* vRes, unsigned const nVar, FFVar const* vVar, FFVar** vDer )
const
{
  NLPMAP& map = _check( nRes, nVar );
  if( _kind != SOLUTION ) _nosecond();
  unsigned const nP = map.np();
  FFVar const* const* vResDer = _derived( *this, SOLUTION, _order+1, nVar, vVar );
  for( unsigned r=0; r<nRes; r++ ){
    for( unsigned i=0; i<nP; i++ )    vDer[r][i] = *vResDer[r*nP+i];
    for( unsigned i=nP; i<nVar; i++ ) vDer[r][i] = 0.;
  }
}

inline void
FFNLPSLV::deriv
( unsigned const nRes, FFVar const* vRes, unsigned const nVar, FFVar const* vVar, FFVar** vDer,
  size_t* nnz, size_t** colnz )
const
{
  NLPMAP& map = _check( nRes, nVar );
  if( _kind != SOLUTION ) _nosecond();
  unsigned const nP = map.np();
  FFVar const* const* vResDer = _derived( *this, SOLUTION, _order+1, nVar, vVar );
  for( unsigned r=0; r<nRes; r++ ){
    nnz[r]   = nP;
    vDer[r]  = new FFVar[nP];
    colnz[r] = new size_t[nP];
    for( unsigned i=0; i<nP; i++ ){
      vDer[r][i]  = *vResDer[r*nP+i];
      colnz[r][i] = i;
    }
  }
}

inline void
FFNLPSLV::tangent
( unsigned const nRes, FFVar const* vRes, unsigned const nVar, FFVar const* vVar,
  FFVar const* const* vTan, FFVar* vResTan )
const
{
  NLPMAP& map = _check( nRes, nVar );
  // Operands of the directional derivative: those of the solution, then the tangents of the
  // parameter values -- zero where one is a structural zero
  std::vector<FFVar> vOpd( vVar, vVar+nVar );
  for( unsigned i=0; i<map.np(); i++ )
    vOpd.push_back( vTan[i]? *vTan[i]: FFVar( 0. ) );
  FFVar const* const* vDer = _derived( *this, TANGENT, 0, vOpd.size(), vOpd.data() );
  for( unsigned r=0; r<nRes; r++ ) vResTan[r] = *vDer[r];
}

inline void
FFNLPSLV::adjoint
( unsigned const nRes, FFVar const* vRes, unsigned const nVar, FFVar const* vVar,
  FFVar const* const* vResAdj, FFVar* vVarAdj )
const
{
  NLPMAP& map = _check( nRes, nVar );
  // Operands of the adjoint: those of the solution, then the adjoints of the results -- zero
  // where one is a structural zero. The initial point gets no adjoint
  std::vector<FFVar> vOpd( vVar, vVar+nVar );
  for( unsigned r=0; r<nRes; r++ )
    vOpd.push_back( vResAdj[r]? *vResAdj[r]: FFVar( 0. ) );
  FFVar const* const* vDer = _derived( *this, ADJOINT, 0, vOpd.size(), vOpd.data() );
  for( unsigned i=0; i<map.np(); i++ ) vVarAdj[i] = *vDer[i];
}

} // end namespace mc

#endif
