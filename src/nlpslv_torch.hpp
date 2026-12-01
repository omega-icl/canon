// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

/*!
\page page_NLPSLV_TORCH Local (Continuous) Nonlinear Optimization using LibTorch with MC++
\author Based on mc::NLPSLV_TORCH by Benoit Chachuat
\version 5
\date 2026

Consider an unconstrained or bound-constrained nonlinear optimization problem:
\f{align*}
\mathcal{P}:\quad & \min_{x_1,\ldots,x_n}\ f(x_1,\ldots,x_n)\\
& \qquad x_i^L\leq x_i\leq x_i^U,\ \ i=1,\ldots,n\,.
\f}
The class mc::NLPSLV_TORCH solves such problems using the
<A href="https://pytorch.org/cppdocs/">LibTorch C++ API</A>. Six optimizers are supported:

| Enum     | LibTorch class             | Family           | Calling convention |
|----------|---------------------------|------------------|--------------------|
| SGD      | torch::optim::SGD          | Gradient descent | step-wise          |
| ADAM     | torch::optim::Adam         | Adaptive moments | step-wise          |
| ADAMW    | torch::optim::AdamW        | Adaptive moments | step-wise          |
| ADAGRAD  | torch::optim::Adagrad      | Adaptive diagonal| step-wise          |
| RMSPROP  | torch::optim::RMSprop      | Adaptive diagonal| step-wise          |
| LBFGS    | torch::optim::LBFGS        | Quasi-Newton     | closure-based      |

Objective and gradient values are computed using the MC++ DAG machinery, following the same
approach as mc::NLPSLV_IPOPT: objective and gradient expressions are treated uniformly without
separating linear and nonlinear contributions. The gradient evaluation strategy is controlled
via \c options.GRADMETH:

- <b>FSYM / BSYM</b>: The full dense objective gradient (nX expressions) is built symbolically
  during \c setup() using \c FFGraph::FAD or \c FFGraph::BAD, stored in \c _Cvar, and evaluated
  via a cached subgraph \c op_df at each iteration.
- <b>FAD / BAD</b>: FADBAD++ forward/backward numeric AD applied directly to the objective node
  \c Fvar[0] at each evaluation — no symbolic pre-processing.
- <b>FD</b>: Central finite differences applied to the objective node \c Fvar[0].

\note mc::NLPSLV_TORCH supports <b>unconstrained and bound-constrained problems only</b>. General
inequality or equality constraints are not supported; \c setup() throws
mc::NLPSLV_TORCH::Exceptions::CONSTRAINED if such constraints are present.

\section sec_NLPSLV_TORCH_solve How to Solve an NLP Model using mc::NLPSLV_TORCH?

\code
  mc::FFGraph DAG;
  const unsigned NX = 2; mc::FFVar X[NX];
  for( unsigned i=0; i<NX; i++ ) X[i].set( &DAG );

  mc::NLPSLV_TORCH NLP;
  NLP.set_dag( &DAG );
  NLP.add_var( X[0], -10., 10. );
  NLP.add_var( X[1], -10., 10. );
  NLP.set_obj( mc::BASE_OPT::MIN, pow(X[0]-3.,2) + pow(X[1]+1.,2) );

  // L-BFGS with backward symbolic gradients (fastest for smooth problems)
  NLP.options.SOLVER      = mc::NLPSLV_TORCH::Options::LBFGS;
  NLP.options.GRADMETH    = mc::NLPSLV_TORCH::Options::BSYM;
  NLP.options.MAXITER     = 200;
  NLP.options.OPTIMTOL    = 1e-8;

  NLP.setup();
  double x0[NX] = { 8., -7. };
  NLP.solve( x0 );
  std::cout << NLP.solution();
\endcode
*/

#ifndef CANON__NLPSLV_TORCH_HPP
#define CANON__NLPSLV_TORCH_HPP

#include <stdexcept>
#include <cassert>
#include <cmath>
#include <limits>
#include <memory>
#include <functional>
#include <thread>
#include <set>
#include <vector>
#include <string>
#include <mutex>
#include <fstream>
#include <sstream>
#include <iomanip>

#include <torch/torch.h>

#include "mctime.hpp"
#include "ffdep.hpp"
#include "base_nlp.hpp"
#include "reader.hpp"

#ifdef CANON__USE_SOBOL
  #include <boost/random/sobol.hpp>
  #include <boost/random/uniform_01.hpp>
  #include <boost/random/variate_generator.hpp>
#endif

//#define CANON__NLPSLV_TORCH_DEBUG
//#define CANON__NLPSLV_TORCH_TRACE

namespace mc
{

class NLPSLV_TORCH;

////////////////////////////////////////////////////////////////////////
//! mc::WORKER_TORCH
//! Per-thread worker that owns a local DAG copy and drives the
//! selected LibTorch optimizer for a single NLP solve call.
////////////////////////////////////////////////////////////////////////
struct WORKER_TORCH
{
  WORKER_TORCH()
    : nP(0), Gmeth(0), solver_type(5),
      maxiter(200),   lr(1.0),
      momentum(0.0),  weight_decay(0.), nesterov(false),
      beta1(0.9),     beta2(0.999),     eps_adam(1e-8), amsgrad(false),
      lr_decay(0.),   init_accum(1e-8),
      alpha_rms(0.99),eps_rms(1e-8),    centered(false),
      lbfgs_hist(10), lbfgs_maxeval(25),
      lbfgs_lsrch("strong_wolfe"),
      optimtol(1e-6), feaspb(false),    gradcheck(false), displevel(0),
      tMAX(0.),       os(&std::cout),   osmtx(nullptr)
  {}

  virtual ~WORKER_TORCH() = default;

  //--------------------------------------------------------------------
  // Thread-local DAG copy
  //--------------------------------------------------------------------
  FFGraph             dag;

  //--------------------------------------------------------------------
  // Parameters (fixed during optimization)
  //--------------------------------------------------------------------
  size_t              nP;
  std::vector<FFVar>  Pvar;
  std::vector<double> Pval;
  std::vector<FADType<double>> FPval;
  std::vector<BADType<double>> BPval;

  //--------------------------------------------------------------------
  // Decision variables
  //--------------------------------------------------------------------
  std::vector<FFVar>  Xvar;
  std::vector<double> Xval;
  std::vector<double> Xlow, Xupp;
  std::vector<FADType<double>> FXval;
  std::vector<BADType<double>> BXval;

  //--------------------------------------------------------------------
  // Objective function node and scalar value
  //--------------------------------------------------------------------
  std::vector<FFVar>  Fvar;   //!< function nodes; objective at index 0
  double              Fobj;   //!< objective value at current iterate

  //--------------------------------------------------------------------
  // Dense objective gradient expressions (FSYM/BSYM only; nX entries)
  //--------------------------------------------------------------------
  std::vector<FFVar>  Cvar;   //!< gradient expressions ∂f/∂x_i, i=0..nX-1

  //--------------------------------------------------------------------
  // FADBAD working scalars
  //--------------------------------------------------------------------
  FADType<double>   FCval;  //!< objective value in FADType arithmetic (FAD)
  BADType<double>   BCval;  //!< objective value in BADType arithmetic (BAD)

  //--------------------------------------------------------------------
  // Gradient method and optimizer selection
  //--------------------------------------------------------------------
  int                 Gmeth;
  int                 solver_type;

  //--------------------------------------------------------------------
  // Optimizer hyper-parameters
  //--------------------------------------------------------------------
  int                 maxiter;
  double              lr;
  // SGD
  double              momentum, weight_decay;
  bool                nesterov;
  // Adam / AdamW
  double              beta1, beta2, eps_adam;
  bool                amsgrad;
  // Adagrad
  double              lr_decay, init_accum;
  // RMSprop
  double              alpha_rms, eps_rms;
  bool                centered;
  // L-BFGS
  int                 lbfgs_hist, lbfgs_maxeval;
  std::string         lbfgs_lsrch;
  // Convergence / display
  double              optimtol;
  bool                feaspb;  //!< feasibility only: no descent, the start point is projected onto the bounds
  bool                gradcheck; //!< compare the gradient with finite differences at the start point
  int                 displevel;
  double              tMAX;
  std::ostream*       os;      //!< display stream: std::cout, or the log file
  std::mutex*         osmtx;   //!< serialises the display of concurrent workers (multistart)

  //--------------------------------------------------------------------
  // DAG subgraph caches (cleared in update(); rebuilt lazily on first use)
  //--------------------------------------------------------------------
  FFSubgraph          op_f;    //!< subgraph for objective evaluation
  FFSubgraph          op_df;   //!< subgraph for gradient evaluation (FSYM/BSYM)

  //--------------------------------------------------------------------
  // Pre-allocated bound and parameter tensors (populated in update();
  // reused across every call to solve() to avoid per-call allocation).
  //--------------------------------------------------------------------
  torch::Tensor       lb_t;    //!< lower bound tensor (kDouble, length nX)
  torch::Tensor       ub_t;    //!< upper bound tensor (kDouble, length nX)

  //--------------------------------------------------------------------
  // Scratch buffers for DAG evaluation
  //--------------------------------------------------------------------
  std::vector<double>            dwk;
  std::vector<FADType<double>> Fwk;
  std::vector<BADType<double>> Bwk;

  //--------------------------------------------------------------------
  // Solution
  //--------------------------------------------------------------------
  SOLUTION_OPT        solution;

  //--------------------------------------------------------------------
  // Public interface
  //--------------------------------------------------------------------

  //! @brief Store variable/parameter bounds; reset subgraph caches
  void update
    ( int nX, double const* Xl, double const* Xu,
      int nP_, double const* P0 );

  //! @brief Set initial iterate
  void initialize
    ( int nX, double const* Xini );

  //! @brief Run the selected LibTorch optimizer
  void solve
    ( int& stat, int ObjDir, int ObjRow );

  //! @brief Store results in solution struct
  void finalize
    ( int stat, int ObjDir, int ObjRow, double ObjMul, int nF );

  //! @brief Bound feasibility check on solution.x
  bool feasible
    ( double FEASTOL, int nX );

  //--------------------------------------------------------------------
  // Private helpers
  //--------------------------------------------------------------------

  //! @brief Evaluate objective at x_ptr → Fobj; returns false on failure
  bool _eval_objective
    ( int nX, int ObjRow, double const* x_ptr );

  //! @brief Evaluate dense objective gradient at x_ptr; empty on failure
  std::vector<double> _eval_gradient
    ( int nX, int ObjRow, double const* x_ptr );

  //! @brief Write a block of display text to os, one worker at a time
  void _log
    ( std::string const& text );

  //! @brief Compare the gradient with finite differences at x_ptr and display the result
  void _gradcheck
    ( int nX, int ObjRow, double const* x_ptr );

  //! @brief Projected-gradient norm (convergence criterion)
  double _pgnorm
    ( int nX, double const* x_ptr,
      std::vector<double> const& grad, double sign ) const;

  //! @brief Copy grad*sign into x_t.grad() (inside NoGradGuard)
  static void _inject_grad
    ( torch::Tensor& x_t,
      std::vector<double> const& grad, double sign );

  //! @brief Project x_t.data() onto [lb, ub] in-place (inside NoGradGuard)
  static void _project
    ( torch::Tensor& x_t,
      torch::Tensor const& lb, torch::Tensor const& ub );

  //! @brief Common step-wise loop: SGD / Adam / AdamW / Adagrad / RMSprop
  void _solve_stepwise
    ( int& stat, int ObjDir, int ObjRow,
      torch::optim::Optimizer& optim,
      torch::Tensor& x_t,
      torch::Tensor const& lb_t, torch::Tensor const& ub_t );

  //! @brief Closure-based loop: L-BFGS
  void _solve_lbfgs
    ( int& stat, int ObjDir, int ObjRow,
      torch::optim::LBFGS& optim,
      torch::Tensor& x_t,
      torch::Tensor const& lb_t, torch::Tensor const& ub_t );
};


////////////////////////////////////////////////////////////////////////
//! mc::NLPSLV_TORCH
//! C++ class for solving unconstrained / bound-constrained NLP
//! problems using LibTorch optimizers and MC++ DAG-based gradients.
//! Follows the same function/gradient evaluation approach as
//! mc::NLPSLV_IPOPT: no separation of linear and nonlinear parts.
////////////////////////////////////////////////////////////////////////
class NLPSLV_TORCH
: public  virtual BASE_NLP,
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

protected:
  using BASE_NLP::_var;    using BASE_NLP::_vartyp;
  using BASE_NLP::_varlb; using BASE_NLP::_varlm;  using BASE_NLP::_varub;
  using BASE_NLP::_varum; using BASE_NLP::_par;    using BASE_NLP::_obj;
  using BASE_NLP::_ctr;

public:

  enum STATUS{
    SUCCESSFUL=0, INFEASIBLE, UNBOUNDED, INTERRUPTED, FAILURE, ABORTED
  };

  struct Options
  {
    Options() { reset(); }
    void reset()
    {
      SOLVER=LBFGS; MAXITER=200; LR=1.0;
      MOMENTUM=0.0; WEIGHT_DECAY=0.0; NESTEROV=false;
      BETA1=0.9; BETA2=0.999; EPS=1e-8; AMSGRAD=false;
      LR_DECAY=0.0; INIT_ACCUM=1e-8;
      ALPHA=0.99; EPS_RMS=1e-8; CENTERED=false;
      LBFGS_HIST=10; LBFGS_MAXEVAL=25; LBFGS_LSRCH="strong_wolfe";
      OPTIMTOL=1e-6; FEASTOL=1e-7;
      GRADMETH=BSYM; GRADCHECK=false; DISPLEVEL=1;
      LOGFILE.clear(); FEASPB=false; TIMELIMIT=72e2; MAXTHREAD=1;
    }
    Options& operator=( Options const& o )
    {
      SOLVER=o.SOLVER; MAXITER=o.MAXITER; LR=o.LR;
      MOMENTUM=o.MOMENTUM; WEIGHT_DECAY=o.WEIGHT_DECAY; NESTEROV=o.NESTEROV;
      BETA1=o.BETA1; BETA2=o.BETA2; EPS=o.EPS; AMSGRAD=o.AMSGRAD;
      LR_DECAY=o.LR_DECAY; INIT_ACCUM=o.INIT_ACCUM;
      ALPHA=o.ALPHA; EPS_RMS=o.EPS_RMS; CENTERED=o.CENTERED;
      LBFGS_HIST=o.LBFGS_HIST; LBFGS_MAXEVAL=o.LBFGS_MAXEVAL;
      LBFGS_LSRCH=o.LBFGS_LSRCH;
      OPTIMTOL=o.OPTIMTOL; FEASTOL=o.FEASTOL;
      GRADMETH=o.GRADMETH; GRADCHECK=o.GRADCHECK; DISPLEVEL=o.DISPLEVEL;
      LOGFILE=o.LOGFILE; FEASPB=o.FEASPB; TIMELIMIT=o.TIMELIMIT;
      MAXTHREAD=o.MAXTHREAD;
      return *this;
    }

    //! @brief Optimizer choice
    enum SOLVER_TYPE{
      SGD=0,    //!< torch::optim::SGD  — gradient descent, optional Nesterov momentum
      ADAM,     //!< torch::optim::Adam — adaptive moments, optional AMSGrad
      ADAMW,    //!< torch::optim::AdamW — Adam + decoupled weight decay
      ADAGRAD,  //!< torch::optim::Adagrad — accumulates squared gradients
      RMSPROP,  //!< torch::optim::RMSprop — running mean of squared gradients
      LBFGS     //!< torch::optim::LBFGS — limited-memory quasi-Newton [default]
    };

    //! @brief Gradient computation strategy (same as NLPSLV_IPOPT)
    enum GRADIENT_STRATEGY{
      FSYM=0, //!< Forward symbolic AD — dense \c _Cvar built in setup() via FFGraph::FAD
      BSYM,   //!< Backward symbolic AD — dense \c _Cvar built in setup() via FFGraph::BAD [default]
      FAD,    //!< Forward numeric AD via FADBAD++ (no symbolic pre-processing)
      BAD,    //!< Backward numeric AD via FADBAD++ (no symbolic pre-processing)
      FD      //!< Central finite differences O(h^2) (no symbolic pre-processing)
    };

    SOLVER_TYPE       SOLVER;       //!< Optimizer (default: LBFGS)
    int               MAXITER;      //!< Maximum outer iterations (default: 200)
    double            LR;           //!< Learning rate / step size (default: 1.0)
    // SGD
    double            MOMENTUM;     //!< SGD momentum (default: 0.0)
    double            WEIGHT_DECAY; //!< L2 weight decay (default: 0.0)
    bool              NESTEROV;     //!< Nesterov momentum for SGD (default: false)
    // Adam / AdamW
    double            BETA1;        //!< First-moment decay (default: 0.9)
    double            BETA2;        //!< Second-moment decay (default: 0.999)
    double            EPS;          //!< Adam epsilon (default: 1e-8)
    bool              AMSGRAD;      //!< AMSGrad variant (default: false)
    // Adagrad
    double            LR_DECAY;     //!< Adagrad lr decay (default: 0.0)
    double            INIT_ACCUM;   //!< Adagrad initial accumulator (default: 1e-8)
    // RMSprop
    double            ALPHA;        //!< RMSprop smoothing constant (default: 0.99)
    double            EPS_RMS;      //!< RMSprop epsilon (default: 1e-8)
    bool              CENTERED;     //!< Centred RMSprop (default: false)
    // L-BFGS
    int               LBFGS_HIST;    //!< History size — number of curvature pairs stored (default: 10)
    int               LBFGS_MAXEVAL; //!< Maximum number of closure (f+grad) evaluations per outer
                                     //!< step, used as LBFGSOptions::max_eval for the line-search
                                     //!< budget. Each outer step performs exactly one LBFGS direction
                                     //!< update; the outer loop (MAXITER steps) controls total
                                     //!< iterations. (default: 25)
    std::string       LBFGS_LSRCH;   //!< Line search: "strong_wolfe" (default) or "" (no line search)
    // Common
    double            OPTIMTOL;     //!< Projected-gradient norm tolerance (default: 1e-6)
    double            FEASTOL;      //!< Bound feasibility tolerance (default: 1e-7)
    GRADIENT_STRATEGY GRADMETH;     //!< Gradient strategy (default: BSYM)
    bool              GRADCHECK;    //!< Compare the gradient with finite differences at the (projected) starting point and display the result (default: false); in multistart, at the first sample only
    int               DISPLEVEL;    //!< 0=silent, 1=summary, >=2=per-iter (default: 1)
    std::string       LOGFILE;      //!< File the display (DISPLEVEL, GRADCHECK) is appended to, instead of std::cout (default: empty = std::cout)
    bool              FEASPB;       //!< Feasibility-only mode (default: false)
    double            TIMELIMIT;    //!< Wall-clock time limit in seconds (default: 7200)
    unsigned          MAXTHREAD;    //!< Max threads for multistart (0 = hw_concurrency)

    //! @brief Whether all the options are the same
    bool operator==
      ( Options const& ) const = default;
  } options;

  class Exceptions
  {
  public:
    enum TYPE{ SETUP, PARAM, CONSTRAINED, INTERN=-33 };
    Exceptions( TYPE ierr ) : _ierr(ierr) {}
    int ierr() { return _ierr; }
    std::string what()
    {
      switch(_ierr){
        case SETUP:       return "NLPSLV_TORCH: Incomplete setup before solve";
        case PARAM:       return "NLPSLV_TORCH: Undefined parameter values";
        case CONSTRAINED: return "NLPSLV_TORCH: General constraints not supported; "
                                 "use NLPSLV_SNOPT or NLPSLV_IPOPT for constrained problems";
        case INTERN:
        default:          return "NLPSLV_TORCH: Internal error";
      }
    }
  private: TYPE _ierr;
  };

  NLPSLV_TORCH()
    : _dag(nullptr), _nP(0), _nX(0), _nF(0),
      _ObjDir(0), _ObjRow(-1), _ObjMul(0.),
      _recModel(false), _solution(FAILURE), _issetup(false)
  {}

  virtual ~NLPSLV_TORCH()
  { for( auto&& w : _worker ) delete w; }

  //! @brief Copy a set-up solver, with its model inserted in the DAG dag (as NLPSLV_SNOPT/IPOPT/SLSQP);
  //!        the copy then no longer depends on the source solver nor on its DAG
  bool deep_copy_from( NLPSLV_TORCH const& src, FFGraph& dag );

  NLPSLV_TORCH( NLPSLV_TORCH const& ) = delete;
  NLPSLV_TORCH& operator=( NLPSLV_TORCH const& ) = delete;

  //! @brief Build internal data structures, with the model inserted in the DAG dag if
  //!        given (as NLPSLV_SNOPT/IPOPT/SLSQP). Throws CONSTRAINED if general
  //!        inequality/equality constraints are present.
  bool setup( FFGraph* dag=nullptr );

  //! @brief Lazily replace the objective (rebuilds _Cvar for FSYM/BSYM)
  bool set_obj_lazy( BASE_OPT::t_OBJ const& type, FFVar const& obj );

  //! @brief Record model for restore symmetry (constraints silently ignored)
  bool add_ctr_lazy( BASE_OPT::t_CTR const type, FFVar const& ctr );

  //! @brief Restore model to state before last set_obj_lazy / add_ctr_lazy
  bool restore_model();

  template<typename T>
  int solve( double const* Xini, T const* Xbnd,
             double const* Pval=nullptr, bool const warm=false );

  int solve( double const* Xini=nullptr, double const* Xlow=nullptr,
             double const* Xupp=nullptr, double const* Pval=nullptr,
             bool const warm=false );

#ifdef CANON__USE_SOBOL
  template<typename T>
  int solve( size_t NSAM, T const* Xbnd, double const* Pval=nullptr,
             bool const* logscal=nullptr, bool const disp=false );

  int solve( size_t NSAM, double const* Xlow=nullptr,
             double const* Xupp=nullptr, double const* Pval=nullptr,
             bool const* logscal=nullptr, bool const disp=false );
#endif

  bool is_feasible( double const& CTRTOL, double const* x, double const* p=nullptr );
  bool is_feasible( double const& CTRTOL );

  SOLUTION_OPT const& solution() const { return _solution; }

  STATUS get_status() const { return get_status(_solution.stat); }
  static STATUS get_status( int s )
  {
    switch(s){
      case 0:  return SUCCESSFUL;
      case 1:  case 3: return INTERRUPTED;
      case 2:  return FAILURE;
      default: return ABORTED;
    }
  }

protected:
  bool _record_model();
  void _set_worker ( WORKER_TORCH* th );
  void _set_options( WORKER_TORCH* th );
  void _resize_workers( int noth );

  //! @brief (Re)build _Cvar from _Fvar[_ObjRow] for FSYM/BSYM; clear for others.
  void _build_cvar();

#ifdef CANON__USE_SOBOL
  void _mssolve( size_t th, size_t NOTHREADS, size_t NSAM,
                 bool const* logscal, bool DISP,
                 int& feasible, SOLUTION_OPT& solution );
#endif

private:
  std::vector<WORKER_TORCH*> _worker;

  //! @brief current DAG (overrides BASE_NLP::_dag): BASE_NLP::_dag after setup, the target DAG after deep_copy_from
  FFGraph*            _dag;

  //! @brief log file (options.LOGFILE) and the mutex serialising the workers' display
  std::ofstream       _logfile;
  std::string         _logname;
  std::mutex          _logmtx;

  // Problem dimensions and DAG nodes
  size_t              _nP;
  std::vector<FFVar>  _Pvar;

  size_t              _nX;
  std::vector<FFVar>  _Xvar;
  std::vector<double> _Xlow, _Xupp, _Xini;

  size_t              _nF;
  std::vector<FFVar>  _Fvar;   //!< [0] = objective
  std::vector<double> _Flow, _Fupp;

  int    _ObjDir;   //!< -1=minimize, +1=maximize, 0=feasibility
  int    _ObjRow;   //!< always 0 when an objective is set, -1 otherwise
  double _ObjMul;

  //! @brief Dense objective gradient expressions (nX entries; empty for FAD/BAD/FD)
  //!        Built by _build_cvar() using FFGraph::FAD (FSYM) or FFGraph::BAD (BSYM).
  std::vector<FFVar>  _Cvar;

  // Model recording (for set_obj_lazy / restore_model)
  bool                _recModel;
  int                 _recObjDir, _recObjRow;
  double              _recObjMul;
  size_t              _recnF;
  std::vector<FFVar>  _recFvar;
  std::vector<double> _recFlow, _recFupp;
  std::vector<FFVar>  _recCvar;

  SOLUTION_OPT        _solution;
  bool                _issetup;
};


// =====================================================================
//  WORKER_TORCH — static helpers
// =====================================================================

inline void
WORKER_TORCH::_inject_grad
( torch::Tensor& x_t, std::vector<double> const& grad, double sign )
{
  // Write grad*sign directly into x_t.grad() without allocating a temporary
  // tensor. This eliminates one heap allocation per gradient injection call,
  // which matters most for the multistart case where many solves are chained.
  torch::NoGradGuard ng;
  const int n = (int)grad.size();
  if( !x_t.grad().defined() )
    x_t.mutable_grad() = torch::zeros( {(long)n},
                           torch::TensorOptions().dtype(torch::kDouble) );
  auto acc = x_t.grad().accessor<double,1>();
  for( int i=0; i<n; ++i )
    acc[i] = grad[i] * sign;
}

inline void
WORKER_TORCH::_project
( torch::Tensor& x_t, torch::Tensor const& lb, torch::Tensor const& ub )
{
  torch::NoGradGuard ng;
  x_t.data().clamp_(lb, ub);
}

inline void
WORKER_TORCH::_log
( std::string const& text )
{
  if( osmtx ){
    std::lock_guard<std::mutex> lock( *osmtx );
    *os << text << std::flush;
  }
  else
    *os << text << std::flush;
}

// =====================================================================
//  WORKER_TORCH::_gradcheck
//
//  Compares the gradient computed with the selected method (GRADMETH) with
//  finite differences at x_ptr: central differences with step eps^(1/3)(1+|x|),
//  or one-sided differences with step eps^(1/2)(1+|x|) when a central step
//  would leave the bounds.  A component is flagged when the relative error
//  |g - g_FD| / (1 + |g_FD|) exceeds 1e-5.
// =====================================================================
inline void
WORKER_TORCH::_gradcheck
( int nX, int ObjRow, double const* x_ptr )
{
  std::ostringstream oss;
  oss << std::scientific << std::setprecision(6);
  if( Gmeth == NLPSLV_TORCH::Options::FD ){
    _log( "  GRADCHECK: skipped, the gradient is computed by finite differences (GRADMETH=FD)\n" );
    return;
  }
  auto const grad = _eval_gradient( nX, ObjRow, x_ptr );
  if( grad.empty() || !_eval_objective( nX, ObjRow, x_ptr ) ){
    _log( "  GRADCHECK: failed to evaluate the objective or its gradient at the starting point\n" );
    return;
  }
  double const f0 = Fobj, eps = std::numeric_limits<double>::epsilon(), TOL = 1e-5;
  static const char* const gm[] = { "FSYM", "BSYM", "FAD", "BAD", "FD" };
  oss << "  GRADCHECK at the starting point: " << gm[Gmeth] << " vs finite differences\n";
  std::vector<double> xp( x_ptr, x_ptr+nX );
  double maxerr = 0.;
  int nbad = 0;
  for( int i=0; i<nX; ++i ){
    double const hc = std::cbrt( eps ) * ( 1. + std::fabs( x_ptr[i] ) );
    double const hs = std::sqrt( eps ) * ( 1. + std::fabs( x_ptr[i] ) );
    double xa = x_ptr[i] + hc, xb = x_ptr[i] - hc;      // central
    if( xa > Xupp[i] || xb < Xlow[i] ){                  // one-sided, inwards
      if( x_ptr[i] + hs <= Xupp[i] ){ xa = x_ptr[i] + hs; xb = x_ptr[i]; }
      else                          { xa = x_ptr[i];      xb = x_ptr[i] - hs; }
    }
    double fa = f0, fb = f0;
    bool ok = true;
    if( xa != x_ptr[i] ){ xp[i] = xa; ok = ok && _eval_objective( nX, ObjRow, xp.data() ); fa = Fobj; }
    if( xb != x_ptr[i] ){ xp[i] = xb; ok = ok && _eval_objective( nX, ObjRow, xp.data() ); fb = Fobj; }
    xp[i] = x_ptr[i];
    double const gfd = ( fa - fb ) / ( xa - xb );
    double const err = std::fabs( grad[i] - gfd ) / ( 1. + std::fabs( gfd ) );
    bool const bad = !ok || !( err <= TOL );
    if( bad ) ++nbad;
    if( ok && err > maxerr ) maxerr = err;
    oss << "    dF/dX[" << i << "] = " << std::setw(14) << grad[i]
        << "   FD: " << std::setw(14) << gfd << "   rel. error: " << err
        << ( bad? "   <-- CHECK": "" ) << "\n";
  }
  oss << "  GRADCHECK: " << ( nbad? std::to_string( nbad ) + " component(s) to check": std::string( "OK" ) )
      << ", max rel. error " << maxerr << "\n";
  Fobj = f0;
  _log( oss.str() );
}

inline double
WORKER_TORCH::_pgnorm
( int nX, double const* x_ptr,
  std::vector<double> const& grad, double sign ) const
{
  double sq = 0.;
  for( int i=0; i<nX; ++i ){
    double gi = grad[i] * sign;
    if( x_ptr[i] <= Xlow[i]+1e-14 && gi > 0. ) continue;
    if( x_ptr[i] >= Xupp[i]-1e-14 && gi < 0. ) continue;
    sq += gi*gi;
  }
  return std::sqrt(sq);
}

// =====================================================================
//  WORKER_TORCH::_eval_objective
// =====================================================================
inline bool
WORKER_TORCH::_eval_objective( int nX, int ObjRow, double const* x_ptr )
{
  try{
    if(nP) dag.eval( op_f, dwk, 1, &Fvar[ObjRow], &Fobj,
                     nX, Xvar.data(), x_ptr, nP, Pvar.data(), Pval.data() );
    else   dag.eval( op_f, dwk, 1, &Fvar[ObjRow], &Fobj,
                     nX, Xvar.data(), x_ptr );
    return true;
  } catch(...){ return false; }
}

// =====================================================================
//  WORKER_TORCH::_eval_gradient
//
//  FSYM/BSYM: evaluate nX pre-built symbolic expressions in Cvar via
//             the cached subgraph op_df — one DAG pass, no temporaries.
//             This mirrors WORKER_IPOPT::eval_grad_f exactly.
//
//  FAD:       seed nX directions in FXval, evaluate Fvar[ObjRow] into
//             a scalar FADType<double>, then read .d(i) for each i.
//             Uses op_f subgraph (same as objective evaluation).
//
//  BAD:       single forward pass of Fvar[ObjRow] with BADType<double>,
//             one reverse pass via BCval.diff(0,1), then read BXval[i].d(0).
//             Uses op_f subgraph.
//
//  FD:        central differences on Fvar[ObjRow], 2*nX evaluations.
// =====================================================================
inline std::vector<double>
WORKER_TORCH::_eval_gradient( int nX, int ObjRow, double const* x_ptr )
{
  std::vector<double> grad( nX, 0. );
  try{
    switch( Gmeth ){

      // ---- FSYM / BSYM: evaluate pre-built dense gradient expressions ----
      case NLPSLV_TORCH::Options::FSYM:
      case NLPSLV_TORCH::Options::BSYM:
        if( nP )
          dag.eval( op_df, dwk, nX, Cvar.data(), grad.data(),
                    nX, Xvar.data(), x_ptr, nP, Pvar.data(), Pval.data() );
        else
          dag.eval( op_df, dwk, nX, Cvar.data(), grad.data(),
                    nX, Xvar.data(), x_ptr );
        break;

      // ---- FAD: forward numeric AD via FADBAD++ -------------------------
      case NLPSLV_TORCH::Options::FAD:
        FXval.resize(nX);
        for( int i=0; i<nX; ++i ){ FXval[i]=x_ptr[i]; FXval[i].diff(i,nX); }
        if( nP ){
          FPval.resize(nP);
          for( size_t iP=0; iP<nP; ++iP ) FPval[iP] = Pval[iP];
          dag.eval( op_f, Fwk, 1, &Fvar[ObjRow], &FCval,
                    nX, Xvar.data(), FXval.data(), nP, Pvar.data(), FPval.data() );
        } else {
          dag.eval( op_f, Fwk, 1, &Fvar[ObjRow], &FCval,
                    nX, Xvar.data(), FXval.data() );
        }
        for( int i=0; i<nX; ++i ) grad[i] = FCval.d(i);
        break;

      // ---- BAD: backward numeric AD via FADBAD++ -----------------------
      case NLPSLV_TORCH::Options::BAD:
        BXval.resize(nX);
        for( int i=0; i<nX; ++i ) BXval[i] = x_ptr[i];
        if( nP ){
          BPval.resize(nP);
          for( size_t iP=0; iP<nP; ++iP ) BPval[iP] = Pval[iP];
          dag.eval( op_f, Bwk, 1, &Fvar[ObjRow], &BCval,
                    nX, Xvar.data(), BXval.data(), nP, Pvar.data(), BPval.data() );
        } else {
          dag.eval( op_f, Bwk, 1, &Fvar[ObjRow], &BCval,
                    nX, Xvar.data(), BXval.data() );
        }
        Bwk.clear();
        BCval.diff(0,1);
        for( int i=0; i<nX; ++i ) grad[i] = BXval[i].d(0);
        break;

      // ---- FD: central finite differences, O(h^2) ----------------------
      case NLPSLV_TORCH::Options::FD:
      {
        const double sqrtEps = std::sqrt( std::numeric_limits<double>::epsilon() );
        std::vector<double> xp(x_ptr, x_ptr+nX), xm(x_ptr, x_ptr+nX);
        double fp=0., fm=0.;
        for( int iX=0; iX<nX; ++iX ){
          const double dx = sqrtEps * (1. + std::fabs(x_ptr[iX]));
          xp[iX] = x_ptr[iX]+dx;  xm[iX] = x_ptr[iX]-dx;
          if( nP ){
            dag.eval( dwk, 1, &Fvar[ObjRow], &fp,
                      nX, Xvar.data(), xp.data(), nP, Pvar.data(), Pval.data() );
            dag.eval( dwk, 1, &Fvar[ObjRow], &fm,
                      nX, Xvar.data(), xm.data(), nP, Pvar.data(), Pval.data() );
          } else {
            dag.eval( dwk, 1, &Fvar[ObjRow], &fp, nX, Xvar.data(), xp.data() );
            dag.eval( dwk, 1, &Fvar[ObjRow], &fm, nX, Xvar.data(), xm.data() );
          }
          grad[iX] = (fp-fm) / (2.*dx);
          xp[iX] = x_ptr[iX];  xm[iX] = x_ptr[iX];
        }
        break;
      }

      default:
        throw NLPSLV_TORCH::Exceptions(NLPSLV_TORCH::Exceptions::INTERN);
    }
  } catch(...){ return {}; }
  return grad;
}

// =====================================================================
//  _solve_stepwise — SGD / Adam / AdamW / Adagrad / RMSprop
// =====================================================================
inline void
WORKER_TORCH::_solve_stepwise
( int& stat, int ObjDir, int ObjRow,
  torch::optim::Optimizer& optim,
  torch::Tensor& x_t, torch::Tensor const& lb_t, torch::Tensor const& ub_t )
{
  const int nX = (int)Xvar.size();
  const double sg = (ObjDir==1) ? -1. : 1.;
  stat = 1;
  Fobj = std::numeric_limits<double>::quiet_NaN();

  for( int iter=0; iter<maxiter; ++iter ){
    if( userclock()>tMAX ){ stat=3; break; }

    double const* xp = x_t.data_ptr<double>();
    if( !_eval_objective(nX,ObjRow,xp) ){ stat=2; return; }

    auto grad = _eval_gradient(nX,ObjRow,xp);
    if( grad.empty() ){ stat=2; return; }

    const double pgn = _pgnorm(nX,xp,grad,sg);
    if( displevel>=2 ){
      std::ostringstream oss;
      oss << "  [TORCH] iter " << iter << "  f=" << Fobj << "  |pg|=" << pgn << "\n";
      _log( oss.str() );
    }
    if( pgn < optimtol ){ stat=0; break; }

    _inject_grad(x_t, grad, sg);
    optim.step();
    _project(x_t, lb_t, ub_t);
    optim.zero_grad();
  }

  Xval.assign(x_t.data_ptr<double>(), x_t.data_ptr<double>()+nX);
  _eval_objective(nX, ObjRow, Xval.data());
}

// =====================================================================
//  _solve_lbfgs — L-BFGS with closure
//
//  Each outer iteration does exactly one LBFGS direction update
//  (LBFGSOptions::max_iter=1). The strong-Wolfe line search may call
//  the closure up to LBFGS_MAXEVAL times per outer step to bracket the
//  step length. Our outer loop therefore directly controls the total
//  number of LBFGS steps (matching how MAXITER works for step-wise
//  solvers).
//
//  Loop order within each outer step:
//    1. optim.step(closure)  — LBFGS direction + line search
//    2. _project             — enforce variable bounds
//    3. _eval_objective      — update Fobj at the projected point
//    4. _eval_gradient       — gradient at the projected point
//    5. pgnorm check         — convergence test at the feasible point
//
//  The closure return tensor (fval_t) is pre-allocated outside the loop
//  to avoid a heap allocation on every line-search function evaluation.
// =====================================================================
inline void
WORKER_TORCH::_solve_lbfgs
( int& stat, int ObjDir, int ObjRow,
  torch::optim::LBFGS& optim,
  torch::Tensor& x_t, torch::Tensor const& lb_t, torch::Tensor const& ub_t )
{
  const int nX = (int)Xvar.size();
  const double sg = (ObjDir==1) ? -1. : 1.;
  stat = 1;
  Fobj = std::numeric_limits<double>::quiet_NaN();
  bool failed = false;

  // Pre-allocate the scalar tensor returned by the closure.  fill_() is
  // used to update its value in-place on every closure call, avoiding a
  // torch::tensor(...) allocation for each line-search trial point.
  torch::Tensor fval_t = torch::zeros( {},
                           torch::TensorOptions().dtype(torch::kDouble) );

  // The closure returns the objective and gradient of f(P(x)), with P the projection
  // onto the bounds: the line search follows the projected path and never evaluates
  // f outside the bounds, and the L-BFGS curvature pairs are those of the function
  // being minimised.  The gradient of f(P(x)) vanishes in the components where x is
  // outside its bounds, or on a bound with the descent direction pointing outwards.
  std::vector<double> xproj( nX );
  auto closure = [&]() -> torch::Tensor
  {
    optim.zero_grad();
    double const* xt = x_t.data_ptr<double>();
    for( int i=0; i<nX; ++i ) xproj[i] = std::min( std::max( xt[i], Xlow[i] ), Xupp[i] );
    if( !_eval_objective(nX,ObjRow,xproj.data()) ){
      failed = true;
      fval_t.fill_( std::numeric_limits<double>::quiet_NaN() );
      return fval_t;
    }
    auto grad = _eval_gradient(nX,ObjRow,xproj.data());
    if( grad.empty() ){
      failed = true;
      fval_t.fill_( std::numeric_limits<double>::quiet_NaN() );
      return fval_t;
    }
    for( int i=0; i<nX; ++i ){
      double const gi = grad[i] * sg;
      if( ( xt[i] <= Xlow[i] && gi > 0. ) || ( xt[i] >= Xupp[i] && gi < 0. )
       || xt[i] < Xlow[i] || xt[i] > Xupp[i] ) grad[i] = 0.;
    }
    _inject_grad(x_t, grad, sg);
    fval_t.fill_( Fobj * sg );
    return fval_t;
  };

  for( int iter=0; iter<maxiter; ++iter ){
    if( userclock()>tMAX ){ stat=3; break; }

    // 1. LBFGS direction update + line search
    optim.step(closure);
    if( failed ){ stat=2; break; }

    // 2. Projected point -- x_t itself is left to L-BFGS, which minimises f(P(x))
    double const* xt = x_t.data_ptr<double>();
    for( int i=0; i<nX; ++i ) xproj[i] = std::min( std::max( xt[i], Xlow[i] ), Xupp[i] );
    double const* xp = xproj.data();

    // 3. Re-evaluate objective at the projected (feasible) point
    if( !_eval_objective(nX,ObjRow,xp) ){ stat=2; break; }

    // 4. Gradient at the projected point
    auto grad = _eval_gradient(nX,ObjRow,xp);
    if( grad.empty() ){ stat=2; break; }

    // 5. Convergence check (projected gradient norm)
    const double pgn = _pgnorm(nX,xp,grad,sg);
    if( displevel>=2 ){
      std::ostringstream oss;
      oss << "  [LBFGS] iter " << iter << "  f=" << Fobj << "  |pg|=" << pgn << "\n";
      _log( oss.str() );
    }
    if( pgn < optimtol ){ stat=0; break; }
  }

  _project(x_t, lb_t, ub_t);
  Xval.assign(x_t.data_ptr<double>(), x_t.data_ptr<double>()+nX);
  _eval_objective(nX, ObjRow, Xval.data());
}

// =====================================================================
//  WORKER_TORCH::update / initialize / solve / finalize / feasible
// =====================================================================

inline void
WORKER_TORCH::update
( int nX, double const* Xl, double const* Xu, int nP_, double const* P0 )
{
  if( Xl ) Xlow.assign(Xl, Xl+nX);
  if( Xu ) Xupp.assign(Xu, Xu+nX);
  nP = nP_;
  if( !Pvar.empty() && !P0 )
    throw NLPSLV_TORCH::Exceptions(NLPSLV_TORCH::Exceptions::PARAM);
  if( P0 ) Pval.assign(P0, P0+nP_);

  // Pre-allocate bound tensors once here; solve() reuses them every call.
  lb_t = torch::from_blob( Xlow.data(), {(long)nX},
           torch::TensorOptions().dtype(torch::kDouble) ).clone();
  ub_t = torch::from_blob( Xupp.data(), {(long)nX},
           torch::TensorOptions().dtype(torch::kDouble) ).clone();

  // Invalidate subgraph caches — they are rebuilt lazily on first eval
  op_f.clear();
  op_df.clear();
}

inline void
WORKER_TORCH::initialize( int nX, double const* Xini )
{
  if( Xini ) Xval.assign(Xini, Xini+nX);
  else        Xval.assign(nX, 0.);
}

inline void
WORKER_TORCH::solve( int& stat, int ObjDir, int ObjRow )
{
  const int nX = (int)Xvar.size();

  // Clone the current iterate into a fresh requires_grad tensor.
  // lb_t and ub_t were pre-allocated in update() and are reused here.
  torch::Tensor x_t = torch::from_blob(
    Xval.data(), {(long)nX},
    torch::TensorOptions().dtype(torch::kDouble)
  ).clone();
  // Start from the projection of the initial point onto the bounds: the iterates,
  // the projected-gradient test and the feasibility check all assume x in bounds
  x_t.clamp_(lb_t, ub_t);
  x_t.requires_grad_(true);

  // Feasibility problem (no objective, or FEASPB): with bounds only, the projected
  // start point is feasible; the objective is evaluated there when there is one
  if( ObjRow < 0 || feaspb ){
    Xval.assign(x_t.data_ptr<double>(), x_t.data_ptr<double>()+nX);
    Fobj = std::numeric_limits<double>::quiet_NaN();
    stat = ( ObjRow < 0 || _eval_objective(nX, ObjRow, Xval.data()) )? 0: 2;
    return;
  }

  if( gradcheck ) _gradcheck( nX, ObjRow, x_t.data_ptr<double>() );

  std::vector<torch::Tensor> params{x_t};

  switch( solver_type ){

    case NLPSLV_TORCH::Options::SGD:{
      auto o = torch::optim::SGDOptions(lr)
        .momentum(momentum).weight_decay(weight_decay).nesterov(nesterov);
      torch::optim::SGD optim(params,o);
      _solve_stepwise(stat,ObjDir,ObjRow,optim,x_t,lb_t,ub_t);
      break; }

    case NLPSLV_TORCH::Options::ADAM:{
      auto o = torch::optim::AdamOptions(lr)
        .betas(std::make_tuple(beta1,beta2)).eps(eps_adam)
        .weight_decay(weight_decay).amsgrad(amsgrad);
      torch::optim::Adam optim(params,o);
      _solve_stepwise(stat,ObjDir,ObjRow,optim,x_t,lb_t,ub_t);
      break; }

    case NLPSLV_TORCH::Options::ADAMW:{
      auto o = torch::optim::AdamWOptions(lr)
        .betas(std::make_tuple(beta1,beta2)).eps(eps_adam)
        .weight_decay(weight_decay).amsgrad(amsgrad);
      torch::optim::AdamW optim(params,o);
      _solve_stepwise(stat,ObjDir,ObjRow,optim,x_t,lb_t,ub_t);
      break; }

    case NLPSLV_TORCH::Options::ADAGRAD:{
      auto o = torch::optim::AdagradOptions(lr)
        .lr_decay(lr_decay).weight_decay(weight_decay)
        .initial_accumulator_value(init_accum).eps(eps_adam);
      torch::optim::Adagrad optim(params,o);
      _solve_stepwise(stat,ObjDir,ObjRow,optim,x_t,lb_t,ub_t);
      break; }

    case NLPSLV_TORCH::Options::RMSPROP:{
      auto o = torch::optim::RMSpropOptions(lr)
        .alpha(alpha_rms).eps(eps_rms).weight_decay(weight_decay)
        .momentum(momentum).centered(centered);
      torch::optim::RMSprop optim(params,o);
      _solve_stepwise(stat,ObjDir,ObjRow,optim,x_t,lb_t,ub_t);
      break; }

    case NLPSLV_TORCH::Options::LBFGS:{
      // max_iter=1: one LBFGS direction update per outer iteration.
      // Our outer loop (maxiter steps) is therefore the sole iteration counter,
      // consistent with how SGD/Adam use MAXITER.
      //
      // max_eval=lbfgs_maxeval: caps the number of closure (f+grad) evaluations
      // that the strong-Wolfe line search may make per outer step (LBFGSOptions::
      // max_eval, not max_iter).
      //
      // tolerance_grad=0 / tolerance_change=0: disable PyTorch's internal early-
      // exit criteria so that our _pgnorm check is the sole convergence test.
      // Without this, PyTorch's default tolerance_change=1e-9 fires when the
      // objective change between inner steps is < 1e-9 (easily true when f is
      // already near 0), making all 200 outer iterations do nothing and returning
      // stat=1 even when the solution is optimal.
      auto o = torch::optim::LBFGSOptions(lr)
        .max_iter(1)
        .max_eval(lbfgs_maxeval)
        .tolerance_grad(0.)
        .tolerance_change(0.)
        .history_size(lbfgs_hist)
        .line_search_fn(lbfgs_lsrch);
      torch::optim::LBFGS optim(params,o);
      _solve_lbfgs(stat,ObjDir,ObjRow,optim,x_t,lb_t,ub_t);
      break; }

    default:
      stat=2; return;
  }
}

inline void
WORKER_TORCH::finalize( int stat, int ObjDir, int ObjRow, double ObjMul, int nF )
{
  solution.stat = stat;
  solution.x    = Xval;
  solution.p    = Pval;
  // Store the raw DAG objective value — ObjMul is a dual-variable convention
  // and must NOT be applied to the primal objective (cf. WORKER_SNOPT::finalize,
  // which stores Fval directly without scaling by ObjMul).
  solution.f.assign(nF, 0.);
  if( ObjRow>=0 && ObjRow<nF ) solution.f[ObjRow] = Fobj;
  // Lagrange multipliers are not produced by first-order methods
  solution.ux.assign(Xval.size(), 0.);
  solution.uf.assign(nF, 0.);
  if( ObjRow>=0 && ObjRow<nF ) solution.uf[ObjRow] = ObjMul;
}

inline bool
WORKER_TORCH::feasible( double FEASTOL, int nX )
{
  for( int i=0; i<nX; ++i ){
    if( solution.x[i] < Xlow[i]-FEASTOL ) return false;
    if( solution.x[i] > Xupp[i]+FEASTOL ) return false;
  }
  return true;
}

// =====================================================================
//  NLPSLV_TORCH::_build_cvar
//  Builds _Cvar (dense nX gradient expressions) using FFGraph::FAD or
//  FFGraph::BAD on the current objective node _Fvar[_ObjRow].
//  Called once by setup() and again by set_obj_lazy() when the
//  objective changes. For FAD/BAD/FD, _Cvar is left empty because
//  derivatives are computed numerically at evaluation time.
// =====================================================================
inline void
NLPSLV_TORCH::_build_cvar()
{
  switch( options.GRADMETH ){
    case Options::FSYM:
      _Cvar = _dag->FAD( { _Fvar[_ObjRow] }, _Xvar );
      break;
    case Options::BSYM:
      _Cvar = _dag->BAD( { _Fvar[_ObjRow] }, _Xvar );
      break;
    default:
      _Cvar.clear();
      break;
  }
}

// =====================================================================
//  NLPSLV_TORCH::setup
// =====================================================================
inline bool
NLPSLV_TORCH::setup( FFGraph* dag )
{
  // Reject general constraints
  unsigned nctr = 0;
  for( unsigned i=0; i<std::get<0>(_ctr).size(); ++i )
    if( !std::get<3>(_ctr)[i] ) ++nctr;
  if( nctr > 0 )
    throw Exceptions(Exceptions::CONSTRAINED);

  _dag = BASE_NLP::_dag;

  // Parameters
  _Pvar = _par;
  _nP   = _Pvar.size();

  // Decision variables and bounds
  _Xvar = _var;
  _nX   = _Xvar.size();
  _Xlow = _varlb;
  _Xupp = _varub;
  _Xini = ModelReader::_varini;

  // Objective
  _Fvar.clear(); _Flow.clear(); _Fupp.clear();
  if( std::get<0>(_obj).size() ){
    _Fvar.push_back( std::get<1>(_obj)[0] );
    _ObjDir = (std::get<0>(_obj)[0]==BASE_OPT::MIN ? -1 : 1);
    _ObjRow = 0;
    _ObjMul = -1.;
    _Flow.push_back(-BASE_OPT::INF);
    _Fupp.push_back( BASE_OPT::INF);
  } else {
    _ObjDir = 0; _ObjRow = -1; _ObjMul = 0.;
  }
  _nF = _Fvar.size();

  // Insert the model in the DAG dag, if given
  if( dag && dag != BASE_NLP::_dag ){
    _dag = dag;
    std::vector<FFVar> Pvar( _nP ), Xvar( _nX ), Fvar( _nF );
    if( _nP ) _dag->insert( BASE_NLP::_dag, _nP, _Pvar.data(), Pvar.data() );
    if( _nX ) _dag->insert( BASE_NLP::_dag, _nX, _Xvar.data(), Xvar.data() );
    if( _nF ) _dag->insert( BASE_NLP::_dag, _nF, _Fvar.data(), Fvar.data() );
    _Pvar.swap( Pvar );
    _Xvar.swap( Xvar );
    _Fvar.swap( Fvar );
  }

  // Build dense symbolic gradient (FSYM/BSYM) or leave empty (FAD/BAD/FD)
  if( _ObjRow >= 0 ) _build_cvar();
  else               _Cvar.clear();

  _recModel = false;
  _issetup  = true;
  return true;
}

// =====================================================================
//  NLPSLV_TORCH::_set_worker / _set_options / _resize_workers
// =====================================================================
inline void
NLPSLV_TORCH::_set_worker( WORKER_TORCH* th )
{
  th->Pvar.resize(_nP);
  th->Xvar.resize(_nX);
  th->Fvar.resize(_nF);
  th->Cvar.resize(_Cvar.size());
  th->dag.insert(_dag, _nP, _Pvar.data(), th->Pvar.data());
  th->dag.insert(_dag, _nX, _Xvar.data(), th->Xvar.data());
  th->dag.insert(_dag, _nF, _Fvar.data(), th->Fvar.data());
  if( !_Cvar.empty() )
    th->dag.insert(_dag, _Cvar.size(), _Cvar.data(), th->Cvar.data());
  th->Xlow  = _Xlow;
  th->Xupp  = _Xupp;
  th->op_f.clear();
  th->op_df.clear();
  th->tMAX  = userclock() + options.TIMELIMIT;
}

inline void
NLPSLV_TORCH::_set_options( WORKER_TORCH* th )
{
  th->solver_type   = (int)options.SOLVER;
  th->maxiter       = options.MAXITER;
  th->lr            = options.LR;
  th->momentum      = options.MOMENTUM;
  th->weight_decay  = options.WEIGHT_DECAY;
  th->nesterov      = options.NESTEROV;
  th->beta1         = options.BETA1;
  th->beta2         = options.BETA2;
  th->eps_adam      = options.EPS;
  th->amsgrad       = options.AMSGRAD;
  th->lr_decay      = options.LR_DECAY;
  th->init_accum    = options.INIT_ACCUM;
  th->alpha_rms     = options.ALPHA;
  th->eps_rms       = options.EPS_RMS;
  th->centered      = options.CENTERED;
  th->lbfgs_hist    = options.LBFGS_HIST;
  th->lbfgs_maxeval = options.LBFGS_MAXEVAL;
  th->lbfgs_lsrch   = options.LBFGS_LSRCH;
  th->optimtol      = options.OPTIMTOL;
  th->feaspb        = options.FEASPB;
  th->gradcheck     = options.GRADCHECK;
  if( options.LOGFILE != _logname ){
    if( _logfile.is_open() ) _logfile.close();
    _logname = options.LOGFILE;
  }
  if( !_logname.empty() && !_logfile.is_open() )
    _logfile.open( _logname, std::ios_base::app );
  th->os            = ( _logfile.is_open()? static_cast<std::ostream*>( &_logfile ): &std::cout );
  th->osmtx         = &_logmtx;
  th->displevel     = options.DISPLEVEL;
  th->Gmeth         = (int)options.GRADMETH;
}

inline void
NLPSLV_TORCH::_resize_workers( int noth )
{ while( (int)_worker.size()<noth ) _worker.push_back(new WORKER_TORCH); }

// =====================================================================
//  solve (single-point)
// =====================================================================
template<typename T>
inline int
NLPSLV_TORCH::solve
( double const* Xini, T const* Xbnd, double const* Pval, bool const warm )
{
  if( !_issetup ) throw Exceptions(Exceptions::SETUP);
  std::vector<double> Xl, Xu;
  if( Xbnd ){
    Xl.resize(_nX); Xu.resize(_nX);
    for( size_t i=0; i<_nX; ++i ){
      Xl[i]=Op<T>::l(Xbnd[i]); Xu[i]=Op<T>::u(Xbnd[i]);
    }
  }
  return solve(Xini, Xl.data(), Xu.data(), Pval, warm);
}

inline int
NLPSLV_TORCH::solve
( double const* Xini, double const* Xlow, double const* Xupp,
  double const* Pval, bool const )
{
  if( !_issetup ) throw Exceptions(Exceptions::SETUP);

  _resize_workers(1);
  _set_worker (_worker[0]);
  _set_options(_worker[0]);
  _worker[0]->update(_nX, Xlow, Xupp, _nP, Pval);

  double const* Xini_eff = Xini;
  if( !Xini_eff && !_Xini.empty() ) Xini_eff = _Xini.data();
  _worker[0]->initialize(_nX, Xini_eff);

  static const char* const nm[] =
    {"SGD","Adam","AdamW","Adagrad","RMSprop","L-BFGS"};
  if( options.DISPLEVEL>=1 ){
    std::ostringstream oss;
    oss << "\nNLPSLV_TORCH: starting " << nm[(int)options.SOLVER]
        << " (lr=" << options.LR << ", maxiter=" << options.MAXITER << ")\n";
    _worker[0]->_log( oss.str() );
  }

  int stat;
  _worker[0]->solve(stat, _ObjDir, _ObjRow);
  _worker[0]->finalize(stat, _ObjDir, _ObjRow, _ObjMul, _nF);
  _solution = _worker[0]->solution;

  if( options.DISPLEVEL>=1 && _ObjRow>=0 ){
    std::ostringstream oss;
    oss << "NLPSLV_TORCH: stat=" << stat << "  obj=" << _solution.f[_ObjRow] << "\n";
    _worker[0]->_log( oss.str() );
  }
  return stat;
}

// =====================================================================
//  solve (multistart)
// =====================================================================
#ifdef CANON__USE_SOBOL

template<typename T>
inline int
NLPSLV_TORCH::solve
( size_t NSAM, T const* Xbnd, double const* Pval,
  bool const* logscal, bool const disp )
{
  if( !_issetup ) throw Exceptions(Exceptions::SETUP);
  std::vector<double> Xl(_nX), Xu(_nX);
  for( size_t i=0; i<_nX; ++i ){
    Xl[i]=Op<T>::l(Xbnd[i]); Xu[i]=Op<T>::u(Xbnd[i]);
  }
  return solve(NSAM, Xl.data(), Xu.data(), Pval, logscal, disp);
}

inline int
NLPSLV_TORCH::solve
( size_t NSAM, double const* Xlow, double const* Xupp,
  double const* Pval, bool const* logscal, bool const DISP )
{
  if( !_issetup ) throw Exceptions(Exceptions::SETUP);

  const size_t NOTH = (options.MAXTHREAD>0 ?
    options.MAXTHREAD : std::thread::hardware_concurrency());
  _resize_workers(NOTH);
  for( size_t th=0; th<NOTH; ++th ){
    _set_worker (_worker[th]);
    _set_options(_worker[th]);
    _worker[th]->update(_nX, Xlow, Xupp, _nP, Pval);
  }

  if( DISP ) std::cout << "\nMULTISTART (TORCH): ";

  std::vector<int>          feasible(NOTH,0);
  std::vector<SOLUTION_OPT> solution(NOTH);
  _solution.reset();

  std::vector<std::thread> vth(NOTH-1);
  for( size_t th=1; th<NOTH; ++th )
    vth[th-1] = std::thread(&NLPSLV_TORCH::_mssolve, this,
                            th, NOTH, NSAM, logscal, DISP,
                            std::ref(feasible[th]), std::ref(solution[th]));
  _mssolve(0, NOTH, NSAM, logscal, DISP, feasible[0], solution[0]);

  // Join all the threads before returning: destroying a joinable std::thread
  // calls std::terminate
  for( size_t th=1; th<NOTH; ++th )
    vth[th-1].join();

  // Select the best feasible solution, or the first feasible one for a feasibility problem
  bool found = false;
  for( size_t th=0; th<NOTH; ++th ){
    if( !feasible[th] ) continue;
    if( !found ){
      _solution=solution[th]; found=true;
      if( options.FEASPB || !_ObjDir ) break;
      continue;
    }
    if( _ObjDir==-1 && solution[th].f[_ObjRow] < _solution.f[_ObjRow] )
      _solution=solution[th];
    else if( _ObjDir==1 && solution[th].f[_ObjRow] > _solution.f[_ObjRow] )
      _solution=solution[th];
  }
  if( DISP ) std::cout << "\n";
  return _solution.stat;
}

inline void
NLPSLV_TORCH::_mssolve
( size_t th, size_t NOTH, size_t NSAM, bool const* logscal,
  bool DISP, int& feasible, SOLUTION_OPT& solution )
{
  std::vector<double> vSAM(_nX), Xini(_nX);
  typedef boost::random::sobol_engine<boost::uint_least64_t,64u> sobol64;
  typedef boost::variate_generator<sobol64,boost::uniform_01<double>> qrgen;
  sobol64 eng(_nX);
  qrgen   gen(eng,boost::uniform_01<double>());
  gen.engine().seed(th);

  int stat;
  for( size_t k=th; k<NSAM && userclock()<_worker[th]->tMAX; k+=NOTH ){
    for( size_t i=0; i<_nX; ++i ){
      vSAM[i] = gen();
      if( !logscal || !logscal[i] || _worker[th]->Xlow[i]<=0. )
        Xini[i] = _worker[th]->Xlow[i] +
                  (_worker[th]->Xupp[i]-_worker[th]->Xlow[i]) * vSAM[i];
      else
        Xini[i] = std::exp( std::log(_worker[th]->Xlow[i]) +
                           (std::log(_worker[th]->Xupp[i]) -
                            std::log(_worker[th]->Xlow[i])) * vSAM[i] );
    }
    _worker[th]->initialize(_nX, Xini.data());
    _worker[th]->gradcheck = ( options.GRADCHECK && th==0 && k==0 );
    _worker[th]->solve(stat, _ObjDir, _ObjRow);
    _worker[th]->finalize(stat, _ObjDir, _ObjRow, _ObjMul, _nF);

    if( !_worker[th]->feasible(options.FEASTOL, _nX) ){
      if(DISP) std::cout << "·";
    } else {
      if(DISP) std::cout << "*";
      if( options.FEASPB || !_ObjDir ){
        solution=_worker[th]->solution; feasible=1; break;
      }
      else if( !feasible ){
        solution=_worker[th]->solution; feasible=1;
      }
      else if( _ObjDir==-1 && _worker[th]->solution.f[_ObjRow] < solution.f[_ObjRow] )
        solution=_worker[th]->solution;
      else if( _ObjDir==1  && _worker[th]->solution.f[_ObjRow] > solution.f[_ObjRow] )
        solution=_worker[th]->solution;
    }
    gen.engine().discard((NOTH-1)*_nX);
  }
}
#endif // CANON__USE_SOBOL

// =====================================================================
//  is_feasible — evaluates directly on _dag without a worker
// =====================================================================
inline bool
NLPSLV_TORCH::is_feasible
( double const& CTRTOL, double const* x, double const* p )
{
  if( !x || !_issetup ) return false;
  for( size_t i=0; i<_nX; ++i ){
    if( _Xlow[i]-x[i] > CTRTOL ) return false;
    if( x[i]-_Xupp[i] > CTRTOL ) return false;
  }
  return true;
}

inline bool
NLPSLV_TORCH::is_feasible( double const& CTRTOL )
{
  if( _solution.x.empty() ) return false;
  return is_feasible(CTRTOL, _solution.x.data(),
                     _nP && !_solution.p.empty() ? _solution.p.data() : nullptr);
}

// =====================================================================
//  _record_model / restore_model
// =====================================================================
inline bool
NLPSLV_TORCH::_record_model()
{
  if( _recModel ) return false;
  _recObjDir = _ObjDir;   _recObjRow = _ObjRow;   _recObjMul = _ObjMul;
  _recFvar   = _Fvar;     _recFlow   = _Flow;      _recFupp   = _Fupp;
  _recnF     = _nF;       _recCvar   = _Cvar;
  _recModel  = true;
  return true;
}

inline bool
NLPSLV_TORCH::restore_model()
{
  if( !_recModel ) return false;
  _ObjDir = _recObjDir;   _ObjRow = _recObjRow;   _ObjMul = _recObjMul;
  _Fvar.swap(_recFvar);   _Flow.swap(_recFlow);    _Fupp.swap(_recFupp);
  _nF    = _recnF;        _Cvar.swap(_recCvar);
  _recModel = false;
  return true;
}

// =====================================================================
//  set_obj_lazy / add_ctr_lazy
// =====================================================================
inline bool
NLPSLV_TORCH::set_obj_lazy
( BASE_OPT::t_OBJ const& type, FFVar const& obj )
{
  if( !_issetup ) throw Exceptions(Exceptions::SETUP);
  _record_model();

  _ObjDir = (type==BASE_OPT::MIN ? -1 : 1);
  if( _ObjRow < 0 ){
    // No objective was present — insert at front
    _ObjRow = 0;
    _Fvar.insert(_Fvar.begin(), obj);
    _Flow.insert(_Flow.begin(), -BASE_OPT::INF);
    _Fupp.insert(_Fupp.begin(),  BASE_OPT::INF);
    _nF = _Fvar.size();
  } else {
    _Fvar[_ObjRow] = obj;
  }
  _ObjMul = -1.;

  // Rebuild dense gradient expressions for the new objective
  _build_cvar();
  return true;
}

inline bool
NLPSLV_TORCH::add_ctr_lazy( BASE_OPT::t_CTR const, FFVar const& )
{
  // General constraints are not supported; record only for model-restore symmetry
  if( !_issetup ) throw Exceptions(Exceptions::SETUP);
  _record_model();
  return false;
}

// =====================================================================
//  deep_copy_from
// =====================================================================
inline bool
NLPSLV_TORCH::deep_copy_from
( NLPSLV_TORCH const& src, FFGraph& dag )
{
  if( this==&src || !src._issetup ) return false;

  for( auto&& w : _worker ) delete w;
  _worker.clear();

  BASE_NLP::set(src); // shallow copy of the model description, in the source DAG
  this->ModelReader::_varini = src.ModelReader::_varini;
  options = src.options;

  // The solver's DAG nodes are inserted in the target DAG dag (which may be
  // the source DAG), from the DAG where they live in the source solver
  _dag  = &dag;

  _nP   = src._nP;
  _Pvar.resize(_nP);
  if( _nP ) _dag->insert(src._dag, _nP, src._Pvar.data(), _Pvar.data());

  _nX   = src._nX;
  _Xvar.resize(_nX);
  if( _nX ) _dag->insert(src._dag, _nX, src._Xvar.data(), _Xvar.data());
  _Xlow = src._Xlow;  _Xupp = src._Xupp;  _Xini = src._Xini;

  _nF   = src._nF;
  _Fvar.resize(_nF);
  if( _nF ) _dag->insert(src._dag, _nF, src._Fvar.data(), _Fvar.data());
  _Flow = src._Flow;  _Fupp = src._Fupp;

  _ObjDir = src._ObjDir;  _ObjRow = src._ObjRow;  _ObjMul = src._ObjMul;

  _Cvar.resize(src._Cvar.size());
  if( !src._Cvar.empty() )
    _dag->insert(src._dag, src._Cvar.size(), src._Cvar.data(), _Cvar.data());

  // Recording state
  _recModel  = src._recModel;
  if( _recModel ){
    _recObjDir = src._recObjDir;  _recObjRow = src._recObjRow;
    _recObjMul = src._recObjMul;  _recnF     = src._recnF;
    _recFvar.resize(_recnF);
    if( _recnF ) _dag->insert(src._dag, _recnF, src._recFvar.data(), _recFvar.data());
    _recFlow = src._recFlow;  _recFupp = src._recFupp;
    _recCvar.resize(src._recCvar.size());
    if( !src._recCvar.empty() )
      _dag->insert(src._dag, src._recCvar.size(), src._recCvar.data(), _recCvar.data());
  }

  _solution.reset();
  _issetup  = true;
  return true;
}

} // namespace mc

#endif // CANON__NLPSLV_TORCH_HPP
