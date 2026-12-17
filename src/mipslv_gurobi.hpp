// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

#ifndef MC__MIPSLV_GUROBI_HPP
#define MC__MIPSLV_GUROBI_HPP

#include <type_traits>
#include <stdexcept>
#include <cassert>
#include <algorithm>
#include <cmath>
#include <set>
#include <memory>
#include <iomanip>
#include <sstream>

#include "base_opt.hpp"
#include "polimage.hpp"
#include "grbapi.hpp"

#undef MC__MIPSLV_DEBUG
#undef MC__MIPSLV_TRACE

// Gurobi is called through its C API, loaded at run time (grbapi.hpp): Gurobi 12 or later, found when the first
// model is built. Nonlinear cuts (PolCut<T>::NLIN) are passed to Gurobi as expression trees, through the calls of
// the release loaded:
//  - Gurobi 12-13: general nonlinear constraints, GRBaddgenconstrNL( y, f );
//  - Gurobi 14+:   nonlinear constraints, GRBaddnlconstr( f - y == 0 ); general nonlinear constraints are
//                  deprecated as of Gurobi 14.
// tanh, an operation of the trees from Gurobi 13, is written 2 logistic(2x) - 1 with Gurobi 12. Defining
// MC__MIPSLV_USE_GENCONSTR12 selects the function constraints instead (GRBaddgenconstrPoly/Pow/Exp/...),
// piecewise-linear approximations deprecated since Gurobi 13.

#if defined(__GLIBC__)
extern "C"{
  #include <fenv.h>
}
#endif

namespace mc
{
//! @brief C++ class for solution of mixed-integer programs using GUROBI
////////////////////////////////////////////////////////////////////////
//! mc::MIPSLV_GUROBI is a C++ class to enable the construction and
//! solution of mixed-integer programs (MILP, MIQP, MIQCQP) using the
//! C API of GUROBI (12 or later), loaded at run time (see grbapi.hpp).
////////////////////////////////////////////////////////////////////////
template< typename T>
class MIPSLV_GUROBI
: public virtual BASE_OPT
{
public:
  // Typedef's
  //! @brief Variable of the Gurobi model: its index
  typedef std::map< const PolVar<T>*, int, lt_PolVar<T> > t_MIPVar;
  //! @brief Linear constraint of the Gurobi model: a handle that stays valid when other constraints are removed
  struct t_MIPCtr
  {
    //! @brief Handle (-1: no constraint)
    long id = -1;
  };

protected:

  //! @brief Gurobi library
  grb::Library const* _GRBlib;

  //! @brief GUROBI environment
  grb::env_t* _GRBenv;

  //! @brief GUROBI model
  grb::model_t* _GRBmodel;

  //! @brief map of variables in MIP model vs DAG
  t_MIPVar _MIPvar;

  //! @brief whether GUROBI has sent an exception
  bool _GRBexcpt;

  //! @brief Polyhedral image environment
  PolImg<T>* _POLenv;

  //! @brief Number of variables in the model (pending ones included)
  int _GRBnvar;

  //! @brief Number of linear constraints in the model (pending ones included)
  int _GRBnrow;

  //! @brief Row of the linear constraint of each handle (-1: removed)
  std::vector<int> _GRBrow;

  //! @brief Whether variables or constraints were added since the last update of the model
  bool _GRBpending;

public:

  //! @brief Constructor
  MIPSLV_GUROBI
    ()
    : _GRBlib( nullptr ),
      _GRBenv( nullptr ),
      _GRBmodel( nullptr ),
      _GRBexcpt( false ),
      _POLenv( nullptr ),
      _GRBnvar( 0 ),
      _GRBnrow( 0 ),
      _GRBpending( false )
    {}

  //! @brief Destructor
  virtual ~MIPSLV_GUROBI()
    {
      if( _GRBmodel ) _GRBlib->freemodel( _GRBmodel );
      if( _GRBenv )   _GRBlib->freeenv( _GRBenv );
    }

  //! @brief MIP solution status
  enum STATUS{
     OPTIMAL=0,   //!< Optimal solution found within tolerances
     SUBOPTIMAL,  //!< Unable to satisfy optimality tolerances, but sub-optimal solution available
     INFEASIBLE,  //!< Infeasible, but not unbounded
     INFORUNBND,  //!< Infeasible or unbounded
     UNBOUNDED,   //!< Unbounded
     TIMELIMIT,   //!< Time limit reached
     OTHER        //!< Undefined
  };

  //! @brief MIP options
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
        ALGO             = -1;
        PRESOLVE         = -1;
        LPWARMSTART      = 1;
        CONTRELAX        = false;
        DUALRED          = 1;
        NONCONVEX        = -1;
        FEASTOL          = 1e-6;
        INTFEASTOL       = 1e-5;
        OPTIMTOL         = 1e-6;
        MIPRELGAP        = 1e-4;
        MIPABSGAP        = 1e-10;
        OBBT             = -1;
        INTEGRALITYFOCUS = 0;
        NUMERICFOCUS     = 0;
        SCALEFLAG        = -1;
        MIPFOCUS         = 0;
        CONCURRENTMIP    = 1;
        HEURISTICS       = 0.05;
        PRESOS1BIGM      = -1.;
        PRESOS2BIGM      = -1.;
        QCPEQFACTOR      = 1;
        FUNCNONLINEAR    = 1;
        FUNCMAXVAL       = 1e6;
        PWLRELGAP        = 1e-5;
        TIMELIMIT        = 6e2;
        THREADS          = 0;
        POOLSIZE         = 1;
        DISPLEVEL        = 1;
        DUALRAY          = false;
        LOGFILE.clear();
        OUTPUTFILE.clear();
      }
    //! @brief Interval type of the solver class
    typedef T t_Interval;

    //! @brief Assignment operator
    Options& operator= ( Options const& options )
      { return _set( options ); }

    //! @brief Constructor from the options of mc::MIPSLV_GUROBI with another interval type
    template <typename OPT, typename = std::enable_if_t<
      !std::is_same_v<OPT,Options> && std::is_same_v<OPT,typename MIPSLV_GUROBI<typename OPT::t_Interval>::Options> >>
    Options ( OPT const& options )
      { _set( options ); }

    //! @brief Assignment of the options of mc::MIPSLV_GUROBI with another interval type
    template <typename OPT, typename = std::enable_if_t<
      !std::is_same_v<OPT,Options> && std::is_same_v<OPT,typename MIPSLV_GUROBI<typename OPT::t_Interval>::Options> >>
    Options& operator= ( OPT const& options )
      { return _set( options ); }

    //! @brief Copy constructor
    Options ( Options const& options )
      { _set( options ); }

  private:
    //! @brief Set the options to those of mc::MIPSLV_GUROBI with any interval type
    template <typename OPT>
    Options& _set ( OPT const& options ){
        ALGO             = options.ALGO;
        PRESOLVE         = options.PRESOLVE;
        LPWARMSTART      = options.LPWARMSTART;        
        CONTRELAX        = options.CONTRELAX;
        DUALRED          = options.DUALRED;
        NONCONVEX        = options.NONCONVEX;
        FEASTOL          = options.FEASTOL;
        INTFEASTOL       = options.INTFEASTOL;
        OPTIMTOL         = options.OPTIMTOL;
        MIPRELGAP        = options.MIPRELGAP;
        MIPABSGAP        = options.MIPABSGAP;
        OBBT             = options.OBBT;
        INTEGRALITYFOCUS = options.INTEGRALITYFOCUS;
        NUMERICFOCUS     = options.NUMERICFOCUS;
        SCALEFLAG        = options.SCALEFLAG;
        MIPFOCUS         = options.MIPFOCUS;
        CONCURRENTMIP    = options.CONCURRENTMIP;
        HEURISTICS       = options.HEURISTICS;
        PRESOS1BIGM      = options.PRESOS1BIGM;
        PRESOS2BIGM      = options.PRESOS2BIGM;
        QCPEQFACTOR      = options.QCPEQFACTOR;
        FUNCNONLINEAR    = options.FUNCNONLINEAR;
        FUNCMAXVAL       = options.FUNCMAXVAL;
        PWLRELGAP        = options.PWLRELGAP;
        TIMELIMIT        = options.TIMELIMIT;
        THREADS          = options.THREADS;
        POOLSIZE         = options.POOLSIZE;
        DISPLEVEL        = options.DISPLEVEL;
        DUALRAY          = options.DUALRAY;
        LOGFILE          = options.LOGFILE;
        OUTPUTFILE       = options.OUTPUTFILE;
        return *this ;
      }

  public:
    //! @brief Algorithm used to solve continuous models or the root node of a MIP model. The default options is: -1=automatic. Other options are: 0=primal simplex, 1=dual simplex, 2=barrier, 3=concurrent, 4=deterministic concurrent, 5=deterministic concurrent simplex. 
    int ALGO;
    //! @brief Controls the presolve level. A value of -1 corresponds to an automatic setting. Other options are off (0), conservative (1), or aggressive (2). More aggressive application of presolve takes more time, but can sometimes lead to a significantly tighter model.
    int PRESOLVE;
    //! @brief Controls whether and how Gurobi uses warm start information for an LP optimization. A value of 0 ignores any start information and solves the model from scratch. Setting it to 1 (the default) uses the provided warm start information to solve the original, unpresolved problem, regardless of whether presolve is enabled. Setting it to 2 uses the start information to solve the presolved problem, assuming that presolve is enabled.
    int LPWARMSTART;
    //! @brief Determines whether to relax binary/integer variables as continuous variables during solve, and to leave out the SOS constraints.
    bool CONTRELAX;
    //! @brief Determines whether dual reductions are performed in presolve. The default value of 1 enables these redutions. You can set the parameter to 0 to disable these reductions if you received an optimization status of INF_OR_UNBD and would like a more definitive conclusion. 
    int DUALRED;
    //! @brief Sets the strategy for handling non-convex quadratic objectives or non-convex quadratic constraints. With setting 0, an error is reported if the original user model contains non-convex quadratic constructs. With setting 1, an error is reported if non-convex quadratic constructs could not be discarded or linearized during presolve. With the default setting 2, non-convex quadratic problems are solved by means of translating them into bilinear form and applying spatial branching. The default -1 setting is currently almost equivalent to 2, except that it takes less care to avoid presolve reductions that might transform a convex constraint into one that can no longer be detected to be convex, and thus can sometimes perform more presolve reductions.
    int NONCONVEX;
    //! @brief All constraints must be satisfied to this tolerance. Tightening this tolerance can produce smaller constraint violations, but for numerically challenging models it can sometimes lead to much larger iteration counts. 
    double FEASTOL;
     //! @brief An integrality restriction on a variable is considered satisfied when the variable's value is less than this tolerance from the nearest integer value.
    double INTFEASTOL;
     //! @brief Reduced costs must all be smaller than this tolerance in the improving direction in order for a model to be declared optimal.
    double OPTIMTOL;
    //! @brief The MIP solver will terminate (with an optimal result) when the gap between the lower and upper objective bound is less than this tolerance times the absolute value of the upper bound. 
    double MIPRELGAP;
    //! @brief The MIP solver will terminate (with an optimal result) when the gap between the lower and upper objective bound is less than this tolerance. 
    double MIPABSGAP;
    //! @brief Controls aggressiveness of Optimality-Based Bound Tightening. The default setting (-1) is an automatic setting which chooses a rather moderate setting. Levels 1-3 describe the amount of work allowed for OBBT ranging from moderate to aggressive. Value 0 disables Optimality-Based Bound Tightening (OBBT).
    int OBBT;
    //! @brief Setting this parameter to 1 requests that the solver work harder to try to avoid solutions that exploit integrality tolerances. More precisely, the solver tries to find solutions that are still (nearly) feasible if all integer variables are rounded to exact integral values. We should say that the solver won’t always succeed in finding such solutions, and that this setting introduces a modest performance penalty, but the setting will significantly reduce the frequency and magnitude of such violations.
    int INTEGRALITYFOCUS;
    //! @brief Controls the degree to which the code attempts to detect and manage numerical issues. The default setting (0) makes an automatic choice, with a slight preference for speed. Settings 1-3 increasingly shift the focus towards being more careful in numerical computations. With higher values, the code will spend more time checking the numerical accuracy of intermediate results, and it will employ more expensive techniques in order to avoid potential numerical issues. 
    int NUMERICFOCUS;
    //! @brief Controls model scaling. By default, the rows and columns of the model are scaled in order to improve the numerical properties of the constraint matrix. The scaling is removed before the final solution is returned. Scaling typically reduces solution times, but it may lead to larger constraint violations in the original, unscaled model. Turning off scaling (ScaleFlag=0) can sometimes produce smaller constraint violations. Choosing a different scaling setting 1-3 can sometimes improve performance for particularly numerically difficult models.  
    int SCALEFLAG;
    //! @brief Modifies high-level solution strategy depending on your goals. By default, the Gurobi MIP solver strikes a balance between finding new feasible solutions and proving that the current solution is optimal. If you are more interested in finding feasible solutions quickly, you can select MIPFocus=1. If you believe the solver is having no trouble finding good quality solutions, and wish to focus more attention on proving optimality, select MIPFocus=2. If the best objective bound is moving very slowly (or not at all), you may want to try MIPFocus=3 to focus on the bound. 
    int MIPFOCUS;
    //! @brief Number of independent MIP solves run in parallel, with different random seeds, which can be useful when MIP solve times vary much with the seed. Each concurrent solve takes a share of the threads. The default value of 1 runs a single MIP solve.
    int CONCURRENTMIP;
    //! @brief Determines the amount of time spent in MIP heuristics. You can think of the value as the desired fraction of total MIP runtime devoted to heuristics. The default value of 0.05 aims to spend 5% of runtime on heuristics. Larger values produce more and better feasible solutions, at a cost of slower progress in the best bound. 
    double HEURISTICS;
    //! @brief Controls the automatic reformulation of SOS1 constraints into binary form. SOS1 constraints are often handled more efficiently using a binary representation. The reformulation often requires big-M values to be introduced as coefficients. This parameter specifies the largest big-M that can be introduced by presolve when performing this reformulation. Larger values increase the chances that an SOS1 constraint will be reformulated, but very large values (e.g., 1e8) can lead to numerical issues. The default value of -1 chooses a threshold automatically. You should set the parameter to 0 to shut off SOS1 reformulation entirely, or a large value to force reformulation. 
    double PRESOS1BIGM;
    //! @brief Controls the automatic reformulation of SOS2 constraints into binary form. SOS2 constraints are often handled more efficiently using a binary representation. The reformulation often requires big-M values to be introduced as coefficients. This parameter specifies the largest big-M that can be introduced by presolve when performing this reformulation. Larger values increase the chances that an SOS2 constraint will be reformulated, but very large values (e.g., 1e8) can lead to numerical issues. The default value of 0 disables the reformulation. You can set the parameter to -1 to choose an automatic approach, or a large value to force reformulation. 
    double PRESOS2BIGM;
    //! @brief Setting the hidden parameter GURO_PAR_QCPEQFACTOR=0 avoids the addition of redundant constraints which describe a factored out quadratic term.
    bool QCPEQFACTOR;
    //! @brief Only with MC__MIPSLV_USE_GENCONSTR12 (function constraints); nonlinear constraints are always treated as nonlinear. Controls whether general function constraints are treated as nonlinear functions (1) or are approximated via the piecewise-linear approximation approach (0). The default value is 1. In the piecewise-linear approach, it is of paramount important to fine-tune the values of the options PWLRELGAP and FUNCMAXVAL.
    int FUNCNONLINEAR;
    //! @brief Sets the maximum allowed value for x and y variables in function constraints. Very large values in piecewise-linear approximations can cause numerical errors. The default value is 1e+6. This parameter limits the bounds on the variables that participate in function constraints - any bound larger than this limit will be truncated.
    double FUNCMAXVAL;
     //! @brief Only with MC__MIPSLV_USE_GENCONSTR12 (function constraints). Sets the maximum relative error in the piecewise-linear approximations of the nonlinear functions. Gurobi will choose pieces, typically of different sizes, to achieve that error bound. Note that the number of pieces required may be quite large when setting a tight error tolerance. The default value of 0.05 specifies a 5% maximal relative error gap.
    double PWLRELGAP;
    //! @brief Limits the total time expended (in seconds). Optimization returns with a TIMELIMIT status if the limit is exceeded.
    double TIMELIMIT;
    //! @brief Limits the number of threads used by the MIP solver. The default value of 0 allows to use all available threads.
    unsigned THREADS;
    //! @brief Largest number of solutions returned by get_variable, see mc::MIPSLV::Options::POOLSIZE. Sets the Gurobi parameter PoolSolutions to POOLSIZE where it is larger than its default 10.
    unsigned POOLSIZE;
    //! @brief Enables or disables solver output. The default value of 1 shows the solver iterations and results.
    int DISPLEVEL;
    //! @brief Whether a ray proving infeasibility is wanted from an infeasible LP, see mc::MIPSLV::Options::SAFEBND. Sets the Gurobi parameter InfUnbdInfo.
    bool DUALRAY;
    //! @brief The name of the Gurobi log file. Modifying this parameter closes the current log file and opens the specified file. Use an empty string for no log file.
    std::string LOGFILE;
    //! @brief The name of the file to be written before solving the model. Valid suffixes are .mps, .rew, .lp, or .rlp for writing the model.
    std::string OUTPUTFILE;
    //! @brief Display
    void display
      ( std::ostream&out = std::cout )
      const;
    //! @brief Piecewise-linear option string
    std::string pwl
      ()
      const;
    //! @brief Piecewise-linear approximation range check
    void check_pwl
      ( T const& x, T const& y )
      const; 
  };
  //! @brief MIP options
  Options options;

  //! @brief Reset MIP model
  void reset
    ();

  //! @brief Set variables and cuts in MIP
  void set_cuts
    ( PolImg<T>* env, bool const reset_=true, std::set<PolCut<T> const*> const* drop_=nullptr );

  //! @brief Set objective in MIP
  void set_objective
    ( PolVar<T> const& pObj, t_OBJ const& tObj, bool const appvar_=true );

  //! @brief Set objective in MIP
  void set_objective
    ( unsigned const nObj, PolVar<T> const* pObj, double const* cObj,
      t_OBJ const& tObj, bool const appvar_=true );

  //! @brief Update objective term in MIP
  void update_objective
    ( PolVar<T> const& pObj, double const& cObj, bool const appvar_=true );

  //! @brief Update objective terms in MIP
  void update_objective
    ( unsigned const nObj, PolVar<T> const* pObj, double const* cObj,
      bool const appvar_=true );

  //! @brief Add constraint in MIP
  t_MIPCtr add_constraint
    ( PolVar<T> const& pCtr, t_CTR const& tCtr, const double rhs=0.,
      bool const appvar_=true );

  //! @brief Add constraint in MIP
  t_MIPCtr add_constraint
    ( unsigned const nCtr, PolVar<T> const* pCtr, double const* cCtr,
      t_CTR const& tCtr, double const rhs=0., bool const appvar_=true );

  //! @brief Modify constraint RHS in MIP
  t_MIPCtr & update_constraint
    ( t_MIPCtr & ctr, double const rhs );

  //! @brief Dummy constraint in MIP
  t_MIPCtr dummy_constraint
    ()
    { return t_MIPCtr(); }

  //! @brief Remove constraint from MIP
  void remove_constraint
    ( t_MIPCtr & ctr );

  //! @brief Solve MIP
  void solve
    ();

  //! @brief Set starting point and branch priority of PolImg variable <a>X</a>
  bool set_variable
    ( PolVar<T> const& X, double const* pval, unsigned const priority,
      bool const appvar_ )
    {
      try{
        auto itv = _set_var( X, appvar_ );
        if( itv == _MIPvar.end() ) return false;
        _check( _GRBlib->setdblattrelement( _GRBmodel, "Start", itv->second, pval? *pval: grb::UNDEFINED ), "Start" );
        _check( _GRBlib->setintattrelement( _GRBmodel, "BranchPriority", itv->second, (int)priority ), "BranchPriority" );
      }
      catch( std::runtime_error const& e ){
        return false;
      }
      return true;
    }

  //! @brief Value of PolImg variable <a>X</a> after last MIP call
  double get_variable
    ( PolVar<T> const& X )
    const
    {
      auto itv = _MIPvar.find( const_cast<PolVar<T>*>(&X) );
      if( itv == _MIPvar.end() )
        throw std::runtime_error("MIPSLV_GUROBI - Error: Querying non-partipating variable");
      return _get_dbl( "X", itv->second );
    }

  //! @brief Value of DAG variable <a>X</a> after last MIP call
  double get_variable
    ( FFVar const& X )
    const
    {
      auto itp = _POLenv->Vars().find( X.id() );
      if( itp == _POLenv->Vars().end() )
        throw std::runtime_error("MIPSLV_GUROBI - Error: Querying variable not registered in polyhedral image");
      auto itv = _MIPvar.find( itp->second );
      if( itv == _MIPvar.end() )
        throw std::runtime_error("MIPSLV_GUROBI - Error: Querying non-partipating variable");
      return _get_dbl( "X", itv->second );
    }

  //! @brief Number of solutions of the last MIP call that get_variable returns (SolCount, at most
  //!        options.POOLSIZE)
  size_t solution_count
    ()
    const
    {
      if( !has_solution() ) return 0;
      return std::min<size_t>( _get_int( "SolCount" ), std::max( 1u, options.POOLSIZE ) );
    }

  //! @brief Value of PolImg variable <a>X</a> in the solution <a>k</a> of the last MIP call, in
  //!        the order of Gurobi's solution pool (best first)
  double get_variable
    ( PolVar<T> const& X, size_t const k )
    const
    {
      auto itv = _MIPvar.find( const_cast<PolVar<T>*>(&X) );
      if( itv == _MIPvar.end() )
        throw std::runtime_error("MIPSLV_GUROBI - Error: Querying non-partipating variable");
      return _get_pool( itv->second, k );
    }

  //! @brief Value of DAG variable <a>X</a> in the solution <a>k</a> of the last MIP call
  double get_variable
    ( FFVar const& X, size_t const k )
    const
    {
      auto itp = _POLenv->Vars().find( X.id() );
      if( itp == _POLenv->Vars().end() )
        throw std::runtime_error("MIPSLV_GUROBI - Error: Querying variable not registered in polyhedral image");
      auto itv = _MIPvar.find( itp->second );
      if( itv == _MIPvar.end() )
        throw std::runtime_error("MIPSLV_GUROBI - Error: Querying non-partipating variable");
      return _get_pool( itv->second, k );
    }

  //! @brief Optimal cost value after last MIP call
  double get_objective
    ()
    const
    {
      return _get_dbl( "ObjVal" );
    }

  //! @brief Optimal cost bound after last MIP call: the bound of the branch and bound of a MIP, and
  //!        of a continuous model that Gurobi solves by branch and bound -- with non-convex quadratic
  //!        or nonlinear constraints --, which Gurobi 14 does not count as a MIP (IsMIP); the objective
  //!        value of a model for which Gurobi gives no ObjBound
  double get_objective_bound
    ()
    const
    {
      if( _get_int( "IsMIP" ) ) return _get_dbl( "ObjBound" );
      double bound = 0.;
      if( !_GRBlib->getdblattr( _GRBmodel, "ObjBound", &bound ) ) return bound;
      return _get_dbl( "ObjVal" );
    }

  //! @brief Whether the model has integer variables, SOS or general constraints
  bool is_mip
    ()
    const
    {
      if( _GRBexcpt || !_GRBmodel ) return false;
      try{ return _get_int( "IsMIP" ); }
      catch( GRBException const& ){ return false; }
    }

  //! @brief Whether the last MIP call found a feasible solution, e.g. before a time limit
  bool has_solution
    ()
    const
    {
      if( _GRBexcpt || !_GRBmodel ) return false;
      try{ return _get_int( "SolCount" ) > 0; }
      catch( GRBException const& ){ return false; }
    }

  //! @brief Status after last MIP call
  STATUS get_status
    ()
    const
    {
      if( _GRBexcpt || !_GRBmodel ) return OTHER;
      switch( _get_int( "Status" ) ){
       case grb::OPTIMAL:      return OPTIMAL;
       case grb::SUBOPTIMAL:   return SUBOPTIMAL;
       case grb::INFEASIBLE:   return INFEASIBLE;
       case grb::INF_OR_UNBD:  return INFORUNBND;
       case grb::UNBOUNDED:    return UNBOUNDED;
       case grb::TIME_LIMIT:   return TIMELIMIT;
       default:                return OTHER;
      }
    }

  //! @brief Linear program held by the solver, with the multipliers of its rows after the last solve: dual values, or a ray proving infeasibility if <a>ray</a> is true (which needs the option DUALRAY). Quadratic, general, nonlinear and SOS constraints are left out. Returns false if the multipliers are not available, e.g. after a MIP solve The linear program <a>lp</a> is of the type mc::MIPSLV<T>::t_LP, or any type with the same fields
  template <typename LP>
  bool get_lp
    ( LP& lp, bool const ray )
    const;

  //! @brief Pointer to the Gurobi model (C API), e.g. for calls of the Gurobi library through mc::grb::library()
  grb::model_t* get_model
    ()
    const
    { return _GRBmodel; }

  //! @brief The Gurobi library in use (null before the first model)
  grb::Library const* library
    ()
    const
    { return _GRBlib; }

  //! @brief Terminate solve process
  void terminate
    ()
    { if( _GRBmodel ) _GRBlib->terminate( _GRBmodel ); }

protected:

  //! @brief Throw mc::GRBException for the error code <a>err</a> of a call of the Gurobi library, if not zero
  void _check
    ( int const err, char const* what )
    const
    {
      if( !err ) return;
      grb::env_t* env = _GRBmodel? _GRBlib->getenv( _GRBmodel ): _GRBenv;
      std::string msg = env? _GRBlib->geterrormsg( env ): "";
      if( msg.empty() ) msg = "error " + std::to_string( err );
      throw GRBException( msg + " (" + what + ")", err );
    }

  //! @brief Integer attribute of the model
  int _get_int
    ( char const* attr )
    const
    {
      int v = 0;
      _check( _GRBlib->getintattr( _GRBmodel, attr, &v ), attr );
      return v;
    }

  //! @brief Real attribute of the model
  double _get_dbl
    ( char const* attr )
    const
    {
      double v = 0.;
      _check( _GRBlib->getdblattr( _GRBmodel, attr, &v ), attr );
      return v;
    }

  //! @brief Real attribute of the variable or constraint <a>i</a>
  double _get_dbl
    ( char const* attr, int const i )
    const
    {
      double v = 0.;
      _check( _GRBlib->getdblattrelement( _GRBmodel, attr, i, &v ), attr );
      return v;
    }

  //! @brief Value of variable <a>i</a> in the solution <a>k</a> of the pool (Xn with
  //!        SolutionNumber = k)
  double _get_pool
    ( int const i, size_t const k )
    const
    {
      if( !k ) return _get_dbl( "X", i );
      _check( _GRBlib->setintparam( _GRBlib->getenv( _GRBmodel ), "SolutionNumber", (int)k ), "SolutionNumber" );
      return _get_dbl( "Xn", i );
    }

  //! @brief Apply the variables and constraints added since the last update
  void _flush
    ()
    {
      if( !_GRBpending ) return;
      _check( _GRBlib->updatemodel( _GRBmodel ), "update" );
      _GRBpending = false;
    }

  //! @brief Append a variable to the Gurobi model; its index
  int _new_var
    ( double const lb, double const ub, char const type, std::string const& name="" )
    {
      _check( _GRBlib->addvar( _GRBmodel, 0, nullptr, nullptr, 0., lb, ub, type, name.empty()? nullptr: name.c_str() ),
              "add variable" );
      _GRBpending = true;
      return _GRBnvar++;
    }

  //! @brief Append the linear constraint sum_k <a>val</a>[k] x[<a>ind</a>[k]] <a>sense</a> <a>rhs</a>, the terms
  //!        of a same variable summed (the C API refuses repeated variables); its row
  int _new_lin
    ( unsigned const n, int const* ind, double const* val, char const sense, double const rhs )
    {
      _merge( n, ind, val );
      _check( _GRBlib->addconstr( _GRBmodel, (int)_linind.size(), _linind.data(), _linval.data(), sense, rhs, nullptr ),
              "add constraint" );
      _GRBpending = true;
      return _GRBnrow++;
    }

  //! @brief Terms of a linear expression, those of a same variable summed, into _linind and _linval
  void _merge
    ( unsigned const n, int const* ind, double const* val );

  //! @brief Set options of MIP solver
  void _set_options
    ();

  //! @brief Append variable to MIP model
  std::pair<typename t_MIPVar::iterator,bool> _add_var
    ( PolVar<T> const* pVar );

  //! @brief Append variable to MIP model
  typename t_MIPVar::iterator _set_var
    ( PolVar<T> const& pVar, bool const appvar_ );

  //! @brief Append constraint to MIP model
  void _add_cut
    ( PolCut<T> const* pCut, bool const appvar_ );

  //! @brief Append constraint to MIP model
  void _add_ctr
    ( PolCut<T> const* pCut, char GRB_Type );

  //! @brief Append nonlinear constraint <a>res</a> = f, with f an expression tree of <a>nnodes</a> nodes rooted at node 0
  void _add_nl
    ( int const res, int const nnodes, int const* opcode, double const* data,
      int const* parent );

  //! @brief Append nonlinear constraint <a>res</a> = op( <a>arg</a> ), with op a unary opcode
  void _add_nl
    ( int const res, int const opcode, int const arg );

  //! @brief Append the objective sum_k <a>cObj</a>[k] x[<a>ind</a>[k]] of sense <a>tObj</a>, in place of the
  //!        current one
  void _set_objective
    ( unsigned const n, int const* ind, double const* cObj, t_OBJ const& tObj );

private:

  //! @brief Vector of Gurobi variables in linear/nonlinear terms
  std::vector<int> _cutvar;

  //! @brief Vector of variable bounds in linear/nonlinear terms
  std::vector<T> _bndvar;

  //! @brief Vector of coefficients in the linear terms of a row multiplied by a power of two
  std::vector<double> _cutcoef;

  //! @brief Vector of Gurobi variables in quadratic terms
  std::vector<int> _cutqvar1;

  //! @brief Vector of Gurobi variables in quadratic terms
  std::vector<int> _cutqvar2;

  //! @brief Terms of a linear expression passed to Gurobi
  std::vector<int> _linind;
  std::vector<double> _linval;

  //! @brief Private methods to block default compiler methods
  MIPSLV_GUROBI
    (const MIPSLV_GUROBI&);
  MIPSLV_GUROBI& operator=
    (const MIPSLV_GUROBI&);
};

template <typename T>
inline void
MIPSLV_GUROBI<T>::_merge
( unsigned const n, int const* ind, double const* val )
{
  _linind.assign( ind, ind+n );
  _linval.assign( val, val+n );
  // Fast path: no repeated variable
  bool repeated = false;
  for( unsigned k=1; k<n && !repeated; ++k )
    if( std::find( ind, ind+k, ind[k] ) != ind+k ) repeated = true;
  if( !repeated ) return;
  std::map<int,double> terms;
  for( unsigned k=0; k<n; ++k ) terms[ ind[k] ] += val[k];
  _linind.clear(); _linval.clear();
  for( auto const& [i,v] : terms ){ _linind.push_back( i ); _linval.push_back( v ); }
}

template <typename T>
template <typename LP>
inline bool
MIPSLV_GUROBI<T>::get_lp
( LP& lp, bool const ray )
const
{
  lp.clear();
  if( _GRBexcpt || !_GRBmodel ) return false;
  try{
    int const ncol = _get_int( "NumVars" );
    int const nrow = _get_int( "NumConstrs" );
    lp.minimize = ( _get_int( "ModelSense" ) > 0 );
    lp.objcst   = _get_dbl( "ObjCon" );
    lp.mip      = _get_int( "IsMIP" );
    lp.partial  = _get_int( "NumQConstrs" ) || _get_int( "NumSOS" ) || _get_int( "NumGenConstrs" )
               || ( _GRBlib->major >= 14 && _get_int( "NumNLConstrs" ) );
    lp.colobj.resize( ncol ); lp.collb.resize( ncol ); lp.colub.resize( ncol );
    if( ncol ){
      _check( _GRBlib->getdblattrarray( _GRBmodel, "Obj", 0, ncol, lp.colobj.data() ), "Obj" );
      _check( _GRBlib->getdblattrarray( _GRBmodel, "LB",  0, ncol, lp.collb.data() ),  "LB" );
      _check( _GRBlib->getdblattrarray( _GRBmodel, "UB",  0, ncol, lp.colub.data() ),  "UB" );
    }
    lp.row.assign( nrow, {} ); lp.rowlb.resize( nrow ); lp.rowub.resize( nrow );
    if( nrow ){
      int const nnz = _get_int( "NumNZs" );
      std::vector<int> beg( nrow ), ind( nnz );
      std::vector<double> val( nnz ), rhs( nrow );
      std::vector<char> sense( nrow );
      int numnz = 0;
      _check( _GRBlib->getconstrs( _GRBmodel, &numnz, beg.data(), ind.data(), val.data(), 0, nrow ), "rows" );
      _check( _GRBlib->getcharattrarray( _GRBmodel, "Sense", 0, nrow, sense.data() ), "Sense" );
      _check( _GRBlib->getdblattrarray( _GRBmodel, "RHS", 0, nrow, rhs.data() ), "RHS" );
      for( int i=0; i<nrow; ++i ){
        int const end = ( i+1 < nrow? beg[i+1]: numnz );
        for( int k=beg[i]; k<end; ++k )
          lp.row[i].push_back( { ind[k], val[k] } );
        lp.rowlb[i] = ( sense[i] == grb::LESS_EQUAL?    -grb::INF: rhs[i] );
        lp.rowub[i] = ( sense[i] == grb::GREATER_EQUAL?  grb::INF: rhs[i] );
      }
    }
    // No multipliers for a MIP, nor for a quadratic objective
    if( lp.mip || _get_int( "IsQP" ) ) return false;
    lp.rowmul.resize( nrow );
    if( nrow )
      _check( _GRBlib->getdblattrarray( _GRBmodel, ray? "FarkasDual": "Pi", 0, nrow, lp.rowmul.data() ),
              ray? "FarkasDual": "Pi" );
    // Values of the variables, if there is a solution
    if( !ray && _get_int( "SolCount" ) > 0 ){
      lp.colval.resize( ncol );
      if( ncol ) _check( _GRBlib->getdblattrarray( _GRBmodel, "X", 0, ncol, lp.colval.data() ), "X" );
    }
    return true;
  }
  catch( GRBException const& ){
    lp.rowmul.clear();
    return false;
  }
}

template <typename T>
inline void
MIPSLV_GUROBI<T>::solve
()
{
  _GRBexcpt = false;

  try{
    _set_options();
    _flush();
    if( options.OUTPUTFILE != "" )
      _check( _GRBlib->write( _GRBmodel, options.OUTPUTFILE.c_str() ), "write" );
#if defined(__GLIBC__)
    fedisableexcept(FE_ALL_EXCEPT);
#endif
    _check( _GRBlib->optimize( _GRBmodel ), "optimize" );
  }

  catch( GRBException const& e ){
    std::cout << "GRBException - Error code: " << e.getErrorCode() << std::endl
              << e.getMessage() << std::endl;
    _GRBexcpt = true;
    throw;
  }

  if( options.DISPLEVEL > 1
   && (get_status() == OPTIMAL || get_status() == TIMELIMIT) ){
    std::cout << "MIP solution complete\n";
    std::cout << std::scientific << std::setprecision(4);
    std::cout << "  Optimal solution: " << get_objective() << std::endl;
    for( auto && pvar : _POLenv->Vars() )
      std::cout << pvar.second->var().name() << " = "
                << get_variable( *pvar.second ) << std::endl;
  }
}

template <typename T>
inline void
MIPSLV_GUROBI<T>::reset
()
{
  if( !_GRBenv ){
    // The library is loaded on the first model: mc::GRBException (error code -1) if there is none
    _GRBlib = &grb::library();
    grb::env_t* env = nullptr;
    int err = _GRBlib->new_env( &env );
    if( !err ) err = _GRBlib->setintparam( env, "OutputFlag", 0 );
    if( !err ) err = _GRBlib->startenv( env );
    if( err ){
      std::string const msg = env? _GRBlib->geterrormsg( env ): "";
      if( env ) _GRBlib->freeenv( env );
      throw GRBException( "Gurobi " + _GRBlib->release() + " (" + _GRBlib->path + "): "
                          + ( msg.empty()? "error " + std::to_string( err ): msg ), err );
    }
    _GRBenv = env;
  }

  if( _GRBmodel ) _GRBlib->freemodel( _GRBmodel );
  _GRBmodel = nullptr;
  _check( _GRBlib->newmodel( _GRBenv, &_GRBmodel, "", 0, nullptr, nullptr, nullptr, nullptr, nullptr ), "new model" );
  _MIPvar.clear();
  _GRBnvar = _GRBnrow = 0;
  _GRBrow.clear();
  _GRBpending = false;
}

template <typename T>
inline void
MIPSLV_GUROBI<T>::set_cuts
( PolImg<T>* env, bool const reset_, std::set<PolCut<T> const*> const* drop_ )
{
  if( reset_ ) reset();
  _POLenv = env;
#ifdef MC__MIPSLV_DEBUG
  std::cout << *_POLenv;
#endif

  // Add participating auxiliaries into Gurobi model
  for( auto const& paux : _POLenv->Aux() ){
    if( !reset_ && _MIPvar.find( paux ) != _MIPvar.end() ) continue;
    _add_var( paux );
  }

  // Add cuts into Gurobi model
  for( auto const& pcut : _POLenv->Cuts() ){
    // cuts that the caller leaves out: a coefficient or right-hand side that is not finite
    if( drop_ && drop_->count( pcut ) ) continue;
#ifdef MC__MIPSLV_DEBUG
    std::cout << *pcut << std::endl;
#endif
    _add_cut( pcut, true );
  }
}

template <typename T>
inline std::pair<typename MIPSLV_GUROBI<T>::t_MIPVar::iterator,bool>
MIPSLV_GUROBI<T>::_add_var
( PolVar<T> const* pVar_ )
{
  int var = -1;
  PolVar<T> const* pVar = pVar_;
  // The _Vars lookup canonicalises a PolVar copy back to the registered entry.
  // It is only meaningful for VARCONT/VARINT nodes, whose _var pointer is
  // non-null and points into the DAG.  For AUXCST/AUXCONT/AUXINT the _var
  // pointer is null (auxiliaries are not registered in _Vars), so calling
  // var().id() would dereference null.
  if( pVar_->id().first == PolVar<T>::VARCONT
   || pVar_->id().first == PolVar<T>::VARINT ){
    auto itvar = _POLenv->Vars().find( pVar_->var().id() );
    if( itvar != _POLenv->Vars().end() ) pVar = itvar->second;
  }

  try{
    switch( pVar->id().first ){
      case PolVar<T>::VARCONT:
      case PolVar<T>::AUXCONT:
      case PolVar<T>::AUXCST:
        var = _new_var( Op<T>::l(pVar->range()), Op<T>::u(pVar->range()), grb::CONTINUOUS, pVar->name() );
        break;

      case PolVar<T>::VARINT:
      case PolVar<T>::AUXINT:
        if( options.CONTRELAX )
          var = _new_var( Op<T>::l(pVar->range()), Op<T>::u(pVar->range()), grb::CONTINUOUS, pVar->name() );
        else if( isequal( Op<T>::l(pVar->range()), 0. ) && isequal( Op<T>::u(pVar->range()), 1. ) )
          var = _new_var( 0., 1., grb::BINARY, pVar->name() );
        else
          var = _new_var( Op<T>::l(pVar->range()), Op<T>::u(pVar->range()), grb::INTEGER, pVar->name() );
        break;

      default:
        throw std::runtime_error("MIPSLV_GUROBI - Error: Invalid auxiliary variable type");
    }
  }

  catch( GRBException const& e ){
    std::cout << "GRBException - Error code: " << e.getErrorCode() << std::endl
              << e.getMessage() << std::endl;
    std::cout << "name: " << pVar->name() << "  range: " << pVar->range() << std::endl;
    throw;
  }

  return _MIPvar.insert( std::make_pair( pVar, var ) );
}

template <typename T>
inline typename MIPSLV_GUROBI<T>::t_MIPVar::iterator
MIPSLV_GUROBI<T>::_set_var
( PolVar<T> const& pVar, bool const appvar_ )
{
  auto itvar = _MIPvar.find( &pVar );
  if( itvar == _MIPvar.end() && appvar_){
    return _add_var( &pVar ).first;
  }
  else if( itvar == _MIPvar.end() )
    throw std::runtime_error("MIPSLV_GUROBI - Error: Unknown variable");
  return itvar;
}

template <typename T>
inline void
MIPSLV_GUROBI<T>::_set_objective
( unsigned const n, int const* ind, double const* cObj, t_OBJ const& tObj )
{
  // The objective replaces the current one: every other coefficient is zero, as is the constant
  std::vector<double> obj( _GRBnvar, 0. );
  for( unsigned k=0; k<n; ++k ) obj[ ind[k] ] += cObj[k];
  if( _GRBnvar )
    _check( _GRBlib->setdblattrarray( _GRBmodel, "Obj", 0, _GRBnvar, obj.data() ), "Obj" );
  _check( _GRBlib->setdblattr( _GRBmodel, "ObjCon", 0. ), "ObjCon" );
  _check( _GRBlib->setintattr( _GRBmodel, "ModelSense", tObj == MAX? -1: 1 ), "ModelSense" );
}

template <typename T>
inline void
MIPSLV_GUROBI<T>::set_objective
( PolVar<T> const& pObj, t_OBJ const& tObj, bool const appvar_ )
{
  auto jtobj = _set_var( pObj, appvar_ );
  double const one = 1.;
  _set_objective( 1, &jtobj->second, &one, tObj );
}

template <typename T>
inline void
MIPSLV_GUROBI<T>::set_objective
( unsigned const nObj, PolVar<T> const* pObj, double const* cObj,
  t_OBJ const& tObj, bool const appvar_ )
{
  _cutvar.resize( nObj );
  for( unsigned k=0; k<nObj; k++ ){
    auto itvar = _set_var( pObj[k], appvar_ );
    _cutvar[k] = itvar->second;
  }
  _set_objective( nObj, _cutvar.data(), cObj, tObj );
}

template <typename T>
inline void
MIPSLV_GUROBI<T>::update_objective
( PolVar<T> const& pObj, double const& cObj, bool const appvar_ )
{
  auto jtobj = _set_var( pObj, appvar_ );
  _check( _GRBlib->setdblattrelement( _GRBmodel, "Obj", jtobj->second, cObj ), "Obj" );
}

template <typename T>
inline void
MIPSLV_GUROBI<T>::update_objective
( unsigned const nObj, PolVar<T> const* pObj, double const* cObj,
  bool const appvar_ )
{
  for( unsigned k=0; k<nObj; k++ ){
    auto jtobj = _set_var( pObj[k], appvar_ );
    _check( _GRBlib->setdblattrelement( _GRBmodel, "Obj", jtobj->second, cObj[k] ), "Obj" );
  }
}

template <typename T>
inline void
MIPSLV_GUROBI<T>::remove_constraint
( typename MIPSLV_GUROBI<T>::t_MIPCtr & ctr )
{
  if( ctr.id < 0 || ctr.id >= (long)_GRBrow.size() || _GRBrow[ctr.id] < 0 )
    throw GRBException( "MIPSLV_GUROBI - Error: Removing a constraint that is not in the model", 0 );
  int row = _GRBrow[ctr.id];
  _flush();
  _check( _GRBlib->delconstrs( _GRBmodel, 1, &row ), "remove constraint" );
  _check( _GRBlib->updatemodel( _GRBmodel ), "update" );
  // The rows after the one removed move up by one
  for( auto& r : _GRBrow ) if( r > row ) --r;
  _GRBrow[ctr.id] = -1;
  --_GRBnrow;
  ctr.id = -1;
}

template <typename T>
inline typename MIPSLV_GUROBI<T>::t_MIPCtr &
MIPSLV_GUROBI<T>::update_constraint
( typename MIPSLV_GUROBI<T>::t_MIPCtr & ctr, double const rhs )
{
  if( ctr.id < 0 || ctr.id >= (long)_GRBrow.size() || _GRBrow[ctr.id] < 0 )
    throw GRBException( "MIPSLV_GUROBI - Error: Updating a constraint that is not in the model", 0 );
  _check( _GRBlib->setdblattrelement( _GRBmodel, "RHS", _GRBrow[ctr.id], rhs ), "RHS" );
  return ctr;
}

template <typename T>
inline typename MIPSLV_GUROBI<T>::t_MIPCtr
MIPSLV_GUROBI<T>::add_constraint
( PolVar<T> const& pCtr, t_CTR const& tCtr, double const rhs,
  bool const appvar_ )
{
  double const one = 1.;
  return add_constraint( 1, &pCtr, &one, tCtr, rhs, appvar_ );
}

template <typename T>
inline typename MIPSLV_GUROBI<T>::t_MIPCtr
MIPSLV_GUROBI<T>::add_constraint
( unsigned const nCtr, PolVar<T> const* pCtr, double const* cCtr,
  t_CTR const& tCtr, double const rhs, bool const appvar_ )
{
  _cutvar.resize( nCtr );
  for( unsigned k=0; k<nCtr; k++ ){
    auto jtctr = _set_var( pCtr[k], appvar_ );
    _cutvar[k] = jtctr->second;
  }
  char sense = grb::EQUAL;
  switch( tCtr ){
    case EQ: sense = grb::EQUAL;         break;
    case LE: sense = grb::LESS_EQUAL;    break;
    case GE: sense = grb::GREATER_EQUAL; break;
  }
  int const row = _new_lin( nCtr, _cutvar.data(), cCtr, sense, rhs );
  t_MIPCtr ctr;
  ctr.id = (long)_GRBrow.size();
  _GRBrow.push_back( row );
  return ctr;
}

template <typename T>
inline void
MIPSLV_GUROBI<T>::_add_ctr
( PolCut<T> const* pCut, char GRB_Type )
{
  if( pCut->nqvar() ){
    _merge( pCut->nvar(), _cutvar.data(), pCut->coef() );
    _check( _GRBlib->addqconstr( _GRBmodel, (int)_linind.size(), _linind.data(), _linval.data(),
              (int)pCut->nqvar(), _cutqvar1.data(), _cutqvar2.data(), const_cast<double*>( pCut->qcoef() ),
              GRB_Type, pCut->rhs(), nullptr ), "add quadratic constraint" );
  }
  else{
    // A row whose coefficients are all small is multiplied by a power of two: GUROBI discards
    // the coefficients under 1e-13
    double const* coef = pCut->coef();
    double rhs = pCut->rhs();
    double const scal = BASE_OPT::row_scale( pCut->nvar(), coef, std::fabs( rhs ) );
    if( scal != 1. ){
      _cutcoef.assign( coef, coef + pCut->nvar() );
      for( auto& c : _cutcoef ) c *= scal;
      coef = _cutcoef.data();
      rhs *= scal;
    }

    // GUROBI discards a coefficient under 1e-13 also where other coefficients of the row are
    // large: such a term, once the terms of a same variable are summed, is moved into the
    // right-hand side instead, and an equality becomes two inequalities -- or one, or none,
    // where a side becomes infinite (1e20 or more in magnitude)
    _merge( pCut->nvar(), _cutvar.data(), coef );
    double const infrhs = 1e20;
    double lo = ( GRB_Type == grb::LESS_EQUAL?    -infrhs: rhs );
    double up = ( GRB_Type == grb::GREATER_EQUAL?  infrhs: rhs );
    auto range = [&]( unsigned const k ){
      unsigned const j = std::find( _cutvar.begin(), _cutvar.end(), _linind[k] ) - _cutvar.begin();
      return std::make_pair( Op<T>::l( _bndvar[j] ), Op<T>::u( _bndvar[j] ) ); };
    std::vector<int> ind;
    std::vector<double> val;
    if( !BASE_OPT::move_small_terms( (unsigned)_linind.size(), _linind.data(), _linval.data(), range, 1e-13,
                                     false, lo, up, infrhs, ind, val ) ){
      _new_lin( pCut->nvar(), _cutvar.data(), coef, GRB_Type, rhs );
      return;
    }
    if( lo > -infrhs ) _new_lin( (unsigned)ind.size(), ind.data(), val.data(), grb::GREATER_EQUAL, lo );
    if( up <  infrhs ) _new_lin( (unsigned)ind.size(), ind.data(), val.data(), grb::LESS_EQUAL,    up );
  }
}

template <typename T>
inline void
MIPSLV_GUROBI<T>::_add_nl
( int const res, int const nnodes, int const* opcode, double const* data,
  int const* parent )
{
  if( _GRBlib->major >= 14 && _GRBlib->addnlconstr ){
    // Nonlinear constraint f - res == 0: a MINUS root over the tree of f, its
    // nodes shifted by one, and a variable node for res as second operand
    std::vector<int>    op( nnodes+2 ), par( nnodes+2 );
    std::vector<double> dat( nnodes+2 );
    op[0] = grb::OPCODE_MINUS;    dat[0] = -1.;                  par[0] = -1;
    for( int i=0; i<nnodes; ++i ){
      op[i+1]  = opcode[i];
      dat[i+1] = data[i];
      par[i+1] = parent[i] < 0? 0: parent[i]+1;
    }
    op[nnodes+1] = grb::OPCODE_VARIABLE; dat[nnodes+1] = (double)res; par[nnodes+1] = 0;
    _check( _GRBlib->addnlconstr( _GRBmodel, nnodes+2, op.data(), dat.data(), par.data(), grb::EQUAL, 0., nullptr ),
            "add nonlinear constraint" );
  }
  else{
    _check( _GRBlib->addgenconstrNL( _GRBmodel, nullptr, res, nnodes, const_cast<int*>( opcode ),
              const_cast<double*>( data ), const_cast<int*>( parent ) ), "add nonlinear constraint" );
  }
}

template <typename T>
inline void
MIPSLV_GUROBI<T>::_add_nl
( int const res, int const opcode, int const arg )
{
  if( opcode == grb::OPCODE_TANH && _GRBlib->major < 13 ){
    // No tanh in the trees of Gurobi 12: tanh(x) = 2 logistic(2x) - 1, i.e.
    // MINUS( MULTIPLY( 2, LOGISTIC( MULTIPLY( 2, x ) ) ), 1 )
    int const    op[8]  = { grb::OPCODE_MINUS, grb::OPCODE_MULTIPLY, grb::OPCODE_CONSTANT, grb::OPCODE_LOGISTIC,
                            grb::OPCODE_MULTIPLY, grb::OPCODE_CONSTANT, grb::OPCODE_VARIABLE, grb::OPCODE_CONSTANT };
    double const dat[8] = { -1., -1., 2., -1., -1., 2., (double)arg, 1. };
    int const    par[8] = { -1, 0, 1, 1, 3, 4, 4, 0 };
    _add_nl( res, 8, op, dat, par );
    return;
  }
  int const    op[2]  = { opcode, grb::OPCODE_VARIABLE };
  double const dat[2] = { -1., (double)arg };
  int const    par[2] = { -1, 0 };
  _add_nl( res, 2, op, dat, par );
}

template <typename T>
inline void
MIPSLV_GUROBI<T>::_add_cut
( PolCut<T> const* pCut, bool const appvar_ )
{
  // Check valid cut
  if( !pCut->nvar() && !pCut->nqvar() ){
    std::cout << *pCut << std::endl;
    throw std::runtime_error("MIPSLV_GUROBI - Error: Invalid cut with no variable participating");
  }

  // Form vector of variables in linear terms or SOS
  _cutvar.resize( pCut->nvar() );
  _bndvar.resize( pCut->nvar() );
  for( unsigned k=0; k<pCut->nvar(); k++ ){
    auto itvar = _set_var( pCut->var()[k], appvar_ );
    _cutvar[k] = itvar->second;
    _bndvar[k] = itvar->first->range();
  }

  // Form vector of variables in quadratic terms
  _cutqvar1.resize( pCut->nqvar() );
  _cutqvar2.resize( pCut->nqvar() );
  for( unsigned k=0; k<pCut->nqvar(); k++ ){
    auto itvar = _set_var( pCut->qvar1()[k], appvar_ );
    auto jtvar = _set_var( pCut->qvar2()[k], appvar_ );
    _cutqvar1[k] = itvar->second;
    _cutqvar2[k] = jtvar->second;
  }

  // Function constraints (piecewise-linear approximations): optional in the library
  auto fc = [&]( auto* f, char const* name ){
    if( !f ) throw GRBException( std::string( "MIPSLV_GUROBI - Error: no function " ) + name + " in Gurobi "
                                 + _GRBlib->release(), 0 );
    return f;
  };
  (void)fc;

  // Add contraint to MIP model
  try{
    switch( pCut->type() ){
      case PolCut<T>::EQ:
        _add_ctr( pCut, grb::EQUAL );
        break;

      case PolCut<T>::LE:
        _add_ctr( pCut, grb::LESS_EQUAL );
        break;

      case PolCut<T>::GE:
        _add_ctr( pCut, grb::GREATER_EQUAL );
        break;

      case PolCut<T>::SOS1:
      case PolCut<T>::SOS2:{
        // A special ordered set is a combinatorial condition, as the integrality of a variable:
        // left out of the continuous relaxation (CONTRELAX), which is then an LP where the model
        // has no quadratic or nonlinear term
        if( options.CONTRELAX ) break;
        if( pCut->nqvar() )
          throw std::runtime_error("MIPSLV_GUROBI - Error: Invalid SOS cut with quadratic terms");
        int type = ( pCut->type() == PolCut<T>::SOS1? grb::SOS_TYPE1: grb::SOS_TYPE2 ), beg = 0;
        _check( _GRBlib->addsos( _GRBmodel, 1, (int)pCut->nvar(), &type, &beg, _cutvar.data(),
                                 const_cast<double*>( pCut->coef() ) ), "add SOS constraint" );
        break;
      }

      case PolCut<T>::NLIN:
        switch( pCut->op()->type ){
#if defined( MC__MIPSLV_USE_GENCONSTR12 )
          case FFOp::IPOW:{
            unsigned const ncoef = pCut->op()->varin[1]->num().n+1;
            std::vector<double> coef( ncoef, 0. ); coef[0] = 1.;
            options.check_pwl( _bndvar[0], _bndvar[1] );
            _check( fc( _GRBlib->addgenconstrPoly, "GRBaddgenconstrPoly" )( _GRBmodel, nullptr, _cutvar[1], _cutvar[0],
                      ncoef, coef.data(), options.pwl().c_str() ), "add function constraint" );
            break;
          }

          case FFOp::DPOW:{
            double const& dExp = pCut->op()->varin[1]->num().val();
            if( dExp < 0 ) throw std::runtime_error("MIPSLV_GUROBI - Error: Nonlinear cut not yet implemented");
            options.check_pwl( _bndvar[0], _bndvar[1] );
            _check( fc( _GRBlib->addgenconstrPow, "GRBaddgenconstrPow" )( _GRBmodel, nullptr, _cutvar[1], _cutvar[0],
                      dExp, options.pwl().c_str() ), "add function constraint" );
            break;
          }

          case FFOp::CHEB:{
            unsigned const ncoef = pCut->op()->varin[1]->num().n+1;
            std::vector<double>&& coef = chebcoef( ncoef-1 );
            options.check_pwl( _bndvar[0], _bndvar[1] );
            _check( fc( _GRBlib->addgenconstrPoly, "GRBaddgenconstrPoly" )( _GRBmodel, nullptr, _cutvar[1], _cutvar[0],
                      ncoef, coef.data(), options.pwl().c_str() ), "add function constraint" );
            break;
          }

          case FFOp::SQR:{
            unsigned const ncoef = 3;
            std::vector<double> coef( ncoef, 0. ); coef[0] = 1.;
            options.check_pwl( _bndvar[0], _bndvar[1] );
            _check( fc( _GRBlib->addgenconstrPoly, "GRBaddgenconstrPoly" )( _GRBmodel, nullptr, _cutvar[1], _cutvar[0],
                      ncoef, coef.data(), options.pwl().c_str() ), "add function constraint" );
            break;}

          case FFOp::SQRT:{
            options.check_pwl( _bndvar[0], _bndvar[1] );
            _check( fc( _GRBlib->addgenconstrPow, "GRBaddgenconstrPow" )( _GRBmodel, nullptr, _cutvar[1], _cutvar[0],
                      0.5, options.pwl().c_str() ), "add function constraint" );
            break;}

#define CANON__GRB_FC( OP, FN, X, Y ) \
          case FFOp::OP: \
            options.check_pwl( _bndvar[0], _bndvar[1] ); \
            _check( fc( _GRBlib->FN, "GRB" #FN )( _GRBmodel, nullptr, _cutvar[X], _cutvar[Y], options.pwl().c_str() ), \
                    "add function constraint" ); \
            break;
          CANON__GRB_FC( EXP,  addgenconstrExp, 1, 0 )
          CANON__GRB_FC( LOG,  addgenconstrLog, 1, 0 )
          CANON__GRB_FC( COS,  addgenconstrCos, 1, 0 )
          CANON__GRB_FC( SIN,  addgenconstrSin, 1, 0 )
          CANON__GRB_FC( TAN,  addgenconstrTan, 1, 0 )
          CANON__GRB_FC( ACOS, addgenconstrCos, 0, 1 )
          CANON__GRB_FC( ASIN, addgenconstrSin, 0, 1 )
          CANON__GRB_FC( ATAN, addgenconstrTan, 0, 1 )
#undef CANON__GRB_FC

          case FFOp::TANH:{
            T bndx = 2. * _bndvar[1];
            int const varx = _new_var( Op<T>::l(bndx), Op<T>::u(bndx), grb::CONTINUOUS );
            { int const ind[2] = { varx, _cutvar[1] }; double const val[2] = { 1., -2. };
              _new_lin( 2, ind, val, grb::EQUAL, 0. ); }
            T bndy = 0.5 * ( Op<T>::tanh( _bndvar[1] ) + 1. );
            int const vary = _new_var( Op<T>::l(bndy), Op<T>::u(bndy), grb::CONTINUOUS );
            options.check_pwl( bndx, bndy );
            _check( fc( _GRBlib->addgenconstrLogistic, "GRBaddgenconstrLogistic" )( _GRBmodel, nullptr, varx, vary,
                      options.pwl().c_str() ), "add function constraint" );
            { int const ind[2] = { _cutvar[0], vary }; double const val[2] = { 1., -2. };
              _new_lin( 2, ind, val, grb::EQUAL, -1. ); }
            break;
          }
#else
          case FFOp::IPOW:
          case FFOp::DPOW:{
            int const    opcode[3] = { grb::OPCODE_POW, grb::OPCODE_VARIABLE, grb::OPCODE_CONSTANT };
            double const data[3]   = { -1., (double)_cutvar[1], pCut->op()->varin[1]->num().val() };
            int const    parent[3] = { -1, 0, 0 };
            _add_nl( _cutvar[0], 3, opcode, data, parent );
            break;
          }

          case FFOp::CHEB:{
            // y = T_n(x): quadratic constraints of the recurrence T_k = 2 x T_{k-1} - T_{k-2}
            int const x = _cutvar[1], y = _cutvar[0];
            // q: 2 x a - b - c = rhs (a, b, c variables, b or c absent if negative)
            auto rec = [&]( int const a, int const b, int const c, double const rhs ){
              std::vector<int> lind; std::vector<double> lval;
              if( b >= 0 ){ lind.push_back( b ); lval.push_back( -1. ); }
              if( c >= 0 ){ lind.push_back( c ); lval.push_back( -1. ); }
              int qr = x, qc = a; double qv = 2.;
              _check( _GRBlib->addqconstr( _GRBmodel, (int)lind.size(), lind.data(), lval.data(), 1, &qr, &qc, &qv,
                                           grb::EQUAL, rhs, nullptr ), "add quadratic constraint" );
            };
            switch( pCut->op()->varin[1]->num().n ){
              case 0:{
                double const one = 1.;
                _new_lin( 1, &y, &one, grb::EQUAL, 1. );
                break;
              }

              case 1:{
                int const ind[2] = { y, x }; double const val[2] = { 1., -1. };
                _new_lin( 2, ind, val, grb::EQUAL, 0. );
                break;
              }

              case 2:
                rec( x, y, -1, 1. );                // 2 x x - y = 1
                break;

              default:{
                // Recurrence T_k = 2 x T_{k-1} - T_{k-2}, from T_1 = x and T_2 = 2 x^2 - 1
                T bndT2 = Op<T>::cheb(_bndvar[1],2);
                int const T2 = _new_var( Op<T>::l(bndT2), Op<T>::u(bndT2), grb::CONTINUOUS );
                rec( x, T2, -1, 1. );               // 2 x x - T2 = 1

                int Tkm2 = x;   // T_{k-2}
                int Tkm1 = T2;  // T_{k-1}
                for( int k=3; k<(int)pCut->op()->varin[1]->num().n; ++k ){
                  T bndTk = Op<T>::cheb(_bndvar[1],k);
                  int const Tk = _new_var( Op<T>::l(bndTk), Op<T>::u(bndTk), grb::CONTINUOUS );
                  rec( Tkm1, Tkm2, Tk, 0. );        // 2 x T_{k-1} - T_{k-2} - T_k = 0
                  Tkm2 = Tkm1;
                  Tkm1 = Tk;
                }

                rec( Tkm1, Tkm2, y, 0. );           // 2 x T_{n-1} - T_{n-2} - y = 0
                break;
              }
            }
            break;
          }

          case FFOp::PROD:{
            int const nnodes = pCut->nvar();
            std::vector<int>    opcode( nnodes, grb::OPCODE_VARIABLE );
            std::vector<double> data( nnodes, -1. );
            std::vector<int>    parent( nnodes, 0 );
            opcode[0] = grb::OPCODE_MULTIPLY;
            parent[0] = -1;
            for( int i=1; i<nnodes; ++i )
              data[i] = (double)_cutvar[i];
            _add_nl( _cutvar[0], nnodes, opcode.data(), data.data(), parent.data() );
            break;
          }

          case FFOp::SQR:  _add_nl( _cutvar[0], grb::OPCODE_SQUARE, _cutvar[1] ); break;
          case FFOp::SQRT: _add_nl( _cutvar[0], grb::OPCODE_SQRT,   _cutvar[1] ); break;
          case FFOp::EXP:  _add_nl( _cutvar[0], grb::OPCODE_EXP,    _cutvar[1] ); break;
          case FFOp::LOG:  _add_nl( _cutvar[0], grb::OPCODE_LOG,    _cutvar[1] ); break;
          case FFOp::COS:  _add_nl( _cutvar[0], grb::OPCODE_COS,    _cutvar[1] ); break;
          case FFOp::SIN:  _add_nl( _cutvar[0], grb::OPCODE_SIN,    _cutvar[1] ); break;
          case FFOp::TAN:  _add_nl( _cutvar[0], grb::OPCODE_TAN,    _cutvar[1] ); break;
          case FFOp::TANH: _add_nl( _cutvar[0], grb::OPCODE_TANH,   _cutvar[1] ); break;

          // Gurobi has no inverse trigonometric opcodes. y = acos(x) is x = cos(y)
          // restricted to y in [0,pi], the range PolImg gives y, where cos is
          // invertible; likewise asin on [-pi/2,pi/2] and atan on (-pi/2,pi/2).
          case FFOp::ACOS: _add_nl( _cutvar[1], grb::OPCODE_COS,    _cutvar[0] ); break;
          case FFOp::ASIN: _add_nl( _cutvar[1], grb::OPCODE_SIN,    _cutvar[0] ); break;
          case FFOp::ATAN: _add_nl( _cutvar[1], grb::OPCODE_TAN,    _cutvar[0] ); break;
#endif
          case FFOp::FABS:
            _check( _GRBlib->addgenconstrAbs( _GRBmodel, nullptr, _cutvar[0], _cutvar[1] ), "add general constraint" );
            break;

          // r = min/max( x_1, ..., x_n [, constant] ): without a constant, +/-INF, the
          // default of the C++ interface
          case FFOp::MINF:
            _check( _GRBlib->addgenconstrMin( _GRBmodel, nullptr, _cutvar[0], (int)pCut->nvar()-1, _cutvar.data()+1,
                      pCut->nvar() > 2? grb::INF: pCut->rhs() ), "add general constraint" );
            break;

          case FFOp::MAXF:
            _check( _GRBlib->addgenconstrMax( _GRBmodel, nullptr, _cutvar[0], (int)pCut->nvar()-1, _cutvar.data()+1,
                      pCut->nvar() > 2? -grb::INF: pCut->rhs() ), "add general constraint" );
            break;

          default:
            throw std::runtime_error("MIPSLV_GUROBI - Error: Nonlinear cut is unavailable");
        }
    }
  }

  catch( GRBException const& e ){
    std::cout << "GRBException - Error code: " << e.getErrorCode() << std::endl
              << e.getMessage() << std::endl;
    throw;
  }
}

template <typename T>
inline void
MIPSLV_GUROBI<T>::_set_options
()
{
  // Gurobi options, on the environment of the model
  grb::env_t* env = _GRBlib->getenv( _GRBmodel );
  auto seti = [&]( char const* p, int const v ){ _check( _GRBlib->setintparam( env, p, v ), p ); };
  auto setd = [&]( char const* p, double const v ){ _check( _GRBlib->setdblparam( env, p, v ), p ); };
  seti( "LogToConsole",     options.LOGFILE!=""? 0: 1 );
  _check( _GRBlib->setstrparam( env, "LogFile", options.LOGFILE.c_str() ), "LogFile" );
  seti( "OutputFlag",       options.DISPLEVEL>0? 1: 0 );
  setd( "TimeLimit",        options.TIMELIMIT>0? options.TIMELIMIT: 0. );
  seti( "Method",           options.ALGO );
  setd( "OptimalityTol",    options.OPTIMTOL );
  setd( "FeasibilityTol",   options.FEASTOL );
  setd( "IntFeasTol",       options.INTFEASTOL );
  setd( "MIPGap",           options.MIPRELGAP );
  setd( "MIPGapAbs",        options.MIPABSGAP );
  setd( "Heuristics",       options.HEURISTICS );
  seti( "OBBT",             options.OBBT );
  seti( "MIPFocus",         options.MIPFOCUS );
  seti( "ConcurrentMIP",    options.CONCURRENTMIP );
  seti( "IntegralityFocus", options.INTEGRALITYFOCUS );
  seti( "NumericFocus",     options.NUMERICFOCUS );
  seti( "ScaleFlag",        options.SCALEFLAG );
  seti( "Presolve",         options.PRESOLVE );
  seti( "LPWarmStart",      options.LPWARMSTART );
  setd( "PreSOS1BigM",      options.PRESOS1BIGM );
  setd( "PreSOS2BigM",      options.PRESOS2BIGM );
  setd( "FuncMaxVal",       options.FUNCMAXVAL );
  seti( "DualReductions",   options.DUALRED );
  seti( "InfUnbdInfo",      options.DUALRAY? 1: 0 );
  seti( "NonConvex",        options.NONCONVEX );
  seti( "Threads",          (int)options.THREADS );
  seti( "PoolSolutions",    (int)std::max( 10u, options.POOLSIZE ) );

  // Gurobi hidden options
  if( !options.QCPEQFACTOR )
    _check( _GRBlib->setparam( env, "GURO_PAR_QCPEQFACTOR", "0" ), "GURO_PAR_QCPEQFACTOR" );
}

template <typename T>
inline void
MIPSLV_GUROBI<T>::Options::display
( std::ostream&out )
const
{
  // Display MIP options
  out << std::left << std::scientific << std::setprecision(1)
      << std::setw(15) << "  ALGO"             << ALGO                       << std::endl
      << std::setw(15) << "  PRESOLVE"         << PRESOLVE                   << std::endl
      << std::setw(15) << "  FEASTOL"          << FEASTOL                    << std::endl
      << std::setw(15) << "  INTFEASTOL"       << INTFEASTOL                 << std::endl
      << std::setw(15) << "  OPTIMTOL"         << OPTIMTOL                   << std::endl
      << std::setw(15) << "  MIPRELGAP"        << MIPRELGAP                  << std::endl
      << std::setw(15) << "  MIPABSGAP"        << MIPABSGAP                  << std::endl
      << std::setw(15) << "  OBBT"             << OBBT                       << std::endl
      << std::setw(15) << "  HEURISTICS"       << HEURISTICS                 << std::endl
      << std::setw(15) << "  MIPFOCUS"         << MIPFOCUS                   << std::endl
      << std::setw(15) << "  CONCURRENTMIP"    << CONCURRENTMIP              << std::endl
      << std::setw(15) << "  INTEGRALITYFOCUS" << INTEGRALITYFOCUS            << std::endl
      << std::setw(15) << "  NUMERICFOCUS"     << NUMERICFOCUS               << std::endl
      << std::setw(15) << "  SCALEFLAG"        << SCALEFLAG                  << std::endl
      << std::setw(15) << "  LPWARMSTART"      << LPWARMSTART                << std::endl
      << std::setw(15) << "  PRESOS1BIGM"      << PRESOS1BIGM                << std::endl
      << std::setw(15) << "  PRESOS2BIGM"      << PRESOS2BIGM                << std::endl
      << std::setw(15) << "  FUNCNONLINEAR"    << FUNCNONLINEAR              << std::endl
      << std::setw(15) << "  PWLRELGAP"        << PWLRELGAP                  << std::endl
      << std::setw(15) << "  FUNCMAXVAL"       << FUNCMAXVAL                 << std::endl
      << std::setw(15) << "  DUALRED"          << DUALRED                    << std::endl
      << std::setw(15) << "  NONCONVEX"        << NONCONVEX                  << std::endl
      << std::setw(15) << "  THREADS"          << THREADS                    << std::endl
      << std::setw(15) << "  POOLSIZE"         << POOLSIZE                   << std::endl
      << std::setw(15) << "  TIMELIMIT"        << (TIMELIMIT>0?TIMELIMIT:0.) << std::endl
      << std::setw(15) << "  DISPLEVEL"        << (DISPLEVEL>0?1:0)          << std::endl
      << std::setw(15) << "  DUALRAY"          << DUALRAY                    << std::endl
      << std::setw(15) << "  OUTPUTFILE"       << OUTPUTFILE                 << std::endl;
}

template <typename T>
inline std::string
MIPSLV_GUROBI<T>::Options::pwl
()
const
{
  std::ostringstream oline;
  oline << "FuncNonlinear=" << FUNCNONLINEAR;
  if( !FUNCNONLINEAR )
    oline << " FuncPieces=-2 FuncPieceError=" << PWLRELGAP;
  //std::cout << "MIPSLV_GUROBI::Options::pwl: " << oline.str() << std::endl;
  return oline.str();
}
template <typename T>
inline void
MIPSLV_GUROBI<T>::Options::check_pwl
( T const& x, T const& y )
const
{
  if( FUNCNONLINEAR ) return;
  if( Op<T>::l(x) < -FUNCMAXVAL || Op<T>::u(x) > FUNCMAXVAL
   || Op<T>::l(y) < -FUNCMAXVAL || Op<T>::u(y) > FUNCMAXVAL )
    throw std::runtime_error("MIPSLV_GUROBI - Error: Parameter FuncMaxVal too small for piecewise-linear approximation of function constraints");
}


} // end namespace mc

#endif
