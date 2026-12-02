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
#include <memory>

#include "base_opt.hpp"
#include "polimage.hpp"
#include "gurobi_c++.h"

#undef MC__MIPSLV_DEBUG
#undef MC__MIPSLV_TRACE

// Nonlinear cuts (PolCut<T>::NLIN) are passed to Gurobi as expression trees:
//  - Gurobi 13:  general nonlinear constraints, addGenConstrNL( y, f )
//  - Gurobi 14+: nonlinear constraints, addNLConstr( f - y == 0 ); general
//                nonlinear constraints are deprecated as of Gurobi 14
// The installed gurobi_c.h decides which, through GRB_VERSION_MAJOR. Defining
// MC__MIPSLV_USE_GENCONSTR12 selects the function constraints instead
// (addGenConstrPoly/Pow/Exp/...), deprecated since Gurobi 13 and needed only
// for Gurobi 12 and earlier.
#ifndef GRB_VERSION_MAJOR
  #error "MIPSLV_GUROBI: GRB_VERSION_MAJOR undefined -- gurobi_c++.h not included?"
#endif
#if GRB_VERSION_MAJOR < 13 && !defined( MC__MIPSLV_USE_GENCONSTR12 )
  #error "MIPSLV_GUROBI: Gurobi 12 or earlier lacks the nonlinear opcodes used here; define MC__MIPSLV_USE_GENCONSTR12"
#endif

extern "C"{
  #include <fenv.h>
  int fedisableexcept( int );
}

namespace mc
{
//! @brief C++ class for solution of mixed-integer programs using GUROBI
////////////////////////////////////////////////////////////////////////
//! mc::MIPSLV_GUROBI is a C++ class to enable the construction and 
//! solution of mixed-integer programs (MILP, MIQP, MIQCQP)  using the
//! C++ API of GUROBI (v13 or later).
////////////////////////////////////////////////////////////////////////
template< typename T>
class MIPSLV_GUROBI
: public virtual BASE_OPT
{
public:
  // Typedef's
  typedef std::map< const PolVar<T>*, GRBVar, lt_PolVar<T> > t_MIPVar;
  typedef GRBConstr t_MIPCtr;
  
protected:

  //! @brief GUROBI environment
  GRBEnv* _GRBenv;

  //! @brief GUROBI model
  GRBModel* _GRBmodel;

  //! @brief map of variables in MIP model vs DAG
  t_MIPVar _MIPvar;

  //! @brief whether GUROBI has sent an exception
  bool _GRBexcpt;

  //! @brief Polyhedral image environment
  PolImg<T>* _POLenv;

public:

  //! @brief Constructor
  MIPSLV_GUROBI
    ()
    : _GRBenv( nullptr ),
      _GRBmodel( nullptr ),
      _GRBexcpt( false ),
      _POLenv( nullptr )
    {}

  //! @brief Destructor
  virtual ~MIPSLV_GUROBI()
    {
      delete _GRBmodel;
      delete _GRBenv;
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
    //! @brief Determines whether to relax binary/integer variables as continuous variables during solve.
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
    ( PolImg<T>* env, bool const reset_=true );

//  //! @brief Set objective in MIP
//  void set_objective
//    ( FFVar const& pObj, t_OBJ const& tObj );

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

//  //! @brief Add constraint in MIP
//  t_MIPCtr add_constraint
//    ( FFVar const& pCtr, t_CTR const& tCtr, const double rhs=0. );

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
    ();
    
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
        auto itv = _set_var( X, appvar_ ); //_MIPvar.find( const_cast<PolVar<T>*>(&X) );
        if( itv == _MIPvar.end() ) return false;
        itv->second.set( GRB_DoubleAttr_Start, pval? *pval: GRB_UNDEFINED );
        itv->second.set( GRB_IntAttr_BranchPriority, (int)priority );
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
      return itv->second.get( GRB_DoubleAttr_X );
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
      if( itv == _MIPvar.end() ) std::cerr << X << " " << *itp->second << std::endl;
      if( itv == _MIPvar.end() )
        throw std::runtime_error("MIPSLV_GUROBI - Error: Querying non-partipating variable");
      return itv->second.get( GRB_DoubleAttr_X );
    }

  //! @brief Optimal cost value after last MIP call
  double get_objective
    ()
    const
    {
      return _GRBmodel->get( GRB_DoubleAttr_ObjVal );
    }

  //! @brief Optimal cost bound after last MIP call
  double get_objective_bound
    ()
    const
    {
      return _GRBmodel->get( GRB_IntAttr_IsMIP )?
             _GRBmodel->get( GRB_DoubleAttr_ObjBound ):
             _GRBmodel->get( GRB_DoubleAttr_ObjVal );
    }

  //! @brief Whether the model has integer variables, SOS or general constraints
  bool is_mip
    ()
    const
    {
      if( _GRBexcpt || !_GRBmodel ) return false;
      try{ return _GRBmodel->get( GRB_IntAttr_IsMIP ); }
      catch( GRBException const& ){ return false; }
    }

  //! @brief Whether the last MIP call found a feasible solution, e.g. before a time limit
  bool has_solution
    ()
    const
    {
      if( _GRBexcpt || !_GRBmodel ) return false;
      try{ return _GRBmodel->get( GRB_IntAttr_SolCount ) > 0; }
      catch( GRBException const& ){ return false; }
    }

  //! @brief Status after last MIP call
  STATUS get_status
    ()
    const
    {
      if( _GRBexcpt )         return OTHER;
      switch( _GRBmodel->get( GRB_IntAttr_Status ) ){
       case GRB_OPTIMAL:      return OPTIMAL;
       case GRB_SUBOPTIMAL:   return SUBOPTIMAL;
       case GRB_INFEASIBLE:   return INFEASIBLE;
       case GRB_INF_OR_UNBD:  return INFORUNBND;
       case GRB_UNBOUNDED:    return UNBOUNDED;
       case GRB_TIME_LIMIT:   return TIMELIMIT;
       default:               return OTHER;
      }
    }

  //! @brief Linear program held by the solver, with the multipliers of its rows after the last solve: dual values, or a ray proving infeasibility if <a>ray</a> is true (which needs the option DUALRAY). Quadratic, general and SOS constraints are left out. Returns false if the multipliers are not available, e.g. after a MIP solve The linear program <a>lp</a> is of the type mc::MIPSLV<T>::t_LP, or any type with the same fields
  template <typename LP>
  bool get_lp
    ( LP& lp, bool const ray )
    const
    {
      lp.clear();
      if( _GRBexcpt || !_GRBmodel ) return false;
      try{
        int const ncol = _GRBmodel->get( GRB_IntAttr_NumVars );
        int const nrow = _GRBmodel->get( GRB_IntAttr_NumConstrs );
        lp.minimize = ( _GRBmodel->get( GRB_IntAttr_ModelSense ) > 0 );
        lp.objcst   = _GRBmodel->get( GRB_DoubleAttr_ObjCon );
        lp.mip      = _GRBmodel->get( GRB_IntAttr_IsMIP );
        lp.partial  = _GRBmodel->get( GRB_IntAttr_NumQConstrs ) || _GRBmodel->get( GRB_IntAttr_NumSOS )
                   || _GRBmodel->get( GRB_IntAttr_NumGenConstrs );
        std::unique_ptr<GRBVar[]>    vars( _GRBmodel->getVars() );
        std::unique_ptr<GRBConstr[]> ctrs( _GRBmodel->getConstrs() );
        lp.colobj.resize( ncol ); lp.collb.resize( ncol ); lp.colub.resize( ncol );
        for( int j=0; j<ncol; ++j ){
          lp.colobj[j] = vars[j].get( GRB_DoubleAttr_Obj );
          lp.collb[j]  = vars[j].get( GRB_DoubleAttr_LB );
          lp.colub[j]  = vars[j].get( GRB_DoubleAttr_UB );
        }
        lp.row.assign( nrow, {} ); lp.rowlb.resize( nrow ); lp.rowub.resize( nrow );
        for( int i=0; i<nrow; ++i ){
          GRBLinExpr lhs = _GRBmodel->getRow( ctrs[i] );
          for( unsigned k=0; k<lhs.size(); ++k )
            lp.row[i].push_back( { lhs.getVar( k ).index(), lhs.getCoeff( k ) } );
          char const   sense = ctrs[i].get( GRB_CharAttr_Sense );
          double const rhs   = ctrs[i].get( GRB_DoubleAttr_RHS );
          lp.rowlb[i] = ( sense == GRB_LESS_EQUAL?    -GRB_INFINITY: rhs );
          lp.rowub[i] = ( sense == GRB_GREATER_EQUAL?  GRB_INFINITY: rhs );
        }
        // No multipliers for a MIP, nor for a quadratic objective
        if( lp.mip || _GRBmodel->get( GRB_IntAttr_IsQP ) ) return false;
        lp.rowmul.resize( nrow );
        for( int i=0; i<nrow; ++i )
          lp.rowmul[i] = ctrs[i].get( ray? GRB_DoubleAttr_FarkasDual: GRB_DoubleAttr_Pi );
        // Values of the variables, if there is a solution
        if( !ray && _GRBmodel->get( GRB_IntAttr_SolCount ) > 0 ){
          lp.colval.resize( ncol );
          for( int j=0; j<ncol; ++j ) lp.colval[j] = vars[j].get( GRB_DoubleAttr_X );
        }
        return true;
      }
      catch( GRBException const& ){
        lp.rowmul.clear();
        return false;
      }
    }

  //! @brief Pointer to MIP model
  GRBModel const* get_model
    ()
    const
    { return _GRBmodel; }

  //! @brief Terminate solve process
  void terminate
    ()
    { if( _GRBmodel ) _GRBmodel->terminate(); }

protected:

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
    ( GRBVar const& res, int const nnodes, int const* opcode, double const* data,
      int const* parent );

  //! @brief Append nonlinear constraint <a>res</a> = op( <a>arg</a> ), with op a unary opcode
  void _add_nl
    ( GRBVar const& res, int const opcode, GRBVar const& arg );

private:

  //! @brief Vector of Gurobi variables in linear/nonlinear terms
  std::vector<GRBVar> _cutvar;

  //! @brief Vector of variable bounds in linear/nonlinear terms
  std::vector<T> _bndvar;

  //! @brief Vector of coefficients in the linear terms of a row multiplied by a power of two
  std::vector<double> _cutcoef;

  //! @brief Vector of Gurobi variables in quadratic terms
  std::vector<GRBVar> _cutqvar1;

  //! @brief Vector of Gurobi variables in quadratic terms
  std::vector<GRBVar> _cutqvar2;

  //! @brief Private methods to block default compiler methods
  MIPSLV_GUROBI
    (const MIPSLV_GUROBI&);
  MIPSLV_GUROBI& operator=
    (const MIPSLV_GUROBI&);
};

template <typename T>
inline void
MIPSLV_GUROBI<T>::solve
()
{
  _GRBexcpt = false;

  try{
    _set_options();
    _GRBmodel->update();
    if( options.OUTPUTFILE != "" )
      _GRBmodel->write( options.OUTPUTFILE );
    fedisableexcept(FE_ALL_EXCEPT);
    _GRBmodel->optimize();
  }

  catch( GRBException const& e ){
    std::cout << "GRBException - Error code: " << e.getErrorCode() << std::endl
              << e.getMessage() << std::endl;
    _GRBexcpt = true;
    throw;
  }

  //if( !_GRBexcpt && options.DISPLEVEL > 1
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
    _GRBenv = new GRBEnv( true );
    //_GRBenv->set( GRB_IntParam_LogToConsole, 1 );
    _GRBenv->set( GRB_IntParam_OutputFlag, 0 );
    _GRBenv->start();
  }
  
  delete _GRBmodel;
  _GRBmodel = new GRBModel( *_GRBenv );
  _MIPvar.clear();
}

template <typename T>
inline void
MIPSLV_GUROBI<T>::set_cuts
( PolImg<T>* env, bool const reset_ )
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
  GRBVar var;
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
        //std::cout << "Adding " << pVar->name() << " in " << pVar->range() << std::endl;
        var = _GRBmodel->addVar( Op<T>::l(pVar->range()), Op<T>::u(pVar->range()),
          0., GRB_CONTINUOUS, pVar->name() );
        break;
      
      case PolVar<T>::VARINT:
      case PolVar<T>::AUXINT:
        if( options.CONTRELAX )
          var = _GRBmodel->addVar( Op<T>::l(pVar->range()), Op<T>::u(pVar->range()),
            0., GRB_CONTINUOUS, pVar->name() );
        else if( isequal( Op<T>::l(pVar->range()), 0. ) && isequal( Op<T>::u(pVar->range()), 1. ) )
          var = _GRBmodel->addVar( 0., 1., 0., GRB_BINARY, pVar->name() );
        else
          var = _GRBmodel->addVar( Op<T>::l(pVar->range()), Op<T>::u(pVar->range()),
            0., GRB_INTEGER, pVar->name() );
        break;

      default:
        throw std::runtime_error("MIPSLV_GUROBI - Error: Invalid auxiliary variable type");
    }
  }

  catch( GRBException const& e ){
    //if( options.DISPLEVEL )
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
MIPSLV_GUROBI<T>::set_objective
( PolVar<T> const& pObj, t_OBJ const& tObj, bool const appvar_ )
{
  // Set objective
  auto jtobj = _set_var( pObj, appvar_ );
  _GRBmodel->setObjective( GRBLinExpr( jtobj->second ) );
  switch( tObj ){
    case MIN: _GRBmodel->set( GRB_IntAttr_ModelSense,  1 ); break;
    case MAX: _GRBmodel->set( GRB_IntAttr_ModelSense, -1 ); break;
  }
}

template <typename T>
inline void
MIPSLV_GUROBI<T>::set_objective
( unsigned const nObj, PolVar<T> const* pObj, double const* cObj,
  t_OBJ const& tObj, bool const appvar_ )
{
  // Set objective
  GRBLinExpr linobj;
  _cutvar.resize( nObj );
  for( unsigned k=0; k<nObj; k++ ){
    auto itvar = _set_var( pObj[k], appvar_ );
    _cutvar[k] = itvar->second;
  }
  linobj.addTerms( cObj, _cutvar.data(), nObj );
  _GRBmodel->setObjective( linobj );
  switch( tObj ){
    case MIN: _GRBmodel->set( GRB_IntAttr_ModelSense,  1 ); break;
    case MAX: _GRBmodel->set( GRB_IntAttr_ModelSense, -1 ); break;
  }
}

template <typename T>
inline void
MIPSLV_GUROBI<T>::update_objective
( PolVar<T> const& pObj, double const& cObj, bool const appvar_ )
{
  // Update objective
  auto jtobj = _set_var( pObj, appvar_ );
  jtobj->second.set( GRB_DoubleAttr_Obj, cObj );
}

template <typename T>
inline void
MIPSLV_GUROBI<T>::update_objective
( unsigned const nObj, PolVar<T> const* pObj, double const* cObj,
  bool const appvar_ )
{
  // Set objective
  for( unsigned k=0; k<nObj; k++ ){
    auto jtobj = _set_var( pObj[k], appvar_ );
    jtobj->second.set( GRB_DoubleAttr_Obj, cObj[k] );
  }
}

template <typename T>
inline void
MIPSLV_GUROBI<T>::remove_constraint
( typename MIPSLV_GUROBI<T>::t_MIPCtr & ctr )
{
  _GRBmodel->remove( ctr );
}

template <typename T>
inline typename MIPSLV_GUROBI<T>::t_MIPCtr &
MIPSLV_GUROBI<T>::update_constraint
( typename MIPSLV_GUROBI<T>::t_MIPCtr & ctr, double const rhs )
{
  ctr.set( GRB_DoubleAttr_RHS, rhs );
  return ctr;
}

template <typename T>
inline typename MIPSLV_GUROBI<T>::t_MIPCtr
MIPSLV_GUROBI<T>::add_constraint
( PolVar<T> const& pCtr, t_CTR const& tCtr, double const rhs,
  bool const appvar_ )
{
  // Set constraint
  auto jtctr = _set_var( pCtr, appvar_ );
  GRBLinExpr lhs( jtctr->second );
  GRBConstr ctr;
  switch( tCtr ){
    case EQ: ctr = _GRBmodel->addConstr( lhs, GRB_EQUAL,         rhs ); break;
    case LE: ctr = _GRBmodel->addConstr( lhs, GRB_LESS_EQUAL,    rhs ); break;
    case GE: ctr = _GRBmodel->addConstr( lhs, GRB_GREATER_EQUAL, rhs ); break;
  }
  return ctr;
}

template <typename T>
inline typename MIPSLV_GUROBI<T>::t_MIPCtr
MIPSLV_GUROBI<T>::add_constraint
( unsigned const nCtr, PolVar<T> const* pCtr, double const* cCtr,
  t_CTR const& tCtr, double const rhs, bool const appvar_ )
{
  // Set constraint
  GRBLinExpr lhs;
  _cutvar.resize( nCtr );
  for( unsigned k=0; k<nCtr; k++ ){
    auto jtctr = _set_var( pCtr[k], appvar_ );
    _cutvar[k] = jtctr->second;
  }
  lhs.addTerms( cCtr, _cutvar.data(), nCtr );
  GRBConstr ctr;
  switch( tCtr ){
    case EQ: ctr = _GRBmodel->addConstr( lhs, GRB_EQUAL,         rhs ); break;
    case LE: ctr = _GRBmodel->addConstr( lhs, GRB_LESS_EQUAL,    rhs ); break;
    case GE: ctr = _GRBmodel->addConstr( lhs, GRB_GREATER_EQUAL, rhs ); break;
  }
  return ctr;
}

template <typename T>
inline typename MIPSLV_GUROBI<T>::t_MIPCtr
MIPSLV_GUROBI<T>::dummy_constraint
()
{
  GRBConstr ctr;
  return ctr;
}

template <typename T>
inline void
MIPSLV_GUROBI<T>::_add_ctr
( PolCut<T> const* pCut, char GRB_Type )
{
  if( pCut->nqvar() ){
    GRBQuadExpr qlhs;
    qlhs.addTerms( pCut->qcoef(), _cutqvar1.data(), _cutqvar2.data(), pCut->nqvar() );
    if( pCut->nvar() )
      qlhs.addTerms( pCut->coef(), _cutvar.data(), pCut->nvar() );
    _GRBmodel->addQConstr( qlhs, GRB_Type, pCut->rhs() );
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
    GRBLinExpr lhs;
    lhs.addTerms( coef, _cutvar.data(), pCut->nvar() );
    _GRBmodel->addConstr( lhs, GRB_Type, rhs );        
  }
}

template <typename T>
inline void
MIPSLV_GUROBI<T>::_add_nl
( GRBVar const& res, int const nnodes, int const* opcode, double const* data,
  int const* parent )
{
#if GRB_VERSION_MAJOR >= 14
  // Nonlinear constraint f - res == 0: a MINUS root over the tree of f, its
  // nodes shifted by one, and a variable node for res as second operand
  std::vector<int>    op( nnodes+2 ), par( nnodes+2 );
  std::vector<double> dat( nnodes+2 );
  op[0] = GRB_OPCODE_MINUS;    dat[0] = -1.;                  par[0] = -1;
  for( int i=0; i<nnodes; ++i ){
    op[i+1]  = opcode[i];
    dat[i+1] = data[i];
    par[i+1] = parent[i] < 0? 0: parent[i]+1;
  }
  op[nnodes+1] = GRB_OPCODE_VARIABLE; dat[nnodes+1] = (double)res.index(); par[nnodes+1] = 0;
  _GRBmodel->addNLConstr( nnodes+2, op.data(), dat.data(), par.data(), GRB_EQUAL, 0., "" );
#else
  _GRBmodel->addGenConstrNL( res, nnodes, opcode, data, parent, "" );
#endif
}

template <typename T>
inline void
MIPSLV_GUROBI<T>::_add_nl
( GRBVar const& res, int const opcode, GRBVar const& arg )
{
  int const    op[2]  = { opcode, GRB_OPCODE_VARIABLE };
  double const dat[2] = { -1., (double)arg.index() };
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

  // Add contraint to MIP model
  try{
    switch( pCut->type() ){
      case PolCut<T>::EQ:
        _add_ctr( pCut, GRB_EQUAL );
        break;

      case PolCut<T>::LE:
        _add_ctr( pCut, GRB_LESS_EQUAL );
        break;

      case PolCut<T>::GE:
        _add_ctr( pCut, GRB_GREATER_EQUAL );
        break;

      case PolCut<T>::SOS1:
        _GRBmodel->addSOS( _cutvar.data(), pCut->coef(), pCut->nvar(), GRB_SOS_TYPE1 );
        if( pCut->nqvar() )
          throw std::runtime_error("MIPSLV_GUROBI - Error: Invalid SOS1 cut with quadratic terms");
        break;

      case PolCut<T>::SOS2:
        _GRBmodel->addSOS( _cutvar.data(), pCut->coef(), pCut->nvar(), GRB_SOS_TYPE2 );
        if( pCut->nqvar() )
          throw std::runtime_error("MIPSLV_GUROBI - Error: Invalid SOS2 cut with quadratic terms");
        break;
        
      case PolCut<T>::NLIN:
        //if( _cutvar.size() < 2 || _cutvar.size() > 3 )
        //  throw std::runtime_error("MIPSLV_GUROBI - Error: Incorrect number of variables in nonlinear cut");

        switch( pCut->op()->type ){
#if defined( MC__MIPSLV_USE_GENCONSTR12 )
          case FFOp::IPOW:{
            unsigned const ncoef = pCut->op()->varin[1]->num().n+1;
            std::vector<double> coef( ncoef, 0. ); coef[0] = 1.;
            options.check_pwl( _bndvar[0], _bndvar[1] );
            _GRBmodel->addGenConstrPoly( _cutvar[1], _cutvar[0], ncoef, coef.data(), "", options.pwl() );
            break;
          }

          case FFOp::DPOW:{
            double const& dExp = pCut->op()->varin[1]->num().val();
            if( dExp < 0 ) throw std::runtime_error("MIPSLV_GUROBI - Error: Nonlinear cut not yet implemented");
            options.check_pwl( _bndvar[0], _bndvar[1] );
            _GRBmodel->addGenConstrPow( _cutvar[1], _cutvar[0], dExp, "", options.pwl() );
            break;
          }

          case FFOp::CHEB:{
            unsigned const ncoef = pCut->op()->varin[1]->num().n+1;
            std::vector<double>&& coef = chebcoef( ncoef-1 );
            options.check_pwl( _bndvar[0], _bndvar[1] );
            _GRBmodel->addGenConstrPoly( _cutvar[1], _cutvar[0], ncoef, coef.data(), "", options.pwl() );
            break;
          }

          case FFOp::SQR:{
            //_GRBmodel->addGenConstrPow( _cutvar[1], _cutvar[0], 2, "", options.pwl() );
            unsigned const ncoef = 3;
            std::vector<double> coef( ncoef, 0. ); coef[0] = 1.;
            options.check_pwl( _bndvar[0], _bndvar[1] );
            _GRBmodel->addGenConstrPoly( _cutvar[1], _cutvar[0], ncoef, coef.data(), "", options.pwl() );
            break;}

          case FFOp::SQRT:{
            options.check_pwl( _bndvar[0], _bndvar[1] );
            _GRBmodel->addGenConstrPow( _cutvar[1], _cutvar[0], 0.5, "", options.pwl() );
            break;}

          case FFOp::EXP:
            options.check_pwl( _bndvar[0], _bndvar[1] );
            _GRBmodel->addGenConstrExp( _cutvar[1], _cutvar[0], "", options.pwl() );
            break;

          case FFOp::LOG:
            options.check_pwl( _bndvar[0], _bndvar[1] );
            _GRBmodel->addGenConstrLog( _cutvar[1], _cutvar[0], "", options.pwl() );
            break;

          case FFOp::COS:
            options.check_pwl( _bndvar[0], _bndvar[1] );
            _GRBmodel->addGenConstrCos( _cutvar[1], _cutvar[0], "", options.pwl() );
            break;

          case FFOp::SIN:
            options.check_pwl( _bndvar[0], _bndvar[1] );
            _GRBmodel->addGenConstrSin( _cutvar[1], _cutvar[0], "", options.pwl() );
            break;

          case FFOp::TAN:
            options.check_pwl( _bndvar[0], _bndvar[1] );
            _GRBmodel->addGenConstrTan( _cutvar[1], _cutvar[0], "", options.pwl() );
            break;

          case FFOp::ACOS:
            options.check_pwl( _bndvar[0], _bndvar[1] );
            _GRBmodel->addGenConstrCos( _cutvar[0], _cutvar[1], "", options.pwl() );
            break;

          case FFOp::ASIN:
            options.check_pwl( _bndvar[0], _bndvar[1] );
            _GRBmodel->addGenConstrSin( _cutvar[0], _cutvar[1], "", options.pwl() );
            break;

          case FFOp::ATAN:
            options.check_pwl( _bndvar[0], _bndvar[1] );
            _GRBmodel->addGenConstrTan( _cutvar[0], _cutvar[1], "", options.pwl() );
            break;

          case FFOp::TANH:{
            T bndx = 2. * _bndvar[1];
            GRBVar grbvarx = _GRBmodel->addVar( Op<T>::l(bndx), Op<T>::u(bndx), 0., GRB_CONTINUOUS );
            _GRBmodel->addConstr( grbvarx, GRB_EQUAL, 2.*_cutvar[1] );
            T bndy = 0.5 * ( Op<T>::tanh( _bndvar[1] ) + 1. );
            GRBVar grbvary = _GRBmodel->addVar( Op<T>::l(bndy), Op<T>::u(bndy), 0., GRB_CONTINUOUS );
            //_GRBmodel->update();
            options.check_pwl( bndx, bndy );
            _GRBmodel->addGenConstrLogistic( grbvarx, grbvary, "", options.pwl() );
            _GRBmodel->addConstr( _cutvar[0], GRB_EQUAL, 2.*grbvary-1. );
            break;
          }
#else
          case FFOp::IPOW:
          case FFOp::DPOW:{
            int const    opcode[3] = { GRB_OPCODE_POW, GRB_OPCODE_VARIABLE, GRB_OPCODE_CONSTANT };
            double const data[3]   = { -1., (double)_cutvar[1].index(), pCut->op()->varin[1]->num().val() };
            int const    parent[3] = { -1, 0, 0 };
            _add_nl( _cutvar[0], 3, opcode, data, parent );
            break;
          }

          case FFOp::CHEB:
            switch( pCut->op()->varin[1]->num().n ){
              case 0: 
                _GRBmodel->addConstr( _cutvar[0], GRB_EQUAL, 1 );
                break;

              case 1:
                _GRBmodel->addConstr( _cutvar[0], GRB_EQUAL, _cutvar[1] );
                break;

              case 2:
                _GRBmodel->addQConstr( 2*_cutvar[1]*_cutvar[1] - _cutvar[0] == 1 );
                break;

              default:{
                // Recurrence T_k = 2 x T_{k-1} - T_{k-2}, from T_1 = x and T_2 = 2 x^2 - 1
                T bndT2 = Op<T>::cheb(_bndvar[1],2);
                GRBVar T2 = _GRBmodel->addVar( Op<T>::l(bndT2), Op<T>::u(bndT2), 0., GRB_CONTINUOUS );
                _GRBmodel->addQConstr( 2*_cutvar[1]*_cutvar[1] - T2 == 1 );

                GRBVar Tkm2 = _cutvar[1];  // T_{k-2}
                GRBVar Tkm1 = T2;          // T_{k-1}
                for( int k=3; k<pCut->op()->varin[1]->num().n; ++k ){
                  T bndTk = Op<T>::cheb(_bndvar[1],k);
                  GRBVar Tk = _GRBmodel->addVar( Op<T>::l(bndTk), Op<T>::u(bndTk), 0., GRB_CONTINUOUS );
                  _GRBmodel->addQConstr( 2*_cutvar[1]*Tkm1 - Tkm2 - Tk == 0 );
                  Tkm2 = Tkm1;
                  Tkm1 = Tk;
                }

                _GRBmodel->addQConstr( 2*_cutvar[1]*Tkm1 - Tkm2 - _cutvar[0] == 0 );
                break;
              }
            }
            break;

          case FFOp::PROD:{
            int const nnodes = pCut->nvar();
            std::vector<int>    opcode( nnodes, GRB_OPCODE_VARIABLE );
            std::vector<double> data( nnodes, -1. );
            std::vector<int>    parent( nnodes, 0 );
            opcode[0] = GRB_OPCODE_MULTIPLY;
            parent[0] = -1;
            for( int i=1; i<nnodes; ++i )
              data[i] = (double)_cutvar[i].index();
            _add_nl( _cutvar[0], nnodes, opcode.data(), data.data(), parent.data() );
            break;
          }

          case FFOp::SQR:  _add_nl( _cutvar[0], GRB_OPCODE_SQUARE, _cutvar[1] ); break;
          case FFOp::SQRT: _add_nl( _cutvar[0], GRB_OPCODE_SQRT,   _cutvar[1] ); break;
          case FFOp::EXP:  _add_nl( _cutvar[0], GRB_OPCODE_EXP,    _cutvar[1] ); break;
          case FFOp::LOG:  _add_nl( _cutvar[0], GRB_OPCODE_LOG,    _cutvar[1] ); break;
          case FFOp::COS:  _add_nl( _cutvar[0], GRB_OPCODE_COS,    _cutvar[1] ); break;
          case FFOp::SIN:  _add_nl( _cutvar[0], GRB_OPCODE_SIN,    _cutvar[1] ); break;
          case FFOp::TAN:  _add_nl( _cutvar[0], GRB_OPCODE_TAN,    _cutvar[1] ); break;
          case FFOp::TANH: _add_nl( _cutvar[0], GRB_OPCODE_TANH,   _cutvar[1] ); break;

          // Gurobi has no inverse trigonometric opcodes. y = acos(x) is x = cos(y)
          // restricted to y in [0,pi], the range PolImg gives y, where cos is
          // invertible; likewise asin on [-pi/2,pi/2] and atan on (-pi/2,pi/2).
          case FFOp::ACOS: _add_nl( _cutvar[1], GRB_OPCODE_COS,    _cutvar[0] ); break;
          case FFOp::ASIN: _add_nl( _cutvar[1], GRB_OPCODE_SIN,    _cutvar[0] ); break;
          case FFOp::ATAN: _add_nl( _cutvar[1], GRB_OPCODE_TAN,    _cutvar[0] ); break;
#endif
          case FFOp::FABS:
            _GRBmodel->addGenConstrAbs( _cutvar[0], _cutvar[1] );
            break;

          case FFOp::MINF:
            if( pCut->nvar() > 2 )
              _GRBmodel->addGenConstrMin( _cutvar[0], _cutvar.data()+1, pCut->nvar()-1 );
            else
              _GRBmodel->addGenConstrMin( _cutvar[0], _cutvar.data()+1, pCut->nvar()-1, pCut->rhs() );
            break;

          case FFOp::MAXF:
            if( pCut->nvar() > 2 )
              _GRBmodel->addGenConstrMax( _cutvar[0], _cutvar.data()+1, pCut->nvar()-1 );
            else
              _GRBmodel->addGenConstrMax( _cutvar[0], _cutvar.data()+1, pCut->nvar()-1, pCut->rhs() );
            break;

          default:
            throw std::runtime_error("MIPSLV_GUROBI - Error: Nonlinear cut is unavailable");
        }
    }
  }

  catch( GRBException const& e ){
    //if( options.DISPLEVEL )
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
  // Gurobi options
  _GRBmodel->getEnv().set( GRB_IntParam_LogToConsole,      options.LOGFILE!=""? 0: 1 );
  _GRBmodel->getEnv().set( GRB_StringParam_LogFile,        options.LOGFILE );
  _GRBmodel->getEnv().set( GRB_IntParam_OutputFlag,        options.DISPLEVEL>0? 1: 0 );
  _GRBmodel->getEnv().set( GRB_DoubleParam_TimeLimit,      options.TIMELIMIT>0? options.TIMELIMIT: 0. );
  _GRBmodel->getEnv().set( GRB_IntParam_Method,            options.ALGO );
  _GRBmodel->getEnv().set( GRB_DoubleParam_OptimalityTol,  options.OPTIMTOL );
  _GRBmodel->getEnv().set( GRB_DoubleParam_FeasibilityTol, options.FEASTOL );
  _GRBmodel->getEnv().set( GRB_DoubleParam_IntFeasTol,     options.INTFEASTOL );
  _GRBmodel->getEnv().set( GRB_DoubleParam_MIPGap,         options.MIPRELGAP );
  _GRBmodel->getEnv().set( GRB_DoubleParam_MIPGapAbs,      options.MIPABSGAP );
  _GRBmodel->getEnv().set( GRB_DoubleParam_Heuristics,     options.HEURISTICS );
  _GRBmodel->getEnv().set( GRB_IntParam_OBBT,              options.OBBT );
  _GRBmodel->getEnv().set( GRB_IntParam_MIPFocus,          options.MIPFOCUS );
  _GRBmodel->getEnv().set( GRB_IntParam_ConcurrentMIP,     options.CONCURRENTMIP );
  _GRBmodel->getEnv().set( GRB_IntParam_IntegralityFocus,  options.INTEGRALITYFOCUS );
  _GRBmodel->getEnv().set( GRB_IntParam_NumericFocus,      options.NUMERICFOCUS );
  _GRBmodel->getEnv().set( GRB_IntParam_ScaleFlag,         options.SCALEFLAG );
  _GRBmodel->getEnv().set( GRB_IntParam_Presolve,          options.PRESOLVE );
  _GRBmodel->getEnv().set( GRB_IntParam_LPWarmStart,       options.LPWARMSTART );
  _GRBmodel->getEnv().set( GRB_DoubleParam_PreSOS1BigM,    options.PRESOS1BIGM );
  _GRBmodel->getEnv().set( GRB_DoubleParam_PreSOS2BigM,    options.PRESOS2BIGM );
  //_GRBmodel->getEnv().set( GRB_IntParam_FuncNonlinear,     options.FUNCNONLINEAR );
  _GRBmodel->getEnv().set( GRB_DoubleParam_FuncMaxVal,     options.FUNCMAXVAL );
  _GRBmodel->getEnv().set( GRB_IntParam_DualReductions,    options.DUALRED );
  _GRBmodel->getEnv().set( GRB_IntParam_InfUnbdInfo,       options.DUALRAY? 1: 0 );
  _GRBmodel->getEnv().set( GRB_IntParam_NonConvex,         options.NONCONVEX );
  _GRBmodel->getEnv().set( GRB_IntParam_Threads,           options.THREADS );

  // Gurobi hidden options
  if( !options.QCPEQFACTOR )
    _GRBmodel->getEnv().set( "GURO_PAR_QCPEQFACTOR",       "0" );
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
/*
template <typename T>
inline void
MIPSLV_GUROBI<T>::Options::check_pwl
( GRBVar const& x, GRBVar const& y )
const
{
  if( x.get(GRB_DoubleAttr_LB) < -FUNCMAXVAL || x.get(GRB_DoubleAttr_UB) > FUNCMAXVAL
   || y.get(GRB_DoubleAttr_LB) < -FUNCMAXVAL || y.get(GRB_DoubleAttr_UB) > FUNCMAXVAL )
    throw std::runtime_error("MIPSLV_GUROBI - Error: Parameter FuncMaxVal too small for piecewise-linear approximation of function constraints");
}
*/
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
