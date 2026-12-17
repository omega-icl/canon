// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

#ifndef MC__MIPSLV_CPLEX_HPP
#define MC__MIPSLV_CPLEX_HPP

#include <type_traits>
#include <stdexcept>
#include <cassert>
#include <algorithm>
#include <cmath>
#include <set>
#include <map>
#include <sstream>
#include <iomanip>
#include <iostream>

#include "base_opt.hpp"
#include "polimage.hpp"
#include "cpxapi.hpp"

#undef MC__MIPSLV_DEBUG
#undef MC__MIPSLV_TRACE

// CPLEX is called through its C callable library, loaded at run time (cpxapi.hpp): CPLEX 20.1 or later, found when
// the first model is built.

namespace mc
{
//! @brief C++ class for solution of mixed-integer programs using CPLEX
////////////////////////////////////////////////////////////////////////
//! mc::MIPSLV_CPLEX is a C++ class to enable the construction and
//! solution of mixed-integer programs (MILP, MIQP, MIQCP) using the
//! C callable library of IBM ILOG CPLEX (20.1 or later), loaded at run
//! time (see cpxapi.hpp). Note that CPLEX does not support general
//! nonlinear constraints or nonconvex quadratic constraints; an
//! exception is thrown if such terms are passed by PolImg.
////////////////////////////////////////////////////////////////////////
template< typename T>
class MIPSLV_CPLEX
: public virtual BASE_OPT
{
public:
  // Typedef's
  //! @brief Variable of the CPLEX problem: its column
  typedef std::map< const PolVar<T>*, int, lt_PolVar<T> > t_MIPVar;
  //! @brief Linear constraint of the CPLEX problem: a handle that stays valid when other constraints are removed
  struct t_MIPCtr
  {
    //! @brief Handle (-1: no constraint)
    long id = -1;
  };

protected:

  //! @brief CPLEX library
  cpx::Library const* _CPXlib;

  //! @brief CPLEX environment
  cpx::env_t* _CPXenv;

  //! @brief CPLEX problem
  cpx::lp_t* _CPXlp;

  //! @brief map of variables in MIP model vs DAG
  t_MIPVar _MIPvar;

  //! @brief whether CPLEX has sent an exception
  bool _CPXexcpt;

  //! @brief Polyhedral image environment
  PolImg<T>* _POLenv;

  //! @brief Number of linear rows in the problem
  int _CPXnrow;

  //! @brief Row of the linear constraint of each handle (-1: removed)
  std::vector<int> _CPXrow;

  //! @brief Termination flag of the environment, set by terminate
  volatile int _CPXterm;

  //! @brief Log file of the environment (empty: none)
  std::string _CPXlog;

public:

  //! @brief Constructor
  MIPSLV_CPLEX
    ()
    : _CPXlib( nullptr ),
      _CPXenv( nullptr ),
      _CPXlp( nullptr ),
      _CPXexcpt( false ),
      _POLenv( nullptr ),
      _CPXnrow( 0 ),
      _CPXterm( 0 )
    {}

  //! @brief Destructor
  virtual ~MIPSLV_CPLEX()
    {
      if( _CPXlp )  _CPXlib->freeprob( _CPXenv, &_CPXlp );
      if( _CPXenv ){
        if( !_CPXlog.empty() ) _CPXlib->setlogfilename( _CPXenv, nullptr, nullptr );
        _CPXlib->closeCPLEX( &_CPXenv );
      }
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
        ALGO             = 0;      // automatic
        PRESOLVE         = true;
        LPWARMSTART      = 1;
        CONTRELAX        = false;
        FEASTOL          = 1e-6;
        INTFEASTOL       = 1e-5;
        OPTIMTOL         = 1e-6;
        MIPRELGAP        = 1e-4;
        MIPABSGAP        = 1e-10;
        NUMERICFOCUS     = false;
        MIPFOCUS         = 0;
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

    //! @brief Constructor from the options of mc::MIPSLV_CPLEX with another interval type
    template <typename OPT, typename = std::enable_if_t<
      !std::is_same_v<OPT,Options> && std::is_same_v<OPT,typename MIPSLV_CPLEX<typename OPT::t_Interval>::Options> >>
    Options ( OPT const& options )
      { _set( options ); }

    //! @brief Assignment of the options of mc::MIPSLV_CPLEX with another interval type
    template <typename OPT, typename = std::enable_if_t<
      !std::is_same_v<OPT,Options> && std::is_same_v<OPT,typename MIPSLV_CPLEX<typename OPT::t_Interval>::Options> >>
    Options& operator= ( OPT const& options )
      { return _set( options ); }

    //! @brief Copy constructor
    Options ( Options const& options )
      { _set( options ); }

  private:
    //! @brief Set the options to those of mc::MIPSLV_CPLEX with any interval type
    template <typename OPT>
    Options& _set ( OPT const& options ){
        ALGO              = options.ALGO;
        PRESOLVE          = options.PRESOLVE;
        LPWARMSTART       = options.LPWARMSTART;
        CONTRELAX         = options.CONTRELAX;
        FEASTOL           = options.FEASTOL;
        INTFEASTOL        = options.INTFEASTOL;
        OPTIMTOL          = options.OPTIMTOL;
        MIPRELGAP         = options.MIPRELGAP;
        MIPABSGAP         = options.MIPABSGAP;
        NUMERICFOCUS      = options.NUMERICFOCUS;
        MIPFOCUS          = options.MIPFOCUS;
        TIMELIMIT         = options.TIMELIMIT;
        THREADS           = options.THREADS;
        POOLSIZE          = options.POOLSIZE;
        DISPLEVEL         = options.DISPLEVEL;
        DUALRAY           = options.DUALRAY;
        LOGFILE           = options.LOGFILE;
        OUTPUTFILE        = options.OUTPUTFILE;
        return *this ;
      }

  public:
    //! @brief Algorithm used to solve the root relaxation. 0=automatic, 1=primal simplex, 2=dual simplex, 3=network simplex, 4=barrier, 5=sifting, 6=concurrent.
    int ALGO;
    //! @brief Controls whether presolve is applied. Default is true (enabled).
    bool PRESOLVE;
    //! @brief Controls whether and how CPLEX uses warm start information for an LP optimization. A value of 0 disables advance start. Setting it to 1 (the default) uses the provided warm start information. Setting it to 2 uses the start information more aggressively, including for crushed problems after presolve.
    int LPWARMSTART;
    //! @brief Determines whether to relax binary/integer variables as continuous variables during solve, and to leave out the SOS constraints.
    bool CONTRELAX;
    //! @brief All constraints must be satisfied to this tolerance.
    double FEASTOL;
    //! @brief An integrality restriction on a variable is considered satisfied when the variable's value is less than this tolerance from the nearest integer value.
    double INTFEASTOL;
    //! @brief Reduced costs must all be smaller than this tolerance in the improving direction in order for a model to be declared optimal.
    double OPTIMTOL;
    //! @brief The MIP solver will terminate (with an optimal result) when the relative gap between the lower and upper objective bound is less than this tolerance.
    double MIPRELGAP;
    //! @brief The MIP solver will terminate (with an optimal result) when the absolute gap between the lower and upper objective bound is less than this tolerance.
    double MIPABSGAP;
    //! @brief Controls whether the solver emphasises precision over speed. Setting to true may help with numerically difficult models.
    bool NUMERICFOCUS;
    //! @brief Controls the MIP emphasis. 0=balanced, 1=feasibility, 2=optimality, 3=best bound, 4=hidden feasibility.
    int MIPFOCUS;
    //! @brief Limits the total time expended (in seconds). Optimization returns with a TIMELIMIT status if the limit is exceeded.
    double TIMELIMIT;
    //! @brief Limits the number of threads used by the solver. The default value of 0 allows CPLEX to decide.
    unsigned THREADS;
    //! @brief Largest number of solutions returned by get_variable, see mc::MIPSLV::Options::POOLSIZE: the incumbent, then the solutions of the CPLEX solution pool.
    unsigned POOLSIZE;
    //! @brief Enables or disables solver output. The default value of 1 shows the solver iterations and results.
    int DISPLEVEL;
    //! @brief Whether a ray proving infeasibility is wanted from an infeasible LP, see mc::MIPSLV::Options::SAFEBND. CPLEX returns one when its dual simplex finds the LP infeasible, but none when its presolve does; with DUALRAY, the presolve is limited to primal reductions (Preprocessing::Reduce = 1), so that it does not report a model as infeasible or unbounded without telling which.
    bool DUALRAY;
    //! @brief The name of the CPLEX log file, to which the output of CPLEX goes instead of the screen when DISPLEVEL is positive (appended to the file). Use an empty string for no log file.
    std::string LOGFILE;
    //! @brief The name of the file to be written before solving the model. Valid suffixes are .mps, .lp, or .sav for writing the model.
    std::string OUTPUTFILE;
    //! @brief Display
    void display
      ( std::ostream&out = std::cout )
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
        if( pval ){
          _startind.push_back( itv->second );
          _startval.push_back( *pval );
        }
        _priority[itv->second] = (int)priority;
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
        throw std::runtime_error("MIPSLV_CPLEX - Error: Querying non-partipating variable");
      return _get_x( itv->second );
    }

  //! @brief Value of DAG variable <a>X</a> after last MIP call
  double get_variable
    ( FFVar const& X )
    const
    {
      auto itp = _POLenv->Vars().find( X.id() );
      if( itp == _POLenv->Vars().end() )
        throw std::runtime_error("MIPSLV_CPLEX - Error: Querying variable not registered in polyhedral image");
      auto itv = _MIPvar.find( itp->second );
      if( itv == _MIPvar.end() )
        throw std::runtime_error("MIPSLV_CPLEX - Error: Querying non-partipating variable");
      return _get_x( itv->second );
    }

  //! @brief Number of solutions of the last MIP call that get_variable returns: the incumbent, and
  //!        the solutions of the solution pool (at most options.POOLSIZE in all)
  size_t solution_count
    ()
    const
    {
      if( !has_solution() ) return 0;
      if( !_is_mip() ) return 1;
      int const npool = _CPXlib->getsolnpoolnumsolns( _CPXenv, _CPXlp );
      return std::min<size_t>( 1 + std::max( npool, 0 ), std::max( 1u, options.POOLSIZE ) );
    }

  //! @brief Value of PolImg variable <a>X</a> in the solution <a>k</a> of the last MIP call: the
  //!        incumbent for k = 0, the solution k-1 of the solution pool after that
  double get_variable
    ( PolVar<T> const& X, size_t const k )
    const
    {
      auto itv = _MIPvar.find( const_cast<PolVar<T>*>(&X) );
      if( itv == _MIPvar.end() )
        throw std::runtime_error("MIPSLV_CPLEX - Error: Querying non-partipating variable");
      return _get_pool( itv->second, k );
    }

  //! @brief Value of DAG variable <a>X</a> in the solution <a>k</a> of the last MIP call
  double get_variable
    ( FFVar const& X, size_t const k )
    const
    {
      auto itp = _POLenv->Vars().find( X.id() );
      if( itp == _POLenv->Vars().end() )
        throw std::runtime_error("MIPSLV_CPLEX - Error: Querying variable not registered in polyhedral image");
      auto itv = _MIPvar.find( itp->second );
      if( itv == _MIPvar.end() )
        throw std::runtime_error("MIPSLV_CPLEX - Error: Querying non-partipating variable");
      return _get_pool( itv->second, k );
    }

  //! @brief Optimal cost value after last MIP call
  double get_objective
    ()
    const
    {
      double v = 0.;
      _check( _CPXlib->getobjval( _CPXenv, _CPXlp, &v ), "objective value" );
      return v;
    }

  //! @brief Optimal cost bound after last MIP call
  double get_objective_bound
    ()
    const
    {
      if( !_is_mip() ) return get_objective();
      double v = 0.;
      _check( _CPXlib->getbestobjval( _CPXenv, _CPXlp, &v ), "objective bound" );
      return v;
    }

  //! @brief Whether the model has integer variables or SOS
  bool is_mip
    ()
    const
    {
      if( _CPXexcpt || !_CPXlp ) return false;
      return _is_mip();
    }

  //! @brief Whether the last MIP call found a feasible solution, e.g. before a time limit
  bool has_solution
    ()
    const
    {
      if( _CPXexcpt || !_CPXlp ) return false;
      int method = 0, type = 0, pfeas = 0, dfeas = 0;
      if( _CPXlib->solninfo( _CPXenv, _CPXlp, &method, &type, &pfeas, &dfeas ) ) return false;
      return type != cpx::NO_SOLN && pfeas;
    }

  //! @brief Status after last MIP call
  STATUS get_status
    ()
    const
    {
      if( _CPXexcpt || !_CPXlp ) return OTHER;
      switch( _CPXlib->getstat( _CPXenv, _CPXlp ) ){
       case cpx::STAT_OPTIMAL:
       case cpx::STAT_OPTIMAL_FACE_UNBOUNDED:
       case cpx::MIP_OPTIMAL:
       case cpx::MIP_OPTIMAL_TOL:
       case cpx::MIP_OPTIMAL_POPULATED:
       case cpx::MIP_OPTIMAL_POPULATED_TOL:
         return OPTIMAL;
       case cpx::STAT_INFEASIBLE:
       case cpx::MIP_INFEASIBLE:
         return INFEASIBLE;
       case cpx::STAT_INForUNBD:
       case cpx::MIP_INForUNBD:
         return INFORUNBND;
       case cpx::STAT_UNBOUNDED:
       case cpx::MIP_UNBOUNDED:
         return UNBOUNDED;
       case cpx::STAT_ABORT_TIME_LIM:
       case cpx::STAT_ABORT_DETTIME_LIM:
       case cpx::MIP_TIME_LIM_FEAS:
       case cpx::MIP_TIME_LIM_INFEAS:
       case cpx::MIP_DETTIME_LIM_FEAS:
       case cpx::MIP_DETTIME_LIM_INFEAS:
         return TIMELIMIT;
       // Stopped or unable to reach the tolerances: sub-optimal if a feasible solution was found
       case cpx::STAT_OPTIMAL_INFEAS:
       case cpx::STAT_NUM_BEST:
       case cpx::STAT_ABORT_IT_LIM:
       case cpx::STAT_ABORT_OBJ_LIM:
       case cpx::STAT_ABORT_USER:
       case cpx::STAT_FEASIBLE:
       case cpx::STAT_FIRSTORDER:
       case cpx::MIP_SOL_LIM:
       case cpx::MIP_NODE_LIM_FEAS:
       case cpx::MIP_FAIL_FEAS:
       case cpx::MIP_MEM_LIM_FEAS:
       case cpx::MIP_ABORT_FEAS:
       case cpx::MIP_OPTIMAL_INFEAS:
       case cpx::MIP_FAIL_FEAS_NO_TREE:
       case cpx::MIP_FEASIBLE:
         return has_solution()? SUBOPTIMAL: OTHER;
       default:
         return OTHER;
      }
    }

  //! @brief Linear program held by the solver, with the multipliers of its rows after the last solve: dual values, or a ray proving infeasibility if <a>ray</a> is true (which needs the option DUALRAY). Quadratic and SOS constraints are left out. Returns false if the multipliers are not available, e.g. after a MIP solve The linear program <a>lp</a> is of the type mc::MIPSLV<T>::t_LP, or any type with the same fields
  template <typename LP>
  bool get_lp
    ( LP& lp, bool const ray )
    const;

  //! @brief Pointer to the CPLEX problem (C callable library), e.g. for calls of the CPLEX library through mc::cpx::library()
  cpx::lp_t* get_model
    ()
    const
    { return _CPXlp; }

  //! @brief Pointer to the CPLEX environment of the problem
  cpx::env_t* get_env
    ()
    const
    { return _CPXenv; }

  //! @brief The CPLEX library in use (null before the first model)
  cpx::Library const* library
    ()
    const
    { return _CPXlib; }

  //! @brief Terminate solve process
  void terminate
    ()
    { _CPXterm = 1; }

protected:

  //! @brief Throw mc::CPXException for the error code <a>err</a> of a call of the CPLEX library, if not zero
  void _check
    ( int const err, char const* what )
    const
    {
      if( !err ) return;
      throw CPXException( _CPXlib->message( _CPXenv, err ) + " (" + what + ")", err );
    }

  //! @brief Whether the problem is mixed-integer
  bool _is_mip
    ()
    const
    {
      int const type = _CPXlib->getprobtype( _CPXenv, _CPXlp );
      return type == cpx::PROB_MILP || type == cpx::PROB_MIQP || type == cpx::PROB_MIQCP;
    }

  //! @brief Value of the variable in column <a>j</a> after the last solve
  double _get_x
    ( int const j )
    const
    {
      double v = 0.;
      _check( _CPXlib->getx( _CPXenv, _CPXlp, &v, j, j ), "variable value" );
      return v;
    }

  //! @brief Value of variable <a>j</a> in the solution <a>k</a>: the incumbent for k = 0, the
  //!        solution k-1 of the solution pool after that
  double _get_pool
    ( int const j, size_t const k )
    const
    {
      if( !k ) return _get_x( j );
      double v = 0.;
      _check( _CPXlib->getsolnpoolx( _CPXenv, _CPXlp, (int)k-1, &v, j, j ), "pool variable value" );
      return v;
    }

  //! @brief Append a variable to the CPLEX problem; its column
  int _new_var
    ( double lb, double ub, char const type, std::string const& name="" )
    {
      lb = std::max( lb, -cpx::INFBOUND );
      ub = std::min( ub,  cpx::INFBOUND );
      double const obj = 0.;
      char* cname = name.empty()? nullptr: const_cast<char*>( name.c_str() );
      // A continuous column is added without a type, which would make the problem mixed-integer
      _check( _CPXlib->newcols( _CPXenv, _CPXlp, 1, &obj, &lb, &ub, type == cpx::CONTINUOUS? nullptr: &type,
                                cname? &cname: nullptr ), "add variable" );
      return _CPXlib->getnumcols( _CPXenv, _CPXlp ) - 1;
    }

  //! @brief Append the linear row sum_k <a>val</a>[k] x[<a>ind</a>[k]] <a>sense</a> <a>rhs</a>, the terms of a
  //!        same variable summed (the C callable library refuses repeated variables); its row
  int _new_lin
    ( unsigned const n, int const* ind, double const* val, char const sense, double const rhs )
    {
      _merge( n, ind, val );
      int const beg = 0;
      _check( _CPXlib->addrows( _CPXenv, _CPXlp, 0, 1, (int)_linind.size(), &rhs, &sense, &beg, _linind.data(),
                                _linval.data(), nullptr, nullptr ), "add constraint" );
      return _CPXnrow++;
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
    ( PolCut<T> const* pCut, char const sense );

  //! @brief Append the objective sum_k <a>cObj</a>[k] x[<a>ind</a>[k]] of sense <a>tObj</a>, in place of the
  //!        current one
  void _set_objective
    ( unsigned const n, int const* ind, double const* cObj, t_OBJ const& tObj );

private:

  //! @brief MIP start: columns and values accumulated until the next solve
  std::vector<int> _startind;
  std::vector<double> _startval;

  //! @brief Branching priorities of the columns
  std::map<int,int> _priority;

  //! @brief Vector of CPLEX variables in linear terms
  std::vector<int> _cutvar;

  //! @brief Vector of variable bounds in linear terms
  std::vector<T> _bndvar;

  //! @brief Vector of coefficients in the linear terms of a row multiplied by a power of two
  std::vector<double> _cutcoef;

  //! @brief Vector of CPLEX variables in quadratic terms
  std::vector<int> _cutqvar1;

  //! @brief Vector of CPLEX variables in quadratic terms
  std::vector<int> _cutqvar2;

  //! @brief Terms of a linear expression passed to CPLEX
  std::vector<int> _linind;
  std::vector<double> _linval;

  //! @brief Private methods to block default compiler methods
  MIPSLV_CPLEX
    (const MIPSLV_CPLEX&);
  MIPSLV_CPLEX& operator=
    (const MIPSLV_CPLEX&);
};

template <typename T>
inline void
MIPSLV_CPLEX<T>::_merge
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
MIPSLV_CPLEX<T>::get_lp
( LP& lp, bool const ray )
const
{
  lp.clear();
  if( _CPXexcpt || !_CPXlp ) return false;
  try{
    cpx::Library const& L = *_CPXlib;
    int const ncol = L.getnumcols( _CPXenv, _CPXlp );
    int const nrow = L.getnumrows( _CPXenv, _CPXlp );
    lp.inf      = cpx::INFBOUND;
    lp.minimize = ( L.getobjsen( _CPXenv, _CPXlp ) == cpx::MIN );
    lp.objcst   = 0.;
    lp.mip      = _is_mip();
    lp.partial  = L.getnumqconstrs( _CPXenv, _CPXlp ) || L.getnumsos( _CPXenv, _CPXlp );
    lp.colobj.resize( ncol ); lp.collb.resize( ncol ); lp.colub.resize( ncol );
    if( ncol ){
      _check( L.getobj( _CPXenv, _CPXlp, lp.colobj.data(), 0, ncol-1 ), "objective" );
      _check( L.getlb(  _CPXenv, _CPXlp, lp.collb.data(),  0, ncol-1 ), "lower bounds" );
      _check( L.getub(  _CPXenv, _CPXlp, lp.colub.data(),  0, ncol-1 ), "upper bounds" );
    }
    lp.row.assign( nrow, {} ); lp.rowlb.resize( nrow ); lp.rowub.resize( nrow );
    if( nrow ){
      // Number of nonzeros: a first call without space returns its opposite as surplus
      int nnz = 0, surplus = 0;
      std::vector<int> beg( nrow );
      L.getrows( _CPXenv, _CPXlp, &nnz, beg.data(), nullptr, nullptr, 0, &surplus, 0, nrow-1 );
      int const space = surplus < 0? -surplus: 0;
      std::vector<int> ind( space );
      std::vector<double> val( space ), rhs( nrow );
      std::vector<char> sense( nrow );
      _check( L.getrows( _CPXenv, _CPXlp, &nnz, beg.data(), ind.data(), val.data(), space, &surplus, 0, nrow-1 ),
              "rows" );
      _check( L.getsense( _CPXenv, _CPXlp, sense.data(), 0, nrow-1 ), "senses" );
      _check( L.getrhs( _CPXenv, _CPXlp, rhs.data(), 0, nrow-1 ), "right-hand sides" );
      for( int i=0; i<nrow; ++i ){
        int const end = ( i+1 < nrow? beg[i+1]: nnz );
        for( int k=beg[i]; k<end; ++k )
          lp.row[i].push_back( { (unsigned)ind[k], val[k] } );
        lp.rowlb[i] = ( sense[i] == 'L'? -cpx::INFBOUND: rhs[i] );
        lp.rowub[i] = ( sense[i] == 'G'?  cpx::INFBOUND: rhs[i] );
      }
    }
    // No multipliers for a MIP
    if( lp.mip ) return false;
    lp.rowmul.resize( nrow );
    if( ray ){
      double proof = 0.;
      _check( L.dualfarkas( _CPXenv, _CPXlp, lp.rowmul.data(), &proof ), "Farkas ray" );
      return true;
    }
    if( nrow ) _check( L.getpi( _CPXenv, _CPXlp, lp.rowmul.data(), 0, nrow-1 ), "dual values" );
    // Values of the variables, if there is a solution
    if( has_solution() ){
      lp.colval.resize( ncol );
      if( ncol ) _check( L.getx( _CPXenv, _CPXlp, lp.colval.data(), 0, ncol-1 ), "variable values" );
    }
    return true;
  }
  catch( CPXException const& ){
    lp.rowmul.clear();
    return false;
  }
}

template <typename T>
inline void
MIPSLV_CPLEX<T>::solve
()
{
  _CPXexcpt = false;

  try{
    _set_options();
    if( _is_mip() ){
      // Branching priorities, and the MIP start accumulated since the last solve
      if( !_priority.empty() ){
        std::vector<int> ind, pri;
        for( auto const& [j,p] : _priority ){ ind.push_back( j ); pri.push_back( p ); }
        _check( _CPXlib->copyorder( _CPXenv, _CPXlp, (int)ind.size(), ind.data(), pri.data(), nullptr ),
                "branching priorities" );
      }
      if( !_startind.empty() && options.LPWARMSTART > 0 ){
        int const beg = 0, effort = cpx::MIPSTART_AUTO;
        _check( _CPXlib->addmipstarts( _CPXenv, _CPXlp, 1, (int)_startind.size(), &beg, _startind.data(),
                                       _startval.data(), &effort, nullptr ), "MIP start" );
      }
    }
    // For LP/QP, warm starting is handled by CPLEX through the basis kept between successive solves,
    // controlled by the advanced start parameter (options.LPWARMSTART)
    _startind.clear();
    _startval.clear();
    if( options.OUTPUTFILE != "" )
      _check( _CPXlib->writeprob( _CPXenv, _CPXlp, options.OUTPUTFILE.c_str(), nullptr ), "write" );
    _CPXterm = 0;
    switch( _CPXlib->getprobtype( _CPXenv, _CPXlp ) ){
      case cpx::PROB_LP:  _check( _CPXlib->lpopt(  _CPXenv, _CPXlp ), "optimize" ); break;
      case cpx::PROB_QP:  _check( _CPXlib->qpopt(  _CPXenv, _CPXlp ), "optimize" ); break;
      case cpx::PROB_QCP: _check( _CPXlib->baropt( _CPXenv, _CPXlp ), "optimize" ); break;
      default:            _check( _CPXlib->mipopt( _CPXenv, _CPXlp ), "optimize" ); break;
    }
  }

  catch( CPXException const& e ){
    std::cout << "CPXException - Error code: " << e.getErrorCode() << std::endl
              << e.getMessage() << std::endl;
    _CPXexcpt = true;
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
MIPSLV_CPLEX<T>::reset
()
{
  if( !_CPXenv ){
    // The library is loaded on the first model: mc::CPXException (error code -1) if there is none
    _CPXlib = &cpx::library();
    int err = 0;
    cpx::env_t* env = _CPXlib->openCPLEX( &err );
    if( !env )
      throw CPXException( "CPLEX " + _CPXlib->release() + " (" + _CPXlib->path + "): cannot open an environment: "
                          + _CPXlib->message( nullptr, err ), err );
    _CPXenv = env;
    _check( _CPXlib->setintparam( _CPXenv, cpx::PARAM_SCRIND, 0 ), "screen output" );
    _check( _CPXlib->setterminate( _CPXenv, &_CPXterm ), "termination flag" );
  }

  if( _CPXlp ) _CPXlib->freeprob( _CPXenv, &_CPXlp );
  _CPXlp = nullptr;
  int err = 0;
  _CPXlp = _CPXlib->createprob( _CPXenv, &err, "canon" );
  if( !_CPXlp ) _check( err? err: -1, "new problem" );
  _MIPvar.clear();
  _CPXnrow = 0;
  _CPXrow.clear();
  _startind.clear();
  _startval.clear();
  _priority.clear();
}

template <typename T>
inline void
MIPSLV_CPLEX<T>::set_cuts
( PolImg<T>* env, bool const reset_, std::set<PolCut<T> const*> const* drop_ )
{
  if( reset_ ) reset();
  _POLenv = env;
#ifdef MC__MIPSLV_DEBUG
  std::cout << *_POLenv;
#endif

  // Add participating auxiliaries into CPLEX model
  for( auto const& paux : _POLenv->Aux() ){
    if( !reset_ && _MIPvar.find( paux ) != _MIPvar.end() ) continue;
    _add_var( paux );
  }

  // Add cuts into CPLEX model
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
inline std::pair<typename MIPSLV_CPLEX<T>::t_MIPVar::iterator,bool>
MIPSLV_CPLEX<T>::_add_var
( PolVar<T> const* pVar_ )
{
  int var = -1;
  PolVar<T> const* pVar = pVar_;
  // Canonicalise a PolVar copy back to the registered entry (see GUROBI version).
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
        var = _new_var( Op<T>::l(pVar->range()), Op<T>::u(pVar->range()), cpx::CONTINUOUS, pVar->name() );
        break;

      case PolVar<T>::VARINT:
      case PolVar<T>::AUXINT:
        if( options.CONTRELAX )
          var = _new_var( Op<T>::l(pVar->range()), Op<T>::u(pVar->range()), cpx::CONTINUOUS, pVar->name() );
        else if( isequal( Op<T>::l(pVar->range()), 0. ) && isequal( Op<T>::u(pVar->range()), 1. ) )
          var = _new_var( 0., 1., cpx::BINARY, pVar->name() );
        else
          var = _new_var( Op<T>::l(pVar->range()), Op<T>::u(pVar->range()), cpx::INTEGER, pVar->name() );
        break;

      default:
        throw std::runtime_error("MIPSLV_CPLEX - Error: Invalid auxiliary variable type");
    }
  }

  catch( CPXException const& e ){
    std::cout << "CPXException - Error code: " << e.getErrorCode() << std::endl
              << e.getMessage() << std::endl;
    std::cout << "name: " << pVar->name() << "  range: " << pVar->range() << std::endl;
    throw;
  }

  return _MIPvar.insert( std::make_pair( pVar, var ) );
}

template <typename T>
inline typename MIPSLV_CPLEX<T>::t_MIPVar::iterator
MIPSLV_CPLEX<T>::_set_var
( PolVar<T> const& pVar, bool const appvar_ )
{
  auto itvar = _MIPvar.find( &pVar );
  if( itvar == _MIPvar.end() && appvar_){
    return _add_var( &pVar ).first;
  }
  else if( itvar == _MIPvar.end() )
    throw std::runtime_error("MIPSLV_CPLEX - Error: Unknown variable");
  return itvar;
}

template <typename T>
inline void
MIPSLV_CPLEX<T>::_set_objective
( unsigned const n, int const* ind, double const* cObj, t_OBJ const& tObj )
{
  // The objective replaces the current one: every other coefficient is zero
  int const ncol = _CPXlib->getnumcols( _CPXenv, _CPXlp );
  std::vector<double> obj( ncol, 0. );
  std::vector<int> col( ncol );
  for( int j=0; j<ncol; ++j ) col[j] = j;
  for( unsigned k=0; k<n; ++k ) obj[ ind[k] ] += cObj[k];
  if( ncol )
    _check( _CPXlib->chgobj( _CPXenv, _CPXlp, ncol, col.data(), obj.data() ), "objective" );
  _check( _CPXlib->chgobjsen( _CPXenv, _CPXlp, tObj == MAX? cpx::MAX: cpx::MIN ), "objective sense" );
}

template <typename T>
inline void
MIPSLV_CPLEX<T>::set_objective
( PolVar<T> const& pObj, t_OBJ const& tObj, bool const appvar_ )
{
  auto jtobj = _set_var( pObj, appvar_ );
  double const one = 1.;
  _set_objective( 1, &jtobj->second, &one, tObj );
}

template <typename T>
inline void
MIPSLV_CPLEX<T>::set_objective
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
MIPSLV_CPLEX<T>::update_objective
( PolVar<T> const& pObj, double const& cObj, bool const appvar_ )
{
  auto jtobj = _set_var( pObj, appvar_ );
  _check( _CPXlib->chgobj( _CPXenv, _CPXlp, 1, &jtobj->second, &cObj ), "objective" );
}

template <typename T>
inline void
MIPSLV_CPLEX<T>::update_objective
( unsigned const nObj, PolVar<T> const* pObj, double const* cObj,
  bool const appvar_ )
{
  for( unsigned k=0; k<nObj; k++ ){
    auto jtobj = _set_var( pObj[k], appvar_ );
    _check( _CPXlib->chgobj( _CPXenv, _CPXlp, 1, &jtobj->second, &cObj[k] ), "objective" );
  }
}

template <typename T>
inline void
MIPSLV_CPLEX<T>::remove_constraint
( typename MIPSLV_CPLEX<T>::t_MIPCtr & ctr )
{
  if( ctr.id < 0 || ctr.id >= (long)_CPXrow.size() || _CPXrow[ctr.id] < 0 )
    throw CPXException( "MIPSLV_CPLEX - Error: Removing a constraint that is not in the model", 0 );
  int const row = _CPXrow[ctr.id];
  _check( _CPXlib->delrows( _CPXenv, _CPXlp, row, row ), "remove constraint" );
  // The rows after the one removed move up by one
  for( auto& r : _CPXrow ) if( r > row ) --r;
  _CPXrow[ctr.id] = -1;
  --_CPXnrow;
  ctr.id = -1;
}

template <typename T>
inline typename MIPSLV_CPLEX<T>::t_MIPCtr &
MIPSLV_CPLEX<T>::update_constraint
( typename MIPSLV_CPLEX<T>::t_MIPCtr & ctr, double const rhs )
{
  if( ctr.id < 0 || ctr.id >= (long)_CPXrow.size() || _CPXrow[ctr.id] < 0 )
    throw CPXException( "MIPSLV_CPLEX - Error: Updating a constraint that is not in the model", 0 );
  int const row = _CPXrow[ctr.id];
  _check( _CPXlib->chgrhs( _CPXenv, _CPXlp, 1, &row, &rhs ), "right-hand side" );
  return ctr;
}

template <typename T>
inline typename MIPSLV_CPLEX<T>::t_MIPCtr
MIPSLV_CPLEX<T>::add_constraint
( PolVar<T> const& pCtr, t_CTR const& tCtr, double const rhs,
  bool const appvar_ )
{
  double const one = 1.;
  return add_constraint( 1, &pCtr, &one, tCtr, rhs, appvar_ );
}

template <typename T>
inline typename MIPSLV_CPLEX<T>::t_MIPCtr
MIPSLV_CPLEX<T>::add_constraint
( unsigned const nCtr, PolVar<T> const* pCtr, double const* cCtr,
  t_CTR const& tCtr, double const rhs, bool const appvar_ )
{
  _cutvar.resize( nCtr );
  for( unsigned k=0; k<nCtr; k++ ){
    auto jtctr = _set_var( pCtr[k], appvar_ );
    _cutvar[k] = jtctr->second;
  }
  char sense = 'E';
  switch( tCtr ){
    case EQ: sense = 'E'; break;
    case LE: sense = 'L'; break;
    case GE: sense = 'G'; break;
  }
  int const row = _new_lin( nCtr, _cutvar.data(), cCtr, sense, rhs );
  t_MIPCtr ctr;
  ctr.id = (long)_CPXrow.size();
  _CPXrow.push_back( row );
  return ctr;
}

template <typename T>
inline void
MIPSLV_CPLEX<T>::_add_ctr
( PolCut<T> const* pCut, char const sense )
{
  if( pCut->nqvar() ){
    // Quadratic constraint: the terms of a same variable, or of a same pair of variables, summed
    _merge( pCut->nvar(), _cutvar.data(), pCut->coef() );
    std::map<std::pair<int,int>,double> quad;
    for( unsigned k=0; k<pCut->nqvar(); k++ )
      quad[ std::minmax( _cutqvar1[k], _cutqvar2[k] ) ] += pCut->qcoef()[k];
    std::vector<int> qrow, qcol;
    std::vector<double> qval;
    for( auto const& [ij,v] : quad ){ qrow.push_back( ij.first ); qcol.push_back( ij.second ); qval.push_back( v ); }
    _check( _CPXlib->addqconstr( _CPXenv, _CPXlp, (int)_linind.size(), (int)qval.size(), pCut->rhs(), (int)sense,
                                 _linind.data(), _linval.data(), qrow.data(), qcol.data(), qval.data(), nullptr ),
            "add quadratic constraint" );
  }
  else{
    // A row whose coefficients are all small is multiplied by a power of two, as for the other
    // solvers, which discard the coefficients under a threshold
    double const* coef = pCut->coef();
    double rhs = pCut->rhs();
    double const scal = BASE_OPT::row_scale( pCut->nvar(), coef, std::fabs( rhs ) );
    if( scal != 1. ){
      _cutcoef.assign( coef, coef + pCut->nvar() );
      for( auto& c : _cutcoef ) c *= scal;
      coef = _cutcoef.data();
      rhs *= scal;
    }
    _new_lin( pCut->nvar(), _cutvar.data(), coef, sense, rhs );
  }
}

template <typename T>
inline void
MIPSLV_CPLEX<T>::_add_cut
( PolCut<T> const* pCut, bool const appvar_ )
{
  // Check valid cut
  if( !pCut->nvar() && !pCut->nqvar() ){
    std::cout << *pCut << std::endl;
    throw std::runtime_error("MIPSLV_CPLEX - Error: Invalid cut with no variable participating");
  }

  // A quadratic equality is nonconvex, which CPLEX does not support (bilinear terms, e.g. as
  // in mc::SQuadOpt, need GUROBI): refused here rather than by CPLEX at solve time
  if( pCut->nqvar() && pCut->type() == PolCut<T>::EQ )
    throw std::runtime_error("MIPSLV_CPLEX - Error: Quadratic equality constraints are nonconvex and not supported by CPLEX. Use GUROBI instead.");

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

  // Add constraint to MIP model
  try{
    switch( pCut->type() ){
      case PolCut<T>::EQ:
        _add_ctr( pCut, 'E' );
        break;

      case PolCut<T>::LE:
        _add_ctr( pCut, 'L' );
        break;

      case PolCut<T>::GE:
        _add_ctr( pCut, 'G' );
        break;

      case PolCut<T>::SOS1:
      case PolCut<T>::SOS2:{
        // A special ordered set is a combinatorial condition, as the integrality of a variable:
        // left out of the continuous relaxation (CONTRELAX)
        if( options.CONTRELAX ) break;
        if( pCut->nqvar() )
          throw std::runtime_error( std::string( "MIPSLV_CPLEX - Error: Invalid " )
                                    + ( pCut->type() == PolCut<T>::SOS1? "SOS1": "SOS2" ) + " cut with quadratic terms");
        char const type = ( pCut->type() == PolCut<T>::SOS1? cpx::TYPE_SOS1: cpx::TYPE_SOS2 );
        int const beg = 0;
        _check( _CPXlib->addsos( _CPXenv, _CPXlp, 1, (int)pCut->nvar(), &type, &beg, _cutvar.data(),
                                 pCut->coef(), nullptr ), "add SOS constraint" );
        break;
      }

      case PolCut<T>::NLIN:
        // CPLEX does not support general nonlinear constraints.
        // All nonlinear cut types from PolImg (IPOW, DPOW, CHEB, PROD,
        // SQR, SQRT, EXP, LOG, COS, SIN, TAN, TANH, FABS, MINF, MAXF,
        // etc.) are unsupported.
        throw std::runtime_error(
          "MIPSLV_CPLEX - Error: Nonlinear constraint (type "
          + std::to_string( (int)pCut->op()->type )
          + ") is not supported by CPLEX. "
          "CPLEX can only solve LP, QP, QCP (convex), and MIP problems.");

      default:
        throw std::runtime_error("MIPSLV_CPLEX - Error: Unknown cut type");
    }
  }

  catch( CPXException const& e ){
    std::cout << "CPXException - Error code: " << e.getErrorCode() << std::endl
              << e.getMessage() << std::endl;
    throw;
  }
}

template <typename T>
inline void
MIPSLV_CPLEX<T>::_set_options
()
{
  // Output: on the screen, or in the log file, if DISPLEVEL is positive
  std::string const log = ( options.DISPLEVEL > 0? options.LOGFILE: std::string() );
  if( log != _CPXlog ){
    _check( _CPXlib->setlogfilename( _CPXenv, log.empty()? nullptr: log.c_str(), log.empty()? nullptr: "a" ),
            "log file" );
    _CPXlog = log;
  }
  _check( _CPXlib->setintparam( _CPXenv, cpx::PARAM_SCRIND, options.DISPLEVEL > 0 && options.LOGFILE.empty() ),
          "screen output" );

  // Display level for simplex and MIP logs
  _check( _CPXlib->setintparam( _CPXenv, cpx::PARAM_SIMDISPLAY,
                                options.DISPLEVEL > 1 ? 2 : (options.DISPLEVEL > 0 ? 1 : 0) ), "simplex display" );
  _check( _CPXlib->setintparam( _CPXenv, cpx::PARAM_MIPDISPLAY, options.DISPLEVEL > 0 ? 2 : 0 ), "MIP display" );

  // CPLEX options
  auto setint = [&]( int const param, int const val, char const* name ){
    _check( _CPXlib->setintparam( _CPXenv, param, val ), name );
  };
  auto setdbl = [&]( int const param, double const val, char const* name ){
    _check( _CPXlib->setdblparam( _CPXenv, param, val ), name );
  };
  setint( cpx::PARAM_ADVIND,            options.LPWARMSTART,                              "LPWARMSTART" );
  setdbl( cpx::PARAM_EPRHS,             options.FEASTOL,                                  "FEASTOL" );
  setdbl( cpx::PARAM_EPOPT,             options.OPTIMTOL,                                 "OPTIMTOL" );
  setdbl( cpx::PARAM_EPINT,             options.INTFEASTOL,                               "INTFEASTOL" );
  setdbl( cpx::PARAM_EPGAP,             options.MIPRELGAP,                                "MIPRELGAP" );
  setdbl( cpx::PARAM_EPAGAP,            options.MIPABSGAP,                                "MIPABSGAP" );
  setdbl( cpx::PARAM_TILIM,             options.TIMELIMIT > 0 ? options.TIMELIMIT : 1e+75, "TIMELIMIT" );
  setint( cpx::PARAM_LPMETHOD,          options.ALGO,                                     "ALGO" );
  setint( cpx::PARAM_PREIND,            options.PRESOLVE ? 1 : 0,                         "PRESOLVE" );
  setint( cpx::PARAM_REDUCE,            options.DUALRAY ? 1 : 3,                          "DUALRAY" ); // primal reductions only for a ray
  setint( cpx::PARAM_NUMERICALEMPHASIS, options.NUMERICFOCUS ? 1 : 0,                     "NUMERICFOCUS" );
  setint( cpx::PARAM_MIPEMPHASIS,       options.MIPFOCUS,                                 "MIPFOCUS" );
  setint( cpx::PARAM_THREADS,           (int)options.THREADS,                             "THREADS" );
}

template <typename T>
inline void
MIPSLV_CPLEX<T>::Options::display
( std::ostream&out )
const
{
  // Display MIP options
  out << std::left << std::scientific << std::setprecision(1)
      << std::setw(20) << "  ALGO"              << ALGO                          << std::endl
      << std::setw(20) << "  PRESOLVE"          << PRESOLVE                      << std::endl
      << std::setw(20) << "  LPWARMSTART"       << LPWARMSTART                   << std::endl
      << std::setw(20) << "  FEASTOL"           << FEASTOL                       << std::endl
      << std::setw(20) << "  INTFEASTOL"        << INTFEASTOL                    << std::endl
      << std::setw(20) << "  OPTIMTOL"          << OPTIMTOL                      << std::endl
      << std::setw(20) << "  MIPRELGAP"         << MIPRELGAP                     << std::endl
      << std::setw(20) << "  MIPABSGAP"         << MIPABSGAP                     << std::endl
      << std::setw(20) << "  NUMERICFOCUS" << NUMERICFOCUS             << std::endl
      << std::setw(20) << "  MIPFOCUS"       << MIPFOCUS                   << std::endl
      << std::setw(20) << "  THREADS"           << THREADS                       << std::endl
      << std::setw(20) << "  POOLSIZE"          << POOLSIZE                      << std::endl
      << std::setw(20) << "  TIMELIMIT"         << (TIMELIMIT>0?TIMELIMIT:0.)    << std::endl
      << std::setw(20) << "  DISPLEVEL"         << (DISPLEVEL>0?1:0)             << std::endl
      << std::setw(20) << "  OUTPUTFILE"        << OUTPUTFILE                    << std::endl;
}

} // end namespace mc

#endif
