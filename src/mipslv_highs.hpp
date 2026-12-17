// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

#ifndef CANON__MIPSLV_HIGHS_HPP
#define CANON__MIPSLV_HIGHS_HPP

#include <type_traits>
#include <stdexcept>
#include <cassert>
#include <algorithm>
#include <sstream>
#include <iomanip>
#include <iostream>
#include <vector>
#include <cmath>
#include <set>

#include "base_opt.hpp"
#include "polimage.hpp"
#include "Highs.h"

#undef CANON__MIPSLV_DEBUG
#undef CANON__MIPSLV_TRACE

namespace mc
{

//! @brief Number of threads last asked of HiGHS by mc::MIPSLV_HIGHS in the calling thread, over all
//!        its instantiations (-1: none yet); see MIPSLV_HIGHS::_set_options
inline long& MIPSLV_HIGHS_threads
()
{
  static thread_local long nthreads = -1;
  return nthreads;
}

//! @brief C++ class for solution of mixed-integer programs using HiGHS
////////////////////////////////////////////////////////////////////////
//! mc::MIPSLV_HIGHS is a C++ class to enable the construction and
//! solution of mixed-integer programs (MILP, MIQP) using the C++ API
//! of the open-source solver HiGHS. Note that HiGHS does not support
//! quadratic constraints or general nonlinear constraints; an
//! exception is thrown if such terms are passed by PolImg.
////////////////////////////////////////////////////////////////////////
template< typename T>
class MIPSLV_HIGHS
: public virtual BASE_OPT
{
public:
  // Typedef's -- variables are column indices, constraints are row indices
  typedef std::map< const PolVar<T>*, HighsInt, lt_PolVar<T> > t_MIPVar;
  typedef HighsInt t_MIPCtr;

protected:

  //! @brief HiGHS solver instance
  Highs* _HGSmodel;

  //! @brief map of variables in MIP model vs DAG
  t_MIPVar _MIPvar;

  //! @brief whether HiGHS has thrown an exception
  bool _HGSexcpt;

  //! @brief Polyhedral image environment
  PolImg<T>* _POLenv;

  //! @brief Whether model contains integer/binary variables
  bool _isMIP;

  //! @brief Accumulated MIP start column indices
  std::vector<HighsInt> _startCols;

  //! @brief Accumulated MIP start values
  std::vector<double> _startVals;

public:

  //! @brief Constructor
  MIPSLV_HIGHS
    ()
    : _HGSmodel( nullptr ),
      _HGSexcpt( false ),
      _POLenv( nullptr ),
      _isMIP( false )
    {}

  //! @brief Destructor
  virtual ~MIPSLV_HIGHS()
    {
      delete _HGSmodel;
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
        ALGO             = 0;      // 0=simplex, 1=ipm
        PRESOLVE         = true;
        LPWARMSTART      = true;
        CONTRELAX        = false;
        FEASTOL          = 1e-6;
        INTFEASTOL       = 1e-5;
        OPTIMTOL         = 1e-6;
        MIPRELGAP        = 1e-4;
        MIPABSGAP        = 1e-10;
        TIMELIMIT        = 6e2;
        THREADS          = 0;
        POOLSIZE         = 1;
        DISPLEVEL        = 1;
        DUALRAY          = false;
        OUTPUTFILE.clear();
      }
    //! @brief Interval type of the solver class
    typedef T t_Interval;

    //! @brief Assignment operator
    Options& operator= ( Options const& options )
      { return _set( options ); }

    //! @brief Constructor from the options of mc::MIPSLV_HIGHS with another interval type
    template <typename OPT, typename = std::enable_if_t<
      !std::is_same_v<OPT,Options> && std::is_same_v<OPT,typename MIPSLV_HIGHS<typename OPT::t_Interval>::Options> >>
    Options ( OPT const& options )
      { _set( options ); }

    //! @brief Assignment of the options of mc::MIPSLV_HIGHS with another interval type
    template <typename OPT, typename = std::enable_if_t<
      !std::is_same_v<OPT,Options> && std::is_same_v<OPT,typename MIPSLV_HIGHS<typename OPT::t_Interval>::Options> >>
    Options& operator= ( OPT const& options )
      { return _set( options ); }

    //! @brief Copy constructor
    Options ( Options const& options )
      { _set( options ); }

  private:
    //! @brief Set the options to those of mc::MIPSLV_HIGHS with any interval type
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
        TIMELIMIT         = options.TIMELIMIT;
        THREADS           = options.THREADS;
        POOLSIZE          = options.POOLSIZE;
        DISPLEVEL         = options.DISPLEVEL;
        DUALRAY           = options.DUALRAY;
        OUTPUTFILE        = options.OUTPUTFILE;
        return *this ;
      }

  public:
    //! @brief Algorithm used for the LP solve. 0=simplex (default), 1=interior point method (IPM).
    int ALGO;
    //! @brief Controls whether presolve is applied. Default is true (enabled).
    bool PRESOLVE;
    //! @brief Controls whether warm start information is used. Default is true (enabled).
    bool LPWARMSTART;
    //! @brief Determines whether to relax binary/integer variables as continuous variables during solve, and to leave out the SOS constraints.
    bool CONTRELAX;
    //! @brief Primal feasibility tolerance.
    double FEASTOL;
    //! @brief Integer feasibility tolerance.
    double INTFEASTOL;
    //! @brief Dual feasibility (optimality) tolerance.
    double OPTIMTOL;
    //! @brief The MIP solver will terminate when the relative gap is less than this tolerance.
    double MIPRELGAP;
    //! @brief The MIP solver will terminate when the absolute gap is less than this tolerance.
    double MIPABSGAP;
    //! @brief Limits the total time expended (in seconds). Optimization returns with a TIMELIMIT status if the limit is exceeded.
    double TIMELIMIT;
    //! @brief Limits the number of threads used by the solver. The default value of 0 lets HiGHS decide.
    unsigned THREADS;
    //! @brief Largest number of solutions returned by get_variable, see mc::MIPSLV::Options::POOLSIZE: the improving solutions of the branch and bound, kept with the HiGHS option mip_improving_solution_save where POOLSIZE is above 1.
    unsigned POOLSIZE;
    //! @brief Enables or disables solver output. The default value of 1 shows the solver iterations and results.
    int DISPLEVEL;
    //! @brief Whether a ray proving infeasibility is wanted from an infeasible LP, see mc::MIPSLV::Options::SAFEBND. No effect in HiGHS, which returns one whenever its simplex solver finds the LP infeasible.
    bool DUALRAY;
    //! @brief The name of the file to be written before solving the model. Valid suffixes are .mps or .lp for writing the model.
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
        auto itv = _set_var( X, appvar_ );
        if( itv == _MIPvar.end() ) return false;
        if( pval ){
          _startCols.push_back( itv->second );
          _startVals.push_back( *pval );
        }
        // HiGHS does not support per-variable branch priorities
        (void)priority;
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
        throw std::runtime_error("MIPSLV_HIGHS - Error: Querying non-partipating variable");
      return _HGSmodel->getSolution().col_value[itv->second];
    }

  //! @brief Value of DAG variable <a>X</a> after last MIP call
  double get_variable
    ( FFVar const& X )
    const
    {
      auto itp = _POLenv->Vars().find( X.id() );
      if( itp == _POLenv->Vars().end() )
        throw std::runtime_error("MIPSLV_HIGHS - Error: Querying variable not registered in polyhedral image");
      auto itv = _MIPvar.find( itp->second );
      if( itv == _MIPvar.end() )
        throw std::runtime_error("MIPSLV_HIGHS - Error: Querying non-partipating variable");
      return _HGSmodel->getSolution().col_value[itv->second];
    }

  //! @brief Number of solutions of the last MIP call that get_variable returns: the solution, and
  //!        the improving solutions found before it (at most options.POOLSIZE in all)
  size_t solution_count
    ()
    const
    {
      if( !has_solution() ) return 0;
      size_t const n = _HGSmodel->getSavedMipSolutions().size();
      return std::min<size_t>( std::max<size_t>( n, 1 ), std::max( 1u, options.POOLSIZE ) );
    }

  //! @brief Value of PolImg variable <a>X</a> in the solution <a>k</a> of the last MIP call: the
  //!        solution for k = 0, the improving solutions found before it, the latest first, after
  //!        that
  double get_variable
    ( PolVar<T> const& X, size_t const k )
    const
    {
      auto itv = _MIPvar.find( const_cast<PolVar<T>*>(&X) );
      if( itv == _MIPvar.end() )
        throw std::runtime_error("MIPSLV_HIGHS - Error: Querying non-partipating variable");
      return _get_pool( itv->second, k );
    }

  //! @brief Value of DAG variable <a>X</a> in the solution <a>k</a> of the last MIP call
  double get_variable
    ( FFVar const& X, size_t const k )
    const
    {
      auto itp = _POLenv->Vars().find( X.id() );
      if( itp == _POLenv->Vars().end() )
        throw std::runtime_error("MIPSLV_HIGHS - Error: Querying variable not registered in polyhedral image");
      auto itv = _MIPvar.find( itp->second );
      if( itv == _MIPvar.end() )
        throw std::runtime_error("MIPSLV_HIGHS - Error: Querying non-partipating variable");
      return _get_pool( itv->second, k );
    }

  //! @brief Optimal cost value after last MIP call
  double get_objective
    ()
    const
    {
      double objval = 0.;
      _HGSmodel->getInfoValue( "objective_function_value", objval );
      return objval;
    }

  //! @brief Optimal cost bound after last MIP call
  double get_objective_bound
    ()
    const
    {
      if( _isMIP ){
        double bound = 0.;
        _HGSmodel->getInfoValue( "mip_dual_bound", bound );
        return bound;
      }
      return get_objective();
    }

  //! @brief Whether the model has integer variables
  bool is_mip
    ()
    const
    { return _isMIP; }

  //! @brief Whether the last MIP call found a feasible solution, e.g. before a time limit
  bool has_solution
    ()
    const
    {
      if( _HGSexcpt || !_HGSmodel ) return false;
      return _HGSmodel->getInfo().primal_solution_status == kSolutionStatusFeasible;
    }

  //! @brief Status after last MIP call
  STATUS get_status
    ()
    const
    {
      if( _HGSexcpt ) return OTHER;
      HighsModelStatus stat = _HGSmodel->getModelStatus();
      switch( stat ){
       case HighsModelStatus::kOptimal:                return OPTIMAL;
       case HighsModelStatus::kObjectiveBound:
       case HighsModelStatus::kSolutionLimit:          return SUBOPTIMAL;
       case HighsModelStatus::kInfeasible:             return INFEASIBLE;
       case HighsModelStatus::kUnbounded:              return UNBOUNDED;
       case HighsModelStatus::kUnboundedOrInfeasible:  return INFORUNBND;
       case HighsModelStatus::kTimeLimit:              return TIMELIMIT;
       default:                                        return OTHER;
      }
    }

  //! @brief Linear program held by the solver, with the multipliers of its rows after the last solve: dual values, or a ray proving infeasibility if <a>ray</a> is true. Returns false if the multipliers are not available, e.g. after a MIP solve The linear program <a>lp</a> is of the type mc::MIPSLV<T>::t_LP, or any type with the same fields
  template <typename LP>
  bool get_lp
    ( LP& lp, bool const ray )
    const
    {
      lp.clear();
      if( _HGSexcpt || !_HGSmodel ) return false;
      HighsLp const& hlp = _HGSmodel->getLp();
      size_t const ncol = hlp.num_col_, nrow = hlp.num_row_;
      lp.minimize = ( hlp.sense_ == ObjSense::kMinimize );
      lp.objcst   = hlp.offset_;
      lp.colobj   = hlp.col_cost_;
      lp.collb    = hlp.col_lower_;
      lp.colub    = hlp.col_upper_;
      lp.rowlb    = hlp.row_lower_;
      lp.rowub    = hlp.row_upper_;
      lp.mip      = _isMIP;
      lp.row.assign( nrow, {} );
      HighsSparseMatrix const& mat = hlp.a_matrix_;
      if( mat.isColwise() ){
        for( size_t j=0; j<ncol; ++j )
          for( HighsInt k=mat.start_[j]; k<mat.start_[j+1]; ++k )
            lp.row[mat.index_[k]].push_back( { j, mat.value_[k] } );
      }
      else{
        for( size_t i=0; i<nrow; ++i )
          for( HighsInt k=mat.start_[i]; k<mat.start_[i+1]; ++k )
            lp.row[i].push_back( { mat.index_[k], mat.value_[k] } );
      }
      if( _isMIP ) return false;
      if( ray ){
        bool hasray = false;
        lp.rowmul.assign( nrow, 0. );
        if( _HGSmodel->getDualRay( hasray, lp.rowmul.data() ) != HighsStatus::kOk || !hasray ){
          lp.rowmul.clear();
          return false;
        }
        return true;
      }
      HighsSolution const& sol = _HGSmodel->getSolution();
      if( !sol.dual_valid || sol.row_dual.size() != nrow ) return false;
      lp.rowmul = sol.row_dual;
      if( sol.value_valid && sol.col_value.size() == ncol ) lp.colval = sol.col_value;
      return true;
    }

  //! @brief Pointer to HiGHS solver
  Highs const* get_solver
    ()
    const
    { return _HGSmodel; }

  //! @brief Pointer to HiGHS model (same as solver in HiGHS)
  Highs const* get_model
    ()
    const
    { return _HGSmodel; }

  //! @brief Terminate solve process
  void terminate
    ()
    {
      // HiGHS has no external abort mechanism; force stop via zero time limit
      if( _HGSmodel )
        _HGSmodel->setOptionValue( "time_limit", 0.0 );
    }

protected:

  //! @brief Set options of MIP solver
  void _set_options
    ();

  //! @brief Value of column <a>j</a> in the solution <a>k</a> (see get_variable): the improving
  //!        solutions are saved in the order found, the solution itself last
  double _get_pool
    ( HighsInt const j, size_t const k )
    const
    {
      auto const& saved = _HGSmodel->getSavedMipSolutions();
      if( !k || k >= saved.size() ) return _HGSmodel->getSolution().col_value[j];
      return saved[saved.size()-1-k].col_value[j];
    }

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
  HighsInt _add_ctr
    ( PolCut<T> const* pCut, double lo, double up );

private:

  //! @brief Vector of HiGHS column indices in linear terms
  std::vector<HighsInt> _cutvar;

  //! @brief Vector of variable bounds in linear terms
  std::vector<T> _bndvar;

  //! @brief Vector of coefficients in the linear terms of a row multiplied by a power of two
  std::vector<double> _cutcoef;

  //! @brief Column indices and coefficients of a row without its terms under small_matrix_value
  std::vector<HighsInt> _rowvar;
  std::vector<double>   _rowcoef;

  //! @brief Private methods to block default compiler methods
  MIPSLV_HIGHS
    (const MIPSLV_HIGHS&);
  MIPSLV_HIGHS& operator=
    (const MIPSLV_HIGHS&);
};

template <typename T>
inline void
MIPSLV_HIGHS<T>::solve
()
{
  _HGSexcpt = false;

  try{
    _set_options();

    // Flush accumulated start values as a single warm start
    if( !_startCols.empty() ){
      if( options.LPWARMSTART ){
        HighsSolution sol;
        sol.col_value.resize( _HGSmodel->getNumCol(), 0.0 );
        for( size_t k=0; k<_startCols.size(); ++k )
          sol.col_value[_startCols[k]] = _startVals[k];
        _HGSmodel->setSolution( sol );
      }
      _startCols.clear();
      _startVals.clear();
    }

    if( options.OUTPUTFILE != "" )
      _HGSmodel->writeModel( options.OUTPUTFILE );

    _HGSmodel->run();
  }

  catch( std::exception const& e ){
    std::cout << "HiGHS exception: " << e.what() << std::endl;
    _HGSexcpt = true;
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
MIPSLV_HIGHS<T>::reset
()
{
  delete _HGSmodel;
  _HGSmodel = new Highs();
  // Silence output immediately; _set_options will restore if needed
  _HGSmodel->setOptionValue( "output_flag", false );
  _MIPvar.clear();
  _isMIP = false;
  _startCols.clear();
  _startVals.clear();
}

template <typename T>
inline void
MIPSLV_HIGHS<T>::set_cuts
( PolImg<T>* env, bool const reset_, std::set<PolCut<T> const*> const* drop_ )
{
  if( reset_ ) reset();
  _POLenv = env;
#ifdef CANON__MIPSLV_DEBUG
  std::cout << *_POLenv;
#endif

  // Add participating auxiliaries into HiGHS model
  for( auto const& paux : _POLenv->Aux() ){
    if( !reset_ && _MIPvar.find( paux ) != _MIPvar.end() ) continue;
    _add_var( paux );
  }

  // Add cuts into HiGHS model
  for( auto const& pcut : _POLenv->Cuts() ){
    // cuts that the caller leaves out: a coefficient or right-hand side that is not finite
    if( drop_ && drop_->count( pcut ) ) continue;
#ifdef CANON__MIPSLV_DEBUG
    std::cout << *pcut << std::endl;
#endif
    _add_cut( pcut, true );
  }
}

template <typename T>
inline std::pair<typename MIPSLV_HIGHS<T>::t_MIPVar::iterator,bool>
MIPSLV_HIGHS<T>::_add_var
( PolVar<T> const* pVar_ )
{
  PolVar<T> const* pVar = pVar_;
  // Canonicalise a PolVar copy back to the registered entry.
  if( pVar_->id().first == PolVar<T>::VARCONT
   || pVar_->id().first == PolVar<T>::VARINT ){
    auto itvar = _POLenv->Vars().find( pVar_->var().id() );
    if( itvar != _POLenv->Vars().end() ) pVar = itvar->second;
  }

  double lo = Op<T>::l(pVar->range());
  double up = Op<T>::u(pVar->range());
  HighsInt col = _HGSmodel->getNumCol();

  // Add column with zero objective coefficient and no matrix entries
  _HGSmodel->addCol( 0., lo, up, 0, nullptr, nullptr );
  _HGSmodel->passColName( col, pVar->name() );  // as Gurobi/CPLEX: named columns in OUTPUTFILE

  switch( pVar->id().first ){
    case PolVar<T>::VARCONT:
    case PolVar<T>::AUXCONT:
    case PolVar<T>::AUXCST:
      // Continuous by default, nothing to do
      break;

    case PolVar<T>::VARINT:
    case PolVar<T>::AUXINT:
      if( !options.CONTRELAX ){
        // Binary and general integer alike: HiGHS has no separate binary type,
        // a binary is an integer column with bounds [0,1]
        _HGSmodel->changeColIntegrality( col, HighsVarType::kInteger );
        _isMIP = true;
      }
      break;

    default:
      throw std::runtime_error("MIPSLV_HIGHS - Error: Invalid auxiliary variable type");
  }

  return _MIPvar.insert( std::make_pair( pVar, col ) );
}

template <typename T>
inline typename MIPSLV_HIGHS<T>::t_MIPVar::iterator
MIPSLV_HIGHS<T>::_set_var
( PolVar<T> const& pVar, bool const appvar_ )
{
  auto itvar = _MIPvar.find( &pVar );
  if( itvar == _MIPvar.end() && appvar_ ){
    return _add_var( &pVar ).first;
  }
  else if( itvar == _MIPvar.end() )
    throw std::runtime_error("MIPSLV_HIGHS - Error: Unknown variable");
  return itvar;
}

template <typename T>
inline void
MIPSLV_HIGHS<T>::set_objective
( PolVar<T> const& pObj, t_OBJ const& tObj, bool const appvar_ )
{
  // Clear all costs first
  for( HighsInt i=0; i<_HGSmodel->getNumCol(); ++i )
    _HGSmodel->changeColCost( i, 0. );

  auto jtobj = _set_var( pObj, appvar_ );
  _HGSmodel->changeColCost( jtobj->second, 1. );

  switch( tObj ){
    case MIN: _HGSmodel->changeObjectiveSense( ObjSense::kMinimize ); break;
    case MAX: _HGSmodel->changeObjectiveSense( ObjSense::kMaximize ); break;
  }
}

template <typename T>
inline void
MIPSLV_HIGHS<T>::set_objective
( unsigned const nObj, PolVar<T> const* pObj, double const* cObj,
  t_OBJ const& tObj, bool const appvar_ )
{
  // Clear all costs first
  for( HighsInt i=0; i<_HGSmodel->getNumCol(); ++i )
    _HGSmodel->changeColCost( i, 0. );

  for( unsigned k=0; k<nObj; k++ ){
    auto itvar = _set_var( pObj[k], appvar_ );
    _HGSmodel->changeColCost( itvar->second, cObj[k] );
  }

  switch( tObj ){
    case MIN: _HGSmodel->changeObjectiveSense( ObjSense::kMinimize ); break;
    case MAX: _HGSmodel->changeObjectiveSense( ObjSense::kMaximize ); break;
  }
}

template <typename T>
inline void
MIPSLV_HIGHS<T>::update_objective
( PolVar<T> const& pObj, double const& cObj, bool const appvar_ )
{
  auto jtobj = _set_var( pObj, appvar_ );
  _HGSmodel->changeColCost( jtobj->second, cObj );
}

template <typename T>
inline void
MIPSLV_HIGHS<T>::update_objective
( unsigned const nObj, PolVar<T> const* pObj, double const* cObj,
  bool const appvar_ )
{
  for( unsigned k=0; k<nObj; k++ ){
    auto jtobj = _set_var( pObj[k], appvar_ );
    _HGSmodel->changeColCost( jtobj->second, cObj[k] );
  }
}

template <typename T>
inline void
MIPSLV_HIGHS<T>::remove_constraint
( typename MIPSLV_HIGHS<T>::t_MIPCtr & ctr )
{
  // Relax bounds to make the constraint redundant rather than
  // deleting it, which would shift all subsequent row indices.
  if( ctr >= 0 )
    _HGSmodel->changeRowBounds( ctr, -kHighsInf, kHighsInf );
  ctr = -1;
}

template <typename T>
inline typename MIPSLV_HIGHS<T>::t_MIPCtr &
MIPSLV_HIGHS<T>::update_constraint
( typename MIPSLV_HIGHS<T>::t_MIPCtr & ctr, double const rhs )
{
  if( ctr < 0 ) return ctr;

  // Query current bounds to determine the constraint type
  double lo = _HGSmodel->getLp().row_lower_[ctr];
  double up = _HGSmodel->getLp().row_upper_[ctr];

  if( std::fabs( lo - up ) < 1e-15 ){
    // Equality constraint
    _HGSmodel->changeRowBounds( ctr, rhs, rhs );
  }
  else if( up < kHighsInf/2. ){
    // LE constraint: lhs <= rhs
    _HGSmodel->changeRowBounds( ctr, lo, rhs );
  }
  else{
    // GE constraint: lhs >= rhs
    _HGSmodel->changeRowBounds( ctr, rhs, up );
  }
  return ctr;
}

template <typename T>
inline typename MIPSLV_HIGHS<T>::t_MIPCtr
MIPSLV_HIGHS<T>::add_constraint
( PolVar<T> const& pCtr, t_CTR const& tCtr, double const rhs,
  bool const appvar_ )
{
  auto jtctr = _set_var( pCtr, appvar_ );
  HighsInt idx[1] = { jtctr->second };
  double val[1]   = { 1. };
  HighsInt row = _HGSmodel->getNumRow();
  switch( tCtr ){
    case EQ: _HGSmodel->addRow( rhs,       rhs,       1, idx, val ); break;
    case LE: _HGSmodel->addRow( -kHighsInf, rhs,       1, idx, val ); break;
    case GE: _HGSmodel->addRow( rhs,       kHighsInf,  1, idx, val ); break;
  }
  return row;
}

template <typename T>
inline typename MIPSLV_HIGHS<T>::t_MIPCtr
MIPSLV_HIGHS<T>::add_constraint
( unsigned const nCtr, PolVar<T> const* pCtr, double const* cCtr,
  t_CTR const& tCtr, double const rhs, bool const appvar_ )
{
  std::vector<HighsInt> idx( nCtr );
  for( unsigned k=0; k<nCtr; k++ ){
    auto jtctr = _set_var( pCtr[k], appvar_ );
    idx[k] = jtctr->second;
  }
  HighsInt row = _HGSmodel->getNumRow();
  switch( tCtr ){
    case EQ: _HGSmodel->addRow( rhs,       rhs,       nCtr, idx.data(), cCtr ); break;
    case LE: _HGSmodel->addRow( -kHighsInf, rhs,       nCtr, idx.data(), cCtr ); break;
    case GE: _HGSmodel->addRow( rhs,       kHighsInf,  nCtr, idx.data(), cCtr ); break;
  }
  return row;
}

template <typename T>
inline typename MIPSLV_HIGHS<T>::t_MIPCtr
MIPSLV_HIGHS<T>::dummy_constraint
()
{
  return -1;
}

template <typename T>
inline HighsInt
MIPSLV_HIGHS<T>::_add_ctr
( PolCut<T> const* pCut, double lo, double up )
{
  if( pCut->nqvar() )
    throw std::runtime_error(
      "MIPSLV_HIGHS - Error: Quadratic constraints are not supported by HiGHS. "
      "HiGHS can only solve LP and MILP problems.");

  // A row whose coefficients are all small is multiplied by a power of two: HiGHS discards the
  // coefficients under 1e-9
  double const* coef = pCut->coef();
  double const scal = BASE_OPT::row_scale( pCut->nvar(), coef,
    std::max( lo > -kHighsInf? std::fabs( lo ): 0., up < kHighsInf? std::fabs( up ): 0. ) );
  if( scal != 1. ){
    _cutcoef.assign( coef, coef + pCut->nvar() );
    for( auto& c : _cutcoef ) c *= scal;
    coef = _cutcoef.data();
    if( lo > -kHighsInf ) lo *= scal;
    if( up <  kHighsInf ) up *= scal;
  }

  // HiGHS discards a coefficient at or under its small_matrix_value (1e-9) also where other
  // coefficients of the row are large: such a term is moved into the bounds of the row instead
  HighsInt nrow = (HighsInt)pCut->nvar();
  HighsInt const* var = _cutvar.data();
  double small = 1e-9, infbnd = 1e20;
  _HGSmodel->getOptionValue( "small_matrix_value", small );
  _HGSmodel->getOptionValue( "infinite_bound", infbnd );
  auto range = [&]( unsigned const k ){ return std::make_pair( Op<T>::l( _bndvar[k] ), Op<T>::u( _bndvar[k] ) ); };
  if( BASE_OPT::move_small_terms( pCut->nvar(), _cutvar.data(), coef, range, small, true, lo, up, infbnd,
                                  _rowvar, _rowcoef ) ){
    if( lo <= -infbnd ) lo = -kHighsInf;
    if( up >=  infbnd ) up =  kHighsInf;
    nrow = (HighsInt)_rowvar.size();
    var  = _rowvar.data();
    coef = _rowcoef.data();
  }

  HighsInt row = _HGSmodel->getNumRow();
  _HGSmodel->addRow( lo, up, nrow, var, coef );
  return row;
}

template <typename T>
inline void
MIPSLV_HIGHS<T>::_add_cut
( PolCut<T> const* pCut, bool const appvar_ )
{
  // Check valid cut
  if( !pCut->nvar() && !pCut->nqvar() ){
    std::cout << *pCut << std::endl;
    throw std::runtime_error("MIPSLV_HIGHS - Error: Invalid cut with no variable participating");
  }

  // Form vector of column indices for linear terms
  _cutvar.resize( pCut->nvar() );
  _bndvar.resize( pCut->nvar() );
  for( unsigned k=0; k<pCut->nvar(); k++ ){
    auto itvar = _set_var( pCut->var()[k], appvar_ );
    _cutvar[k] = itvar->second;
    _bndvar[k] = itvar->first->range();
  }

  // Add constraint to MIP model
  switch( pCut->type() ){
    case PolCut<T>::EQ:
      _add_ctr( pCut, pCut->rhs(), pCut->rhs() );
      break;

    case PolCut<T>::LE:
      _add_ctr( pCut, -kHighsInf, pCut->rhs() );
      break;

    case PolCut<T>::GE:
      _add_ctr( pCut, pCut->rhs(), kHighsInf );
      break;

    case PolCut<T>::SOS1:
    case PolCut<T>::SOS2:
      // A special ordered set is left out of the continuous relaxation (CONTRELAX), as the
      // integrality of a variable is. HiGHS has no special ordered sets otherwise. PolImg emits
      // SOS2 cuts only for BREAKPOINT_TYPE = SOS2; its default, BIN, reformulates with binaries.
      if( options.CONTRELAX ) break;
      throw std::runtime_error(
        "MIPSLV_HIGHS - Error: SOS constraints are not supported by HiGHS. "
        "Set PolImg options.BREAKPOINT_TYPE to BIN.");

    case PolCut<T>::NLIN:
      throw std::runtime_error(
        "MIPSLV_HIGHS - Error: Nonlinear constraint (type "
        + std::to_string( (int)pCut->op()->type )
        + ") is not supported by HiGHS. "
        "HiGHS can only solve LP and MILP problems.");

    default:
      throw std::runtime_error("MIPSLV_HIGHS - Error: Unknown cut type");
  }
}

template <typename T>
inline void
MIPSLV_HIGHS<T>::_set_options
()
{
  // Configure output first
  _HGSmodel->setOptionValue( "output_flag", options.DISPLEVEL > 0 );

  // Solver selection: the MIP solver only accepts "choose" (anything else is
  // warned about and overridden); ALGO picks the LP solver otherwise
  _HGSmodel->setOptionValue( "solver",
    _isMIP ? "choose" : ( options.ALGO == 1 ? "ipm" : "simplex" ) );

  // Presolve
  _HGSmodel->setOptionValue( "presolve", options.PRESOLVE ? "on" : "off" );

  // Tolerances
  _HGSmodel->setOptionValue( "primal_feasibility_tolerance", options.FEASTOL );
  _HGSmodel->setOptionValue( "dual_feasibility_tolerance",   options.OPTIMTOL );
  _HGSmodel->setOptionValue( "mip_feasibility_tolerance",    options.INTFEASTOL );
  _HGSmodel->setOptionValue( "mip_rel_gap",                  options.MIPRELGAP );
  _HGSmodel->setOptionValue( "mip_abs_gap",                  options.MIPABSGAP );

  // Time limit
  _HGSmodel->setOptionValue( "time_limit",
                              options.TIMELIMIT > 0 ? options.TIMELIMIT : 1e+20 );

  // Threads: HiGHS runs its tasks on a scheduler that each calling thread creates at its first
  // solve, with the number of threads asked for then, and it refuses to solve with another number
  // afterwards. The scheduler of the calling thread is therefore reset when the number changes
  long& nthreads = MIPSLV_HIGHS_threads();
  if( nthreads >= 0 && nthreads != (long)options.THREADS )
    Highs::resetGlobalScheduler( true );
  nthreads = (long)options.THREADS;
  _HGSmodel->setOptionValue( "threads", (HighsInt)options.THREADS );

  // Improving solutions of the branch and bound, kept for get_variable
  _HGSmodel->setOptionValue( "mip_improving_solution_save", options.POOLSIZE > 1 );
}

template <typename T>
inline void
MIPSLV_HIGHS<T>::Options::display
( std::ostream&out )
const
{
  out << std::left << std::scientific << std::setprecision(1)
      << std::setw(20) << "  ALGO"              << ALGO                          << std::endl
      << std::setw(20) << "  PRESOLVE"          << PRESOLVE                      << std::endl
      << std::setw(20) << "  LPWARMSTART"       << LPWARMSTART                   << std::endl
      << std::setw(20) << "  FEASTOL"           << FEASTOL                       << std::endl
      << std::setw(20) << "  INTFEASTOL"        << INTFEASTOL                    << std::endl
      << std::setw(20) << "  OPTIMTOL"          << OPTIMTOL                      << std::endl
      << std::setw(20) << "  MIPRELGAP"         << MIPRELGAP                     << std::endl
      << std::setw(20) << "  MIPABSGAP"         << MIPABSGAP                     << std::endl
      << std::setw(20) << "  THREADS"           << THREADS                       << std::endl
      << std::setw(20) << "  POOLSIZE"          << POOLSIZE                      << std::endl
      << std::setw(20) << "  TIMELIMIT"         << (TIMELIMIT>0?TIMELIMIT:0.)    << std::endl
      << std::setw(20) << "  DISPLEVEL"         << (DISPLEVEL>0?1:0)             << std::endl
      << std::setw(20) << "  OUTPUTFILE"        << OUTPUTFILE                    << std::endl;
}

} // end namespace mc

#endif
