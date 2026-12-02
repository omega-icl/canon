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
#include <sstream>
#include <iomanip>
#include <iostream>

#include "base_opt.hpp"
#include "polimage.hpp"
#include <ilcplex/ilocplex.h>

#undef MC__MIPSLV_DEBUG
#undef MC__MIPSLV_TRACE

namespace mc
{
//! @brief C++ class for solution of mixed-integer programs using CPLEX
////////////////////////////////////////////////////////////////////////
//! mc::MIPSLV_CPLEX is a C++ class to enable the construction and 
//! solution of mixed-integer programs (MILP, MIQP, MIQCQP) using the
//! Concert Technology C++ API of IBM ILOG CPLEX. Note that CPLEX does
//! not support general nonlinear constraints or nonconvex quadratic
//! constraints; an exception is thrown if such terms are passed by
//! PolImg.
////////////////////////////////////////////////////////////////////////
template< typename T>
class MIPSLV_CPLEX
: public virtual BASE_OPT
{
public:
  // Typedef's
  typedef std::map< const PolVar<T>*, IloNumVar, lt_PolVar<T> > t_MIPVar;
  typedef IloRange t_MIPCtr;
  
protected:

  //! @brief CPLEX environment
  IloEnv _CPXenv;

  //! @brief CPLEX model
  IloModel* _CPXmodel;

  //! @brief CPLEX solver
  IloCplex* _CPXcplex;

  //! @brief CPLEX objective
  IloObjective _CPXobj;

  //! @brief map of variables in MIP model vs DAG
  t_MIPVar _MIPvar;

  //! @brief CPLEX aborter for terminating a running solve
  IloCplex::Aborter* _CPXaborter;

  //! @brief whether CPLEX has sent an exception
  bool _CPXexcpt;

  //! @brief Polyhedral image environment
  PolImg<T>* _POLenv;

public:

  //! @brief Constructor
  MIPSLV_CPLEX
    ()
    : _CPXmodel( nullptr ),
      _CPXcplex( nullptr ),
      _CPXaborter( nullptr ),
      _CPXexcpt( false ),
      _POLenv( nullptr ),
      _startVars( nullptr ),
      _startVals( nullptr ),
      _CPXpartial( false )
    {}

  //! @brief Destructor
  virtual ~MIPSLV_CPLEX()
    {
      delete _startVals;
      delete _startVars;
      delete _CPXaborter;
      delete _CPXcplex;
      delete _CPXmodel;
      if( _CPXenv.getImpl() ) _CPXenv.end();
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
    //! @brief Determines whether to relax binary/integer variables as continuous variables during solve.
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
    //! @brief Enables or disables solver output. The default value of 1 shows the solver iterations and results.
    int DISPLEVEL;
    //! @brief Whether a ray proving infeasibility is wanted from an infeasible LP, see mc::MIPSLV::Options::SAFEBND. CPLEX returns one when its dual simplex finds the LP infeasible, but none when its presolve does; with DUALRAY, the presolve is limited to primal reductions (Preprocessing::Reduce = 1), so that it does not report a model as infeasible or unbounded without telling which.
    bool DUALRAY;
    //! @brief The name of the CPLEX log file. Use an empty string for no log file.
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
    ( PolImg<T>* env, bool const reset_=true );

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
          if( !_startVars ){
            _startVars = new IloNumVarArray( _CPXenv );
            _startVals = new IloNumArray( _CPXenv );
          }
          _startVars->add( itv->second );
          _startVals->add( *pval );
        }
        _CPXcplex->setPriority( itv->second, (int)priority );
      }
      catch( std::runtime_error const& e ){
        return false;
      }
      catch( IloException const& e ){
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
      return _CPXcplex->getValue( itv->second );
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
      if( itv == _MIPvar.end() ) std::cerr << X << " " << *itp->second << std::endl;
      if( itv == _MIPvar.end() )
        throw std::runtime_error("MIPSLV_CPLEX - Error: Querying non-partipating variable");
      return _CPXcplex->getValue( itv->second );
    }

  //! @brief Optimal cost value after last MIP call
  double get_objective
    ()
    const
    {
      return _CPXcplex->getObjValue();
    }

  //! @brief Optimal cost bound after last MIP call
  double get_objective_bound
    ()
    const
    {
      if( _CPXcplex->isMIP() )
        return _CPXcplex->getBestObjValue();
      else
        return _CPXcplex->getObjValue();
    }

  //! @brief Whether the model has integer variables or SOS
  bool is_mip
    ()
    const
    {
      if( _CPXexcpt || !_CPXcplex ) return false;
      try{ return _CPXcplex->isMIP(); }
      catch( IloException const& ){ return false; }
    }

  //! @brief Whether the last MIP call found a feasible solution, e.g. before a time limit
  bool has_solution
    ()
    const
    {
      if( _CPXexcpt || !_CPXcplex ) return false;
      try{ return _CPXcplex->isPrimalFeasible(); }
      catch( IloException const& ){ return false; }
    }

  //! @brief Status after last MIP call
  STATUS get_status
    ()
    const
    {
      if( _CPXexcpt ) return OTHER;
      IloAlgorithm::Status stat = _CPXcplex->getStatus();
      IloCplex::CplexStatus cstat = _CPXcplex->getCplexStatus();
      switch( stat ){
       case IloAlgorithm::Optimal:    return OPTIMAL;
       case IloAlgorithm::Feasible:
         // Distinguish sub-optimal from time-limit
         if( cstat == IloCplex::AbortTimeLim )
           return TIMELIMIT;
         return SUBOPTIMAL;
       case IloAlgorithm::Infeasible:  return INFEASIBLE;
       case IloAlgorithm::Unbounded:   return UNBOUNDED;
       case IloAlgorithm::InfeasibleOrUnbounded: return INFORUNBND;
       default:
         if( cstat == IloCplex::AbortTimeLim )
           return TIMELIMIT;
         return OTHER;
      }
    }

  //! @brief Linear program held by the solver, with the multipliers of its rows after the last solve: dual values, or a ray proving infeasibility if <a>ray</a> is true. Quadratic and SOS constraints are left out. Returns false if the multipliers are not available, e.g. after a MIP solve The linear program <a>lp</a> is of the type mc::MIPSLV<T>::t_LP, or any type with the same fields
  template <typename LP>
  bool get_lp
    ( LP& lp, bool const ray )
    const
    {
      lp.clear();
      if( _CPXexcpt || !_CPXcplex || !_CPXmodel ) return false;
      try{
        // Variables, in the order of the map, and their indices
        std::map<IloInt,unsigned> ndx;
        for( auto const& [pvar,var] : _MIPvar ){
          if( !ndx.insert( { var.getId(), (unsigned)lp.collb.size() } ).second ) continue;
          lp.collb.push_back( var.getLB() );
          lp.colub.push_back( var.getUB() );
        }
        lp.colobj.assign( lp.collb.size(), 0. );

        // Objective
        lp.minimize = ( _CPXobj.getSense() == IloObjective::Minimize );
        lp.objcst   = _CPXobj.getConstant();
        for( IloExpr::LinearIterator it = _CPXobj.getLinearIterator(); it.ok(); ++it ){
          auto itv = ndx.find( it.getVar().getId() );
          if( itv == ndx.end() ) return false;
          lp.colobj[itv->second] += it.getCoef();
        }

        // Linear rows
        size_t const nrow = _CPXrows.size();
        lp.row.assign( nrow, {} ); lp.rowlb.resize( nrow ); lp.rowub.resize( nrow );
        for( size_t i=0; i<nrow; ++i ){
          lp.rowlb[i] = _CPXrows[i].getLB();
          lp.rowub[i] = _CPXrows[i].getUB();
          for( IloExpr::LinearIterator it = _CPXrows[i].getLinearIterator(); it.ok(); ++it ){
            auto itv = ndx.find( it.getVar().getId() );
            if( itv == ndx.end() ) return false;
            lp.row[i].push_back( { itv->second, it.getCoef() } );
          }
        }
        lp.partial = _CPXpartial;
        lp.mip     = _CPXcplex->isMIP();
        if( lp.mip ) return false;

        // Multipliers
        lp.rowmul.assign( nrow, 0. );
        if( !ray ){
          for( size_t i=0; i<nrow; ++i )
            lp.rowmul[i] = _CPXcplex->getDual( _CPXrows[i] );
          // Values of the variables, if there is a solution
          if( _CPXcplex->isPrimalFeasible() ){
            lp.colval.assign( lp.collb.size(), 0. );
            for( auto const& [pvar,var] : _MIPvar ){
              auto itv = ndx.find( var.getId() );
              if( itv == ndx.end() ){ lp.colval.clear(); break; }
              try{ lp.colval[itv->second] = _CPXcplex->getValue( var ); }
              catch( IloException const& ){ lp.colval.clear(); break; }
            }
          }
          return true;
        }
        std::map<IloInt,unsigned> rndx;
        for( size_t i=0; i<nrow; ++i ) rndx[_CPXrows[i].getId()] = i;
        IloConstraintArray rayctr( _CPXenv );
        IloNumArray        rayval( _CPXenv );
        _CPXcplex->dualFarkas( rayctr, rayval );
        for( IloInt k=0; k<rayctr.getSize(); ++k ){
          auto itr = rndx.find( rayctr[k].getId() );
          if( itr != rndx.end() ) lp.rowmul[itr->second] = rayval[k];
        }
        rayctr.end();
        rayval.end();
        return true;
      }
      catch( IloException const& ){
        lp.rowmul.clear();
        return false;
      }
    }

  //! @brief Pointer to CPLEX solver
  IloCplex const* get_solver
    ()
    const
    { return _CPXcplex; }

  //! @brief Pointer to CPLEX model
  IloModel const* get_model
    ()
    const
    { return _CPXmodel; }

  //! @brief Terminate solve process
  void terminate
    ()
    { if( _CPXaborter ) _CPXaborter->abort(); }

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
    ( PolCut<T> const* pCut, double lo, double up );

private:

  //! @brief Accumulated MIP start variables
  IloNumVarArray* _startVars;

  //! @brief Accumulated MIP start values
  IloNumArray* _startVals;

  //! @brief Linear rows of the model, for get_lp
  std::vector<IloRange> _CPXrows;

  //! @brief Whether the model has constraints other than linear rows (quadratic, SOS), for get_lp
  bool _CPXpartial;

  //! @brief Vector of CPLEX variables in linear terms
  std::vector<IloNumVar> _cutvar;

  //! @brief Vector of variable bounds in linear terms
  std::vector<T> _bndvar;

  //! @brief Vector of CPLEX variables in quadratic terms
  std::vector<IloNumVar> _cutqvar1;

  //! @brief Vector of CPLEX variables in quadratic terms
  std::vector<IloNumVar> _cutqvar2;

  //! @brief Private methods to block default compiler methods
  MIPSLV_CPLEX
    (const MIPSLV_CPLEX&);
  MIPSLV_CPLEX& operator=
    (const MIPSLV_CPLEX&);
};

template <typename T>
inline void
MIPSLV_CPLEX<T>::solve
()
{
  _CPXexcpt = false;

  try{
    _set_options();
    // Flush accumulated MIP start values
    if( _startVars && _startVars->getSize() > 0 ){
      if( options.LPWARMSTART > 0 && _CPXcplex->isMIP() )
        _CPXcplex->addMIPStart( *_startVars, *_startVals );
      // For LP/QP, warm starting is handled automatically by CPLEX
      // through basis retention between successive solve() calls,
      // controlled by the Advance parameter (options.LPWARMSTART).
      _startVars->clear();
      _startVals->clear();
    }
    if( options.OUTPUTFILE != "" )
      _CPXcplex->exportModel( options.OUTPUTFILE.c_str() );
    _CPXcplex->solve();
  }

  catch( IloException const& e ){
    std::cout << "IloException: " << e.getMessage() << std::endl;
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
  // Delete C++ handles first
  delete _startVals;  _startVals  = nullptr;
  delete _startVars;  _startVars  = nullptr;
  delete _CPXaborter; _CPXaborter = nullptr;
  delete _CPXcplex;   _CPXcplex   = nullptr;
  delete _CPXmodel;   _CPXmodel   = nullptr;
  _MIPvar.clear();
  _CPXrows.clear();
  _CPXpartial = false;

  // Tear down the Concert environment to release ALL objects
  // (IloNumVar, IloRange, IloSOS, etc.) accumulated in its pool.
  // Without this, memory grows at every reset() call because
  // Concert objects survive the deletion of IloModel/IloCplex.
  if( _CPXenv.getImpl() ) _CPXenv.end();
  _CPXenv = IloEnv();

  _CPXmodel   = new IloModel( _CPXenv );
  _CPXcplex   = new IloCplex( *_CPXmodel );
  _CPXcplex->setOut( _CPXenv.getNullStream() );
  _CPXcplex->setWarning( _CPXenv.getNullStream() );
  _CPXaborter = new IloCplex::Aborter( _CPXenv );
  _CPXcplex->use( *_CPXaborter );
  _CPXobj     = IloObjective( _CPXenv );
  _CPXmodel->add( _CPXobj );
}

template <typename T>
inline void
MIPSLV_CPLEX<T>::set_cuts
( PolImg<T>* env, bool const reset_ )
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
  IloNumVar var;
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
        var = IloNumVar( _CPXenv, Op<T>::l(pVar->range()), Op<T>::u(pVar->range()),
          ILOFLOAT, pVar->name().c_str() );
        break;
      
      case PolVar<T>::VARINT:
      case PolVar<T>::AUXINT:
        if( options.CONTRELAX )
          var = IloNumVar( _CPXenv, Op<T>::l(pVar->range()), Op<T>::u(pVar->range()),
            ILOFLOAT, pVar->name().c_str() );
        else if( isequal( Op<T>::l(pVar->range()), 0. ) && isequal( Op<T>::u(pVar->range()), 1. ) )
          var = IloNumVar( _CPXenv, 0., 1., ILOBOOL, pVar->name().c_str() );
        else
          var = IloNumVar( _CPXenv, Op<T>::l(pVar->range()), Op<T>::u(pVar->range()),
            ILOINT, pVar->name().c_str() );
        break;

      default:
        throw std::runtime_error("MIPSLV_CPLEX - Error: Invalid auxiliary variable type");
    }
  }

  catch( IloException const& e ){
    std::cout << "IloException: " << e.getMessage() << std::endl;
    std::cout << "name: " << pVar->name() << "  range: " << pVar->range() << std::endl;
    throw;
  }

  _CPXmodel->add( var );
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
MIPSLV_CPLEX<T>::set_objective
( PolVar<T> const& pObj, t_OBJ const& tObj, bool const appvar_ )
{
  // Set objective
  auto jtobj = _set_var( pObj, appvar_ );
  IloExpr expr( _CPXenv );
  expr += jtobj->second;
  _CPXobj.setExpr( expr );
  switch( tObj ){
    case MIN: _CPXobj.setSense( IloObjective::Minimize ); break;
    case MAX: _CPXobj.setSense( IloObjective::Maximize ); break;
  }
  expr.end();
}

template <typename T>
inline void
MIPSLV_CPLEX<T>::set_objective
( unsigned const nObj, PolVar<T> const* pObj, double const* cObj,
  t_OBJ const& tObj, bool const appvar_ )
{
  // Set objective
  IloExpr linobj( _CPXenv );
  for( unsigned k=0; k<nObj; k++ ){
    auto itvar = _set_var( pObj[k], appvar_ );
    linobj += cObj[k] * itvar->second;
  }
  _CPXobj.setExpr( linobj );
  switch( tObj ){
    case MIN: _CPXobj.setSense( IloObjective::Minimize ); break;
    case MAX: _CPXobj.setSense( IloObjective::Maximize ); break;
  }
  linobj.end();
}

template <typename T>
inline void
MIPSLV_CPLEX<T>::update_objective
( PolVar<T> const& pObj, double const& cObj, bool const appvar_ )
{
  // Update objective: extract current expression, modify coefficient
  auto jtobj = _set_var( pObj, appvar_ );
  _CPXobj.setLinearCoef( jtobj->second, cObj );
}

template <typename T>
inline void
MIPSLV_CPLEX<T>::update_objective
( unsigned const nObj, PolVar<T> const* pObj, double const* cObj,
  bool const appvar_ )
{
  for( unsigned k=0; k<nObj; k++ ){
    auto jtobj = _set_var( pObj[k], appvar_ );
    _CPXobj.setLinearCoef( jtobj->second, cObj[k] );
  }
}

template <typename T>
inline void
MIPSLV_CPLEX<T>::remove_constraint
( typename MIPSLV_CPLEX<T>::t_MIPCtr & ctr )
{
  if( ctr.getImpl() )
    for( auto it=_CPXrows.begin(); it!=_CPXrows.end(); ++it )
      if( it->getImpl() == ctr.getImpl() ){ _CPXrows.erase( it ); break; }
  _CPXmodel->remove( ctr );
}

template <typename T>
inline typename MIPSLV_CPLEX<T>::t_MIPCtr &
MIPSLV_CPLEX<T>::update_constraint
( typename MIPSLV_CPLEX<T>::t_MIPCtr & ctr, double const rhs )
{
  // For IloRange, adjust bounds depending on current sense
  double lo = ctr.getLB();
  double up = ctr.getUB();
  if( lo == up ){
    // Equality constraint
    ctr.setBounds( rhs, rhs );
  }
  else if( up < IloInfinity/2. ){
    // LE constraint: lhs <= rhs
    ctr.setUB( rhs );
  }
  else{
    // GE constraint: lhs >= rhs
    ctr.setLB( rhs );
  }
  return ctr;
}

template <typename T>
inline typename MIPSLV_CPLEX<T>::t_MIPCtr
MIPSLV_CPLEX<T>::add_constraint
( PolVar<T> const& pCtr, t_CTR const& tCtr, double const rhs,
  bool const appvar_ )
{
  // Set constraint
  auto jtctr = _set_var( pCtr, appvar_ );
  IloExpr lhs( _CPXenv );
  lhs += jtctr->second;
  IloRange ctr;
  switch( tCtr ){
    case EQ: ctr = IloRange( _CPXenv, rhs, lhs, rhs );             break;
    case LE: ctr = IloRange( _CPXenv, -IloInfinity, lhs, rhs );    break;
    case GE: ctr = IloRange( _CPXenv, rhs, lhs, IloInfinity );     break;
  }
  _CPXmodel->add( ctr );
  _CPXrows.push_back( ctr );
  lhs.end();
  return ctr;
}

template <typename T>
inline typename MIPSLV_CPLEX<T>::t_MIPCtr
MIPSLV_CPLEX<T>::add_constraint
( unsigned const nCtr, PolVar<T> const* pCtr, double const* cCtr,
  t_CTR const& tCtr, double const rhs, bool const appvar_ )
{
  // Set constraint
  IloExpr lhs( _CPXenv );
  for( unsigned k=0; k<nCtr; k++ ){
    auto jtctr = _set_var( pCtr[k], appvar_ );
    lhs += cCtr[k] * jtctr->second;
  }
  IloRange ctr;
  switch( tCtr ){
    case EQ: ctr = IloRange( _CPXenv, rhs, lhs, rhs );             break;
    case LE: ctr = IloRange( _CPXenv, -IloInfinity, lhs, rhs );    break;
    case GE: ctr = IloRange( _CPXenv, rhs, lhs, IloInfinity );     break;
  }
  _CPXmodel->add( ctr );
  _CPXrows.push_back( ctr );
  lhs.end();
  return ctr;
}

template <typename T>
inline typename MIPSLV_CPLEX<T>::t_MIPCtr
MIPSLV_CPLEX<T>::dummy_constraint
()
{
  IloRange ctr;
  return ctr;
}

template <typename T>
inline void
MIPSLV_CPLEX<T>::_add_ctr
( PolCut<T> const* pCut, double lo, double up )
{
  if( pCut->nqvar() ){
    // Build quadratic expression
    IloExpr qlhs( _CPXenv );
    for( unsigned k=0; k<pCut->nqvar(); k++ )
      qlhs += pCut->qcoef()[k] * _cutqvar1[k] * _cutqvar2[k];
    for( unsigned k=0; k<pCut->nvar(); k++ )
      qlhs += pCut->coef()[k] * _cutvar[k];
    _CPXmodel->add( IloRange( _CPXenv, lo, qlhs, up ) );
    _CPXpartial = true;
    qlhs.end();
  }
  else{
    // A row whose coefficients are all small is multiplied by a power of two, as for the other
    // solvers, which discard the coefficients under a threshold
    double const scal = BASE_OPT::row_scale( pCut->nvar(), pCut->coef(),
      std::max( lo > -IloInfinity? std::fabs( lo ): 0., up < IloInfinity? std::fabs( up ): 0. ) );
    if( scal != 1. ){
      if( lo > -IloInfinity ) lo *= scal;
      if( up <  IloInfinity ) up *= scal;
    }

    // Build linear expression
    IloExpr lhs( _CPXenv );
    for( unsigned k=0; k<pCut->nvar(); k++ )
      lhs += ( scal * pCut->coef()[k] ) * _cutvar[k];
    IloRange ctr( _CPXenv, lo, lhs, up );
    _CPXmodel->add( ctr );
    _CPXrows.push_back( ctr );
    lhs.end();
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
  // in mc::SQuad, need GUROBI): refused here rather than by CPLEX at solve time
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
        _add_ctr( pCut, pCut->rhs(), pCut->rhs() );
        break;

      case PolCut<T>::LE:
        _add_ctr( pCut, -IloInfinity, pCut->rhs() );
        break;

      case PolCut<T>::GE:
        _add_ctr( pCut, pCut->rhs(), IloInfinity );
        break;

      case PolCut<T>::SOS1:{
        if( pCut->nqvar() )
          throw std::runtime_error("MIPSLV_CPLEX - Error: Invalid SOS1 cut with quadratic terms");
        IloNumVarArray vars( _CPXenv, (IloInt)pCut->nvar() );
        IloNumArray    wts( _CPXenv, (IloInt)pCut->nvar() );
        for( unsigned k=0; k<pCut->nvar(); k++ ){
          vars[(IloInt)k] = _cutvar[k];
          wts[(IloInt)k]  = pCut->coef()[k];
        }
        _CPXmodel->add( IloSOS1( _CPXenv, vars, wts ) );
        _CPXpartial = true;
        vars.end();
        wts.end();
        break;
      }

      case PolCut<T>::SOS2:{
        if( pCut->nqvar() )
          throw std::runtime_error("MIPSLV_CPLEX - Error: Invalid SOS2 cut with quadratic terms");
        IloNumVarArray vars( _CPXenv, (IloInt)pCut->nvar() );
        IloNumArray    wts( _CPXenv, (IloInt)pCut->nvar() );
        for( unsigned k=0; k<pCut->nvar(); k++ ){
          vars[(IloInt)k] = _cutvar[k];
          wts[(IloInt)k]  = pCut->coef()[k];
        }
        _CPXmodel->add( IloSOS2( _CPXenv, vars, wts ) );
        _CPXpartial = true;
        vars.end();
        wts.end();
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
          "CPLEX can only solve LP, QP, QCQP (convex), and MIP problems.");

      default:
        throw std::runtime_error("MIPSLV_CPLEX - Error: Unknown cut type");
    }
  }

  catch( IloException const& e ){
    std::cout << "IloException: " << e.getMessage() << std::endl;
    throw;
  }
}

template <typename T>
inline void
MIPSLV_CPLEX<T>::_set_options
()
{
  // Configure output streams first so that setParam diagnostics go
  // to the intended destination (or are suppressed)
  if( options.DISPLEVEL > 0 && options.LOGFILE.empty() ){
    _CPXcplex->setOut( std::cout );
    _CPXcplex->setWarning( std::cerr );
  }
  else{
    _CPXcplex->setOut( _CPXenv.getNullStream() );
    _CPXcplex->setWarning( _CPXenv.getNullStream() );
  }

  // Display level for simplex and MIP logs
  _CPXcplex->setParam( IloCplex::Param::Simplex::Display,
                        options.DISPLEVEL > 1 ? 2 : (options.DISPLEVEL > 0 ? 1 : 0) );
  if( options.DISPLEVEL > 0 )
    _CPXcplex->setParam( IloCplex::Param::MIP::Display, 2 );
  else
    _CPXcplex->setParam( IloCplex::Param::MIP::Display, 0 );

  // CPLEX options
  _CPXcplex->setParam( IloCplex::Param::Advance,                          options.LPWARMSTART );
  _CPXcplex->setParam( IloCplex::Param::Simplex::Tolerances::Feasibility, options.FEASTOL );
  _CPXcplex->setParam( IloCplex::Param::Simplex::Tolerances::Optimality,  options.OPTIMTOL );
  _CPXcplex->setParam( IloCplex::Param::MIP::Tolerances::Integrality,     options.INTFEASTOL );
  _CPXcplex->setParam( IloCplex::Param::MIP::Tolerances::MIPGap,          options.MIPRELGAP );
  _CPXcplex->setParam( IloCplex::Param::MIP::Tolerances::AbsMIPGap,       options.MIPABSGAP );
  _CPXcplex->setParam( IloCplex::Param::TimeLimit,                        options.TIMELIMIT > 0 ? options.TIMELIMIT : 1e+75 );
  _CPXcplex->setParam( IloCplex::Param::RootAlgorithm,                    options.ALGO );
  _CPXcplex->setParam( IloCplex::Param::Preprocessing::Presolve,          options.PRESOLVE ? 1 : 0 );
  _CPXcplex->setParam( IloCplex::Param::Preprocessing::Reduce,            options.DUALRAY ? 1 : 3 ); // primal reductions only for a ray
  _CPXcplex->setParam( IloCplex::Param::Emphasis::Numerical,              options.NUMERICFOCUS ? 1 : 0 );
  _CPXcplex->setParam( IloCplex::Param::Emphasis::MIP,                    options.MIPFOCUS );
  _CPXcplex->setParam( IloCplex::Param::Threads,                          (int)options.THREADS );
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
      << std::setw(20) << "  TIMELIMIT"         << (TIMELIMIT>0?TIMELIMIT:0.)    << std::endl
      << std::setw(20) << "  DISPLEVEL"         << (DISPLEVEL>0?1:0)             << std::endl
      << std::setw(20) << "  OUTPUTFILE"        << OUTPUTFILE                    << std::endl;
}

} // end namespace mc

#endif
