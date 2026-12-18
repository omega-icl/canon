// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

#ifndef CANON__BASE_NLP_HPP
#define CANON__BASE_NLP_HPP

#include <assert.h>
#include <algorithm>
#include <exception>
#include <string>
#include <typeinfo>
#include <vector>
#if defined(__GNUG__)
 #include <cxxabi.h>
 #include <cstdlib>
#endif
#include "ffunc.hpp"
#include "base_opt.hpp"


namespace mc
{
//! @brief C++ structure recording the evaluations of a model that failed inside an NLP solver
////////////////////////////////////////////////////////////////////////
//! mc::NLPEVALERR records the exceptions that the evaluation of the
//! model throws inside the callbacks of an NLP solver -- an operation
//! of the DAG without an evaluation in the arithmetic of the
//! derivative method, an integration that fails, a function outside
//! its domain. The solver cannot let them through: its callback
//! reports the point as undefined and the search goes on or stops.
//! The record keeps their number and the message of the first one.
//! The message is that of a std::exception, of mc::FFBase::Exceptions,
//! or of an exception class registered with add_translator -- those of
//! the classes whose evaluation may throw from the DAG, such as
//! mc::NLPMAP::Exceptions of the operation mc::FFNLPSLV --, else the
//! name of the type of the exception.
////////////////////////////////////////////////////////////////////////
struct NLPEVALERR
{
  //! @brief Number of evaluations that threw
  size_t      count = 0;
  //! @brief Message of the first exception
  std::string first;

  //! @brief Reset the record
  void reset
    ()
    { count = 0; first.clear(); }

  //! @brief Add the record of another worker
  void merge
    ( NLPEVALERR const& other )
    { if( !count ) first = other.first;
      count += other.count; }

  //! @brief Record the exception being handled: to be called in a catch block
  void record
    ()
    noexcept
    {
      try{
        if( count++ ) return;
        std::exception_ptr const ep = std::current_exception();
        bool known = false;
        for( auto const& tr : _translators() )
          if( ( known = tr( ep, first ) ) ) break;
        if( !known ){
          try{ throw; }
          catch( std::exception const& e ){ first = e.what(); }
          catch( FFBase::Exceptions& e ){ first = "mc::FFBase::Exceptions: " + e.what(); }
          catch(...){ first = "exception of type " + _type(); }
        }
        while( !first.empty() && ( first.back() == '\n' || first.back() == ' ' ) ) first.pop_back();
      }
      catch(...){}
    }

  //! @brief Register the exception class E, whose member function what() const returns the message as a
  //!        std::string (the classes of exceptions of MC++ and CANON are not derived from std::exception).
  //!        Returns true, so that a header registers its class with an inline variable at namespace scope
  template <typename E>
  static bool add_translator
    ()
    {
      auto& tr = _translators();
      if( std::find( tr.begin(), tr.end(), &_translate<E> ) == tr.end() ) tr.push_back( &_translate<E> );
      return true;
    }

 private:
  //! @brief Type of a translator: writes the message of the exception in @p ep and returns true if it is of its class
  typedef bool (*t_translator)( std::exception_ptr const& ep, std::string& msg );

  //! @brief Translators of the registered classes of exceptions
  static std::vector<t_translator>& _translators
    ()
    {
      static std::vector<t_translator> tr;
      return tr;
    }

  //! @brief Translator of the class E
  template <typename E>
  static bool _translate
    ( std::exception_ptr const& ep, std::string& msg )
    {
      try{ std::rethrow_exception( ep ); }
      catch( E const& e ){ msg = e.what(); return true; }
      catch(...){}
      return false;
    }

  //! @brief Name of the type of the exception being handled
  static std::string _type
    ()
    {
#if defined(__GNUG__)
      std::type_info const* ti = abi::__cxa_current_exception_type();
      if( !ti ) return "unknown";
      int status = 0;
      char* name = abi::__cxa_demangle( ti->name(), nullptr, nullptr, &status );
      std::string const type = ( !status && name? name: ti->name() );
      std::free( name );
      return type;
#else
      return "unknown";
#endif
    }
};

//! @brief C++ base class for the definition of nonlinear programs
////////////////////////////////////////////////////////////////////////
//! mc::BASE_NLP is a C++ base class for definition of the variables,
//! objective and constraints participating in nonlinear programs.
////////////////////////////////////////////////////////////////////////
class BASE_NLP
: public virtual BASE_OPT
{
protected:
  //! @brief pointer to DAG of equation
  FFGraph*               _dag;

  //! @brief parameters
  std::vector<FFVar>     _par;

  //! @brief decision variables
  std::vector<FFVar>     _var;

  //! @brief variable lower bounds
  std::vector<double>    _varlb;

  //! @brief variable upper bounds
  std::vector<double>    _varub;

  //! @brief variable lower bound multipliers
  std::vector<FFVar>     _varlm;

  //! @brief variable upper bound multipliers
  std::vector<FFVar>     _varum;

  //! @brief variable types
  std::vector<unsigned>  _vartyp;

public:
  //! @brief Class constructor
  BASE_NLP
    ()
    : BASE_OPT(),
      _dag( nullptr )
    {}

  //! @brief Class destructor
  virtual ~BASE_NLP
    ()
    {}

  //! @brief Get pointer to DAG
  FFGraph* dag
    ()
    const
    { return _dag; }

  //! @brief Set pointer to DAG
  void set_dag
    ( FFGraph* dag )
    { _dag = dag; }

  //! @brief Get parameters
  std::vector<FFVar> const& par
    ()
    const
    { return _par; }

  //! @brief Set parameters
  void set_par
    ( std::vector<FFVar> const& par )
    { _par = par; }

  //! @brief Add parameters
  void add_par
    ( std::vector<FFVar> const& par )
    { _par.insert( _par.end(), par.begin(), par.end() ); }

  //! @brief Set parameters
  void set_par
    ( unsigned const npar, FFVar const* par )
    { _par.assign( par, par+npar ); }

  //! @brief Add parameters
  void add_par
    ( unsigned const npar, FFVar const* par )//, double const* val=nullptr )
    { _par.insert( _par.end(), par, par+npar ); }

  //! @brief Set parameters
  void set_par
    ( FFVar const& par )
    { _par.assign( &par, &par+1 );
    }

  //! @brief Add parameter
  void add_par
    ( FFVar const& par )
    { _par.push_back( par );
    }

  //! @brief Reset parameters
  void reset_par
    ()
    { _par.clear();
    }

  //! @brief Get decision variables
  std::vector<FFVar> const& var
    ()
    const
    { return _var; }

  //! @brief Get decision variable types
  std::vector<unsigned> const& vartyp
    ()
    const
    { return _vartyp; }

  //! @brief Get decision variable lower bounds
  std::vector<double> const& varlb
    ()
    const
    { return _varlb; }

  //! @brief Get decision variable upper bounds
  std::vector<double> const& varub
    ()
    const
    { return _varub; }

  //! @brief Set decision variables
  void set_var
    ( std::vector<FFVar> const& var, std::vector<double> const& lb,
      std::vector<double> const& ub=std::vector<double>(),
      std::vector<unsigned> const& typ=std::vector<unsigned>() )
    { _var = var;
      _varlb  = lb;
      _varub  = ub;
      _vartyp = typ;
      if( _varlb.size()  < _var.size() ) _varlb.insert( _varlb.end(), _var.size()-_varlb.size(), -INF );
      if( _varub.size()  < _var.size() ) _varub.insert( _varub.end(), _var.size()-_varub.size(),  INF );
      if( _vartyp.size() < _var.size() ) _vartyp.insert( _vartyp.end(), _var.size()-_vartyp.size(), 0 );
      _varlm.clear();
      _varum.clear();
      for( unsigned i=0; i<_var.size(); i++ ){
        _varlm.push_back( FFVar( _dag ) );
        _varum.push_back( FFVar( _dag ) );
      }
    }

  //! @brief Set decision variables
  void set_var
    ( std::vector<FFVar> const& var, double const& lb=-INF, double const& ub=INF, unsigned const typ=0 )
    { _var = var;
      _varlb.assign(  var.size(), lb  );
      _varub.assign(  var.size(), ub  );
      _vartyp.assign( var.size(), typ );
      _varlm.clear();
      _varum.clear();
      for( unsigned i=0; i<var.size(); i++ ){
        _varlm.push_back( FFVar( _dag ) );
        _varum.push_back( FFVar( _dag ) );
      }
    }

  //! @brief Add decision variables
  void add_var
    ( std::vector<FFVar> const& var,
      std::vector<double> const& lb,
      std::vector<double> const& ub=std::vector<double>(),
      std::vector<unsigned> const& typ=std::vector<unsigned>() )
    { _var.insert( _var.end(), var.begin(), var.end() );
      _varlb.insert( _varlb.end(), lb.begin(), lb.end() );
      _varub.insert( _varub.end(), ub.begin(), ub.end() );
      _vartyp.insert( _vartyp.end(), typ.begin(), typ.end() );
      if( _varlb.size()  < _var.size() ) _varlb.insert( _varlb.end(), _var.size()-_varlb.size(), -INF );
      if( _varub.size()  < _var.size() ) _varub.insert( _varub.end(), _var.size()-_varub.size(),  INF );
      if( _vartyp.size() < _var.size() ) _vartyp.insert( _vartyp.end(), _var.size()-_vartyp.size(), 0 );
      for( unsigned i=0; i<var.size(); i++ ){
        _varlm.push_back( FFVar( _dag ) );
        _varum.push_back( FFVar( _dag ) );
      }
    }

  //! @brief Add decision variables
  void add_var
    ( std::vector<FFVar> const& var, double const& lb=-INF, double const& ub=INF, unsigned const typ=0 )
    { _var.insert( _var.end(), var.begin(), var.end() );
      _varlb.insert( _varlb.end(), var.size(), lb );
      _varub.insert( _varub.end(), var.size(), ub );
      _vartyp.insert( _vartyp.end(), var.size(), typ );
      for( unsigned i=0; i<var.size(); i++ ){
        _varlm.push_back( FFVar( _dag ) );
        _varum.push_back( FFVar( _dag ) );
      }
    }

  //! @brief Set decision variables
  void set_var
    ( unsigned const nvar, FFVar const* var, double const* lb, double const* ub=nullptr, const unsigned* typ=nullptr )
    { _var.assign( var, var+nvar );
      if( lb )  _varlb.assign( lb, lb+nvar );
      else      _varlb.assign( nvar,  -INF );
      if( ub )  _varub.assign( ub, ub+nvar );
      else      _varub.assign( nvar,   INF );
      if( typ ) _vartyp.assign( typ, typ+nvar );
      else      _vartyp.assign( nvar,       0 );
      _varlm.clear();
      _varum.clear();
      for( unsigned i=0; i<nvar; i++ ){
        _varlm.push_back( FFVar( _dag ) );
        _varum.push_back( FFVar( _dag ) );
      }
    }

  //! @brief Set decision variables
  void set_var
    ( unsigned const nvar, FFVar const* var, double const& lb=-INF, double const& ub=INF, unsigned const typ=0 )
    { _var.assign( var, var+nvar );
      _varlb.assign( nvar, lb );
      _varub.assign( nvar, ub );
      _vartyp.assign( nvar, typ );
      _varlm.clear();
      _varum.clear();
      for( unsigned i=0; i<nvar; i++ ){
        _varlm.push_back( FFVar( _dag ) );
        _varum.push_back( FFVar( _dag ) );
      }
    }

  //! @brief Add decision variables
  void add_var
    ( unsigned const nvar, FFVar const* var, double const* lb, double const* ub=nullptr, const unsigned* typ=nullptr )
    { _var.insert( _var.end(), var, var+nvar );
      if( lb ) _varlb.insert( _varlb.end(), lb, lb+nvar );
      else     _varlb.insert( _varlb.end(), nvar, -INF  );
      if( ub ) _varub.insert( _varub.end(), ub, ub+nvar );
      else     _varub.insert( _varub.end(), nvar,  INF  );
      if( typ ) _vartyp.insert( _vartyp.end(), typ, typ+nvar );
      else      _vartyp.insert( _vartyp.end(), nvar,       0 );
      for( unsigned i=0; i<nvar; i++ ){
        _varlm.push_back( FFVar( _dag ) );
        _varum.push_back( FFVar( _dag ) );
      }
    }

  //! @brief Add decision variables
  void add_var
    ( unsigned const nvar, FFVar const* var, double const& lb=-INF, double const& ub=INF, unsigned const typ=0 )
    { _var.insert( _var.end(), var, var+nvar );
      _varlb.insert( _varlb.end(), nvar, lb );
      _varub.insert( _varub.end(), nvar, ub );
      _vartyp.insert( _vartyp.end(), nvar, typ );
      for( unsigned i=0; i<nvar; i++ ){
        _varlm.push_back( FFVar( _dag ) );
        _varum.push_back( FFVar( _dag ) );
      }
    }

  //! @brief Add decision variable
  void add_var
    ( FFVar const& var, double const& lb=-INF, double const& ub=INF, unsigned const typ=0 )
    { _var.push_back( var );
      _varlb.push_back( lb );
      _varub.push_back( ub );
      _vartyp.push_back( typ );
      _varlm.push_back( FFVar( _dag ) );
      _varum.push_back( FFVar( _dag ) );
    }

  //! @brief Reset decision variables
  void reset_var
    ()
    { _var.clear();
      _varlm.clear();
      _varum.clear();
      _varlb.clear();
      _varub.clear();
      _vartyp.clear();
    }

  //! @brief Update decision variable types
  void update_vartyp
    ( unsigned const typ=0 )
    { _vartyp.assign( _vartyp.size(), typ ); }

  //! @brief Get constraints
  std::tuple< std::vector<t_CTR>, std::vector<FFVar>, std::vector<FFVar>, std::vector<bool> > const& ctr
    ()
    const
    { return _ctr; }

  //! @brief Reset constraints
  void reset_ctr
    ()
    { std::get<0>(_ctr).clear(); std::get<1>(_ctr).clear(); std::get<2>(_ctr).clear(); std::get<3>(_ctr).clear(); }

  //! @brief Add constraint
  void add_ctr
    ( t_CTR const type, FFVar const& ctr, bool const is_redundant=false )
    { std::get<0>(_ctr).push_back( type );
      std::get<1>(_ctr).push_back( ctr );
      std::get<2>(_ctr).push_back( FFVar( ctr.dag() ) );
      std::get<3>(_ctr).push_back( is_redundant ); }

  //! @brief Get objective
  std::tuple< std::vector<t_OBJ>, std::vector<FFVar>, std::vector<FFVar> > const& obj
    ()
    const
    { return _obj; }

  //! @brief Set objective
  void set_obj
    ( t_OBJ const type, FFVar const& obj )
    { std::get<0>(_obj).clear(); std::get<0>(_obj).push_back( type );
      std::get<1>(_obj).clear(); std::get<1>(_obj).push_back( obj );
      std::get<2>(_obj).clear(); 
      if( obj.dag() != nullptr )
        std::get<2>(_obj).push_back( FFVar( obj.dag() ) );
      else
        std::get<2>(_obj).push_back( FFVar( 0. ) );
    }
    
  //! @brief Reset objective
  void reset_obj
    ()
    { std::get<0>(_obj).clear(); std::get<1>(_obj).clear(); std::get<2>(_obj).clear(); }

  //! @brief Copy equations
  void set
    ( BASE_NLP const& nlp )
    { _dag    = nlp._dag;
      _par    = nlp._par;
      _var    = nlp._var;
      _vartyp = nlp._vartyp;
      _varlb  = nlp._varlb;
      _varub  = nlp._varub;
      _varlm  = nlp._varlm;
      _varum  = nlp._varum;
      _ctr    = nlp._ctr;
      _obj    = nlp._obj;
      _nco    = nlp._nco; }
   
  //! @brief Reset mode
  void reset
    ()
    { reset_obj();
      reset_ctr();
      reset_var();
      reset_nco(); }

  //! @brief Extract stub and extension from filename
  static std::pair<std::string, std::string> extract_filename
    ( std::string const& fullname )
    { std::string stub = fullname;
      std::string ext  = "";
      size_t dot_pos = fullname.find_last_of(".");
      if( dot_pos != std::string::npos ){
        ext  = fullname.substr( dot_pos );
        stub = fullname.substr( 0, dot_pos );
      }
      return { stub, ext };
    }

protected:

  //! @brief constraints (types, constraint variables, constraint multipliers)
  std::tuple< std::vector<t_CTR>, std::vector<FFVar>, std::vector<FFVar>, std::vector<bool> > _ctr;

  //! @brief objective (type, cost variable, cost multiplier)
  std::tuple< std::vector<t_OBJ>, std::vector<FFVar>, std::vector<FFVar> > _obj;

  //! @brief constraints (types, NCO variables), including dependent equations
  std::tuple< std::vector<t_CTR>, std::vector<FFVar> > _nco;

  //! @brief Get 1st-order necessary conditions for optimality (NCO)
  std::tuple< std::vector<t_CTR>, std::vector<FFVar> > const& nco
    ()
    const
    { return _nco; }

  //! @brief Reset NCO
  void reset_nco
    ()
    { std::get<0>(_nco).clear(); std::get<1>(_nco).clear(); }

  //! @brief Define NCO w.r.t. continuous variables only
  bool set_nco
    ( unsigned const* tvar=nullptr, bool const BADIFF=true );

  //! @brief Private methods to block default compiler methods
  BASE_NLP( BASE_NLP const& ) = delete;
  BASE_NLP& operator=( BASE_NLP const& ) = delete;
};

inline bool
BASE_NLP::set_nco
( unsigned const* tvar, bool const BADIFF )
{
  reset_nco();
  if( !std::get<0>(_obj).size() )
    return false;

  // Expressions of Lagrangian function and multiplier scaling condition
  FFVar lagr = 0., scal = -1.;
  switch( std::get<0>(_obj)[0] ){
   case BASE_OPT::MIN:
    lagr += std::get<2>(_obj)[0] * std::get<1>(_obj)[0];
    scal += std::get<2>(_obj)[0];
    break;
   case BASE_OPT::MAX:
    lagr -= std::get<2>(_obj)[0] * std::get<1>(_obj)[0];
    scal += std::get<2>(_obj)[0];
    break;
  }
  for( unsigned ic=0; ic<std::get<0>(_ctr).size(); ++ic ){
    switch( std::get<0>(_ctr)[ic] ){
     case BASE_OPT::EQ:
      lagr += std::get<2>(_ctr)[ic] * std::get<1>(_ctr)[ic];
      scal += sqr( std::get<2>(_ctr)[ic] );
      break;
     case BASE_OPT::LE:
      lagr += std::get<2>(_ctr)[ic] * std::get<1>(_ctr)[ic];
      scal += std::get<2>(_ctr)[ic];
      break;
     case BASE_OPT::GE:
      lagr -= std::get<2>(_ctr)[ic] * std::get<1>(_ctr)[ic];
      scal += std::get<2>(_ctr)[ic];
      break;
    }
  }
#ifdef CANON__BASE_NLP__DEBUG
  std::cout << "_var.size = " << _var.size() << ", _varlm.size = " << _varlm.size() << std::endl;
#endif
  assert(_var.size() == _varlm.size() );
  assert(_var.size() == _varum.size() );
  for( unsigned ip=0; ip<_var.size(); ip++ ){
    // Only accout for finite bounds on continuous variables in Lagrangian function
    if( tvar && tvar[ip] ) continue;
    if( _varub[ip] < BASE_OPT::INF ){
      lagr += _varum[ip] * _var[ip];
      scal += _varum[ip];
    }
    if( _varlb[ip] > -BASE_OPT::INF ){
      lagr -= _varlm[ip] * _var[ip];
      scal += _varlm[ip];
    }
  }
  
  // Multipliers normalization (all multipliers between [0,1])
  std::get<0>(_nco).push_back( BASE_OPT::EQ );
  std::get<1>(_nco).push_back( scal );
#ifdef CANON__BASE_NLP__DEBUG
  std::cout << "scaling:";
  _dag->output( _dag->subgraph( 1, &scal ) );
#endif

  // Lagrangian stationarity conditions (w.r.t. continuous variables only)
  std::vector<FFVar> vPCNT;
  for( unsigned ip=0; ip<_var.size(); ip++ ){
    if( tvar && tvar[ip] ) continue;
    vPCNT.push_back( _var[ip] );
  }
  FFVar const* dlagr = nullptr;
  if( !BADIFF ) // Forward differentiation
    dlagr = _dag->FAD( 1, &lagr, vPCNT.size(), vPCNT.data() );
  else          // Backward differentiation
    dlagr = _dag->BAD( 1, &lagr, vPCNT.size(), vPCNT.data() );
  for( unsigned ip=0; ip<vPCNT.size(); ip++ ){
    std::get<0>(_nco).push_back( BASE_OPT::EQ );
    std::get<1>(_nco).push_back( dlagr[ip] );
#ifdef CANON__BASE_NLP__DEBUG
    std::cout << "dLagr/d" << vPCNT[ip] << ":";
    _dag->output( _dag->subgraph( 1, dlagr+ip ) );
#endif
  }
  delete[] dlagr;

  // Complementarity slackness conditions (continuous parameters only)
  // TO DO: ONLY ENFORCE IF BOUND IS FINITE!!!
  for( unsigned ip=0; ip<_var.size(); ip++ ){
    if( tvar && tvar[ip] ) continue;
    if( _varub[ip] < BASE_OPT::INF ){
      std::get<0>(_nco).push_back( BASE_OPT::EQ );
      std::get<1>(_nco).push_back( _varum[ip] * ( _var[ip] - _varub[ip] ) );
    }
    if( _varlb[ip] > -BASE_OPT::INF ){
      std::get<0>(_nco).push_back( BASE_OPT::EQ );
      std::get<1>(_nco).push_back( _varlm[ip] * ( _var[ip] - _varlb[ip] ) );
    }
  }
  for( unsigned ic=0; ic<std::get<0>(_ctr).size(); ++ic ){
    switch( std::get<0>(_ctr)[ic] ){
     case BASE_OPT::EQ:
      break;
     case BASE_OPT::LE:
     case BASE_OPT::GE:
      std::get<0>(_nco).push_back( BASE_OPT::EQ );
      std::get<1>(_nco).push_back( std::get<2>(_ctr)[ic] * std::get<1>(_ctr)[ic] );
      break;
    }
  }
  return true;
}

} // end namescape mc

#endif

