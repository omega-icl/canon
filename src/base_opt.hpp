// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

#ifndef CANON__BASE_OPT_HPP
#define CANON__BASE_OPT_HPP

#include <vector>
#include <cmath>
#include <chrono>

namespace mc
{
//! @brief Wall-clock time in seconds, from a monotonic clock: the time limits of the solvers and the timings of
//! their statistics are differences of two readings.  std::chrono's, and not MC++'s mctime.hpp, which reads the POSIX
//! clocks (sys/resource.h, sys/time.h) that Windows has not
inline double
wallclock()
{
  return std::chrono::duration<double>( std::chrono::steady_clock::now().time_since_epoch() ).count();
}

//! @brief C++ base class for definition of optimization problems
////////////////////////////////////////////////////////////////////////
//! mc::BASE_OPT is a C++ base class for definition of the objective 
//! and constraint functions participating in optimization problems.
////////////////////////////////////////////////////////////////////////
class BASE_OPT
{
public:

  //! @brief Infinity
  static double INF;

  //! @brief Enumeration type for objective function
  enum t_OBJ{
    MIN=0,	//!< Minimization
    MAX		//!< Maximization
  };

  //! @brief Enumeration type for constraints
  enum t_CTR{
    EQ=0,	//!< Equality constraint
    LE,		//!< Inequality constraint
    GE		//!< Inequality constraint
  };

  //! @brief Power of two by which to multiply a linear row whose <a>n</a> coefficients <a>coef</a> are all below 0.5 in magnitude, so that the largest one comes into [0.5,1). An LP solver discards the coefficients under a threshold (1e-13 in GUROBI, 1e-9 in HIGHS), and a row whose coefficients are all small then loses terms that matter in it; multiplying by a power of two changes no digit. Returns 1, for a row to leave as it is, when a coefficient is 0.5 or more in magnitude, when none is nonzero, or when <a>bmax</a>, the largest magnitude among the finite sides of the row, would reach <a>binf</a> once multiplied, the value from which a solver takes a side as infinite
  static double row_scale
    ( unsigned const n, double const* coef, double const bmax=0., double const binf=1e20 )
    {
      double amax = 0.;
      for( unsigned k=0; k<n; ++k )
        if( std::fabs( coef[k] ) > amax ) amax = std::fabs( coef[k] );
      if( !( amax > 0. ) || !( amax < 0.5 ) ) return 1.;
      int e;
      std::frexp( amax, &e );
      double const scal = std::ldexp( 1., -e );
      return bmax * scal < binf? scal: 1.;
    }

  //! @brief Terms of the linear row <a>lo</a> <= sum_k <a>coef</a>[k] x[<a>var</a>[k]] <= <a>up</a> that an LP solver would discard: a solver drops a coefficient under its threshold <a>thres</a> (at it too with <a>inclusive</a>) also where other coefficients of the row are large, which leaves a row that need not hold where the cut does. Each such term is moved into the bounds of the row instead, with the range [l,u] = <a>range</a>(k) of its variable, rounded outward, so that the row still holds wherever the cut does; a side of the row becomes infinite -- <a>inf</a> or -<a>inf</a>, the value from which the solver takes a side as infinite -- where a range is not bounded or the side reaches that value. The other terms are written to <a>keepvar</a> and <a>keepcoef</a>. Returns false, with nothing changed or written, if no coefficient is under the threshold
  template <typename I, typename RANGE>
  static bool move_small_terms
    ( unsigned const n, I const* var, double const* coef, RANGE const& range, double const thres,
      bool const inclusive, double& lo, double& up, double const inf, std::vector<I>& keepvar,
      std::vector<double>& keepcoef )
    {
      auto small = [&]( double const c ){
        return c != 0. && ( inclusive? std::fabs( c ) <= thres: std::fabs( c ) < thres ); };
      unsigned k = 0;
      while( k < n && !small( coef[k] ) ) ++k;
      if( k == n ) return false;
      keepvar.clear();
      keepcoef.clear();
      for( k=0; k<n; ++k ){
        double const c = coef[k];
        if( !small( c ) ){
          keepvar.push_back( var[k] );
          keepcoef.push_back( c );
          continue;
        }
        // range [tl,tu] of the term c*x, rounded outward
        auto const [xl, xu] = range( k );
        double const tl = std::nextafter( c > 0.? c*xl: c*xu, -HUGE_VAL );
        double const tu = std::nextafter( c > 0.? c*xu: c*xl,  HUGE_VAL );
        if( lo > -inf )
          lo = ( std::isfinite( tu ) && std::fabs( tu ) < inf )? std::nextafter( lo - tu, -HUGE_VAL ): -inf;
        if( up <  inf )
          up = ( std::isfinite( tl ) && std::fabs( tl ) < inf )? std::nextafter( up - tl,  HUGE_VAL ):  inf;
        if( lo <= -inf ) lo = -inf;
        if( up >=  inf ) up =  inf;
      }
      return true;
    }

  //! @brief Class constructor
  BASE_OPT()
    {}

  //! @brief Class destructor
  virtual ~BASE_OPT()
    {}

protected:
  //! @brief Private methods to block default compiler methods
  BASE_OPT(const BASE_OPT&) = delete;
  BASE_OPT& operator=(const BASE_OPT&) = delete;
};

inline double BASE_OPT::INF = 1E30;
}

#include <iostream>
#include <iomanip>

namespace mc
{
//! @brief C++ structure for holding the solution of optimization models
////////////////////////////////////////////////////////////////////////
//! mc::SOLUTION_OPT is a C++ structure for holding the solution of 
//! optimization models, including variables, cost and constraint
//! functions and multiplers.
////////////////////////////////////////////////////////////////////////
struct SOLUTION_OPT
{
  //! @brief Default constructor
  SOLUTION_OPT
    ( int stat_ = -999 )
    : stat( stat_ )
    {}
  //! @brief Destructor
  ~SOLUTION_OPT
    ()
    {}
  //! @brief Copy constructor
  SOLUTION_OPT
    ( const SOLUTION_OPT &sol )
    : stat( sol.stat ), p( sol.p ), x( sol.x ), ux( sol.ux ), f( sol.f ), uf( sol.uf )
    {}

  SOLUTION_OPT& operator=
    ( SOLUTION_OPT const& sol )
    { stat = sol.stat; p = sol.p; x = sol.x; ux = sol.ux; f = sol.f; uf = sol.uf; 
      return *this; }

  //! @brief Resets the solution fields
  void reset
    ( int const stat_ = -999 )
    { stat = stat_; p.clear(); x.clear(); ux.clear(); f.clear(); uf.clear(); }

  //! @brief Solver status
  int stat;
  //! @brief Parameter values
  std::vector<double> p;
  //! @brief Variable values
  std::vector<double> x;
  //! @brief Variable bound multipliers
  std::vector<double> ux;
  //! @brief Function values  
  std::vector<double> f;
  //! @brief Function multipliers
  std::vector<double> uf;
};

inline
std::ostream&
operator<<
( std::ostream& out, SOLUTION_OPT const& sol )
{
  std::cout << "STATUS: " << sol.stat << std::endl;
  std::cout << std::scientific << std::setprecision(6) << std::right;
  for( unsigned int i=0; i<sol.p.size(); i++ ){
    std::cout << "P[" << i << "]:  LEVEL = " << std::setw(13) << sol.p[i];
    std::cout << std::endl;
  }
  for( unsigned int i=0; i<sol.x.size(); i++ ){
    std::cout << "X[" << i << "]:  LEVEL = " << std::setw(13) << sol.x[i];
    if( i < sol.ux.size() )
      std::cout << "  MARGINAL = " << std::setw(13) << sol.ux[i];
    std::cout << std::endl;
  }
  for( unsigned int j=0; j<sol.f.size(); j++ ){
    std::cout << "F[" << j << "]:  LEVEL = " << std::setw(13) << sol.f[j];
    if( j < sol.uf.size() )
      std::cout << "  MARGINAL = " << std::setw(13) << sol.uf[j];
    std::cout << std::endl;
  }
  return out;
}

} // end namescape mc

#endif

