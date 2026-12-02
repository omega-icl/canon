// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

// Dump an .nl model as read by mc::AMPLIO (AMPL MP): variables, stored constraints, values and gradients
#include <cstdio>
#include "amplio.hpp"
#include "pts.hpp"
struct R : mc::AMPLIO {
  using mc::AMPLIO::read; using mc::AMPLIO::_varini; using mc::AMPLIO::_varname; using mc::AMPLIO::_ctrname;
  using mc::AMPLIO::_nctr;
};
static void pr( double v ){ if( std::isnan(v) ) std::printf( " nan" ); else std::printf( " %.17g", v ); }
int main( int argc, char** argv )
{
  R r;
  try{ if( !r.read( argv[1], true, argc > 2 ? 1 : 0 ) ){ std::printf( "ERROR read returned false\n" ); return 1; } }
  catch( std::exception const& e ){ std::printf( "ERROR %s\n", e.what() ); return 1; }
  auto const& X = r.var(); size_t const nv = X.size();
  std::vector<double> lb( r.varlb() ), ub( r.varub() );
  for( size_t i=0; i<nv; i++ ){
    std::printf( "V %zu", i ); pr( lb[i] ); pr( ub[i] ); std::printf( " %u", r.vartyp()[i] );
    if( !r._varini.empty() ) pr( r._varini[i] ); else std::printf( " none" );
    std::printf( " %s\n", r._varname[i].c_str() );
  }
  for( size_t i=0; i<r._ctrname.size(); i++ ) std::printf( "CN %zu %s\n", i, r._ctrname[i].c_str() );
  auto const& CT = std::get<0>( r.ctr() ); auto const& C = std::get<1>( r.ctr() );
  for( size_t j=0; j<C.size(); j++ ) std::printf( "K %zu %d\n", j, (int)CT[j] );
  auto const& OT = std::get<0>( r.obj() ); auto const& O = std::get<1>( r.obj() );
  std::printf( "O %zu %d\n", O.size(), O.size() ? (int)OT[0] : -1 );
  std::vector<mc::FFVar> F; if( O.size() ) F.push_back( O[0] ); F.insert( F.end(), C.begin(), C.end() );
  std::vector<double> x0; if( !r._varini.empty() ) x0 = r._varini;
  // constant functions (no DAG) are evaluated directly
  auto P = make_points( lb, ub, x0 );
  std::vector<double> f( F.size() );
  mc::FFGraph* dag = r.dag();
  for( size_t k=0; k<P.size(); k++ ){
    for( size_t j=0; j<F.size(); j++ ){
      if( F[j].cst() ){ f[j] = F[j].num().val(); continue; }
      try{ dag->eval( 1, &F[j], &f[j], nv, X.data(), P[k].data() ); } catch(...){ f[j] = NAN; }
      if( !std::isfinite( f[j] ) ) f[j] = NAN;
    }
    size_t j = 0;
    if( O.size() ){ std::printf( "F %zu", k ); pr( f[j++] ); std::printf( "\n" ); }
    for( size_t i=0; i<C.size(); i++, j++ ){ std::printf( "H %zu %zu", k, i ); pr( f[j] ); std::printf( "\n" ); }
    if( k ) continue;
    // first derivatives, sparse forward mode
    std::vector<mc::FFVar> Fv; std::vector<size_t> idx;
    for( size_t j=0; j<F.size(); j++ ) if( !F[j].cst() ){ Fv.push_back( F[j] ); idx.push_back( j ); }
    if( Fv.empty() ) continue;
    auto [ne, ri, ci, D] = dag->SFAD( Fv.size(), Fv.data(), nv, X.data() );
    std::vector<double> d( ne );
    if( ne ) try{ dag->eval( ne, D, d.data(), nv, X.data(), P[0].data() ); } catch(...){ std::fill( d.begin(), d.end(), NAN ); }
    for( unsigned e=0; e<ne; e++ ){
      size_t const jj = idx[ri[e]];
      if( O.size() && jj == 0 ) std::printf( "DO %u", ci[e] ); else std::printf( "DH %zu %u", jj - ( O.size() ? 1 : 0 ), ci[e] );
      pr( std::isfinite( d[e] ) ? d[e] : NAN ); std::printf( "\n" );
    }
    delete[] ri; delete[] ci; delete[] D;
  }
  return 0;
}
