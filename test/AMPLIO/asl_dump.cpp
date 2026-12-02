// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

// Dump an .nl model as ASL sees it: variables, rows, objective, values and gradients at fixed points
#include <cstdio>
#include <cstring>
#include <vector>
#include <string>
#include "pts.hpp"
extern "C" {
#include "asl.h"
}
static void pr( double v ){ if( std::isnan(v) ) printf( " nan" ); else printf( " %.17g", v ); }
int main( int argc, char** argv )
{
  ASL* asl = ASL_alloc( ASL_read_fg );
  std::string stub( argv[1] );
  if( stub.size() > 3 && stub.substr( stub.size()-3 ) == ".nl" ) stub.resize( stub.size()-3 );
  std::vector<char> buf( stub.begin(), stub.end() ); buf.push_back( 0 );
  FILE* nl = jac0dim( buf.data(), (fint)stub.size() );
  if( !nl ){ printf( "ERROR open\n" ); return 1; }
  want_xpi0 = 1; want_deriv = 1;
  if( fg_read( nl, 0 ) ){ printf( "ERROR read\n" ); return 1; }
  int const nv = n_var, nc = n_con;
  std::vector<char> disc( nv, 0 );
  auto tail = [&]( int end, int cnt ){ for( int k=end-cnt; k<end; k++ ) if( k>=0 && k<nv ) disc[k] = 1; };
  tail( nlvb, nlvbi ); tail( nlvc, nlvci ); tail( nlvo, nlvoi ); tail( nv, nbv+niv );
  std::vector<double> lb( nv ), ub( nv ), x0;
  if( X0 ) x0.assign( X0, X0+nv );
  for( int i=0; i<nv; i++ ){
    lb[i] = LUv[2*i]; ub[i] = LUv[2*i+1];
    printf( "V %d", i ); pr( lb[i] ); pr( ub[i] ); printf( " %d", (int)disc[i] );
    if( X0 ) pr( X0[i] ); else printf( " none" );
    char* nm = var_name( i ); printf( " %s\n", nm ? nm : "?" );
  }
  for( int i=0; i<nc; i++ ){
    printf( "C %d", i ); pr( LUrhs[2*i] ); pr( LUrhs[2*i+1] );
    char* nm = con_name( i ); printf( " %s\n", nm ? nm : "?" );
  }
  printf( "O %d %d\n", n_obj, n_obj ? (int)objtype[0] : -1 );
  printf( "L %d %d\n", n_lcon, n_cc );
  auto P = make_points( lb, ub, x0 );
  std::vector<double> g( nv );
  for( size_t k=0; k<P.size(); k++ ){
    double* x = P[k].data();
    if( n_obj ){ fint ne = 0; double f = objval( 0, x, &ne ); printf( "F %zu", k ); pr( ne ? NAN : f ); printf( "\n" ); }
    for( int i=0; i<nc; i++ ){ fint ne = 0; double c = conival( i, x, &ne ); printf( "G %zu %d", k, i ); pr( ne ? NAN : c ); printf( "\n" ); }
    if( k ) continue;
    if( n_obj ){ fint ne = 0; objgrd( 0, x, g.data(), &ne );
      for( int j=0; j<nv; j++ ) if( ne || g[j] != 0. ){ printf( "DO %d", j ); pr( ne ? NAN : g[j] ); printf( "\n" ); } }
    for( int i=0; i<nc; i++ ){ fint ne = 0; std::fill( g.begin(), g.end(), 0. ); congrd( i, x, g.data(), &ne );
      for( int j=0; j<nv; j++ ) if( ne || g[j] != 0. ){ printf( "DC %d %d", i, j ); pr( ne ? NAN : g[j] ); printf( "\n" ); } }
  }
  return 0;
}
