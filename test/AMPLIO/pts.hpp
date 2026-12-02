// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

// Deterministic evaluation points shared by the ASL and MP dump programs
#include <vector>
#include <cmath>
#include <cstdint>
#include <algorithm>
inline std::vector<std::vector<double>> make_points
( std::vector<double> const& lb, std::vector<double> const& ub, std::vector<double> const& x0, int npts=3 )
{
  uint64_t s = 88172645463325252ull;
  auto rnd = [&](){ s ^= s << 13; s ^= s >> 7; s ^= s << 17; return (s >> 11) * (1.0/9007199254740992.0); };
  size_t const n = lb.size();
  std::vector<std::vector<double>> P;
  for( int k=0; k<npts; k++ ){
    std::vector<double> x( n );
    for( size_t i=0; i<n; i++ ){
      double l = lb[i] < -1e20 ? -HUGE_VAL : lb[i], u = ub[i] > 1e20 ? HUGE_VAL : ub[i];
      double c = std::min( std::max( 0.3, l ), u );            // centre: 0.3 moved into the bounds
      double w = std::min( u - l, 4. );                         // width at most 4
      if( !(w > 0) ) { x[i] = c; continue; }
      double lo = std::max( l, c - w/2 ), hi = std::min( u, lo + w );
      lo = std::max( l, hi - w );
      x[i] = lo + ( hi - lo ) * rnd();
    }
    if( k == 0 && x0.size() == n && std::any_of( x0.begin(), x0.end(), []( double v ){ return v != 0.; } ) ) x = x0;
    P.push_back( x );
  }
  return P;
}
