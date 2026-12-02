// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

#include "amplio.hpp"
struct R : mc::AMPLIO { using mc::AMPLIO::read; };
int main( int argc, char** argv ){
  R r;
  r.read( argv[1], true ); std::cout << "first:  vars " << r.var().size() << "  constraints " << std::get<1>( r.ctr() ).size() << "  objectives " << std::get<1>( r.obj() ).size() << std::endl;
  r.read( argv[2], true ); std::cout << "second: vars " << r.var().size() << "  constraints " << std::get<1>( r.ctr() ).size() << "  objectives " << std::get<1>( r.obj() ).size() << std::endl;
  for( auto const& c : std::get<1>( r.ctr() ) ) if( c.dag() && c.dag() != r.dag() ){ std::cout << "constraint on a deleted DAG\n"; break; }
}
