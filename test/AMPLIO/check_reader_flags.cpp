// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

// Read a model through mc::ModelReader and print the outcome: read flag and numbers of variables
// and constraints, or the exception. The argument --presolve turns the presolve of AMPL on for
// the files that follow it (mc::AMPLIO::options.PRESOLVE)
#include <cstring>
#include "reader.hpp"
struct R : mc::ModelReader {
  using mc::ModelReader::read;
  size_t nvar() const { return mc::BASE_NLP::var().size(); }
  size_t nctr() const { return std::get<1>( mc::BASE_NLP::ctr() ).size(); }
};
int main( int argc, char** argv ){
  for( int i=1; i<argc; i++ ){
    if( !std::strcmp( argv[i], "--presolve" ) ){ mc::AMPLIO::options.PRESOLVE = true; continue; }
    R r;
    try{
      bool ok = r.read( argv[i], true );
      std::cout << argv[i] << ": read " << ( ok? "true": "false" ) << "  " << r.nvar() << " variables, " << r.nctr() << " constraints" << std::endl;
    }
    catch( mc::ModelReader::Exceptions& e ){ std::cout << argv[i] << ": " << e.what() << std::endl; }
    catch( std::exception& e ){ std::cout << argv[i] << ": exception " << e.what() << std::endl; }
  }
}
