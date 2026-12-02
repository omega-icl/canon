// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

#include <iostream>
#include <vector>
#include "reader.hpp"

int main
( int argc, char** argv )
{
/*
  std::cout << "OP1POW: " << (void*)r_ops_ASL[OP1POW] << '\n';
  std::cout << "OP2POW: " << (void*)r_ops_ASL[OP2POW] << '\n';
  std::cout << "OPPOW:  " << (void*)r_ops_ASL[OPPOW]  << '\n';
  std::cout << "OP77:   " << (void*)r_ops_ASL[77]     << '\n';
*/

  // 1. Instantiate the AMPLIO class
  mc::ModelReader model;

  // 2. Define the input file (using the file you uploaded)
  std::string filename = "ex6_1_4.gms"; //"ex14_2_8.nl";
    
  // Check if user provided a filename argument
  if( argc > 1 ){
    filename = argv[1];
  }

  std::cout << "Attempting to read: " << filename << std::endl;

  // 3. Call the read method
  // Arguments: filename, initialize(false), display_logs(true)
  // Note: This requires the 'ampl' executable in your PATH to convert .mod to .nl
  bool success;
  try{
    success = model.read( filename, true, true );
  }

  catch( mc::ModelReader::Exceptions& e ){
    std::cerr << "Error " << e.ierr() << " in ModelReader:" << std::endl
              << e.what() << std::endl;
    success = false;
  }

  if( success ){
    std::cout << "\n--- Model Loaded Successfully ---" << std::endl;
        
    // You can now access the DAG or variables via BASE_NLP methods
    // For example, accessing the underlying DAG:
    // mc::FFGraph* dag = model.dag; 
        
    // Or simply print bounds as a test (accessible via BASE_NLP vectors)
    // Note: In a real scenario, you would inspect _varlb, _varub, etc.
    std::cout << "Model processing complete." << std::endl;
  }

  else{
    std::cerr << "Failed to read the model." << std::endl;
    return 1;
  }

  return 0;
}
