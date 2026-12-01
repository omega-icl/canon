// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

#undef  CANON__MINLGO_PREPROCESS_DEBUG
#undef  CANON__MINLPBND_DEBUG_SCQ
#undef  CANON__MINLPBND_SHOW_REDUC
#undef  CANON__MINLPBND_SHOW_BREAKPTS
#undef  CANON__SQUAD_DEBUG_CHECK

#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <csignal>

#ifdef MC__USE_PROFIL
 #include "mcprofil.hpp"
 typedef INTERVAL I;
#else
 #ifdef MC__USE_BOOST
  #include "mcboost.hpp"
   typedef boost::numeric::interval_lib::save_state<boost::numeric::interval_lib::rounded_transc_opp<double>> T_boost_round;
   typedef boost::numeric::interval_lib::checking_base<double> T_boost_check;
   typedef boost::numeric::interval_lib::policies<T_boost_round,T_boost_check> T_boost_policy;
   typedef boost::numeric::interval<double,T_boost_policy> I;
 #else
  #ifdef MC__USE_FILIB
   #include "mcfilib.hpp"
   typedef filib::interval<double> I;
  #else
   #include "interval.hpp"
   typedef mc::Interval I;
  #endif
 #endif
#endif

// The NLP and MIP solvers are selected at run time, among those compiled in: see the keys
// MIPSOLVER and NLPSOLVER of the option file
#include "minlgo.hpp"
typedef mc::MINLGO<I> MINLGO;
MINLGO MINLP;

static
void
signalHandler
( int signum )
{
  std::cout << "Interrupt signal (" << signum << ") received.\n";
  MINLP.interrupt();
  exit( signum );
}

static
std::string header_usage
( std::string exec )
{
  std::ostringstream os;
  os << "Usage: " << exec << " [OPTION]... MODELFILE" << std::endl
     << "Run global optimizer CANON on model MODELFILE (GAMS model .gms, or AMPL model .mod or .nl)." << std::endl
     << "The solver options below may also be given on the command line as --KEY VALUE, where" << std::endl
     << "they take precedence over the option file." << std::endl
     << std::endl
     << "Mandatory arguments to long options are mandatory for short options too";
  return os.str();
}

int main
( int argc, char* argv[] )
{
  signal( SIGINT, signalHandler );

  ////////////////////////////////////////////////////////////
  // PARSE COMMAND LINE
  opt::options_description cli_main( header_usage( argv[0] ) );
  cli_main.add_options()
    ( "option-file,o", opt::value<std::string>(), "load option file" )
    ( "gams-verbose,v", "verbose model reader" )
    ( "help,h", "display help and exit" )
    ;

  opt::options_description cli_hidden;
  cli_hidden.add_options()
    ( "gams-model", opt::value<std::string>(), "load model file" )
    ;

  opt::options_description const& cli_user = MINLP.options.user_options();

  opt::options_description cli_all;
  cli_all.add( cli_main );
  cli_all.add( cli_hidden );
  cli_all.add( cli_user );

  opt::positional_options_description cli_pos;
  cli_pos.add( "gams-model", -1 );

  // The values of the solver options are set below, after those of the option file
  opt::variables_map map_main;
  try{
    opt::store( opt::command_line_parser( argc, argv ).options( cli_all ).positional( cli_pos ).run(),
                map_main);
  }
  catch( const opt::error& e ){
    std::cerr << "Error: " << e.what() << std::endl;
    return MINLGO::STATUS::ABORTED;
  }

  if( map_main.count( "help" ) )
  {
    std::cout << cli_main << std::endl
              << cli_user << std::endl;
    return MINLGO::STATUS::SUCCESSFUL;
  }

  if( !map_main.count( "gams-model" ) )
  {
    std::cerr << "Error: model file missing" << std::endl;
    return MINLGO::STATUS::ABORTED;
  }
  std::string const MODELFILE = map_main["gams-model"].as<std::string>();

  ////////////////////////////////////////////////////////////
  // PARSE OPTION FILE, THEN THE OPTIONS OF THE COMMAND LINE
  std::ofstream logfile;
  if( map_main.count( "option-file" ) )
  {
    std::string optionfilename = map_main["option-file"].as<std::string>();
    if( !MINLP.options.read( optionfilename, logfile, std::cerr, &map_main ) ){
      std::cerr << "# Exit: Error loading option file " << optionfilename << std::endl;
      return MINLGO::STATUS::ABORTED;
    }
  }
  else if( !MINLP.options.set( map_main, std::cerr ) ){
    std::cerr << "# Exit: Error in the options of the command line" << std::endl;
    return MINLGO::STATUS::ABORTED;
  }

  ////////////////////////////////////////////////////////////
  std::cout << "# USING INTERVAL LIBRARY: ";
#ifdef MC__USE_PROFIL
  std::cout << "PROFIL/BIAS " << std::endl << std::endl;
#else
 #ifdef MC__USE_FILIB
  std::cout << "FILIB++" << std::endl << std::endl;
 #else
  #ifdef MC__USE_BOOST
  std::cout << "BOOST" << std::endl << std::endl;
  #else
  std::cout << "MC++ (NON-VERIFIED)" << std::endl << std::endl;
  #endif
 #endif
#endif

  int flag = MINLGO::STATUS::ABORTED;
  try{
    ////////////////////////////////////////////////////////////
    // READ MODEL
    std::cout << "# READING MODEL..." << std::endl;
    if( !MINLP.read( MODELFILE, false, map_main.count( "gams-verbose" ) ) ){
      std::cerr << "# Exit: Error reading model file" << std::endl;
      return MINLGO::STATUS::ABORTED;
    }

    ////////////////////////////////////////////////////////////
    // SET-UP AND PRESOLVE MODEL
    std::cout << "# SETTING UP MODEL IN CANON..." << std::endl;
    MINLP.setup();
    std::ostream& os = logfile.is_open()? logfile: std::cout;
    std::cout << "# PRESOLVING MODEL IN CANON..." << std::endl;
    flag = MINLP.presolve( nullptr, nullptr, nullptr, os );
    switch( flag ){
//      case MINLGO::STATUS::INFEASIBLE:
//        if( logfile.is_open() ) logfile.close();
//        std::cerr << "# Exit: model was proven infeasible during preprocessing" << std::endl;
//        return flag;
//      case MINLGO::STATUS::UNBOUNDED:
//        if( logfile.is_open() ) logfile.close();
//        std::cerr << "# Exit: model could not be bounded during preprocessing" << std::endl;
//        return flag;
      case MINLGO::STATUS::INTERRUPTED:
        if( logfile.is_open() ) logfile.close();
        std::cerr << "# Exit: model preprocessing was interrupted" << std::endl;
        return flag;
      case MINLGO::STATUS::FAILED:
      case MINLGO::STATUS::ABORTED:
        if( logfile.is_open() ) logfile.close();
        std::cerr << "# Exit: model preprocessing failed" << std::endl;
        return flag;
      default:
        break;
    }

    ////////////////////////////////////////////////////////////
    // EXPORT/OPTIMIZE MODEL
    flag = MINLGO::STATUS::SUCCESSFUL;
    if( !MINLP.GAMSexport( false, os ) )
      flag = MINLP.optimize( os );
    if( MINLP.options.DISPLEVEL >= 1 )
      MINLP.stats.display();
  }

  // A solver that is not compiled in, a strategy that the MIP solver cannot run, ...
  catch( MINLGO::Exceptions& e ){
    std::cerr << "# Exit: " << e.what() << std::endl;
    flag = MINLGO::STATUS::ABORTED;
  }
  catch( MINLGO::MIP::Exceptions& e ){
    std::cerr << "# Exit: " << e.what() << std::endl;
    flag = MINLGO::STATUS::ABORTED;
  }
  catch( MINLGO::NLP::Exceptions& e ){
    std::cerr << "# Exit: " << e.what() << std::endl;
    flag = MINLGO::STATUS::ABORTED;
  }
  catch( mc::MINLPSLV<I>::Exceptions& e ){
    std::cerr << "# Exit: " << e.what() << std::endl;
    flag = MINLGO::STATUS::ABORTED;
  }
  catch( mc::MINLPREF<I>::Exceptions& e ){
    std::cerr << "# Exit: " << e.what() << std::endl;
    flag = MINLGO::STATUS::ABORTED;
  }
  catch( mc::ModelReader::Exceptions& e ){
    std::cerr << "# Exit: " << e.what() << std::endl;
    flag = MINLGO::STATUS::ABORTED;
  }
  catch( std::exception const& e ){
    std::cerr << "# Exit: " << e.what() << std::endl;
    flag = MINLGO::STATUS::ABORTED;
  }

  if( logfile.is_open() ) logfile.close();
  return flag;
}
