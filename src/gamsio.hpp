// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

#ifndef CANON__GAMSIO_HPP
#define CANON__GAMSIO_HPP

// Build flag: CANON__WITH_GAMS, whose value is the GAMS system directory, as in
// -DCANON__WITH_GAMS=\"/opt/gams54.5_linux_x64_64_sfx\", or the gams executable itself; without a
// value (-DCANON__WITH_GAMS), the gams executable of a directory added with
// mc::extcall::add_search_path( "gams", dir ) -- e.g. by the Python module canon, that of the package
// gamspy_base --, or else the one found in the PATH. At run time, the environment variable GAMS_EXE,
// where set, takes the place of that value. The calls to gams go through extcall.hpp, which works
// with /bin/sh (Linux, macOS) and cmd.exe (MS-Windows)
//
// Two routes read the model that GAMS compiles (mc::GAMSIO::options.ROUTE):
// - NL, the default with the AMPL MP library (CANON__WITH_MP): the solver CONVERT of GAMS writes the
//   model as an AMPL .nl file, which mc::AMPLIO reads. Nothing of GAMS is loaded into the program
// - API, the default without AMPL MP: GAMS writes its model instance, read through the GAMS C API,
//   whose libraries are loaded from the directory of the gams executable
// On both routes the expressions are built in the DAG in the form of mc::AMPLIO::options.FORM
#if defined (CANON__WITH_GAMS)
#include <cassert>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <list>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <system_error>
#include <vector>
#include "extcall.hpp"
 
// Include GAMS header
// Ensure the GAMS include directory is in your include path
extern "C" {
  #include "gmomcc.h"
  #include "gevmcc.h"
  #include "palmcc.h"
  #include "GamsNLinstr.h"
}
#define CANON__GAMS_SSSIZE 256
#endif

#include "ffexpr.hpp"
#include "base_nlp.hpp"
#include "amplio.hpp"   // route NL: the .nl file that GAMS writes is read by mc::AMPLIO (with CANON__WITH_MP)

#undef CANON__GAMSIO_DEBUG
#undef CANON__GAMSIO_TRACE

namespace mc
{

//! @brief C++ class for importing a GAMS model into CANON
////////////////////////////////////////////////////////////////////////
//! mc::GAMSIO is a C++ class for importing a GAMS model into
//! CANON. The gams executable compiles the model, which is then read
//! by one of two routes, selected with mc::GAMSIO::options.ROUTE:
//! - mc::GAMSIO::NL (the default with the AMPL MP library,
//!   CANON__WITH_MP): the solver CONVERT of GAMS writes the model as
//!   an AMPL .nl file, with the names of its variables and equations,
//!   which mc::AMPLIO reads. Nothing of GAMS is loaded into the
//!   program. CONVERT does not write every model as a .nl file: not
//!   one with the function errorf, entropy, sigmoid, sign or
//!   signpower, or with semicontinuous or semi-integer variables; the
//!   read then fails with its message. A model that calls arctan2 or
//!   centropy, which CONVERT (GAMS 54.7, 55.1) writes as other
//!   expressions, is refused.
//!   An inequality is held as an expression that is at least zero
//!   (<a>BASE_OPT::GE</a>), as for an AMPL model
//! - mc::GAMSIO::API (the default without AMPL MP): GAMS writes its
//!   model instance, read through the GAMS model object (GMO) with the
//!   GAMS C API (header files gmomcc.h, gevmcc.h) and GAMSLink in COIN
//!   (header files GamsNLinstr.h, GamsCompatibility.h). The GAMS
//!   libraries are loaded into the program from the directory of the
//!   gams executable; on Linux they need the C++ runtime library
//!   (libstdc++) of the program to be as recent as their own. The
//!   implementation is heavily inspired by the GMO file reader by
//!   Stefan Vigerske for the solver SCIP (C files reader_gmo.h,
//!   reader_gmo.c, reader_gms.h, reader_gms.c; see
//!   https://scip.zib.de/doc/html/).
//! .
//! Both routes give the same variables, with their names, bounds,
//! types and initial values, and the same objective and constraints,
//! possibly in another order and with the opposite sign for an
//! inequality. On both, the constant factors of the products are
//! gathered in one coefficient unless mc::AMPLIO::options.FORM is
//! mc::AMPLIO::ASIS, so that 3*x*y*z and x*(5*y)*w share the
//! operation x*y, on which the relaxations depend.
////////////////////////////////////////////////////////////////////////
class GAMSIO:
  public virtual BASE_NLP,
  protected virtual AMPLIO
{
protected:

  using BASE_NLP::_var;
  using BASE_NLP::_vartyp;
  using BASE_NLP::_varlb;
  using BASE_NLP::_varub;
  using BASE_NLP::_varlm;
  using BASE_NLP::_varum;

  using BASE_NLP::set_obj;
  using BASE_NLP::add_ctr;

public:

  using BASE_NLP::dag;
  using BASE_NLP::var;
  using BASE_NLP::vartyp;
  using BASE_NLP::varlb;
  using BASE_NLP::varub;
  using BASE_NLP::obj;
  using BASE_NLP::ctr;

  //! @brief Route by which the model that GAMS compiles is read
  enum ROUTE_TYPE{
    NL=0,  //!< Through an AMPL .nl file that GAMS writes (solver CONVERT), read by mc::AMPLIO (CANON__WITH_MP)
    API    //!< Through the model instance that GAMS writes, read with the GAMS C API and libraries
  };

  //! @brief Options of the GAMS reader. They are shared by all the objects that read a model, of
  //!        which mc::GAMSIO is a base class: set them through mc::GAMSIO::options, before the
  //!        call to read
  struct Options
  {
    //! @brief Constructor
    Options():
#if defined (CANON__WITH_MP)
      ROUTE( NL )
#else
      ROUTE( API )
#endif
      {}
    //! @brief Route by which the model that GAMS compiles is read: through an AMPL .nl file (NL),
    //!        or through the GAMS C API and libraries (API). NL needs the AMPL MP library
    //!        (CANON__WITH_MP) and a GAMS whose solver CONVERT writes .nl files (option AmplNL);
    //!        API reads the models that CONVERT does not write as a .nl file (function errorf)
    //!        [Default: NL with CANON__WITH_MP, API without]
    ROUTE_TYPE ROUTE;
  };

  //! @brief Options of the GAMS reader, shared by all the objects that read a model
  inline static Options options;

  //! @brief Class constructor
  GAMSIO
    ()
    : BASE_NLP(),
      _gmo( nullptr ),
      _gev( nullptr ),
      //_pal( nullptr ),
      _dag( nullptr ),
      _nvar( 0 ),
      _nctr( 0 )
    {}

  //! @brief Class destructor
  virtual ~GAMSIO()
    { 
      //if( _pal ) palFree( &_pal );
      delete _dag;
    }

  //! @brief GAMS reader
#if defined (CANON__WITH_GAMS)
  //! @brief Read the GAMS model in filename, by calling gams_executable() with the solver CONVERT,
  //!        by the route of options.ROUTE. Returns false if GAMS fails (its scratch directory is then
  //!        kept, with its log gams.log and listing, the messages of the log displayed) or the model
  //!        cannot be loaded
  bool read
    ( std::string const& filename, bool const init=false, int const verb=0 );

  //! @brief GAMS executable: GAMS_EXE from the environment where set, otherwise the value of
  //!        CANON__WITH_GAMS (the GAMS system directory, or the executable), otherwise the gams of a
  //!        directory added with mc::extcall::add_search_path( "gams", dir ), otherwise gams from
  //!        the PATH
  static std::string gams_executable
    ()
    { return _gams_located().exe; }

  //! @brief GAMS API
  bool read
    ( struct gmoRec* gmo, bool const init=false, int const verb=0 );
#endif

private:

   //! @brief GAMS modeling object
   struct gmoRec*        _gmo;

   //! @brief GAMS environment
   struct gevRec*        _gev;

   //! @brief GAMS audit and license object
   //struct palRec*        _pal;

  //! @brief DAG environment
  FFGraph* _dag;

#if defined (CANON__WITH_GAMS)
  //! @brief GAMS executable, and where it was found
  static extcall::Located _gams_located
    ()
    { return extcall::locate( std::getenv( "GAMS_EXE" ), "GAMS_EXE", extcall::flag_value( CANON__WITH_GAMS ), "gams", "CANON__WITH_GAMS" ); }

  //! @brief New scratch directory for a call to GAMS, in the temporary directory (or the current
  //!        directory if there is none); empty path if it cannot be created
  static std::filesystem::path _scratch_dir
    ()
    {
      namespace fs = std::filesystem;
      std::error_code ec;
      fs::path base = fs::temp_directory_path( ec );
      if( ec ) base = fs::current_path( ec );
      std::mt19937_64 rng( std::random_device{}()
        ^ static_cast<unsigned long long>( std::chrono::steady_clock::now().time_since_epoch().count() ) );
      for( int k = 0; k < 100; ++k ){
        fs::path const p = base / ( "canon_gams_" + std::to_string( rng() % 1000000000000ULL ) );
        if( fs::create_directory( p, ec ) ) return p;
      }
      return fs::path();
    }

  //! @brief Meaning of the return code <a>rc</a> of GAMS, as a parenthesis to append to a message
  //!        (empty for a code that GAMS does not document)
  static std::string _return_code
    ( int const rc );

  //! @brief Messages of the GAMS log <a>log</a>: its lines that start with "***", each with the
  //!        indented lines that follow it, at most 12 lines; empty if there is no such line or no log
  static std::vector<std::string> _log_errors
    ( std::filesystem::path const& log );

#if defined (CANON__WITH_MP)
  //! @brief Route NL: read the .nl file that CONVERT wrote in the scratch directory <a>tmp</a>;
  //!        <a>keep</a> is set for a model that CONVERT could not write, whose listing is kept
  bool _read_nl
    ( std::filesystem::path const& tmp, bool const init, int const verb, bool& keep );

  //! @brief Whether the listing of GAMS reports the solver CONVERT as completed normally
  //!        (true also for a listing without a solver status); <a>why</a> receives its error
  //!        messages otherwise
  static bool _convert_completed
    ( std::filesystem::path const& listing, std::string& why );

  //! @brief First of the GAMS functions that CONVERT does not write correctly in a .nl file to be
  //!        called in the scalar GAMS model <a>scalar</a> (see _read_nl); empty if there is none
  static std::string _miswritten_function
    ( std::filesystem::path const& scalar );
#endif
#endif

  //! @brief setup optimization model from GAMS modelling object
  bool _populate
    ( bool const init, bool const disp );
    
  //! @brief parse nonlinear function from GAMS modelling object
  std::pair<FFVar,bool> _parse
    ( int const codelen, std::vector<int>& opcodes, std::vector<int>& fields,
      double const* constants );

  //! @brief format string to remove left/right brackets (...) - e.g. in name of indexed variable
  std::string _format_name
    ( std::string const& name );

protected:

  //! @brief number of variables
  int _nvar;
  
  //! @brief number of constraints
  int _nctr;

  //! @brief variable initial values
  std::vector<double> _varini;
};

#if defined (CANON__WITH_GAMS)
inline
bool
GAMSIO::read
( std::string const& filename, bool const init, int const verb )
{
  namespace fs = std::filesystem;

  // reset
  _gmo = nullptr;
  _gev = nullptr;

  // route of this read: through an AMPL .nl file, or through the GAMS C API
  bool const vianl = ( options.ROUTE == NL );
#if !defined (CANON__WITH_MP)
  if( vianl ){
    std::cerr << "ERROR: mc::GAMSIO::options.ROUTE is NL, which reads the GAMS model through an AMPL .nl file "
                 "and needs the AMPL MP library (CANON__WITH_MP): this build reads it with ROUTE = API only"
              << std::endl;
    return false;
  }
#endif

  extcall::Located const located = _gams_located();
  std::string const& exe = located.exe;
  if( extcall::missing( exe ) ){
    std::cerr << "ERROR: GAMS executable " << exe << " not found (set by " << located.from << ")" << std::endl;
    return false;
  }
  // GAMS system directory, whose libraries the GAMS C API loads: that of the executable (symbolic
  // links resolved); empty if it is not found, the libraries being then looked for by the loader
  std::string sysdir;
  {
    std::error_code ec;
    fs::path const p = extcall::which( exe );
    if( !p.empty() ){
      fs::path const c = fs::canonical( p, ec );
      sysdir = ( ec? p: c ).parent_path().string();
    }
  }
  if( verb ) std::cout << "Invoking " << exe << " to read model from " << filename << std::endl;

  // scratch directory of this read, in the temporary directory: reads at the same time do not
  // share it, and one left behind does not stop the next read
  fs::path const tmp = _scratch_dir();
  if( tmp.empty() ){
    std::cerr << "ERROR: Failed to create a temporary directory for GAMS. Missing write permissions in the temporary directory?" << std::endl;
    return false;
  }
  bool keep = false; // the scratch directory is kept after a failed GAMS call, for its log and listing
 
  auto const load = [&]() -> bool
  {
    // options files of the solver CONVERT: convert.opt (recent GAMS, whose CONVERT writes the model
    // as gams.gms and a dictionary dict.txt by default -- written in the scratch directory, not where
    // the reader runs), and convertd.opt (earlier GAMS). Route NL: the model as the AMPL file
    // model.nl of the scratch directory, with the levels of all the variables as its initial point;
    // CONVERT writes the names of the variables and equations next to it (model.col, model.row).
    // The model in scalar GAMS form (gams.gms) is asked for too: it tells the functions of the model
    {
      std::ofstream convertopt( tmp / "convert.opt", std::ios::trunc );
      std::ofstream convertdopt( tmp / "convertd.opt", std::ios::trunc );
      if( !convertopt.is_open() || !convertdopt.is_open() ){
        std::cerr << "ERROR: Failed to create the options files of CONVERT in " << tmp.string() << std::endl;
        return false;
      }
      if( vianl ){
        std::string const nlopt = "AmplNL \"" + ( tmp / "model.nl" ).string() + "\"\nAmplNlInitPrimal 2\n"
                                + "Gams \"" + ( tmp / "gams.gms" ).string() + "\"\n";
        convertopt  << nlopt;
        convertdopt << nlopt << "Terminate\n";
      }
      else{
        convertopt << "ConeReform 1\n"
                   << "Gams \"" << ( tmp / "gams.gms" ).string() << "\"\n"
                   << "Dict \"" << ( tmp / "dict.txt" ).string() << "\"\n";
        convertdopt << "ConeReform  1\nTerminate\n";
      }
    }
 
    // call GAMS with convert solver to get compiled model instance in the scratch directory;
    // the executable, model and scratch paths are quoted (spaces in them). GAMS reads its command
    // line itself: a path is quoted as the value of its key, SCRDIR="...", not as a whole argument
    // ("SCRDIR=..."), which it refuses -- as cmd.exe passed it on MS-Windows
    std::string const call = extcall::quote( exe ) + " " + extcall::quote( filename )
      + " LP=CONVERT RMIP=CONVERT QCP=CONVERT RMIQCP=CONVERT NLP=CONVERT DNLP=CONVERT RMINLP=CONVERT CNS=CONVERT"
        " MIP=CONVERT MIQCP=CONVERT MINLP=CONVERT MCP=CONVERT MPEC=CONVERT RMPEC=CONVERT "
      + extcall::keyvalue( "SCRDIR", tmp.string() ) + " "
      + extcall::keyvalue( "output", ( tmp / "listing" ).string() ) + " "
      + extcall::keyvalue( "optdir", tmp.string() ) + " "
      + extcall::keyvalue( "lf", ( tmp / "gams.log" ).string() )
      + " optfile=1 pf4=0 solprint=0 limcol=0 limrow=0 pc=2 lo=" + ( verb > 1? "4": "2" );
    if( verb > 1 ) std::cerr << call << std::endl;
    int const rc = extcall::run( call );
    if( rc == extcall::NOTFOUND ){
      std::cerr << "ERROR: GAMS executable " << exe << " not found: give the GAMS system directory with "
                   "-DCANON__WITH_GAMS=\"/path/to/gams\", or the environment variable GAMS_EXE" << std::endl;
      return false;
    }
    if( rc ){
      // the log of GAMS, written to the scratch directory (also to the screen with verb > 1), tells
      // why: GAMS stops before it writes a listing on a licensing error, among others
      keep = true;
      std::cerr << "ERROR: GAMS call returned with code " << rc << _return_code( rc ) << std::endl;
      for( auto const& line : _log_errors( tmp / "gams.log" ) ) std::cerr << "  " << line << std::endl;
      std::error_code ec;
      std::cerr << "Check " << ( tmp / "gams.log" ).string();
      if( fs::exists( tmp / "listing", ec ) ) std::cerr << " and " << ( tmp / "listing" ).string();
      std::cerr << " for details." << std::endl;
      return false;
    }
 
    // route NL: the .nl file that CONVERT wrote, read by mc::AMPLIO
    if( vianl )
#if defined (CANON__WITH_MP)
      return _read_nl( tmp, init, verb, keep );
#else
      return false;
#endif

    // initialize GEV & GMO libraries and create _gev & _gmo; the message of a library that cannot
    // be loaded holds its path and the reason of the loader, in full
    char buffer[2048];
    if( sysdir.empty()?
          ( !gevCreate( &_gev, buffer, sizeof(buffer) ) || !gmoCreate( &_gmo, buffer, sizeof(buffer) ) ):
          ( !gevCreateD( &_gev, sysdir.c_str(), buffer, sizeof(buffer) )
         || !gmoCreateD( &_gmo, sysdir.c_str(), buffer, sizeof(buffer) ) ) ){
      std::cerr << "ERROR: " << buffer << std::endl;
      // GAMS libraries built with a more recent compiler than the C++ runtime library (libstdc++)
      // already loaded by the program, which the loader does not replace with the one GAMS carries
      if( std::string( buffer ).find( "GLIBCXX" ) != std::string::npos )
        std::cerr << "The GAMS libraries need a more recent C++ runtime library (libstdc++) than the one of this "
                     "system, which the program has already loaded. Start the program with that of GAMS loaded first"
                  << ( sysdir.empty()? std::string()
                                     : ": LD_PRELOAD=" + ( fs::path( sysdir ) / "libstdc++.so.6" ).string() )
                  << std::endl;
#if defined (CANON__WITH_MP)
      std::cerr << "mc::GAMSIO::options.ROUTE = mc::GAMSIO::NL reads the model through an AMPL .nl file, without "
                   "the GAMS libraries." << std::endl;
#endif
      return false;
    }
 
    // load control file; if the GAMS library refuses it, the message tells whether GAMS left it in
    // the scratch directory, and what else is there
    std::string const cntr = ( tmp / "gamscntr.dat" ).string();
    if( gevInitEnvironmentLegacy( _gev, cntr.c_str() ) ){
      std::error_code ec;
      std::uintmax_t const size = fs::file_size( tmp / "gamscntr.dat", ec );
      std::cerr << "ERROR: Failed to load control file " << cntr;
      if( ec ) std::cerr << ", which GAMS did not leave in its scratch directory";
      else     std::cerr << " (" << size << " bytes)";
      std::cerr << ". The scratch directory holds:";
      std::set<std::string> names;
      for( fs::directory_iterator it( tmp, ec ), end; !ec && it != end; it.increment( ec ) )
        names.insert( it->path().filename().string() );
      for( auto const& name : names ) std::cerr << " " << name;
      if( names.empty() ) std::cerr << " nothing";
      std::cerr << std::endl;
#if defined (CANON__WITH_MP)
      std::cerr << "mc::GAMSIO::options.ROUTE = mc::GAMSIO::NL reads the model through an AMPL .nl file, without "
                   "the GAMS libraries." << std::endl;
#endif
      return false;
    }

    // tell _gmo about _gev
    if( gmoRegisterEnvironment( _gmo, _gev, buffer) ){
      std::cerr << "ERROR: Failed to register GAMS Environment: " << buffer << std::endl;
      return false;
    }

    // load GAMS model instance into _gmo
    if( gmoLoadDataLegacy( _gmo, buffer) ){
      std::cerr << "ERROR: Failed to load model data." << std::endl;
      return false;
    }

    // populate optimization model out of _gmo
    return _populate( init, verb? true: false );
  };

  // clean-up, also after an exception
  auto const cleanup = [&](){
    if( _gmo ) gmoFree( &_gmo );
    if( _gev ) gevFree( &_gev );
    std::error_code ec;
    if( !keep ) fs::remove_all( tmp, ec );
  };
  bool flag = false;
  try{ flag = load(); }
  catch(...){ cleanup(); throw; }
  cleanup();
  return flag;
}

inline
std::string
GAMSIO::_return_code
( int const rc )
{
  // The return codes of GAMS (GAMS User's Guide, "GAMS Return Codes")
  switch( rc ){
    case 2:  return " (a compilation error)";
    case 3:  return " (an execution error)";
    case 4:  return " (system limits reached)";
    case 5:  return " (a file error)";
    case 6:  return " (a parameter error)";
    case 7:  return " (a licensing error)";
    case 8:  return " (a GAMS system error)";
    case 9:  return " (GAMS could not be started)";
    case 10: return " (out of memory)";
    case 11: return " (out of disk)";
    default: return std::string();
  }
}

inline
std::vector<std::string>
GAMSIO::_log_errors
( std::filesystem::path const& log )
{
  // "*** Error: The installed license ... is invalid." and its indented reason on the next line;
  // "*** Error 140 in model.gms" and "    Unknown symbol"; "*** Status: Compilation error(s)"
  std::vector<std::string> lines;
  std::ifstream is( log );
  std::string line;
  bool cont = false;
  while( lines.size() < 12 && std::getline( is, line ) ){
    if( !line.empty() && line.back() == '\r' ) line.pop_back();
    std::size_t const b = line.find_first_not_of( ' ' );
    if( b == std::string::npos ){ cont = false; continue; }
    if( line.compare( 0, 3, "***" ) == 0 ){ lines.push_back( line ); cont = true; }
    else if( cont && b > 0 ) lines.push_back( line.substr( b ) );
    else cont = false;
  }
  return lines;
}

#if defined (CANON__WITH_MP)
inline
bool
GAMSIO::_convert_completed
( std::filesystem::path const& listing, std::string& why )
{
  // The solve summary of the listing: "**** SOLVER STATUS     1 Normal Completion" (the last one,
  // for a model file with several solve statements); the messages of CONVERT are the lines
  // "Error: ..." of its status file, listed after a failure
  std::ifstream is( listing );
  std::string const key = "**** SOLVER STATUS";
  std::string line;
  int status = 1;
  why.clear();
  while( std::getline( is, line ) ){
    if( !line.empty() && line.back() == '\r' ) line.pop_back();
    if( line.compare( 0, key.size(), key ) == 0 ){
      std::istringstream iss( line.substr( key.size() ) );
      int n;
      if( iss >> n ){ status = n; why.clear(); }
    }
    else if( line.compare( 0, 6, "Error:" ) == 0 ){
      std::size_t const b = line.find_first_not_of( ' ', 6 );
      if( b != std::string::npos ) why += ( why.empty()? "": " " ) + line.substr( b );
    }
  }
  return status == 1;
}

inline
std::string
GAMSIO::_miswritten_function
( std::filesystem::path const& scalar )
{
  // Functions for which CONVERT writes a .nl file that reads without error as another model, as
  // found with GAMS 54.7 and 55.1 by comparison with the route API and with the definitions of
  // GAMS: arctan2(y,x) is written as y alone; centropy(x,y) as y*log((x+Z)/(y+Z)), in place of
  // x*log((x+Z)/(y+Z)). (log2 is written as a file that cannot be parsed, which fails by itself.)
  static char const* const functions[] = { "arctan2", "centropy" };

  std::ifstream is( scalar );
  std::string line;
  while( std::getline( is, line ) ){
    for( char& c : line ) c = static_cast<char>( std::tolower( static_cast<unsigned char>( c ) ) );
    for( char const* f : functions ){
      std::string const name( f );
      for( std::size_t pos = line.find( name ); pos != std::string::npos; pos = line.find( name, pos+1 ) ){
        // a call: the name on its own, then an opening bracket
        if( pos && ( std::isalnum( static_cast<unsigned char>( line[pos-1] ) ) || line[pos-1] == '_' ) ) continue;
        std::size_t const next = line.find_first_not_of( ' ', pos + name.size() );
        if( next != std::string::npos && line[next] == '(' ) return name;
      }
    }
  }
  return std::string();
}

inline
bool
GAMSIO::_read_nl
( std::filesystem::path const& tmp, bool const init, int const verb, bool& keep )
{
  namespace fs = std::filesystem;
  std::string const hint = "mc::GAMSIO::options.ROUTE = mc::GAMSIO::API reads a GAMS model through the GAMS "
                           "libraries instead.";

  // GAMS returns 0 for a model that CONVERT could not write as a .nl file, and may leave the
  // start of the file: the listing tells, and the files of names, which CONVERT writes last
  fs::path const nlfile = tmp / "model.nl";
  std::error_code ec;
  std::string why;
  bool const completed = _convert_completed( tmp / "listing", why );
  std::uintmax_t const nlsize = fs::file_size( nlfile, ec );
  if( !completed || ec || !nlsize || !fs::exists( tmp / "model.col", ec ) || !fs::exists( tmp / "gams.gms", ec ) ){
    keep = true;
    std::cerr << "ERROR: GAMS did not write the model as an AMPL .nl file";
    if( !why.empty() ) std::cerr << ": " << why;
    else if( completed ) std::cerr << " (a model file without a solve statement, or a GAMS whose solver CONVERT "
                                      "does not have the option AmplNL?)";
    std::cerr << std::endl << "Check " << ( tmp / "listing" ).string() << " for details. " << hint << std::endl;
    return false;
  }

  // a function that CONVERT does not write correctly: the .nl file would read as another model
  std::string const fct = _miswritten_function( tmp / "gams.gms" );
  if( !fct.empty() ){
    std::cerr << "ERROR: The model calls the GAMS function " << fct << ", which the solver CONVERT of GAMS does not "
                 "write correctly in an AMPL .nl file. " << hint << std::endl;
    return false;
  }

  // names of the variables and equations: as with the GAMS API, x(i,j) is x_i_j
  for( char const* ext : { "model.col", "model.row" } ){
    std::vector<std::string> names;
    {
      std::ifstream is( tmp / ext );
      std::string line;
      while( std::getline( is, line ) ){
        if( !line.empty() && line.back() == '\r' ) line.pop_back();
        names.push_back( _format_name( line ) );
      }
    }
    std::ofstream os( tmp / ext, std::ios::trunc );
    for( auto const& name : names ) os << name << '\n';
  }

  // the model, read by mc::AMPLIO, which throws for a model that it cannot translate
  bool flag = false;
  try{
    flag = AMPLIO::read( nlfile.string(), init, verb );
  }
  catch( std::runtime_error const& e ){
    std::cerr << "ERROR: " << e.what() << " -- in the AMPL .nl file that GAMS wrote for the model. " << hint
              << std::endl;
    return false;
  }
  if( !flag ){
    keep = true;
    std::cerr << "ERROR: The AMPL .nl file that GAMS wrote for the model, " << nlfile.string() << ", cannot be read. "
              << hint << std::endl;
    return false;
  }

  // the DAG is that of mc::AMPLIO: the one of a model read before through the GAMS API is no
  // longer referred to
  _nvar   = AMPLIO::_nvar;
  _nctr   = AMPLIO::_nctr;
  _varini = AMPLIO::_varini;
  delete _dag;
  _dag = nullptr;

  // The expression of a constraint takes the name of its equation, as with the GAMS API -- unless
  // it is a variable of the model itself
  auto& Fctr = std::get<1>(_ctr);
  for( std::size_t k = 0; k < Fctr.size() && k < AMPLIO::_ctrrow.size(); ++k )
    if( Fctr[k].id().first == FFVar::AUX ) Fctr[k].set( AMPLIO::_ctrname[AMPLIO::_ctrrow[k]] );
  return true;
}
#endif

inline
bool
GAMSIO::read
( struct gmoRec* gmo, bool const init, int const verb )
{
   _gmo = gmo;
   if( _gmo == nullptr ){
     std::cerr << "ERROR: GMO is a null pointer" << std::endl;
     return false;
   }

   _gev = (gevRec*)gmoEnvironment( gmo );
   if( _gev == nullptr ){
     std::cerr << "ERROR: GEV is a null pointer" << std::endl;
     return false;
   }

   //char buffer[CANON__GAMS_SSSIZE];
   //if( _pal == nullptr && !palCreate( &_pal, buffer, sizeof(buffer)) )
   //{
   //  gevLogStat( _gev, buffer );
   //  return false;
   //}
//#if PALAPIVERSION >= 3
//   palSetSystemName( _pal, "CANON" );
//   palGetAuditLine( _pal, buffer );
//   gevLogStat( _gev, "" );
//   gevLogStat( _gev, buffer );
//   gevStatAudit( _gev, buffer );
//#endif

//   GAMSinitLicensing( _gmo, _pal );
//#ifdef GAMS_BUILD
//   ipoptlicensed = GAMScheckIpoptLicense(pal, false);
//   if( ipoptlicensed )
//      GamsHSLInit();
//#endif

   gevLogStatPChar( _gev, "\nCANON\nwritten by Benoit Chachuat\n\n");

   return _populate( init, verb? true: false );
}
#endif

inline
std::string
GAMSIO::_format_name
( std::string const& name )
{
  // remove brackets and commas
  auto left = name.find_last_of( '(' );
  if( left == std::string::npos )
    return name;
  
  std::string namecompat = name.substr(0, left);

  for( auto right = name.find_first_of( ',', left );
       right != std::string::npos;
       left = right, right = name.find_first_of( ',', left+1 ) ){
    namecompat += '_' + name.substr(left+1, right-left-1);
  }

  auto right = name.find_first_of( ')', left );
  assert( name.find_first_of( ')', left ) != std::string::npos );
  namecompat += '_' + name.substr(left+1, right-left-1);

  // remove dash
  for( auto pos = namecompat.find_first_of( '-' );
       pos != std::string::npos;
       pos = namecompat.find_first_of( '-' ) )
    namecompat.replace( pos, 1, "" );

  return namecompat;
}

// _populate and _parse call the GAMS API: only with CANON__WITH_GAMS, so that the class compiles
// without GAMS
#if defined (CANON__WITH_GAMS)
inline
bool
GAMSIO::_populate
( bool const init, bool const disp )
{
  assert( _gmo != nullptr );
  gmoInterfaceSet( _gmo, gmoIFace_Raw );
  gmoObjStyleSet( _gmo, gmoObjType_Fun );
  gmoObjReformSet( _gmo, 1 );
  gmoIndexBaseSet( _gmo, 0 );
  gmoUseQSet( _gmo, 1 );

  // get rid of free rows
  if( gmoGetEquTypeCnt( _gmo, gmoequ_N ) )
    gmoSetNRowPerm( _gmo );

  // CANON cannot handle complementarity: the model would be read as its equations alone
  if( gmoModelType( _gmo ) == gmoProc_mcp || gmoModelType( _gmo ) == gmoProc_mpec
   || gmoModelType( _gmo ) == gmoProc_rmpec ){
    std::cerr << "ERROR: Models with complementarity conditions (MCP, MPEC) are not supported." << std::endl;
    gevLogStat( _gev, "ERROR: Complementarity conditions not supported in CANON.\n" );
    gmoSolveStatSet( _gmo, gmoSolveStat_Capability );
    gmoModelStatSet( _gmo, gmoModelStat_NoSolutionReturned );
    return false;
  }

   // CANON cannot handle problems without decision variables
   if( !gmoN( _gmo ) ){
     gevLogStat( _gev, "ERROR: CANON requires variables.\n" );
     gmoSolveStatSet( _gmo, gmoSolveStat_Capability );
     gmoModelStatSet( _gmo, gmoModelStat_NoSolutionReturned );
     return false;
   }

  // CANON cannot handle semicontinuous, semiinteger or SOS
  if( gmoGetVarTypeCnt( _gmo, gmovar_SC ) > 0
   || gmoGetVarTypeCnt( _gmo, gmovar_SI ) > 0 ){
    gevLogStat( _gev, "ERROR: Semicontinuous and semiinteger variables not supported in CANON.\n" );
    gmoSolveStatSet( _gmo, gmoSolveStat_Capability );
    gmoModelStatSet( _gmo, gmoModelStat_NoSolutionReturned );
    return false;
  }

  if( gmoGetVarTypeCnt( _gmo, gmovar_S1 ) > 0
   || gmoGetVarTypeCnt( _gmo, gmovar_S2 ) > 0 ){
    gevLogStat( _gev, "ERROR: Special ordered sets not supported in CANON.\n");
    gmoSolveStatSet( _gmo, gmoSolveStat_Capability );
    gmoModelStatSet( _gmo, gmoModelStat_NoSolutionReturned );
    return false;
  }

  // process options file
  try{
    if( gmoOptFile( _gmo ) ){
      char buffer[GMS_SSSIZE];
      gmoNameOptFile( _gmo, buffer );
      //couenne_setup->BabSetupBase::readOptionsFile(buffer);

      //std::string useroptions;
      //couenne_setup->options()->PrintUserOptions(useroptions);
      //gevLogPChar(gev, "List of user-set options (ignore column 'used'):\n");
      //gevLogPChar(gev, useroptions.c_str());
    }
  }
  catch( ... ){
    gevLogStat( _gev, "ERROR: Failed to process option file.\n");
    return false;
  }

  // process variables and expressions
  _nvar = gmoN( _gmo );
  _var.resize( _nvar );
  _vartyp.resize( _nvar );
  _varlb.resize( _nvar );
  _varub.resize( _nvar );
  _varlm.resize( _nvar );
  _varum.resize( _nvar );

  if( init ){
    _varini.resize( _nvar );
    gmoGetVarL( _gmo, _varini.data() );
  }
  else
    _varini.clear();

  gmoGetVarLower( _gmo, _varlb.data() );
  for( auto& lb : _varlb )
    if( lb < -BASE_OPT::INF ) lb = -BASE_OPT::INF;
  gmoGetVarUpper( _gmo, _varub.data() );
  for( auto& ub : _varub )
    if( ub >  BASE_OPT::INF ) ub =  BASE_OPT::INF;

  // reset DAG environment
  if( _dag ) delete _dag;
  BASE_NLP::_dag = _dag = new FFGraph;

  // set DAG variables
  char buffer[255];
  for( int i=0; i<_nvar; ++i ){
    gmoGetVarNameOne( _gmo, i, buffer );
    _var[i].set( _dag, _format_name( buffer ) );
    _varlm[i].set( _dag );
    _varum[i].set( _dag );

    switch( gmoGetVarTypeOne( _gmo, i ) ){
      case gmovar_SC:
        _varlb[i] = 0e0;
        /* no break */
      case gmovar_X:
      case gmovar_S1:
      case gmovar_S2:
        _vartyp[i] = 0; // continuous variable
        break;

      case gmovar_SI:
        _varub[i] = 0e0;
        /* no break */
      case gmovar_B:
      case gmovar_I:
        _vartyp[i] = 1; // discrete variable
        break;

      default:
        gevLogStat( _gev, "ERROR: Unknown variable type." );
        return false;
    }

    if( disp ) {
      std::cout << _var[i] << ":" << std::scientific << std::setprecision(5) << std::right;
      if( !_varini.empty() ) std::cout << std::setw(12) << _varini[i];
      std::cout << " [";
      if( _varlb[i] > -BASE_OPT::INF ) std::cout << std::setw(12) << _varlb[i];
      else                             std::cout << "-INF";
      std::cout << " : "; 
      if( _varub[i] <  BASE_OPT::INF ) std::cout << std::setw(12) << _varub[i];
      else                             std::cout << "+INF";
      std::cout << " ] ";
      if( _vartyp[i] ) std::cout << "INTEGER\n";
      else             std::cout << "CONTINUOUS\n";
    }
  }

  // set DAG functions
  int nz;
  int nlnz;
  std::vector<double> lincoefs( _nvar );
  std::vector<int> lincolidx( _nvar );
  std::vector<int> nlflag( _nvar );

  int nquad = gmoMaxQNZ( _gmo );
  std::vector<double> quadcoefs( nquad );
  std::vector<int> qrow( nquad );
  std::vector<int> qcol( nquad );

  std::vector<int> opcodes( gmoNLCodeSizeMaxRow(_gmo)+1 );
  std::vector<int> fields( gmoNLCodeSizeMaxRow(_gmo)+1 );
  //int constantlen = gmoNLConst( _gmo );
  double const* constants = (double*)gmoPPool( _gmo );
  int codelen;

  // set objective function -- none for a model without objective (model type CNS), whose sense is
  // gmoObj_None. With the objective as a function (gmoObjStyleSet above), GMO names neither an
  // objective variable nor an objective row: gmoObjVar and gmoObjRow do not tell
  reset_obj();

  if( gmoSense( _gmo ) == gmoObj_Min || gmoSense( _gmo ) == gmoObj_Max ){
    gmoGetObjSparse( _gmo, lincolidx.data(), lincoefs.data(), nlflag.data(), &nz, &nlnz );
    FFVar objvar( gmoObjConst(_gmo) ); // initialize with constant objective term

    // linear/quadratic objective
    if( gmoGetObjOrder( _gmo ) <= gmoorder_Q ){

      //linear terms
      for( int i=0; i<nz; ++i )
        objvar += _var[lincolidx[i]] * lincoefs[i];

      // quadratic terms
      if( gmoGetObjOrder( _gmo ) == gmoorder_Q ){
        int qnz = gmoObjQNZ( _gmo );
        gmoGetObjQ( _gmo, qcol.data(), qrow.data(), quadcoefs.data() );
        for( int j=0; j<qnz; ++j ){
          assert( qcol[j] >= 0 && qcol[j] < _nvar && qrow[j] >= 0 && qrow[j] < _nvar );
          if( qcol[j] == qrow[j] )
            objvar += ( quadcoefs[j] / 2.0 ) * sqr( _var[qcol[j]] );
          else
            objvar += quadcoefs[j] * ( _var[qcol[j]] * _var[qrow[j]] );
        }
      }
    }

    // general nonlinear objective
    else{
      for( int i=0; i<nz; ++i ){
        if( nlflag[i] ) continue;
        objvar += _var[lincolidx[i]] * lincoefs[i];
      }

      gmoDirtyGetObjFNLInstr( _gmo, &codelen, opcodes.data(), fields.data() );
      // Not sure what check this is making...
      if( (gevGetIntOpt( _gev, gevInteger1) & 0x4) && (2651979 != gevGetIntOpt( _gev, gevInteger1)) )
        std::clog << "parse instructions for objective" << std::endl;
    
      auto [nlpart,def] = _parse( codelen, opcodes, fields, constants );
      if( !def ){
        gevLogStatPChar( _gev, "ERROR: Failed to process nonlinear instructions of objective equation.\n" );
        return false;
      }
      // Not sure why division by ObjJacVal is needed...
      objvar -= nlpart / gmoObjJacVal( _gmo );
    }

    //objvar.set( _format_name( buffer ) );
    //std::cout << "Objective variable: " << objvar << std::endl;
    set_obj( gmoSense( _gmo ) == gmoObj_Min? BASE_OPT::MIN: BASE_OPT::MAX, objvar );

    std::vector<FFExpr> ex_obj;
    if( disp ){
      auto sg_obj = _dag->subgraph( 1, &objvar );
      ex_obj = FFExpr::subgraph( _dag, sg_obj );
      std::cout << (gmoSense( _gmo ) == gmoObj_Min? "min: ": "max: ") << std::fixed
                << ex_obj.front() << std::endl;
    }
  }
  
  // add constraints
  reset_ctr();
  _nctr = gmoM( _gmo );
  for( int j = 0; j < _nctr; ++j )
  {
    gmoGetEquNameOne( _gmo, j, buffer );
    gmoGetRowSparse( _gmo, j, lincolidx.data(), lincoefs.data(), nlflag.data(), &nz, &nlnz );
    FFVar ctrvar( 0e0 ); // initialize to 0

    // linear/quadratic constraint
    if( gmoGetEquOrderOne( _gmo, j ) <= gmoorder_Q )
    {
      //linear terms
      for( int i=0; i<nz; ++i )
        ctrvar += _var[lincolidx[i]] * lincoefs[i];

      // quadratic terms
      if( gmoGetEquOrderOne( _gmo, j ) == gmoorder_Q ){
        int qnz = gmoGetRowQNZOne( _gmo, j );
        gmoGetRowQ( _gmo, j, qcol.data(), qrow.data(), quadcoefs.data() );
        for( int k=0; k<qnz; ++k ){
          assert( qcol[k] >= 0 && qcol[k] < _nvar && qrow[k] >= 0 && qrow[k] < _nvar );
          if( qcol[k] == qrow[k] )
            ctrvar += ( quadcoefs[k] / 2.0 ) * sqr( _var[qcol[k]] );
          else
            ctrvar += quadcoefs[k] * ( _var[qcol[k]] * _var[qrow[k]] );
        }
      }
    }

    // general nonlinear constraint
    else{
      for( int i=0; i<nz; ++i ){
        if( nlflag[i] ) continue;
        ctrvar += _var[lincolidx[i]] * lincoefs[i];
      }

      gmoDirtyGetRowFNLInstr( _gmo, j, &codelen, opcodes.data(), fields.data() );
      // Not sure what check this is making...
      if( (gevGetIntOpt( _gev, gevInteger1) & 0x4) && (2651979 != gevGetIntOpt( _gev, gevInteger1)) )
        std::clog << "parse instructions for constraint " << j << std::endl;

      auto [nlpart, def] = _parse( codelen, opcodes, fields, constants );
      if( !def ){
        char buffer[256];
        snprintf( buffer, sizeof buffer, "ERROR: Failed to process nonlinear instructions of constraint equation %d.\n", j );
        gevLogStatPChar( _gev, buffer );
        return false;
      }
      ctrvar += nlpart;
    }

    std::vector<FFExpr> ex_ctr;
    if( disp ){
      auto sg_ctr = _dag->subgraph( 1, &ctrvar );
      ex_ctr = FFExpr::subgraph( _dag, sg_ctr );
    }

    // The expression of the constraint takes the name of the equation -- unless it is a variable of
    // the model itself, as for an equation in one variable with coefficient 1 and no right-hand
    // side (x3 =E= 0), which would then be displayed under the equation's name
    auto name_ctr = [&](){
      FFVar& Fctr = std::get<1>(_ctr).back();
      if( Fctr.id().first == FFVar::AUX ) Fctr.set( _format_name( buffer ) );
    };

    switch( gmoGetEquTypeOne( _gmo, j ) )
    {
      case gmoequ_E:
        add_ctr( BASE_OPT::EQ, ctrvar - gmoGetRhsOne( _gmo, j ) );
        name_ctr();
        if( disp ) std::cout << std::get<1>(_ctr).back() << ": " << ex_ctr.front()
                             << " = " << gmoGetRhsOne( _gmo, j ) << std::endl;
        break;
      case gmoequ_L:
        add_ctr( BASE_OPT::LE, ctrvar - gmoGetRhsOne( _gmo, j ) );
        name_ctr();
        if( disp ) std::cout << std::get<1>(_ctr).back() << ": " << ex_ctr.front()
                             << " <= " << gmoGetRhsOne( _gmo, j ) << std::endl;
        break;
      case gmoequ_G:
        add_ctr( BASE_OPT::GE, ctrvar - gmoGetRhsOne( _gmo, j ) );
        name_ctr();
        if( disp ) std::cout << std::get<1>(_ctr).back() << ": " << ex_ctr.front()
                             << " >= " << gmoGetRhsOne( _gmo, j ) << std::endl;
        break;
      case gmoequ_X:
        gevLogStat( _gev, "ERROR: GAMS external functions not supported.\n" );
        return false;
      case gmoequ_C:
        gevLogStat( _gev, "ERROR: GAMS conic constraints not supported.\n" );
        return false;
      case gmoequ_B:
        gevLogStat( _gev, "ERROR: GAMS logic constraints not supported.\n" );
        return false;
      case gmoequ_N:
        // ignore free constraints, should have been permutated out anyway
      default:
        gevLogStat( _gev, "ERROR: Unexpected constraint type.\n" );
        return false;
    }
  }

//   if( (gevGetIntOpt(gev, gevInteger1) & 0x2) && (2651979 != gevGetIntOpt(gev, gevInteger1)) )
//      prob->print();
//   prob->initOptions(couenne_setup->options());

//   // if we made it until here, then we are successful, so store prob in prob_
//   prob_ = prob;

  gmoUseQSet( _gmo, 0 );
  return true;
}

inline
std::pair<FFVar,bool>
GAMSIO::_parse
( int const codelen, std::vector<int>& opcodes, std::vector<int>& fields,
  double const* constants )
{
  //bool debugoutput = true;
  bool debugoutput = (gevGetIntOpt(_gev, gevInteger1) & 0x4) && (2651979 != gevGetIntOpt(_gev, gevInteger1));
#define debugout if( debugoutput ) std::clog

  // An entry of the stack is an expression with a coefficient. With mc::AMPLIO::options.FORM other
  // than ASIS, the constant factors of a product, a quotient or an opposite are gathered in the
  // coefficient, so that 3*x*y*z and x*(5*y)*w hold the same operation x*y -- as mc::AMPLIO does
  // for a .nl file (route NL). GAMS hands over a quadratic function by its monomials, which are
  // not parsed here: this is for the other functions. A division by the number zero is left as
  // it is written
  bool const gather = ( AMPLIO::options.FORM != AMPLIO::ASIS );
  struct Entry {
    double coef;
    FFVar expr;
    Entry( FFVar const& x ) : coef( 1. ), expr( x ) {}
    Entry( double const c, FFVar const& x ) : coef( c ), expr( x ) {}
    bool number() const { return expr.cst(); }
    double num() const { return coef * expr.num().val(); }
    FFVar value() const { return coef == 1.? expr: number()? FFVar( num() ): coef * expr; }
  };
  auto mul = [gather]( Entry const& a, Entry const& b ) -> Entry {
    if( !gather )    return a.value() * b.value();
    if( a.number() ) return Entry( a.num() * b.coef, b.expr );
    if( b.number() ) return Entry( b.num() * a.coef, a.expr );
    return Entry( a.coef * b.coef, a.expr * b.expr );
  };
  auto div = [gather]( Entry const& a, Entry const& b ) -> Entry { // a / b
    if( !gather || ( b.number() && b.num() == 0. ) ) return a.value() / b.value();
    if( b.number() ) return Entry( a.coef / b.num(), a.expr );
    if( a.number() ) return Entry( a.num() / b.coef, 1. / b.expr );
    return Entry( a.coef / b.coef, a.expr / b.expr );
  };
  auto neg = [gather]( Entry const& a ) -> Entry {
    if( !gather ) return -a.value();
    return Entry( -a.coef, a.expr );
  };
  std::list<Entry> stack;

  int nargs = -1;
  for( int pos = 0; pos < codelen; ++pos ){

    GamsOpCode opcode = (GamsOpCode)opcodes[pos];
    int address = fields[pos]-1;
    debugout << '\t' << GamsOpCodeName[opcode] << ": ";

    FFVar res;
    bool def = false;

    switch( opcode )
    {
      case nlNoOp:   // no operation
      case nlStore:  // store row
      case nlHeader: // header
        debugout << "ignored" << std::endl;
        break;

      case nlPushV: // push variable
        address = gmoGetjSolver( _gmo, address );
        debugout << "push variable " << address << std::endl;
        res = _var[address];
        def = true;
        break;

      case nlPushI: // push constant
        debugout << "push constant " << constants[address] << std::endl;
        res = constants[address];
        def = true;
        break;

      case nlPushZero: // push zero
        debugout << "push constant zero" << std::endl;
        res = 0e0;
        def = true;
        break;

      case nlAdd: // add
        debugout << "add" << std::endl;
        res  = stack.back().value();  stack.pop_back();
        res += stack.back().value(); stack.pop_back();
        def = true;
        break;
      
      case nlAddV: // add variable
        address = gmoGetjSolver( _gmo, address );
        debugout << "add variable " << address << std::endl;
        res  = stack.back().value(); stack.pop_back();
        res += _var[address];
        def = true;
        break;

      case nlAddI: // add immediate
        debugout << "add constant " << constants[address] << std::endl;
        res = stack.back().value(); stack.pop_back();
        res += constants[address];
        def = true;
        break;
        
      case nlUMin: // unary minus
      {
        debugout << "negate" << std::endl;
        Entry const term = neg( stack.back() ); stack.pop_back();
        stack.push_back( term );
        continue;
      }

      case nlUMinV: // unary minus variable
        address = gmoGetjSolver( _gmo, address );
        debugout << "push negated variable " << address << std::endl;
        stack.push_back( neg( _var[address] ) );
        continue;

      case nlSub: // subtract
      {
        debugout << "subtract" << std::endl;
        FFVar term1 = stack.back().value(); stack.pop_back();
        res  = stack.back().value(); stack.pop_back();
        res -= term1;
        def = true;
        break;
      }
 
      case nlSubV: // subtract variable
        address = gmoGetjSolver( _gmo, address );
        debugout << "subtract variable " << address << std::endl;
        res  = stack.back().value(); stack.pop_back();
        res -= _var[address];
        def = true;
        break;

      case nlSubI: // subtract immediate
        debugout << "subtract constant " << constants[address] << std::endl;
        res  = stack.back().value(); stack.pop_back();
        res -= constants[address];
        def = true;
        break;

      case nlMul: // multiply
      {
        debugout << "multiply" << std::endl;
        Entry const term1 = stack.back(); stack.pop_back();
        Entry const term2 = mul( term1, stack.back() ); stack.pop_back();
        stack.push_back( term2 );
        continue;
      }

      case nlMulV: // multiply variable
      {
        address = gmoGetjSolver( _gmo, address );
        debugout << "multiply variable " << address << std::endl;
        Entry const term = mul( stack.back(), _var[address] ); stack.pop_back();
        stack.push_back( term );
        continue;
      }

      case nlMulI: // multiply immediate
      {
        debugout << "multiply constant " << constants[address] << std::endl;
        Entry const term = mul( stack.back(), FFVar( constants[address] ) ); stack.pop_back();
        stack.push_back( term );
        continue;
      }

      case nlMulIAdd: // multiply immediate add
      {
        debugout << "multiply constant " << constants[address] << " and add " << std::endl;
        Entry const term = mul( stack.back(), FFVar( constants[address] ) ); stack.pop_back();
        res  = term.value();
        res += stack.back().value(); stack.pop_back();
        def = true;
        break;
      }

      case nlDiv: // divide
      {
        debugout << "divide" << std::endl;
        Entry const term1 = stack.back(); stack.pop_back();
        Entry const term2 = div( stack.back(), term1 ); stack.pop_back();
        stack.push_back( term2 );
        continue;
      }
 
      case nlDivV: // divide variable
      {
        address = gmoGetjSolver( _gmo, address );
        debugout << "divide variable " << address << std::endl;
        Entry const term = div( stack.back(), _var[address] ); stack.pop_back();
        stack.push_back( term );
        continue;
      }

      case nlDivI: // divide immediate
      {
        debugout << "divide constant " << constants[address] << std::endl;
        Entry const term = div( stack.back(), FFVar( constants[address] ) ); stack.pop_back();
        stack.push_back( term );
        continue;
      }

      case nlFuncArgN: // number of function arguments
        nargs = address + 1;  // undo shift by 1
        debugout << nargs << " arguments" << std::endl;
        break;

      case nlCallArg1 :
        nargs = 1;
        /* no break */
      case nlCallArg2 :
        if( opcode == nlCallArg2 )
          nargs = 2;
          /* no break */
      case nlCallArgN :
      {
        debugout << "call function ";

        switch( GamsFuncCode(address+1) )  // undo shift by 1
        {
          case fnpi:
            debugout << "pi" << std::endl;
            res = PI;
            def = true;
            break;

          case fnmin:
          {
            debugout << "min" << std::endl;
            FFVar term1 = stack.back().value(); stack.pop_back();
            FFVar term2 = stack.back().value(); stack.pop_back();
            res = min( term1, term2 );
            def = true;
            break;
          }

          case fnmax:
          {
            debugout << "max" << std::endl;
            FFVar term1 = stack.back().value(); stack.pop_back();
            FFVar term2 = stack.back().value(); stack.pop_back();
            res = max( term1, term2 );
            def = true;
            break;
          }

          case fndiv:
          {
            debugout << "divide" << std::endl;
            Entry const term1 = stack.back(); stack.pop_back();
            res = div( stack.back(), term1 ).value(); stack.pop_back();
            def = true;
            break;
          }

          case fnsqr:
            debugout << "sqr" << std::endl;
            res = sqr( stack.back().value() ); stack.pop_back();
            def = true;
            break;

          case fnexp:
            debugout << "exp" << std::endl;
            res = exp( stack.back().value() ); stack.pop_back();
            def = true;
            break;
            
          case fnlog:
            debugout << "log" << std::endl;
            res = log( stack.back().value() ); stack.pop_back();
            def = true;
            break;

          case fnlog10:
            debugout << "log10" << std::endl;
            res = log( stack.back().value() ) * ( 1e0 / std::log(1e1) ); stack.pop_back();
            def = true;
            break;

          case fnlog2:
            debugout << "log2" << std::endl;
            res = log( stack.back().value() ) * ( 1e0 / std::log(2e0) ); stack.pop_back();
            def = true;
            break;
            
          case fnentropy:
            debugout << "entropy" << std::endl;
            res = -xlog( stack.back().value() ); stack.pop_back();
            def = true;
            break;
            
          case fnsigmoid:
            debugout << "sigmoid" << std::endl;
            res = 0.5*(1+tanh(0.5*stack.back().value())); stack.pop_back();
            def = true;
            break;

          case fnsqrt:
            debugout << "sqrt" << std::endl;
            res = sqrt( stack.back().value() ); stack.pop_back();
            def = true;
            break;

          case fnabs:
            debugout << "abs" << std::endl;
            res = fabs( stack.back().value() ); stack.pop_back();
            def = true;
            break;

          case fnerrf: // errorf of GAMS: the distribution function of the standard normal variable
            debugout << "errorf" << std::endl;
            res = 0.5 * ( 1. + erf( stack.back().value() / std::sqrt( 2. ) ) ); stack.pop_back();
            def = true;
            break;

          case fncos:
            debugout << "cos" << std::endl;
            res = cos( stack.back().value() ); stack.pop_back();
            def = true;
            break;

          case fnsin:
            debugout << "sin" << std::endl;
            res = sin( stack.back().value() ); stack.pop_back();
            def = true;
            break;

          case fntan:
            debugout << "tan" << std::endl;
            res = tan( stack.back().value() ); stack.pop_back();
            def = true;
            break;

          case fncosh:
            debugout << "cosh" << std::endl;
            res = cosh( stack.back().value() ); stack.pop_back();
            def = true;
            break;

          case fnsinh:
            debugout << "sinh" << std::endl;
            res = sinh( stack.back().value() ); stack.pop_back();
            def = true;
            break;

          case fntanh:
            debugout << "tanh" << std::endl;
            res = tanh( stack.back().value() ); stack.pop_back();
            def = true;
            break;

          case fnarccos:
            debugout << "acos" << std::endl;
            res = acos( stack.back().value() ); stack.pop_back();
            def = true;
            break;

          case fnarcsin:
            debugout << "asin" << std::endl;
            res = asin( stack.back().value() ); stack.pop_back();
            def = true;
            break;

          case fnarctan:
            debugout << "atan" << std::endl;
            res = atan( stack.back().value() ); stack.pop_back();
            def = true;
            break;

          case fnarctan2:
          {
            debugout << "atan2" << std::endl;
            FFVar term1 = stack.back().value(); stack.pop_back();
            FFVar term2 = stack.back().value(); stack.pop_back();
            res = atan( term2 / term1 );
            def = true;
            break;
          }
          
          case fnpower:  // x ^ y
          case fnrpower: // x ^ y
          case fncvpower: // constant ^ x
          case fnvcpower: // x ^ constant
          {
            debugout << "power" << std::endl;
            FFVar term1 = stack.back().value(); stack.pop_back();
            FFVar term2 = stack.back().value(); stack.pop_back();
            res = pow( term2, term1 );
            def = true;
            break;
          }

          case fnsign:
            debugout << "sign" << std::endl;
            res = fstep( stack.back().value() ) - bstep( stack.back().value() ); stack.pop_back();
            def = true;
            break;
            
          case fnsignpower:
          {
            debugout << "signpower" << std::endl;
            FFVar term1 = stack.back().value(); stack.pop_back();
            res = stack.back().value() * pow( fabs( stack.back().value() ), term1-1 ) ; stack.pop_back();
            def = true;
            break;
          }

          case fnpoly: /* univariate polynomial */
          {
            debugout << "univariate polynomial of degree " << nargs-2 << std::endl;
            assert(nargs > 0);
            switch( nargs )
            {
              case 1:
                stack.pop_back(); // erase variable of polynomial
                res = 0e0;
                break;
 
              case 2: // "constant" polynomial
                res = stack.back().value(); stack.pop_back();
                stack.pop_back(); // erase variable of polynomial
                break;

              default: // polynomial is at least linear
              {
                std::vector<double> coef(nargs-1);
                while( nargs > 1 )
                {
                  assert( !stack.empty() && stack.back().number() );
                  coef[nargs-2] = stack.back().num();
                  stack.pop_back();
                  --nargs;
                }
                assert( !stack.empty() );
                FFVar var = stack.back().value(); stack.pop_back();
                res = coef[0] + coef[1] * var;
                for( unsigned i=2; i<coef.size(); ++i )
                  res += coef[i] * pow( var, (int)i );
              }
            }
            nargs = -1;
            def = true;
            break;
          }

//               // TODO some more we could handle
//               case fnceil: case fnfloor: case fnround:
//               case fnmod: case fntrunc: case fnsign:
//               case fndunfm:
//               case fndnorm: case fnerror: case fnfrac: case fnerrorl:
//               case fnfact /* factorial */:
//               case fnunfmi /* uniform random number */:
//               case fnncpf /* fischer: sqrt(x1^2+x2^2+2*x3) */:
//               case fnncpcm /* chen-mangasarian: x1-x3*ln(1+exp((x1-x2)/x3))*/:
//               case fnentropy /* -x*ln(x) */: case fnsigmoid /* 1/(1+exp(-x)) */:
//               case fnboolnot: case fnbooland:
//               case fnboolor: case fnboolxor: case fnboolimp:
//               case fnbooleqv: case fnrelopeq: case fnrelopgt:
//               case fnrelopge: case fnreloplt: case fnrelople:
//               case fnrelopne: case fnifthen:
//               case fnedist /* euclidian distance */:
//               case fncentropy /* x*ln((x+d)/(y+d))*/:
//               case fngamma: case fnloggamma: case fnbeta:
//               case fnlogbeta: case fngammareg: case fnbetareg:
//               case fnncpvusin /* veelken-ulbrich */:
//               case fnncpvupow /* veelken-ulbrich */:
//               case fnbinomial:
//               case fnarctan2 /* arctan(x2/x1) */:
          default:
          {
            char buffer[256];
            snprintf( buffer, sizeof buffer, "GAMS function %s not supported.", GamsFuncCodeName[address+1] );
            gevLogStat( _gev, buffer );
            return std::make_pair( res, def );
          }
        }
        break;
      }

      default:
      {
        char buffer[256];
        snprintf( buffer, sizeof buffer, "GAMS opcode %s not supported.", GamsOpCodeName[opcode] );
        gevLogStat( _gev, buffer );
        return std::make_pair( res, def );
      }
    }

    if( !def ) continue;
    stack.push_back( res );
  }

  assert( stack.size() == 1 );
  return std::make_pair( stack.back().value(), true );
#undef debugout
}
#endif

} // end: namespace mc
#endif // CANON__GAMSIO_HPP
