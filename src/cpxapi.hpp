// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

#ifndef CANON__CPXAPI_HPP
#define CANON__CPXAPI_HPP

// The C callable library of CPLEX, loaded at run time.
//
// mc::MIPSLV_CPLEX calls the CPLEX library through the table of functions below, filled when the library is first
// needed: nothing of CPLEX is needed to compile CANON, and a build of CANON uses whichever CPLEX (20.1 or later) it
// finds when it runs -- a CPLEX Optimization Studio, or the library inside the Python package cplex. The
// declarations are those of cpxconst.h and cplex.h for the functions used (checked against CPLEX 22.1); constants
// are in namespace mc::cpx rather than macros, so that this header can be included next to cplex.h.
//
// The library is looked for, in this order:
//   1. CANON_CPLEX_LIBRARY: the library file itself, or a directory holding it;
//   2. CPLEX_HOME: the CPLEX Optimization Studio directory (or its subdirectory cplex/), whose library is in
//      cplex/bin/<platform>/; then the directories CPLEX_STUDIO_DIR<release> that the installer of CPLEX sets;
//   3. the directories given with mc::cpx::add_search_path, e.g. that of the Python package cplex (the Python module
//      canon does so when it is imported), and their subdirectory _internal;
//   4. the library search path of the system, under the names of the releases 20.1 to 29.2 (newest first).
// In a directory, the library of the newest release is taken: libcplexXXXX.so, libcplexXXXX.dylib or cplexXXXX.dll.
//
// The CPLEX of the Python package cplex is the Community Edition, limited to models of 1000 variables and 1000
// constraints: CPLEX refuses larger ones when solving them (error 1016). mc::cpx::community tells which edition was
// loaded.

#include <algorithm>
#include <array>
#include <cstdlib>
#include <filesystem>
#include <mutex>
#include <regex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#if defined(_WIN32)
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  // no min and max macros: they break std::min, std::numeric_limits<T>::max and the headers of HiGHS included after
  #ifndef NOMINMAX
    #define NOMINMAX
  #endif
  #include <windows.h>
#else
  #include <dlfcn.h>
#endif

// The opaque types of cplex.h (declared the same way there)
struct cpxenv;
struct cpxlp;

namespace mc
{

//! @brief Error of the CPLEX library, or of its loading: message and error code (0 if none)
class CPXException
: public std::runtime_error
{
  int _code;
public:
  CPXException
    ( std::string const& msg, int const code=0 )
    : std::runtime_error( msg ), _code( code )
    {}
  //! @brief Message
  std::string getMessage
    ()
    const
    { return what(); }
  //! @brief Error code of the CPLEX library, or -1 if the library could not be loaded
  int getErrorCode
    ()
    const
    { return _code; }
};

namespace cpx
{

typedef ::cpxenv env_t;
typedef ::cpxlp  lp_t;

//! @brief Oldest release of CPLEX supported, as returned by CPXversionnumber (20.1.0.0)
inline constexpr int MIN_VERSION = 20010000;

// Constants of cpxconst.h
inline constexpr double INFBOUND = 1.0e20;
inline constexpr int MESSAGEBUFSIZE = 1024;
inline constexpr int MIN = 1;
inline constexpr int MAX = -1;
inline constexpr char CONTINUOUS = 'C';
inline constexpr char BINARY     = 'B';
inline constexpr char INTEGER    = 'I';
inline constexpr char TYPE_SOS1  = '1';
inline constexpr char TYPE_SOS2  = '2';
inline constexpr int MIPSTART_AUTO = 0;
inline constexpr int NO_SOLN = 0;
// Problem types
inline constexpr int PROB_LP    = 0;
inline constexpr int PROB_MILP  = 1;
inline constexpr int PROB_QP    = 5;
inline constexpr int PROB_MIQP  = 7;
inline constexpr int PROB_QCP   = 10;
inline constexpr int PROB_MIQCP = 11;
// Solution status of continuous problems
inline constexpr int STAT_OPTIMAL                = 1;
inline constexpr int STAT_UNBOUNDED              = 2;
inline constexpr int STAT_INFEASIBLE             = 3;
inline constexpr int STAT_INForUNBD              = 4;
inline constexpr int STAT_OPTIMAL_INFEAS         = 5;
inline constexpr int STAT_NUM_BEST               = 6;
inline constexpr int STAT_ABORT_IT_LIM           = 10;
inline constexpr int STAT_ABORT_TIME_LIM         = 11;
inline constexpr int STAT_ABORT_OBJ_LIM          = 12;
inline constexpr int STAT_ABORT_USER             = 13;
inline constexpr int STAT_OPTIMAL_FACE_UNBOUNDED = 20;
inline constexpr int STAT_FEASIBLE               = 23;
inline constexpr int STAT_FIRSTORDER             = 24;
inline constexpr int STAT_ABORT_DETTIME_LIM      = 25;
// Solution status of mixed-integer problems
inline constexpr int MIP_OPTIMAL                = 101;
inline constexpr int MIP_OPTIMAL_TOL            = 102;
inline constexpr int MIP_INFEASIBLE             = 103;
inline constexpr int MIP_SOL_LIM                = 104;
inline constexpr int MIP_NODE_LIM_FEAS          = 105;
inline constexpr int MIP_TIME_LIM_FEAS          = 107;
inline constexpr int MIP_TIME_LIM_INFEAS        = 108;
inline constexpr int MIP_FAIL_FEAS              = 109;
inline constexpr int MIP_MEM_LIM_FEAS           = 111;
inline constexpr int MIP_ABORT_FEAS             = 113;
inline constexpr int MIP_OPTIMAL_INFEAS         = 115;
inline constexpr int MIP_FAIL_FEAS_NO_TREE      = 116;
inline constexpr int MIP_UNBOUNDED              = 118;
inline constexpr int MIP_INForUNBD              = 119;
inline constexpr int MIP_FEASIBLE               = 127;
inline constexpr int MIP_OPTIMAL_POPULATED      = 129;
inline constexpr int MIP_OPTIMAL_POPULATED_TOL  = 130;
inline constexpr int MIP_DETTIME_LIM_FEAS       = 131;
inline constexpr int MIP_DETTIME_LIM_INFEAS     = 132;
// Error codes
inline constexpr int ERR_RESTRICTED_VERSION = 1016;
// Parameters
inline constexpr int PARAM_ADVIND            = 1001;
inline constexpr int PARAM_EPOPT             = 1014;
inline constexpr int PARAM_EPRHS             = 1016;
inline constexpr int PARAM_SIMDISPLAY        = 1019;
inline constexpr int PARAM_PREIND            = 1030;
inline constexpr int PARAM_SCRIND            = 1035;
inline constexpr int PARAM_TILIM             = 1039;
inline constexpr int PARAM_REDUCE            = 1057;
inline constexpr int PARAM_LPMETHOD          = 1062;
inline constexpr int PARAM_THREADS           = 1067;
inline constexpr int PARAM_NUMERICALEMPHASIS = 1083;
inline constexpr int PARAM_EPAGAP            = 2008;
inline constexpr int PARAM_EPGAP             = 2009;
inline constexpr int PARAM_EPINT             = 2010;
inline constexpr int PARAM_MIPDISPLAY        = 2012;
inline constexpr int PARAM_MIPEMPHASIS       = 2058;

//! @brief The functions of the CPLEX library used by CANON, and the library they come from
struct Library
{
  //! @brief Path of the library loaded
  std::string path;
  //! @brief Release of the library loaded, as returned by CPXversionnumber: 22010100 for 22.1.1.0
  int version = 0;

  // Environments
  env_t* (*openCPLEX)( int* ) = nullptr;
  int  (*closeCPLEX)( env_t** ) = nullptr;
  int  (*versionnumber)( env_t const*, int* ) = nullptr;
  char const* (*geterrorstring)( env_t const*, int, char* ) = nullptr;
  int  (*setintparam)( env_t*, int, int ) = nullptr;
  int  (*setdblparam)( env_t*, int, double ) = nullptr;
  int  (*setlogfilename)( env_t const*, char const*, char const* ) = nullptr;
  int  (*setterminate)( env_t*, volatile int* ) = nullptr;
  // Problems
  lp_t* (*createprob)( env_t const*, int*, char const* ) = nullptr;
  int  (*freeprob)( env_t const*, lp_t** ) = nullptr;
  int  (*newcols)( env_t const*, lp_t*, int, double const*, double const*, double const*, char const*,
                   char** ) = nullptr;
  int  (*addrows)( env_t const*, lp_t*, int, int, int, double const*, char const*, int const*, int const*,
                   double const*, char**, char** ) = nullptr;
  int  (*addqconstr)( env_t const*, lp_t*, int, int, double, int, int const*, double const*, int const*,
                      int const*, double const*, char const* ) = nullptr;
  int  (*addsos)( env_t const*, lp_t*, int, int, char const*, int const*, int const*, double const*,
                  char** ) = nullptr;
  int  (*delrows)( env_t const*, lp_t*, int, int ) = nullptr;
  int  (*chgobj)( env_t const*, lp_t*, int, int const*, double const* ) = nullptr;
  int  (*chgobjsen)( env_t const*, lp_t*, int ) = nullptr;
  int  (*chgrhs)( env_t const*, lp_t*, int, int const*, double const* ) = nullptr;
  int  (*copyorder)( env_t const*, lp_t*, int, int const*, int const*, int const* ) = nullptr;
  int  (*addmipstarts)( env_t const*, lp_t*, int, int, int const*, int const*, double const*, int const*,
                        char** ) = nullptr;
  int  (*writeprob)( env_t const*, lp_t const*, char const*, char const* ) = nullptr;
  // Optimization
  int  (*lpopt)( env_t const*, lp_t* ) = nullptr;
  int  (*qpopt)( env_t const*, lp_t* ) = nullptr;
  int  (*baropt)( env_t const*, lp_t* ) = nullptr;
  int  (*mipopt)( env_t const*, lp_t* ) = nullptr;
  // Queries
  int  (*getprobtype)( env_t const*, lp_t const* ) = nullptr;
  int  (*getnumcols)( env_t const*, lp_t const* ) = nullptr;
  int  (*getnumrows)( env_t const*, lp_t const* ) = nullptr;
  int  (*getnumqconstrs)( env_t const*, lp_t const* ) = nullptr;
  int  (*getnumsos)( env_t const*, lp_t const* ) = nullptr;
  int  (*getobjsen)( env_t const*, lp_t const* ) = nullptr;
  int  (*getobj)( env_t const*, lp_t const*, double*, int, int ) = nullptr;
  int  (*getlb)( env_t const*, lp_t const*, double*, int, int ) = nullptr;
  int  (*getub)( env_t const*, lp_t const*, double*, int, int ) = nullptr;
  int  (*getrhs)( env_t const*, lp_t const*, double*, int, int ) = nullptr;
  int  (*getsense)( env_t const*, lp_t const*, char*, int, int ) = nullptr;
  int  (*getrows)( env_t const*, lp_t const*, int*, int*, int*, double*, int, int*, int, int ) = nullptr;
  int  (*getstat)( env_t const*, lp_t const* ) = nullptr;
  int  (*solninfo)( env_t const*, lp_t const*, int*, int*, int*, int* ) = nullptr;
  int  (*getobjval)( env_t const*, lp_t const*, double* ) = nullptr;
  int  (*getbestobjval)( env_t const*, lp_t const*, double* ) = nullptr;
  int  (*getx)( env_t const*, lp_t const*, double*, int, int ) = nullptr;
  int  (*getpi)( env_t const*, lp_t const*, double*, int, int ) = nullptr;
  int  (*dualfarkas)( env_t const*, lp_t const*, double*, double* ) = nullptr;
  int  (*getsolnpoolnumsolns)( env_t const*, lp_t const* ) = nullptr;
  int  (*getsolnpoolx)( env_t const*, lp_t const*, int, double*, int, int ) = nullptr;

  //! @brief Message of the error code <a>err</a>, without the prefix "CPLEX Error <code>: " and the final newline
  std::string message
    ( env_t const* env, int const err )
    const
    {
      char buf[MESSAGEBUFSIZE] = "";
      char const* m = geterrorstring( env, err, buf );
      std::string msg = m? m: "";
      while( !msg.empty() && ( msg.back() == '\n' || msg.back() == ' ' || msg.back() == '.' ) ) msg.pop_back();
      std::size_t const p = msg.find( ": " );
      if( msg.rfind( "CPLEX Error", 0 ) == 0 && p != std::string::npos ) msg.erase( 0, p+2 );
      if( msg.empty() ) msg = "error " + std::to_string( err );
      return msg;
    }

  //! @brief Release as a string, e.g. 22.1.1.0
  std::string release
    ()
    const
    {
      return std::to_string( version / 1000000 ) + "." + std::to_string( version / 10000 % 100 ) + "."
           + std::to_string( version / 100 % 100 ) + "." + std::to_string( version % 100 );
    }
};

namespace detail
{

struct State
{
  std::mutex mtx;
  std::vector<std::string> hints;
  bool tried = false, loaded = false;
  std::string msg;
  Library lib;
  void* handle = nullptr;
  bool envtried = false, envok = false, community = false;
  std::string envmsg;
};

inline State& state
()
{
  static State s;   // never destroyed before the users of the library
  return s;
}

inline void* open
( std::string const& path, std::string& err )
{
#if defined(_WIN32)
  HMODULE h = LoadLibraryA( path.c_str() );
  if( !h ) err = "cannot be loaded (error " + std::to_string( GetLastError() ) + ")";
  return (void*)h;
#else
  void* h = dlopen( path.c_str(), RTLD_NOW | RTLD_LOCAL );
  if( !h ){ char const* e = dlerror(); err = e? e: "cannot be loaded"; }
  return h;
#endif
}

inline void close
( void* h )
{
#if defined(_WIN32)
  FreeLibrary( (HMODULE)h );
#else
  dlclose( h );
#endif
}

inline void* symbol
( void* h, char const* name )
{
#if defined(_WIN32)
  return (void*)GetProcAddress( (HMODULE)h, name );
#else
  return dlsym( h, name );
#endif
}

//! @brief Release of the digits in a library name: 2211 is 22.1.1, 12100 is 12.10.0
inline std::array<int,3> release_of
( std::string const& d )
{
  if( d.size() == 4 ) return { std::stoi( d.substr( 0, 2 ) ), d[2]-'0', d[3]-'0' };
  if( d.size() == 5 ) return { std::stoi( d.substr( 0, 2 ) ), std::stoi( d.substr( 2, 2 ) ), d[4]-'0' };
  return { 0, 0, 0 };
}

//! @brief The library files of CPLEX in a directory, newest release first
inline std::vector<std::string> scan
( std::filesystem::path const& dir )
{
  std::vector<std::pair<std::array<int,3>,std::string>> found;
  std::error_code ec;
  if( !std::filesystem::is_directory( dir, ec ) ) return {};
#if defined(_WIN32)
  static std::regex const pat( "^cplex([0-9]{4,5})\\.dll$", std::regex::icase );
#elif defined(__APPLE__)
  static std::regex const pat( "^libcplex([0-9]{4,5})\\.dylib$" );
#else
  static std::regex const pat( "^libcplex([0-9]{4,5})\\.so$" );
#endif
  for( auto const& e : std::filesystem::directory_iterator( dir, ec ) ){
    std::smatch m;
    std::string const name = e.path().filename().string();
    if( std::regex_match( name, m, pat ) ) found.push_back( { release_of( m[1] ), e.path().string() } );
  }
  std::sort( found.begin(), found.end(), []( auto const& a, auto const& b ){ return a.first > b.first; } );
  std::vector<std::string> paths;
  for( auto const& f : found ) paths.push_back( f.second );
  return paths;
}

//! @brief The library files in the platform directories bin/<platform> of a CPLEX installation <a>dir</a> (the
//!        CPLEX Optimization Studio directory, or its subdirectory cplex/)
inline std::vector<std::string> scan_studio
( std::filesystem::path const& dir )
{
  std::vector<std::string> paths;
  std::error_code ec;
  for( auto const& base : { dir / "cplex" / "bin", dir / "bin" } ){
    if( !std::filesystem::is_directory( base, ec ) ) continue;
    for( auto const& p : scan( base ) ) paths.push_back( p );
    std::vector<std::filesystem::path> sub;
    for( auto const& e : std::filesystem::directory_iterator( base, ec ) )
      if( e.is_directory( ec ) ) sub.push_back( e.path() );
    std::sort( sub.begin(), sub.end() );
    for( auto const& d : sub )
      for( auto const& p : scan( d ) ) paths.push_back( p );
  }
  return paths;
}

//! @brief File name of the library of a release (digits as in the name, e.g. 2211) on the library search path
inline std::string libname
( std::string const& digits )
{
#if defined(_WIN32)
  return "cplex" + digits + ".dll";
#elif defined(__APPLE__)
  return "libcplex" + digits + ".dylib";
#else
  return "libcplex" + digits + ".so";
#endif
}

//! @brief The releases looked for on the library search path and in CPLEX_STUDIO_DIR<release>, newest first
inline std::vector<std::string> releases
()
{
  std::vector<std::string> r;
  for( int major = 29; major >= 20; --major )
    for( int minor = 2; minor >= 0; --minor )
      for( int fix = 3; fix >= 0; --fix )
        r.push_back( std::to_string( major ) + std::to_string( minor ) + std::to_string( fix ) );
  return r;
}

//! @brief The candidates, in the order they are tried, with where each comes from
inline std::vector<std::pair<std::string,std::string>> candidates
( State const& s )
{
  std::vector<std::pair<std::string,std::string>> c;
  auto add = [&]( std::vector<std::string> const& paths, std::string const& from ){
    for( auto const& p : paths ) c.push_back( { p, from } );
  };
  if( char const* v = std::getenv( "CANON_CPLEX_LIBRARY" ); v && *v ){
    std::error_code ec;
    if( std::filesystem::is_directory( v, ec ) ){
      add( scan( v ), "CANON_CPLEX_LIBRARY" );
      add( scan_studio( v ), "CANON_CPLEX_LIBRARY" );
    }
    else
      c.push_back( { v, "CANON_CPLEX_LIBRARY" } );
  }
  if( char const* v = std::getenv( "CPLEX_HOME" ); v && *v )
    add( scan_studio( v ), "CPLEX_HOME" );
  for( auto const& r : releases() ){
    std::string const var = "CPLEX_STUDIO_DIR" + r;
    if( char const* v = std::getenv( var.c_str() ); v && *v )
      add( scan_studio( v ), var );
  }
  for( auto const& h : s.hints ){
    add( scan( h ), h );
    add( scan( std::filesystem::path( h ) / "_internal" ), h );
  }
  for( auto const& r : releases() )
    c.push_back( { libname( r ), "the library search path" } );
  return c;
}

//! @brief Resolve the functions of the library <a>h</a> into <a>L</a>; the name of the first missing one otherwise
inline std::string resolve
( void* h, Library& L )
{
#define CANON__CPX_REQ( field, name ) \
  if( !( L.field = reinterpret_cast<decltype(L.field)>( symbol( h, #name ) ) ) ) return #name;
  CANON__CPX_REQ( openCPLEX,      CPXopenCPLEX )
  CANON__CPX_REQ( closeCPLEX,     CPXcloseCPLEX )
  CANON__CPX_REQ( versionnumber,  CPXversionnumber )
  CANON__CPX_REQ( geterrorstring, CPXgeterrorstring )
  CANON__CPX_REQ( setintparam,    CPXsetintparam )
  CANON__CPX_REQ( setdblparam,    CPXsetdblparam )
  CANON__CPX_REQ( setlogfilename, CPXsetlogfilename )
  CANON__CPX_REQ( setterminate,   CPXsetterminate )
  CANON__CPX_REQ( createprob,     CPXcreateprob )
  CANON__CPX_REQ( freeprob,       CPXfreeprob )
  CANON__CPX_REQ( newcols,        CPXnewcols )
  CANON__CPX_REQ( addrows,        CPXaddrows )
  CANON__CPX_REQ( addqconstr,     CPXaddqconstr )
  CANON__CPX_REQ( addsos,         CPXaddsos )
  CANON__CPX_REQ( delrows,        CPXdelrows )
  CANON__CPX_REQ( chgobj,         CPXchgobj )
  CANON__CPX_REQ( chgobjsen,      CPXchgobjsen )
  CANON__CPX_REQ( chgrhs,         CPXchgrhs )
  CANON__CPX_REQ( copyorder,      CPXcopyorder )
  CANON__CPX_REQ( addmipstarts,   CPXaddmipstarts )
  CANON__CPX_REQ( writeprob,      CPXwriteprob )
  CANON__CPX_REQ( lpopt,          CPXlpopt )
  CANON__CPX_REQ( qpopt,          CPXqpopt )
  CANON__CPX_REQ( baropt,         CPXbaropt )
  CANON__CPX_REQ( mipopt,         CPXmipopt )
  CANON__CPX_REQ( getprobtype,    CPXgetprobtype )
  CANON__CPX_REQ( getnumcols,     CPXgetnumcols )
  CANON__CPX_REQ( getnumrows,     CPXgetnumrows )
  CANON__CPX_REQ( getnumqconstrs, CPXgetnumqconstrs )
  CANON__CPX_REQ( getnumsos,      CPXgetnumsos )
  CANON__CPX_REQ( getobjsen,      CPXgetobjsen )
  CANON__CPX_REQ( getobj,         CPXgetobj )
  CANON__CPX_REQ( getlb,          CPXgetlb )
  CANON__CPX_REQ( getub,          CPXgetub )
  CANON__CPX_REQ( getrhs,         CPXgetrhs )
  CANON__CPX_REQ( getsense,       CPXgetsense )
  CANON__CPX_REQ( getrows,        CPXgetrows )
  CANON__CPX_REQ( getstat,        CPXgetstat )
  CANON__CPX_REQ( solninfo,       CPXsolninfo )
  CANON__CPX_REQ( getobjval,      CPXgetobjval )
  CANON__CPX_REQ( getbestobjval,  CPXgetbestobjval )
  CANON__CPX_REQ( getx,           CPXgetx )
  CANON__CPX_REQ( getpi,          CPXgetpi )
  CANON__CPX_REQ( dualfarkas,     CPXdualfarkas )
  CANON__CPX_REQ( getsolnpoolnumsolns, CPXgetsolnpoolnumsolns )
  CANON__CPX_REQ( getsolnpoolx,   CPXgetsolnpoolx )
#undef CANON__CPX_REQ
  return "";
}

//! @brief Load the first library that can be used, into <a>s</a>; false with the reasons in s.msg otherwise
inline bool load
( State& s )
{
  std::string tried;
  for( auto const& [path, from] : candidates( s ) ){
    std::string err;
    void* h = open( path, err );
    if( !h ){
      if( from != "the library search path" ) tried += "\n  " + path + " (" + from + "): " + err;
      continue;
    }
    Library L;
    std::string const missing = resolve( h, L );
    if( !missing.empty() ){
      tried += "\n  " + path + " (" + from + "): no function " + missing + " -- not a CPLEX library?";
      close( h );
      continue;
    }
    // The release is that of an environment: CPXversionnumber needs one
    int status = 0;
    env_t* env = L.openCPLEX( &status );
    if( !env ){
      tried += "\n  " + path + " (" + from + "): cannot open a CPLEX environment: " + L.message( nullptr, status );
      close( h );
      continue;
    }
    L.versionnumber( env, &L.version );
    L.closeCPLEX( &env );
    if( L.version < MIN_VERSION ){
      tried += "\n  " + path + " (" + from + "): CPLEX " + L.release() + ", CANON needs 20.1 or later";
      close( h );
      continue;
    }
    L.path = path;
    s.lib = L;
    s.handle = h;   // never closed: the functions stay in use until the process ends
    return true;
  }
  s.msg = "no CPLEX library (20.1 or later) could be loaded";
  if( !tried.empty() ) s.msg += ":" + tried;
  s.msg += "\n  none of the names " + libname( "2923" ) + " ... " + libname( "2010" ) + " on the library search path"
           "\nSet CANON_CPLEX_LIBRARY to the CPLEX library, or CPLEX_HOME to the CPLEX Optimization Studio directory,"
           " or install the Python package cplex (Community Edition, limited to 1000 variables and constraints)";
  return false;
}

} // namespace detail

//! @brief Add a directory to look for the CPLEX library in (and in its subdirectory _internal), after
//!        CANON_CPLEX_LIBRARY, CPLEX_HOME and CPLEX_STUDIO_DIR<release>; no effect once the library is loaded
inline void add_search_path
( std::string const& dir )
{
  auto& s = detail::state();
  std::lock_guard<std::mutex> lock( s.mtx );
  if( !s.tried ) s.hints.push_back( dir );
}

//! @brief The CPLEX library, loaded on the first call; throws mc::CPXException (error code -1) if none can be
inline Library const& library
()
{
  auto& s = detail::state();
  std::lock_guard<std::mutex> lock( s.mtx );
  if( !s.tried ){ s.tried = true; s.loaded = detail::load( s ); }
  if( !s.loaded ) throw CPXException( s.msg, -1 );
  return s.lib;
}

//! @brief Whether a CPLEX library can be loaded, with the reason in <a>why</a> if not
inline bool loadable
( std::string* why=nullptr )
{
  try{ library(); return true; }
  catch( CPXException const& e ){ if( why ) *why = e.getMessage(); return false; }
}

//! @brief Whether CPLEX can be used: the library loads and opens an environment, and solves a small linear program
//!        (tried once, the result is kept); the reason in <a>why</a> if not. The edition is found at the same time:
//!        see mc::cpx::community
inline bool usable
( std::string* why=nullptr )
{
  if( !loadable( why ) ) return false;
  auto& s = detail::state();
  std::lock_guard<std::mutex> lock( s.mtx );
  if( !s.envtried ){
    s.envtried = true;
    Library const& L = s.lib;
    int err = 0;
    env_t* env = L.openCPLEX( &err );
    lp_t* lp = nullptr;
    if( env ) lp = L.createprob( env, &err, "canon" );
    // A linear program of 1001 variables, which the Community Edition refuses (error 1016)
    if( lp ){
      int const n = 1001;
      std::vector<double> obj( n, 1. ), lb( n, 0. ), ub( n, 1. );
      err = L.newcols( env, lp, n, obj.data(), lb.data(), ub.data(), nullptr, nullptr );
      if( !err ) err = L.setintparam( env, PARAM_SCRIND, 0 );
      if( !err ) err = L.lpopt( env, lp );
      if( err == ERR_RESTRICTED_VERSION ){ s.community = true; err = 0; }
      else if( !err && L.getstat( env, lp ) != STAT_OPTIMAL ) err = -1;
    }
    s.envok = !err;
    if( err ){
      s.envmsg = "CPLEX " + L.release() + " (" + L.path + ") "
               + ( !env? "cannot open an environment: ": !lp? "cannot create a problem: ": "cannot solve a problem: " )
               + ( err > 0? L.message( env, err ): std::string( "unexpected status" ) );
    }
    if( lp ) L.freeprob( env, &lp );
    if( env ) L.closeCPLEX( &env );
  }
  if( !s.envok && why ) *why = s.envmsg;
  return s.envok;
}

//! @brief Whether the CPLEX loaded is the Community Edition, limited to models of 1000 variables and 1000
//!        constraints, as in the Python package cplex (false if CPLEX cannot be used)
inline bool community
()
{
  if( !usable() ) return false;
  auto& s = detail::state();
  std::lock_guard<std::mutex> lock( s.mtx );
  return s.community;
}

} // namespace cpx

} // namespace mc

#endif
