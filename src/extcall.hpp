// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

#ifndef CANON__EXTCALL_HPP
#define CANON__EXTCALL_HPP

#include <cstdlib>
#include <filesystem>
#include <map>
#include <mutex>
#include <string>
#include <system_error>
#include <vector>
#if !defined(_WIN32)
  #include <sys/wait.h>
#endif

namespace mc
{

//! @brief Calls to external executables (GAMS, AMPL) through the command interpreter of
//!        std::system: /bin/sh on POSIX systems, cmd.exe on MS-Windows. Only this file depends on
//!        the platform
namespace extcall
{

//! @brief Value of a build flag naming an executable or its directory, e.g.
//!        -DCANON__WITH_GAMS=\"/opt/gams\": a string; empty for a flag without a value
//!        (-DCANON__WITH_GAMS, which is 1) or with an empty one (-DCANON__WITH_GAMS=)
inline std::string flag_value( char const* s ) { return s? s: ""; }
inline std::string flag_value( int )           { return ""; }
inline std::string flag_value()                { return ""; }

//! @brief Executable from the value of a build flag or environment variable: the value itself,
//!        the executable name in the directory that it names, or name alone (looked up in the PATH
//!        by the command interpreter) for an empty value
inline std::string executable
( std::string const& value, std::string const& name )
{
  if( value.empty() ) return name;
  std::error_code ec;
  if( std::filesystem::is_directory( value, ec ) )
    return ( std::filesystem::path( value ) / name ).string();
  return value;
}

//! @brief Whether an executable given with a directory does not exist (one without a directory
//!        is looked up in the PATH when it is run). On MS-Windows, exe stands for exe.exe too
inline bool missing
( std::string const& exe )
{
  std::filesystem::path const p( exe );
  if( !p.has_parent_path() ) return false;
  std::error_code ec;
  if( std::filesystem::exists( p, ec ) ) return false;
#if defined(_WIN32)
  if( std::filesystem::exists( p.string() + ".exe", ec ) ) return false;
#endif
  return true;
}

//! @brief Directories added to look for an executable in, by its name (e.g. by the Python module canon: the GAMS
//!        system of the package gamspy_base, the AMPL of the package ampl_module_base)
inline std::map<std::string,std::vector<std::string>>& search_paths
()
{
  static std::map<std::string,std::vector<std::string>> s;
  return s;
}

inline std::mutex& search_mutex
()
{
  static std::mutex m;
  return m;
}

//! @brief Add the directory <a>dir</a> to look for the executable <a>name</a> in (and in its subdirectory bin)
inline void add_search_path
( std::string const& name, std::string const& dir )
{
  std::lock_guard<std::mutex> lock( search_mutex() );
  search_paths()[name].push_back( dir );
}

//! @brief Whether the file <a>p</a> exists (on MS-Windows, also <a>p</a>.exe)
inline bool is_file
( std::filesystem::path const& p )
{
  std::error_code ec;
  if( std::filesystem::is_regular_file( p, ec ) ) return true;
#if defined(_WIN32)
  if( std::filesystem::is_regular_file( p.string() + ".exe", ec ) ) return true;
#endif
  return false;
}

//! @brief An executable and where it was found
struct Located
{
  //! @brief The executable: a path, or the name alone (looked up in the PATH when it is run)
  std::string exe;
  //! @brief Where it was found: the environment variable, the build flag, a directory added, or the PATH
  std::string from;
};

//! @brief The executable <a>name</a>: the value <a>env</a> of the environment variable <a>var</a> where set; otherwise
//!        the value of the build flag <a>flag</a> where not empty; otherwise the first of the directories added with
//!        add_search_path (or their subdirectory bin) that holds it; otherwise <a>name</a> alone, looked up in the PATH
inline Located locate
( char const* env, char const* var, std::string const& flag, std::string const& name, char const* flagname )
{
  if( env && *env )
    return { executable( env, name ), var };
  if( !flag.empty() )
    return { executable( flag, name ), flagname };
  {
    std::lock_guard<std::mutex> lock( search_mutex() );
    auto it = search_paths().find( name );
    if( it != search_paths().end() )
      for( auto const& d : it->second )
        for( auto const& p : { std::filesystem::path( d ) / name, std::filesystem::path( d ) / "bin" / name } )
          if( is_file( p ) ) return { p.string(), d };
  }
  return { name, "the PATH" };
}

//! @brief Full path of an executable: <a>exe</a> itself if given with a directory, otherwise the first match in the
//!        directories of the PATH (with the extensions of PATHEXT on MS-Windows); empty if not found
inline std::filesystem::path which
( std::string const& exe )
{
  namespace fs = std::filesystem;
  fs::path const p( exe );
  std::error_code ec;
  if( p.has_parent_path() ){
    if( fs::is_regular_file( p, ec ) ) return p;
#if defined(_WIN32)
    if( fs::is_regular_file( p.string() + ".exe", ec ) ) return p.string() + ".exe";
#endif
    return {};
  }
  char const* path = std::getenv( "PATH" );
  if( !path ) return {};
#if defined(_WIN32)
  char const sep = ';';
  std::vector<std::string> exts = { "", ".exe", ".bat", ".cmd" };
#else
  char const sep = ':';
  std::vector<std::string> exts = { "" };
#endif
  std::string const s( path );
  for( std::size_t b = 0, e; b <= s.size(); b = e+1 ){
    e = s.find( sep, b );
    if( e == std::string::npos ) e = s.size();
    std::string const d = s.substr( b, e-b );
    if( !d.empty() )
      for( auto const& x : exts )
        if( fs::is_regular_file( fs::path( d ) / ( exe + x ), ec ) ) return fs::path( d ) / ( exe + x );
  }
  return {};
}

//! @brief One argument, quoted for the command interpreter: single quotes for /bin/sh; double
//!        quotes for cmd.exe and the C runtime of the program called (a double quote cannot appear
//!        in a Windows path; trailing backslashes are doubled, so that the closing quote is not
//!        escaped). On MS-Windows, a '%' in an argument may still be expanded by cmd.exe
inline std::string quote
( std::string const& s )
{
#if defined(_WIN32)
  std::string r = "\"" + s;
  for( auto it = s.rbegin(); it != s.rend() && *it == '\\'; ++it ) r += '\\';
  return r + "\"";
#else
  std::string r = "'";
  for( char c : s ){
    if( c == '\'' ) r += "'\\''";
    else            r += c;
  }
  return r + "'";
#endif
}

//! @brief One argument <a>key</a>="<a>value</a>" for a program that reads its command line itself and takes a
//!        value with spaces between double quotes, as GAMS does (SCRDIR="/my dir"): the double quotes reach the
//!        program -- protected by single quotes for /bin/sh, as they are for cmd.exe, which passes the line on. Such
//!        a program does not take the whole argument between double quotes ("key=value"), which is what quote
//!        gives on MS-Windows. A value shall not hold a double quote
inline std::string keyvalue
( std::string const& key, std::string const& value )
{
  std::string const arg = key + "=\"" + value + "\"";
#if defined(_WIN32)
  return arg;
#else
  return quote( arg );
#endif
}

//! @brief Exit code of a command not found by the command interpreter
#if defined(_WIN32)
inline constexpr int NOTFOUND = 9009;
#else
inline constexpr int NOTFOUND = 127;
#endif

//! @brief Run a command line made of quoted arguments, and return the exit code of the command:
//!        NOTFOUND if the command interpreter cannot find it, 128+n if it is killed by signal n
//!        (POSIX), -1 if no command interpreter can be started
inline int run
( std::string const& cmd )
{
#if defined(_WIN32)
  // cmd.exe /c removes the first and the last quote of a command line that starts with a quote:
  // the line is put in one more pair of them
  return std::system( ( "\"" + cmd + "\"" ).c_str() );
#else
  int const rc = std::system( cmd.c_str() );
  if( rc == -1 ) return -1;
  if( WIFEXITED( rc ) )   return WEXITSTATUS( rc );
  if( WIFSIGNALED( rc ) ) return 128 + WTERMSIG( rc );
  return rc;
#endif
}

} // end namespace extcall
} // end namespace mc

#endif
