#!/usr/bin/env python3
# Copyright (C) Benoit Chachuat, Imperial College London.
# All Rights Reserved.
# This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
# SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
#
# update_licence_header.py -- state the licence (EPL-2.0 with GPL-2.0-or-later as a Secondary License) in the header of
# every .hpp and .cpp file of CANON (after CRONOS's tools/update_licence_header.py).
#
#   python tools/update_licence_header.py [ROOT] [--dry-run | --check]
#
# ROOT defaults to the repository holding this script.  The files are the .hpp and .cpp files under src/ (the library
# and the Python binders) and test/ (the drivers); the directories .git, extern (vendored third-party code),
# src/deprecated and build* are not searched.  In each file:
#   - a header carrying the project's copyright line and the licence line
#         // This code is published under the Eclipse Public License.        (or "... License 2.0.")
#     has that line replaced by
#         // This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
#         // SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
#   - a file with no copyright line at all gets the four lines of the project's header, then an empty line, at its
#     top;
#   - a file whose header carries ANOTHER copyright (third-party code) is left alone and listed;
#   - a file with the project's copyright line but no recognisable licence line is REPORTED and left alone, rather
#     than guessed at.
# Nothing else is touched (line endings preserved).  Running it again changes nothing.
#   --dry-run   list what would change, write nothing
#   --check     exit 1 if any file still needs a change (for `make check`)
import os, re, sys

COPYRIGHT = "// Copyright (C) Benoit Chachuat, Imperial College London."
OLD = re.compile( r"^// This code is published under the Eclipse Public License( 2\.0)?\.[ \t]*$" )
NEW = [ "// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.",
        "// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later" ]
HEADER = [ COPYRIGHT, "// All Rights Reserved." ] + NEW
SEARCHED = ( "src", "test" )
SKIP_DIRS = { ".git", "extern" }
SKIP_PATHS = { os.path.normpath( "src/deprecated" ) }
HEADER_LINES = 6                     # the copyright and licence lines sit at the top of the file
OTHER = re.compile( r"copyright", re.I )

def candidates( root ):
    for top in SEARCHED:
        for d, dirs, files in os.walk( os.path.join( root, top ) ):
            rel = os.path.relpath( d, root )
            dirs[:] = sorted( x for x in dirs
                              if x not in SKIP_DIRS and not x.startswith( "build" )
                              and os.path.normpath( os.path.join( rel, x ) ) not in SKIP_PATHS )
            for f in sorted( files ):
                if f.endswith( ( ".hpp", ".cpp" ) ):
                    yield os.path.join( d, f )

def main():
    args = [ a for a in sys.argv[ 1: ] if not a.startswith( "--" ) ]
    flags = { a for a in sys.argv[ 1: ] if a.startswith( "--" ) }
    if flags - { "--dry-run", "--check" } or len( args ) > 1:
        sys.exit( "usage: update_licence_header.py [ROOT] [--dry-run | --check]" )
    root = args[ 0 ] if args else os.path.dirname( os.path.dirname( os.path.abspath( __file__ ) ) )
    write = not ( flags & { "--dry-run", "--check" } )
    updated, added, current, unrecognised, foreign = [], [], [], [], []
    for path in candidates( root ):
        raw = open( path, "rb" ).read()
        try:
            text = raw.decode( "utf-8" )
        except UnicodeDecodeError:
            unrecognised.append( os.path.relpath( path, root ) + " (not UTF-8)" ); continue
        nl = "\r\n" if "\r\n" in text else "\n"
        lines = text.split( nl )
        head = lines[ :HEADER_LINES ]
        rel = os.path.relpath( path, root )
        if COPYRIGHT not in head:
            if any( OTHER.search( l ) for l in head ):
                foreign.append( rel ); continue      # third-party code: its own licence
            lines[ 0:0 ] = HEADER + [ "" ]
            added.append( rel )
        elif NEW[ 0 ] in head:
            current.append( rel ); continue
        else:
            hits = [ i for i, l in enumerate( head ) if OLD.match( l ) ]
            if len( hits ) != 1:
                unrecognised.append( rel ); continue
            i = hits[ 0 ]
            lines[ i:i + 1 ] = NEW
            updated.append( rel )
        if write:
            open( path, "wb" ).write( nl.join( lines ).encode( "utf-8" ) )
    verb = "" if write else "to be "
    print( "update_licence_header.py: %d %supdated, %d %sgiven the header, %d already current, %d with another copyright"
           " (left alone)" % ( len( updated ), verb, len( added ), verb, len( current ), len( foreign ) ) )
    if flags & { "--dry-run", "--check" }:
        for r in updated: print( "  licence line to update: " + r )
        for r in added:   print( "  header missing: " + r )
    for r in foreign:
        print( "  another copyright (left alone): " + r )
    for r in unrecognised:
        print( "  UNRECOGNISED licence line (left alone): " + r )
    if "--check" in flags:
        return 1 if ( updated or added or unrecognised ) else 0
    return 1 if unrecognised else 0

sys.exit( main() )
