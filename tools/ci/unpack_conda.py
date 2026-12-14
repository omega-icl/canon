#!/usr/bin/env python3
# Copyright (C) Benoit Chachuat, Imperial College London.
# All Rights Reserved.
# This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
# SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
"""unpack_conda.py -- unpack conda packages (.conda files) into an installation prefix, without conda.

    python tools/ci/unpack_conda.py PREFIX FILE.conda=SHA256 [FILE.conda=SHA256 ...]

Used by tools/ci/build_deps.sh for the Windows wheels, which take Ipopt, MUMPS and OpenBLAS as built by conda-forge
(there is no Fortran compiler in the build of the wheels to build MUMPS with).  Each file is checked against its
SHA-256 first.  A .conda file is a zip archive holding pkg-<name>.tar.zst (the files) and info-<name>.tar.zst; the
files of a Windows package are under Library/ (bin, lib, include), which is taken as PREFIX: Library/bin/x.dll goes to
PREFIX/bin/x.dll.  Left out: pkgconfig files (their prefix is that of conda-forge's build machine) and whatever is not
under Library/.  The licence files of the package (info/licenses) go to PREFIX/share/licenses/<package>/.

Zstandard is read with the standard library from Python 3.14 (compression.zstd), with the package zstandard before
that, which is installed with pip if it is missing.
"""
import hashlib, io, os, subprocess, sys, tarfile, zipfile


def zstd_reader( stream ):
    try:
        from compression import zstd                    # Python 3.14 and later
        return zstd.ZstdFile( stream )
    except ImportError:
        pass
    try:
        import zstandard
    except ImportError:
        subprocess.check_call( [ sys.executable, "-m", "pip", "install", "--quiet", "zstandard" ] )
        import zstandard
    return zstandard.ZstdDecompressor().stream_reader( stream )


def members( conda, part ):
    """The tar archive of a part ("pkg" or "info") of a .conda file, read whole: these packages are a few MB"""
    with zipfile.ZipFile( conda ) as z:
        names = [ n for n in z.namelist() if n.startswith( part + "-" ) and n.endswith( ".tar.zst" ) ]
        if len( names ) != 1:
            raise SystemExit( "unpack_conda.py: %s holds %d '%s-*.tar.zst', not one" % ( conda, len( names ), part ) )
        with z.open( names[ 0 ] ) as raw:
            data = zstd_reader( raw ).read()
    return tarfile.open( fileobj = io.BytesIO( data ) )


def write( tar, member, dest ):
    os.makedirs( os.path.dirname( dest ), exist_ok = True )
    with tar.extractfile( member ) as src, open( dest, "wb" ) as out:
        out.write( src.read() )


def unpack( conda, prefix ):
    package = os.path.basename( conda )[ : -len( ".conda" ) ]
    count = 0
    with members( conda, "pkg" ) as tar:
        for m in tar.getmembers():
            parts = m.name.split( "/" )
            if not m.isfile() or parts[ 0 ] != "Library" or ".." in parts or "pkgconfig" in parts: continue
            write( tar, m, os.path.join( prefix, *parts[ 1: ] ) )
            count += 1
    with members( conda, "info" ) as tar:
        for m in tar.getmembers():
            parts = m.name.split( "/" )
            if not m.isfile() or parts[ :2 ] != [ "info", "licenses" ] or ".." in parts: continue
            write( tar, m, os.path.join( prefix, "share", "licenses", package, *parts[ 2: ] ) )
    return count


def main():
    if len( sys.argv ) < 3:
        print( __doc__ ); return 2
    prefix = sys.argv[ 1 ]
    for arg in sys.argv[ 2: ]:
        conda, _, want = arg.rpartition( "=" )
        if not conda or len( want ) != 64:
            print( "unpack_conda.py: '%s' is not FILE.conda=SHA256" % arg ); return 2
        with open( conda, "rb" ) as f:
            got = hashlib.sha256( f.read() ).hexdigest()
        if got != want.lower():
            print( "unpack_conda.py: %s has SHA-256 %s, not %s" % ( conda, got, want ) ); return 1
        n = unpack( conda, prefix )
        if not n:
            print( "unpack_conda.py: %s holds no file under Library/" % conda ); return 1
        print( "unpack_conda.py: %s -> %s (%d files)" % ( os.path.basename( conda ), prefix, n ) )
    return 0


if __name__ == "__main__":
    sys.exit( main() )
