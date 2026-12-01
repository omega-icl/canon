#!/bin/bash
# Build mc::ModelReader with each combination of CANON__WITH_MP and CANON__WITH_AMPL, and read an .nl
# and a .mod file with each, the AMPL executable being the stand-in fake_ampl (which copies the .nl
# file of the same base name from FAKE_AMPL_FIXTURES). Prints the outcome of each case.
# usage: check_flags.sh model.nl     (with model.row/.col next to it if any)
# environment: CANON_SRC (with reader.hpp, amplio.hpp, gamsio.hpp, base_nlp.hpp, base_opt.hpp),
#              MCPP_SRC, MP_HOME (as for check_amplio.sh)
here=$(cd $(dirname $0); pwd); nl=$(cd $(dirname $1); pwd)/$(basename $1); b=$(basename $1 .nl)
CANON_SRC=${CANON_SRC:-$here/../../src}; MCPP_SRC=${MCPP_SRC:-$MCPP_HOME/src/mc}; MP_HOME=${MP_HOME:-$AMPLMP_HOME}
w=$here/flags; rm -rf $w; mkdir -p $w/bin $w/ampldir $w/fix $w/models
cp $here/fake_ampl $w/bin/ampl; cp $here/fake_ampl $w/ampldir/ampl; chmod +x $w/bin/ampl $w/ampldir/ampl
cp ${nl%.nl}.* $w/fix/ 2>/dev/null; cp $nl $w/models/; echo "# model" > $w/models/$b.mod
CXX="g++ -std=c++20 -O1 -w -DMC__USE_THREAD -DMC__USE_BOOST -I$CANON_SRC -I$MCPP_SRC -isystem $MP_HOME/include $here/check_reader_flags.cpp"
LK="-L$MP_HOME/build/lib -lmp -pthread"
$CXX -o $w/r_none -pthread || exit 1
$CXX -DCANON__WITH_MP -o $w/r_mp $LK || exit 1
$CXX -DCANON__WITH_AMPL -o $w/r_ampl $LK || exit 1
$CXX "-DCANON__WITH_AMPL=\"$w/ampldir/ampl\"" -o $w/r_exe $LK || exit 1
$CXX "-DCANON__WITH_AMPL=\"$w/ampldir\"" -o $w/r_dir $LK || exit 1
$CXX "-DCANON__WITH_AMPL=\"/nonexistent/ampl\"" -o $w/r_bad $LK || exit 1
cd $w/models; export FAKE_AMPL_FIXTURES=$w/fix
P0="/usr/bin:/bin"; PF="$w/bin:/usr/bin:/bin"
run(){ name=$1; shift; echo "== $name"; "$@" 2>&1 | sed 's/^/   /'; }
run "no flag" env PATH=$P0 $w/r_none $b.nl $b.mod
run "CANON__WITH_MP" env PATH=$P0 $w/r_mp $b.nl $b.mod
run "CANON__WITH_AMPL, ampl in the PATH" env PATH=$PF $w/r_ampl $b.mod
run "CANON__WITH_AMPL, no ampl in the PATH" env PATH=$P0 $w/r_ampl $b.mod
run "CANON__WITH_AMPL, AMPL_EXE set" env PATH=$P0 AMPL_EXE=$w/ampldir/ampl $w/r_ampl $b.mod
run "CANON__WITH_AMPL=executable" env PATH=$P0 $w/r_exe $b.mod $b.nl
run "CANON__WITH_AMPL=directory" env PATH=$P0 $w/r_dir $b.mod
run "CANON__WITH_AMPL=missing executable" env PATH=$PF $w/r_bad $b.mod
run "CANON__WITH_AMPL=missing executable, AMPL_EXE set" env PATH=$P0 AMPL_EXE=$w/ampldir $w/r_bad $b.mod
# Presolve of AMPL: off in the script that AMPL runs unless mc::AMPLIO::options.PRESOLVE is set
script(){ grep '^PRESOLVE' $1 | sed 's/^PRESOLVE/   presolve of AMPL in the script:/'; }
run "presolve of AMPL, by default" env PATH=$PF FAKE_AMPL_LOG=$w/log_off $w/r_ampl $b.mod; script $w/log_off
run "presolve of AMPL, with options.PRESOLVE" env PATH=$PF FAKE_AMPL_LOG=$w/log_on $w/r_ampl --presolve $b.mod; script $w/log_on
