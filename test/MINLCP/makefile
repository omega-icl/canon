# THIRD-PARTY LIBRARIES <<-- CHANGE AS APPROPRIATE -->>

PATH_CANON = $(shell cd ../.. ; pwd)
include $(PATH_CANON)/src/makeoptions.mk

LDFLAGS = -ldl -Wl,-rpath,\$$ORIGIN -Wl,-rpath,$(PATH_GAMS)

#####

all : check_MINLCP check_SBPSLV ann_peaks test_roots

check_MINLCP : check_MINLCP.o
	$(CPP) $(PROF) $^ $(LIB_CANON) -o $@

check_SBPSLV : check_SBPSLV.o
	$(CPP) $(PROF) $^ $(LIB_CANON) -o $@

ann_peaks : ann_peaks.o
	$(CPP) $(PROF) $^ $(LIB_CANON) -o $@

test_roots : test_roots.o gmomcc.o gevmcc.o optcc.o palmcc.o
	$(CPP) $(PROF) $^ $(LIB_CANON) -o $@

# Checks: the branch-and-prune solver on its own, then MINLCP with each MIP solver compiled in
# (exit code 77 skips a solver that is not), then the model file roots.nl through the reader of
# AMPL files (exit code 77 skips it in a build without CANON__WITH_MP)
check : check_SBPSLV check_MINLCP test_roots
	./check_SBPSLV
	@for SLV in GUROBI CPLEX HIGHS; do \
		./check_MINLCP $$SLV; RC=$$?; \
		if test $$RC -ne 0 -a $$RC -ne 77; then exit $$RC; fi; \
	done
	@./test_roots roots.nl > test_roots.log 2>&1; RC=$$?; \
	if test $$RC -eq 0; then echo "test_roots roots.nl: 16 clusters"; \
	elif test $$RC -eq 77; then echo "test_roots roots.nl: skipped, no reader for .nl files in this build"; \
	else echo "test_roots roots.nl: FAILED with exit code $$RC, see test_roots.log"; exit $$RC; fi

%.o : %.cpp
	$(CPP) -c $(FLAG_CPP) $(FLAG_CANON) $(INC_CANON) $< -o $@

%.o : %.c
	$(CPP) -c $(FLAG_CPP) $(FLAG_CANON) $(INC_CANON) $< -o $@

%.c : $(PATH_GAMS)/apifiles/C/api/%.c
	cp $< $@

#####

clean:
	rm -f check_MINLCP check_SBPSLV ann_peaks test_roots
	rm -f *.o *.lp *.lst *.out *.dat *.png *.log *~
