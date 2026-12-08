# THIRD-PARTY LIBRARIES <<-- CHANGE AS APPROPRIATE -->>

PATH_CANON = $(shell cd ../.. ; pwd)
include $(PATH_CANON)/src/makeoptions.mk

LDFLAGS = -ldl -Wl,-rpath,\$$ORIGIN -Wl,-rpath,$(PATH_GAMS)

#####

all : doxydoc main test_ANN test_NN check_MINLGO check_SBBSLV

doxydoc : doxydoc.o gmomcc.o gevmcc.o optcc.o palmcc.o
	$(CPP) $(PROF) $^ $(LIB_CANON) -o $@

main : main.o gmomcc.o gevmcc.o optcc.o palmcc.o
	$(CPP) $(PROF) $^ $(LIB_CANON) -o $@

test_ANN : test_ANN.o
	$(CPP) $(PROF) $^ $(LIB_CANON) -o $@

test_ANN_DYNOPT : test_ANN_DYNOPT.o
	$(CPP) $(PROF) $^ $(LIB_CANON) -o $@

test_NN : test_NN.o
	$(CPP) $(PROF) $^ $(LIB_CANON) -o $@

check_MINLGO : check_MINLGO.o
	$(CPP) $(PROF) $^ $(LIB_CANON) -o $@

check_SBBSLV : check_SBBSLV.o
	$(CPP) $(PROF) $^ $(LIB_CANON) -o $@

# Checks: the branch-and-bound solver on its own, then MINLGO with each MIP solver compiled in
# (exit code 77 skips a solver that is not)
check : check_SBBSLV check_MINLGO
	./check_SBBSLV
	@for SLV in GUROBI CPLEX HIGHS; do \
		./check_MINLGO $$SLV; RC=$$?; \
		if test $$RC -ne 0 -a $$RC -ne 77; then exit $$RC; fi; \
	done

%.o : %.cpp
	$(CPP) -c $(FLAG_CPP) $(FLAG_CANON) $(INC_CANON) $< -o $@

%.o : %.c
	$(CPP) -c $(FLAG_CPP) $(FLAG_CANON) $(INC_CANON) $< -o $@

%.c : $(PATH_GAMS)/apifiles/C/api/%.c
	cp $< $@

#####

clean:
	rm -f doxydoc main test_ANN test_NN check_MINLGO check_SBBSLV
	rm -f *.o *.lp *.lst *.out *.dat *.eps *.dot *.svg *.ilp *.log *~

