# THIRD-PARTY LIBRARIES <<-- CHANGE AS APPROPRIATE -->>

PATH_CANON = $(shell cd ../.. ; pwd)
include $(PATH_CANON)/src/makeoptions.mk

#LDFLAGS = -ldl -Wl,-rpath,\$$ORIGIN -Wl,-rpath,$(PATH_GAMS)

#####

all: check_SQUAD check_SELIM check_SRED SQUAD-TEST SELIM-TEST SRED-TEST

check_SQUAD : check_SQUAD.o
	$(CPP) $(PROF) $^ $(LIB_CANON) -o $@

check_SELIM : check_SELIM.o
	$(CPP) $(PROF) $^ $(LIB_CANON) -o $@

check_SRED : check_SRED.o
	$(CPP) $(PROF) $^ $(LIB_CANON) -o $@

SQUAD-TEST : SQUAD-TEST.o
	$(CPP) $(PROF) $^ $(LIB_CANON) -o $@

SELIM-TEST : SELIM-TEST.o
	$(CPP) $(PROF) $^ $(LIB_CANON) -o $@

SRED-TEST : SRED-TEST.o
	$(CPP) $(PROF) $^ $(LIB_CANON) -o $@

%.o : %.cpp
	$(CPP) -c $(FLAG_CPP) $(FLAG_CANON) $(INC_CANON) $< -o $@

#####

clean :
	rm -f check_SQUAD check_SELIM check_SRED SQUAD-TEST SELIM-TEST SRED-TEST
	rm -f *.o *.out *.eps *.dot *.svg *.lp *~

