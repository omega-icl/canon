# This makefile compiles a shared library of CANON and it creates symbolic links
# to the header files in $(incpath), binaries in $(binpath), and libraries in $(libpath)

include $(srcpath)/makeoptions.mk

#####

incobjs = base_opt.hpp base_nlp.hpp base_ae.hpp \
          squadopt.hpp selim.hpp sred.hpp aebnd.hpp \
          GamsNLinstr.h extcall.hpp gamsio.hpp gamswriter.hpp amplio.hpp reader.hpp \
          nlpsens.hpp nlpslv_ipopt.hpp nlpslv_snopt.hpp nlpslv_slsqp.hpp nlpslv_torch.hpp nlpslv.hpp ffnlpslv.hpp \
          grbapi.hpp cpxapi.hpp mipslv_gurobi.hpp mipslv_cplex.hpp mipslv_highs.hpp mipslv.hpp \
          minlpslv.hpp minlpref.hpp minlpbnd.hpp sbbslv.hpp minlgo.hpp sbpslv.hpp minlcp.hpp

binobjs = minlgo.o gmomcc.o gevmcc.o optcc.o palmcc.o

libobjs =

binname = canon

#libname = libcanon.so

#####

install: dispBuild canon_inc canon canon_lib dispInstall
	@if test ! -e $(binpath)/$(binname); then \
		echo creating symbolic link to executable $(binname); \
		cd $(binpath); ln -s $(srcpath)/$(binname) $(binname); \
	fi
#	@if test ! -e $(libpath)/$(libname); then \
#		echo creating symbolic link to shared library $(libname); \
#		cd $(libpath); ln -s $(srcpath)/$(libname) $(libname); \
#	fi
	@echo

canon: $(binobjs)
	$(CPP) $^ $(LIB_CANON) -o $@ $(LDFLAGS)

canon_lib: $(libobjs)
#	$(CPP) -shared -o $(libname) $(libobjs)

canon_inc:
	@for INC in $(incobjs); do \
		if test ! -e $(incpath)/$$INC; then \
			echo creating symbolic link to header file $$INC; \
			cd $(incpath); ln -s $(srcpath)/$$INC $$INC; \
		fi; \
	done
	@if test ! -e $(incpath)/torch_optim.hpp; then \
		echo creating symbolic link to header file torch_optim.hpp; \
		cd $(incpath); ln -s $(PATH_CANON)/extern/torch/torch_optim.hpp torch_optim.hpp; \
	fi

%.o: %.cpp
	$(CPP) -c $(FLAG_CPP) $(FLAG_CANON) $(INC_CANON) $< -o $@

%.o: %.c
	$(CPP) -c $(FLAG_CPP) $(FLAG_CANON) $(INC_CANON) $< -o $@

%.c: $(PATH_GAMS)/apifiles/C/api/%.c
	cp $< $@

dispBuild:
	@echo
	@(echo '***Compiling CANON library (ver.' $(version)')***')
	@echo

dispInstall:
	@echo
	@(echo '***Installing CANON library (ver.' $(version)')***')
	@echo

#####

clean: dispClean
	rm -fi $(libobjs) $(binobjs) $(binname) $(libname)

dispClean:
	@echo
	@(echo '***Cleaning CANON directory (ver.' $(version)')***')
	@echo

#####

uninstall: dispUninstall
	rm -f $(binobjs) $(libobjs) $(binname) $(libname)
	-(cd $(incpath); rm -f $(incobjs))
	-(cd $(binpath); rm -f $(binname))
#	-(cd $(libpath); rm -f $(libname))

dispUninstall:
	@echo
	@(echo '***Uninstalling CANON library (ver.' $(version)')***')
	@echo
