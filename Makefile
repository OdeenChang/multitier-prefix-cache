CXX ?= g++
CXXFLAGS ?= -O3 -std=c++20 -fopenmp
PY ?= $(shell command -v /home/odeen/01-projects/zhike/.venv-ft/bin/python || command -v python3)
TECTONIC ?= $(shell command -v /home/odeen/.local/bin/tectonic || command -v tectonic)

.PHONY: all build verify milp closedloop mooncake full figures paper audit clean

all: build verify milp closedloop mooncake figures paper

build:
	$(CXX) $(CXXFLAGS) src/verify_theorems.cpp -o verify_theorems
	$(CXX) $(CXXFLAGS) src/multitier_benchmark.cpp -lzstd -o multitier_benchmark
	$(CXX) $(CXXFLAGS) src/closed_loop_2tier_crn.cpp -o closed_loop_2tier_crn

verify: build
	./verify_theorems | tee results/theorems_verified.txt

milp:
	$(PY) scripts/exact_2tier_milp_v2.py

closedloop: build
	./closed_loop_2tier_crn

mooncake: build
	./multitier_benchmark mooncake

full: build
	./multitier_benchmark mooncake
	./multitier_benchmark freeinference
	./multitier_benchmark chutes

roofline:
	$(PY) scripts/roofline_h100_projection.py

figures:
	$(PY) scripts/make_figures.py

paper: figures
	cd paper && $(TECTONIC) main.tex && $(TECTONIC) main_anonymous.tex

audit:
	$(PY) scripts/audit_paper_b.py

clean:
	rm -f verify_theorems multitier_benchmark closed_loop_2tier_crn paper/main.pdf paper/main_anonymous.pdf
