# SP1 Metal gate tools (docs/metal-port/PLAN.md section 7; item T1).
#
#   source ~/zkminer/env.sh
#   make -C sp1-gpu/tools/metal metal-gates            # static gates: G-IR + table (no GPU)
#   The full run takes longer than 10 minutes (the -O0 IR); split it on one LOG (T1b, E-W2-5):
#   make metal-gates-common LOG=D                      # selftest, table
#   make metal-gates-setting LOG=D S=O0                # ir, audit, lib of one setting (each of the six)
#     STEPS=ir / STEPS="audit lib" split one setting further (O0 on a loaded machine: ir 367 s,
#     audit + lib 145 s, measured by T1b)
#   make metal-gates-final LOG=D                       # loops, prod; LOG/summary.txt has the verdict
#   make -C sp1-gpu/tools/metal metal-gates-gpu        # pipeline audit + quick stress (gpu-run --light)
#   make -C sp1-gpu/tools/metal metal-stress REPS=1000 # G-DET stress gate (gpu-run, exclusive)
#   make -C sp1-gpu/tools/metal tools-test             # self-tests of the tools only
#
# LOG (default $(HOME)/zkminer/scratch/sp1/gates/<target>-<timestamp>) holds every log.
# CARGO_TARGET_DIR defaults to the worktree's own target/ (PLAN 5: one target dir per worktree).
SHELL := /bin/bash
TOOLS := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
ROOT := $(abspath $(TOOLS)/../../..)
STAMP := $(shell date +%Y%m%d-%H%M%S)
SCRATCH ?= $(HOME)/zkminer/scratch/sp1/gates
REPS ?= 30
GPU_RUN ?= $(HOME)/zkminer/bin/gpu-run
export SP1_GPU_BACKEND ?= metal
export CARGO_TARGET_DIR ?= $(ROOT)/target

.PHONY: metal-gates metal-gates-common metal-gates-setting metal-gates-final metal-gates-gpu metal-stress tools-test

tools-test:
	python3 -I $(TOOLS)/test_tools.py

metal-gates:
	$(TOOLS)/metal_gates.sh $(or $(LOG),$(SCRATCH)/gates-$(STAMP))

metal-gates-common:
	GATES_STEPS="selftest table" $(TOOLS)/metal_gates.sh $(or $(LOG),$(error set LOG=<dir> for a split run))

metal-gates-setting:
	GATES_STEPS="$(or $(STEPS),ir audit lib)" GATES_SETTINGS="$(or $(S),$(error set S=<setting>))" \
	  $(TOOLS)/metal_gates.sh $(or $(LOG),$(error set LOG=<dir> for a split run))

metal-gates-final:
	GATES_STEPS="loops prod" $(TOOLS)/metal_gates.sh $(or $(LOG),$(error set LOG=<dir> for a split run))

metal-gates-gpu:
	cd $(ROOT) && $(GPU_RUN) --light --tag metal-gates -- \
	  cargo test -p sp1-gpu-sys --test metal_audit --test metal_stress -- --nocapture

metal-stress:
	cd $(ROOT) && $(GPU_RUN) --tag metal-stress -- \
	  $(TOOLS)/run_stress.sh $(or $(LOG),$(SCRATCH)/stress-$(STAMP)) $(REPS)
