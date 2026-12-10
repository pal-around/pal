# Benchmarks for the paper. Run from inside `nix develop` (for dice, bngen-upstream, alea-jl).
#
#   make -C popl setup              download Alea.jl's Julia packages (once; needs the network)
#   make -C popl smoke              small instances of everything, the report, and the check
#   make -C popl full               the paper's sweeps (about 20 hours), the report, and the check
#   make -C popl full GPU=0         the same, with PAL/XLA on GPU 0 where the paper uses a GPU
#   make -C popl caesar             one suite, every tool/backend
#   make -C popl caesar.pal-xla-cpu one suite, one tool/backend
#   make -C popl check              compare answers across tools in RESULTS_ROOT
#   make -C popl report             the paper's figures and Table 1 from RESULTS_ROOT:
#                                   RESULTS_ROOT/report.pdf
#   make -C popl microbench         §11's three microbenchmarks, PAL and BayesTensor
#
# The dev shell provides BayesTensor (nix/bayestensor.nix) through BAYESTENSOR_HOME and
# BAYESTENSOR_CLASSPATH.
#
# Results go to RESULTS_ROOT (default results/<date>; smoke runs use
# results/smoke_<date>). A run whose CSV already exists is skipped, so an interrupted
# `make all` resumes with `make all RESULTS_ROOT=<that directory>`.

SHELL := bash
.SHELLFLAGS := -o pipefail -c

PYTHON ?= python3
DATE := $(shell date +%Y-%m-%d_%H-%M)

# Fixed settings: the paper's runs are float64 on every backend, and Dice runs with its
# default options, determinism among them (upstream Dice, 1d8a277).
DTYPE    := float64
DICE_CMD := dice
WARMUP   := 1
# The GPU as nvidia-smi numbers it; empty for none. Without a GPU, the grids run PAL/XLA on
# the CPU, slam runs it on the CPU only, and natlist trains on the CPU.
GPU      ?=
# Every run but Dice's is limited to MEM_GB of address space; Dice reserves several times
# the memory it uses, so it runs without a limit.
MEM_GB   ?= 64

MARKOV_SUITES := caesar diamond dicefig1 ladder casino slam
GRID_SUITES   := grid-link grid-router
SUITES        := $(MARKOV_SUITES) bayes $(GRID_SUITES)

# Tool/backend pairs per suite, as in the paper. The Markov models run PAL/XLA on the CPU,
# the grids on the GPU, and slam on both (with no GPU, on the CPU); Bayes nets run PAL on
# NumPy only; memo runs dicefig1 only; casino and slam are compared with Dice only. A
# `-nomarg` pair runs PAL with eager marginalization off.
GRID_XLA   := $(if $(GPU),pal-xla-gpu,pal-xla-cpu)
TBS_MARKOV := pal-xla-cpu dice pyro-cpu
TBS_GRID   := $(GRID_XLA) $(GRID_XLA)-nomarg pal-numpy dice pyro-cpu
TBS_BAYES  := pal-numpy pal-numpy-nomarg dice pyro-cpu
TBS.dicefig1    := $(TBS_MARKOV) memo-cpu
TBS.casino      := pal-xla-cpu dice
TBS.slam        := pal-xla-cpu $(if $(GPU),pal-xla-gpu) dice
TBS.grid-link   := $(TBS_GRID)
TBS.grid-router := $(TBS_GRID)

ifeq ($(SMOKE),1)
RESULTS_ROOT ?= results/smoke_$(DATE)
TRIALS       ?= 1
GRID_TRIALS  ?= 1
CALLS        ?= 3
TIMEOUT        ?= 120
MARKOV_TIMEOUT ?= 120
GRID_TIMEOUT   ?= 120
BAYES_TIMEOUT  ?= 120
CAESAR_L     ?= 1,2,5
DIAMOND_L    ?= 1,2,5
DICEFIG1_L   ?= 1,2,5
LADDER_L     ?= 1,2,5
CASINO_L     ?= 1,2,5
SLAM_L       ?= 1,2,5
GRID_L       ?= 1,2,3
# Asymmetric probabilities, so a mistranslated orientation changes the answer.
GRID_LINK_OPTS   ?= -p 0.3
GRID_ROUTER_OPTS ?= --p-init 0.4 --p-edge 0.51 0.52 --p-inner 0.53 0.54 0.55 0.56
VALUE_EXPANSION_N ?= 2,4,8
UNBALANCED_N      ?= 2,3,4,5
NESTED_OBSERVE_N  ?= 2,3,4,5
BAYES_NETWORKS      ?= cancer,survey,alarm
BAYES_DICE_NETWORKS ?= cancer,survey
# andes and diabetes: Pyro's expected failures, which must be recorded as such.
BAYES_PYRO_NETWORKS ?= cancer,survey,alarm,andes,diabetes
BAYES_TRIALS        ?= 1
NATLIST_EPOCHS      ?= 10
# Cross-check each Pyro answer against compute_marginals (untimed).
PYRO_ARGS           ?= --check-allmarg
else
RESULTS_ROOT ?= results/$(DATE)
TRIALS       ?= 5
GRID_TRIALS  ?= 3
CALLS        ?= 5
# Per process: a trial's warm-up, compilation and calls together, the same for every tool:
# 10 min on the Markov models and the microbenchmarks, 60 min on the grids and the Bayesian
# networks.
TIMEOUT        ?= 600
MARKOV_TIMEOUT ?= 600
GRID_TIMEOUT   ?= 3600
BAYES_TIMEOUT  ?= 3600
CAESAR_L     ?= 1,2,5,10,25,50,100,250,500,1000,5000,10000,20000,30000,40000,50000,60000,70000,80000,90000,100000
DIAMOND_L    ?= 1,2,5,10,25,50,100,250,500,1000,2000,3000,4000,5000,10000,20000,30000,40000,50000,60000,70000,80000,90000,100000,120000,140000,160000,180000,200000
DICEFIG1_L   ?= 1,2,5,10,25,50,100,250,500,1000,2000,3000,4000,5000,6000,7000,8000,9000,10000,20000,30000,40000,50000
LADDER_L     ?= 1,2,5,10,25,50,100,250,500,1000,2000,3000,4000,5000,6000,7000,8000,9000,10000,15000,20000,25000,30000
CASINO_L     ?= 1,2,5,10,25,50,100,250,500,1000,5000,10000,20000,30000,40000,50000,60000,70000,80000,90000,100000
SLAM_L       ?= 1,2,3,4,5,6,8,10,12,15,20,25,50,100,250,500,1000,2000,4000,8000
GRID_L       ?= 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28
# BayesTensor's largest table: 2n^2 entries for value expansion, 2^(d+1) for unbalanced,
# 2^(d+2) for nested-observe.
VALUE_EXPANSION_N ?= 2,4,8,16,32,64,128,256,512,1024,2048
UNBALANCED_N      ?= 2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21
NESTED_OBSERVE_N  ?= 2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21
GRID_LINK_OPTS   ?=
GRID_ROUTER_OPTS ?=
BAYES_NETWORKS      ?= cancer,survey,alarm,insurance,hepar2,hailfinder,pigs,water,andes,munin,link,diabetes
BAYES_DICE_NETWORKS ?= $(BAYES_NETWORKS)
BAYES_PYRO_NETWORKS ?= $(BAYES_NETWORKS)
BAYES_TRIALS        ?= 3
NATLIST_EPOCHS      ?= 1000
PYRO_ARGS           ?=
endif
NATLIST_LR      ?= 0.3
NATLIST_BACKEND ?= $(if $(GPU),cuda,cpu)
# List length, and the element domain every tool draws from.
NATLIST_N       ?= 400
NATLIST_ELEM    ?= 100

SUITE_ARGS.caesar      = -L $(CAESAR_L)
SUITE_ARGS.diamond     = -L $(DIAMOND_L)
SUITE_ARGS.dicefig1    = -L $(DICEFIG1_L)
SUITE_ARGS.ladder      = -L $(LADDER_L)
SUITE_ARGS.casino      = -L $(CASINO_L)
SUITE_ARGS.slam        = -L $(SLAM_L)
SUITE_ARGS.grid-link   = -L $(GRID_L) $(GRID_LINK_OPTS)
SUITE_ARGS.grid-router = -L $(GRID_L) $(GRID_ROUTER_OPTS)
SUITE_ARGS.value-expansion = -N $(VALUE_EXPANSION_N)
SUITE_ARGS.unbalanced      = -N $(UNBALANCED_N)
SUITE_ARGS.nested-observe  = -N $(NESTED_OBSERVE_N)

BENCH = $(PYTHON) bench.py --dtype $(DTYPE) --warmup $(WARMUP) --calls $(CALLS) $(if $(GPU),--gpu $(GPU)) \
        --dice-cmd "$(DICE_CMD)"

# $(call tool_args,<tb>): bench.py's --tool/--backend for a tool/backend pair.
tool_args = $(if $(filter dice,$(1)),--tool dice,--tool $(word 1,$(subst -, ,$(1))) --backend $(patsubst $(word 1,$(subst -, ,$(1)))-%,%,$(patsubst %-nomarg,%,$(1))))

# Extra bench.py arguments for a tool/backend pair. PAL warms up on pal_warmup.py's
# unrelated program, so the measured compile also parses the model; Pyro first answers a
# small unrelated model's query.
extra_args = $(if $(filter pyro-%,$(1)),--pyro-warmup $(PYRO_ARGS)) \
             $(if $(filter pal-%,$(1)),--pal-warmup unrelated) $(if $(filter %-nomarg,$(1)),--no-marg) \
             $(if $(filter dice,$(1)),,--mem-limit-gb $(MEM_GB))

# $(call csv_name,<tb>): the CSV bench.py writes for a tool/backend pair.
csv_name = $(1)$(if $(filter pal-%,$(1)),-unrelated)$(if $(filter pyro-%,$(1)),-warm)

# $(call trials,<suite>) and $(call timeout,<suite>,<tb>): a sweep's trials and per-process
# timeout.
trials  = $(if $(filter $(1),$(GRID_SUITES)),$(GRID_TRIALS),$(TRIALS))
timeout = $(if $(filter $(1),$(GRID_SUITES)),$(GRID_TIMEOUT),$(if \
            $(filter $(1),$(MARKOV_SUITES)),$(MARKOV_TIMEOUT),$(TIMEOUT)))

.PHONY: all full setup smoke markov bayes grid natlist report check env clean-smoke $(SUITES)

all: markov memory bayes grid natlist microbench env
	-$(MAKE) report RESULTS_ROOT=$(RESULTS_ROOT)
	$(MAKE) check RESULTS_ROOT=$(RESULTS_ROOT)

full:
	$(MAKE) -k all

smoke:
	$(MAKE) -k SMOKE=1 RESULTS_ROOT=results/smoke_$(DATE) all

# Downloads and precompiles Alea.jl's Julia packages, so that no later step needs the network.
setup:
	alea-jl -e 'using Dice; println("Alea.jl is ready.")'

markov: $(MARKOV_SUITES)
grid: $(GRID_SUITES)

# --- Markov models and grids -------------------------------------------------------

define sweep_suite
$(1): $(foreach tb,$(or $(TBS.$(1)),$(TBS_MARKOV)),$(1).$(tb))
$(foreach tb,$(or $(TBS.$(1)),$(TBS_MARKOV)),$(eval $(call sweep_run,$(1),$(tb))))
endef

define sweep_run
.PHONY: $(1).$(2)
$(1).$(2):
	@test -f $(RESULTS_ROOT)/$(1)/$(call csv_name,$(2)).csv || \
	  $(BENCH) $(call tool_args,$(2)) $(call extra_args,$(2)) --output-dir $(RESULTS_ROOT)/$(1) \
	    --trials $(call trials,$(1)) --timeout $(call timeout,$(1),$(2)) $(1) $(SUITE_ARGS.$(1))
endef

$(foreach s,$(MARKOV_SUITES) $(GRID_SUITES),$(eval $(call sweep_suite,$(s))))

# --- §11's microbenchmarks: BayesTensor's normalization passes, against PAL ---

MICRO_SUITES := value-expansion unbalanced nested-observe
TBS.value-expansion := pal-numpy bayestensor-cpu
TBS.unbalanced      := pal-numpy bayestensor-cpu
TBS.nested-observe  := pal-numpy bayestensor-cpu

.PHONY: microbench
microbench: $(MICRO_SUITES)
$(foreach s,$(MICRO_SUITES),$(eval $(call sweep_suite,$(s))))

# --- Memory: what each Markov model's compiled program allocates on the CPU (XLA's buffer
# assignment, from a compile-only pass).

.PHONY: memory
memory: $(foreach s,$(MARKOV_SUITES),$(s).memory)

%.memory:
	@mkdir -p $(RESULTS_ROOT)/$*
	@test -f $(RESULTS_ROOT)/$*/pal-xla-cpu-memory.csv || \
	  PYTHONPATH=$(abspath ..)$${PYTHONPATH:+:$$PYTHONPATH} JAX_PLATFORMS=cpu \
	  $(PYTHON) xla_memory.py $(RESULTS_ROOT) $* $(SUITE_ARGS.$*)

# --- Bayes nets --------------------------------------------------------------------

BAYES_NETS_FOR.dice      = $(BAYES_DICE_NETWORKS)
BAYES_NETS_FOR.pyro-cpu  = $(BAYES_PYRO_NETWORKS)

define bayes_run
.PHONY: bayes.$(1)
bayes.$(1):
	@test -f $(RESULTS_ROOT)/bayes/$(call csv_name,$(1)).csv || \
	  $(BENCH) $(call tool_args,$(1)) $(call extra_args,$(1)) --output-dir $(RESULTS_ROOT)/bayes \
	    --trials $(BAYES_TRIALS) --timeout $(BAYES_TIMEOUT) \
	    bayes --networks $(or $(BAYES_NETS_FOR.$(1)),$(BAYES_NETWORKS))
endef

bayes: $(foreach tb,$(TBS_BAYES),bayes.$(tb))
$(foreach tb,$(TBS_BAYES),$(eval $(call bayes_run,$(tb))))

# --- NatList: loss against time, PAL (JAX), Dice (Alea.jl) and Pyro ------------------

natlist: natlist.pal natlist.dice natlist.pyro

.PHONY: natlist.pal natlist.dice natlist.pyro
natlist.pal:
	@mkdir -p $(RESULTS_ROOT)/natlist
	@test -f $(RESULTS_ROOT)/natlist/pal_loss.csv || \
	  PYTHONPATH=$(abspath ..)$${PYTHONPATH:+:$$PYTHONPATH} JAX_PLATFORMS=$(NATLIST_BACKEND) \
	  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(GPU) \
	  $(PYTHON) natlist/natlist.py --dtype $(DTYPE) --n $(NATLIST_N) --elem $(NATLIST_ELEM) \
	    --lr $(NATLIST_LR) --epochs $(NATLIST_EPOCHS) \
	    --output-csv $(RESULTS_ROOT)/natlist/pal_loss.csv \
	    2>&1 | tee $(RESULTS_ROOT)/natlist/pal.log

natlist.dice:
	@mkdir -p $(RESULTS_ROOT)/natlist
	@test -f $(RESULTS_ROOT)/natlist/dice_loss.csv || \
	  alea-jl natlist/natlist.jl --n $(NATLIST_N) --elem $(NATLIST_ELEM) \
	    --lr $(NATLIST_LR) --epochs $(NATLIST_EPOCHS) \
	    --output-csv $(RESULTS_ROOT)/natlist/dice_loss.csv \
	    2>&1 | tee $(RESULTS_ROOT)/natlist/dice.log

natlist.pyro:
	@mkdir -p $(RESULTS_ROOT)/natlist
	@test -f $(RESULTS_ROOT)/natlist/pyro_loss.csv || \
	  $(PYTHON) natlist/natlist_pyro.py --device cpu --n $(NATLIST_N) --elem $(NATLIST_ELEM) \
	    --lr $(NATLIST_LR) --epochs $(NATLIST_EPOCHS) \
	    --output-csv $(RESULTS_ROOT)/natlist/pyro_loss.csv \
	    2>&1 | tee $(RESULTS_ROOT)/natlist/pyro.log

# --- The report --------------------------------------------------------------------

report:
	$(PYTHON) report/make_report.py $(RESULTS_ROOT)
	cd $(RESULTS_ROOT)/report && latexmk -pdf -interaction=nonstopmode -halt-on-error report.tex \
	  > latexmk.log 2>&1 || { tail -20 latexmk.log; exit 1; }
	cp $(RESULTS_ROOT)/report/report.pdf $(RESULTS_ROOT)/report.pdf

# --- Checks and bookkeeping --------------------------------------------------------

check:
	$(PYTHON) check_agreement.py $(RESULTS_ROOT) --dtype $(DTYPE) --dice-cmd "$(DICE_CMD)"

env:
	@mkdir -p $(RESULTS_ROOT)
	@{ echo "date: $$(date -Iseconds)"; \
	   echo "host: $$(hostname)"; \
	   echo "commit: $$(git rev-parse HEAD 2>/dev/null)"; \
	   echo "cpu: $$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2-)"; \
	   echo "gpu used: $(or $(GPU),none) (PCI order)"; nvidia-smi -L 2>/dev/null; \
	   echo "python: $$($(PYTHON) --version 2>&1)"; \
	   $(PYTHON) -c 'import jax, numpy; print("jax:", jax.__version__); print("numpy:", numpy.__version__)'; \
	   $(PYTHON) -c 'import torch, pyro; print("torch:", torch.__version__); print("pyro:", pyro.__version__)'; \
	   echo "dice: $$(command -v dice)"; \
	   echo "dtype: $(DTYPE)"; echo "dice command: $(DICE_CMD)"; \
	} > $(RESULTS_ROOT)/environment.txt 2>&1

clean-smoke:
	rm -rf results/smoke_*
