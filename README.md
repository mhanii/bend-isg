# Symbolic planning with and without Bend: the Granada planning group, no LLMs

This repo takes the **non-LLM** research of Juan Fernández-Olivares and his
group (University of Granada: Carlos Núñez-Molina, Pablo Mesejo, Raúl Pérez,
Ignacio Vellido, Israel Puerta-Merino) and benchmarks the compute-heavy part of
each paper in two ways:
- **without Bend**: pure Python (how research pipelines are usually glued
  together), C with 1 thread, and C with OpenMP;
- **with Bend 2** ([bendlang/bend](https://github.com/bendlang/bend)): one CPU
  thread, all CPU threads, and the GPU.

Every version must print the same output line, and `run_bench.sh` checks it.

> **Status: all three Bend programs compile and run, and every version prints
> the identical, correct output.** Python, C and Bend were all measured on a
> 4-vCPU sandbox with no GPU (results in §3). The GPU rows are still to be
> measured on a CUDA machine. **Claude Code on that machine: follow
> [`CLAUDE.md`](CLAUDE.md).**

## 1. Fernández-Olivares' non-LLM papers

| Paper | Venue | Idea | Here |
|---|---|---|---|
| **Driver Activity Recognition by Means of Temporal HTN Planning**, Fernández-Olivares & Pérez | [ICAPS 2020](https://ojs.aaai.org/index.php/ICAPS/article/view/6683) | Turns the EU driving-time law (Reg. 561/2006) into a "HoS tree". This is an attribute grammar compiled to a temporal HTN domain. An HTN planner then parses a tachograph log to label every activity and spot infractions. | **`hos_labelling/`** |
| **Discovering and Explaining Driver Behaviour under HoS Regulations**, Vellido, Fdez-Olivares & Pérez | [arXiv 2301.05082](https://arxiv.org/abs/2301.05082) (2023), after Vellido-Expósito et al. 2022 | Same labelling at fleet level (290 drivers, two weeks each), plus infraction explanation and driver clustering. | **`hos_labelling/`** (fleet-scale labelling) |
| **Addressing HTN Planning with Blind Depth First Search** (SIADEX), Fernández-Olivares, Vellido & Castillo | IPC 2020 HTN track | A SHOP-style blind DFS HTN planner over HPDL. It is the planner behind the HoS work. | Covered by the HoS recogniser (see the note below) |
| **Automated planning instance generation with neuro-symbolic AI** (NeSIG), Núñez-Molina, Mesejo & Fernández-Olivares | [*Artificial Intelligence* 2026](https://doi.org/10.1016/j.artint.2025.104471) / [arXiv 2301.10280](https://arxiv.org/abs/2301.10280) | An RL generator of PDDL problems. Its reward is difficulty: a planner's search effort on every generated problem. | **`nesig_difficulty/`** |
| **On Using Admissible Bounds for Learning Forward Search Heuristics**, Núñez-Molina, Asai, Mesejo & Fernández-Olivares | [arXiv 2308.11905](https://arxiv.org/abs/2308.11905) | Learns heuristics using h\* labels with admissible lower bounds. The labels come from many optimal searches. | **`nesig_difficulty/`** (it outputs h\* for every problem) |
| **Learning Numerical Action Models from Noisy Input Data** (PlanMiner-N), Segura-Muros, Fernández-Olivares & Pérez | [arXiv 2111.04997](https://arxiv.org/abs/2111.04997) | Learns planning action models from traces. | **`strips_world_model/`** (the symbolic, propositional core) |
| Learning to Select Goals with Deep-Q Learning, Núñez-Molina, Fernández-Olivares & Pérez | [arXiv 2406.14779](https://arxiv.org/abs/2406.14779) | A neural subgoal selector before a planner, tested in a video game. | Not ported: the cost is neural-net training |
| Review of symbolic, subsymbolic and hybrid sequential decision making (ACM CSUR 2024); unified SDM framework (2023) | | Surveys / theory | — |

Related, without Fernández-Olivares: [From Next Token Prediction to (STRIPS)
World Models](https://arxiv.org/abs/2509.13389) (Núñez-Molina, Gómez, Geffner,
2025–26). It checks learned STRIPS models exactly over exponentially many
states, which is the verification half of `strips_world_model/`.

Left out on purpose: L2HP ([2511.18165](https://arxiv.org/abs/2511.18165)) and
the HTN-LLM Roadmap ([2501.08068](https://arxiv.org/abs/2501.08068)). Their cost
is LLM calls.

**Note on HTN.** The HoS papers parse logs with a general temporal HTN planner
(SIADEX, DFS with backtracking). `hos_labelling/` recognises the same grammar
with a deterministic left-to-right automaton, one per driver. That is the
fastest correct algorithm for this grammar, and it is the same in every
language here. The with/without-Bend comparison is therefore fair, but it is
**not** a measurement of SIADEX itself.

## 2. The three workloads

### `hos_labelling/`: fleet-scale tachograph labelling (Fernández-Olivares et al.)
- 262,144 drivers × 400 events each, about 105 million activities. The paper's
  dataset was 290 drivers; this is "every truck of a large fleet operator".
- Each log is synthesised by a seeded behaviour model, because real logs are
  proprietary.
- Each event is labelled against the HoS tree:
  - normal (≤ 9 h) or extended (≤ 10 h) driving day;
  - split breaks (15 + 30 min);
  - reduced daily rests and weekly rests;
  - infractions: more than 4.5 h of driving without a qualifying break, a day
    over 10 h, more than 2 extended days a week, more than 3 reduced rests a
    week, a week over 56 h.
- In Bend, the recogniser is branch-free (every decision is a 0/1 word), with
  one flat loop per driver.

### `nesig_difficulty/`: NeSIG's difficulty reward and h\* labels
- 65,536 generated 7-block Blocksworld problems, each solved optimally by IDA*.
- Outputs per problem: node count (difficulty) and optimal length (h\*).

### `strips_world_model/`: action-model learning plus exact verification
- 256 random-walk traces, with a set-intersection learner (PlanMiner's
  propositional core).
- Then an exact check of the learned model on all 2^25 states × 32 actions.

## 3. Results with and without Bend

### Measured: 4 vCPU Intel Xeon @ 2.1 GHz, no GPU (2026-11-28)

Full sizes, median of 3 runs (Python: 1 run), every row printed the expected
output (OK). Bend 2 from `bendlang/bend` at commit of 2026-11-24, clang 18.

| Workload | Python | C 1 thread | C 4 threads | Bend 1 thread | Bend 4 threads |
|---|---|---|---|---|---|
| HoS labelling, 262k drivers × 401 events | 173.9 s | 1.58 s | 0.47 s | 2.72 s | 0.72 s |
| NeSIG IDA*, 65,536 problems | 102.7 s | 1.13 s | 0.30 s | 2.12 s | 0.47 s |
| World model, 2^25 states × 32 actions | 188.0 s | 4.79 s | 1.44 s | 6.07 s | 1.64 s |

Speedups (higher is better):

| Workload | Bend 4T vs Python | Bend 4T vs Bend 1T | Bend 1T vs C 1T | Bend 4T vs C 4T |
|---|---|---|---|---|
| HoS labelling | **241x** | 3.8x | 0.58x | 0.65x |
| NeSIG IDA* | **216x** | 4.5x | 0.53x | 0.64x |
| World model | **115x** | 3.7x | 0.79x | 0.88x |

What this says:
- **Without Bend vs with Bend, from Python:** Bend gives 115–241x on 4 cores
  with no threads, locks or kernels written. It scales near-linearly with cores
  (3.7–4.5x on 4).
- **Against hand-written C**, Bend is 1.3–1.9x slower on one core and 1.1–1.6x
  slower on all cores. Its advantage over C is the GPU path, from the same
  source.
- The `run_bench.sh` "GPU" row on this machine was the CPU fallback (no CUDA
  toolkit). Its times (0.85 / 0.47 / 1.52 s) equal PAR-CPU and are not GPU
  numbers.

### Predicted for the GPU machine

On a typical rental (16+ vCPUs, RTX 4090-class GPU), scaling the measured runs
by core count and by the GPU/CPU ratios in Bend's pinned benchmarks
(`bench/runtime/_pin_`):
- GPU is 2–3x slower than all-cores CPU for divergent search (`queens`);
- GPU is 6–14x faster for uniform flat loops (`gameoflife`, `nbody`, `merkle`).

| Workload | Bend 16 threads | Bend GPU | Expected best |
|---|---|---|---|
| HoS labelling | 0.2–0.3 s | 0.05–0.3 s (uncertain: allocates per event) | ~600–3,000x vs Python |
| NeSIG IDA* | 0.12–0.15 s | 0.3–0.5 s (**expected slower**) | CPU: ~700–850x vs Python |
| World model | 0.4–0.5 s | 0.05–0.15 s | GPU: ~1,200–3,700x vs Python, ~30–100x vs C 1T |

## 4. Running it

```bash
curl -fsSL https://bend-lang.com/install.sh | sh   # Bend 2 (needs clang >= 19, CUDA 12/13)
./run_bench.sh                 # everything, full-size Python (several minutes)
./run_bench.sh --quick         # extrapolate Python from a scaled run
./run_bench.sh hos             # one workload: hos | nesig | wm
```

Each line prints the median time, then **OK/FAIL** against the expected output.
Each section ends with a speedup table versus Python and versus C 1 thread.
Logs go to `results/`.

Sizes are config defs at the top of each `main.bend`, documented there with
their expected outputs. `main.c` and `ref.py` take the same numbers as
arguments.

Without a `bend` install, a checkout works through a wrapper:
`printf '#!/bin/sh\nexec bun /path/to/bend/bend2/main.ts "$@"\n' > ~/bin/bend`.
That is how the sandbox run above was made.
