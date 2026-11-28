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

> **Status: the Bend code has never been compiled.** In the session that wrote
> it, the sandbox blocked running the Bend toolchain. All Python and C versions
> were run, and they agree bit for bit. The Bend files mirror the C line by line
> and follow the idioms of Bend's own `bench/runtime/*`, but expect a round of
> compiler-error fixes on the first build (logs go to `results/`).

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

## 3. Results without Bend (measured) and with Bend (predicted)

**Measured** in the sandbox (4 vCPU Xeon @ 2.1 GHz). Python times for full sizes
are extrapolated from a scaled run (`--quick`); a plain `./run_bench.sh` times
them in full.

| Workload | Python | C, 1 thread | C, 4 threads | C 1T vs Python |
|---|---|---|---|---|
| HoS labelling, 262k drivers | ≈ 173 s | 1.55 s | 0.44 s | 111x |
| NeSIG IDA*, 65k problems | ≈ 93 s | 1.18 s | 0.27 s | 79x |
| World-model check, 2^25 × 32 | ≈ 273 s | 4.96 s | 1.51 s | 55x |

**Predicted for Bend** on a typical rental (16+ vCPUs, RTX 4090-class GPU).
These scale the measured C times by the ratios in Bend's pinned benchmarks
(Apple M4 / M4 Max; Bend publishes no CUDA pins):

| Workload | Bend 1 thread | Bend 16 threads | Bend GPU | Best Bend vs Python | Best Bend vs C 1 thread |
|---|---|---|---|---|---|
| HoS labelling | 2–5 s (one small record allocated per event) | 0.2–0.5 s | 0.05–0.3 s | **~600–3,000x** | **~5–30x** |
| NeSIG IDA* (divergent search) | 1.3–1.8 s | 0.10–0.15 s | 0.3–0.5 s (slower: run on CPU) | **~600–900x** | **~8–12x** |
| World-model check (uniform bits) | 6–8 s | 0.5–0.8 s | 0.05–0.15 s | **~2,000–5,000x** | **~35–100x** |

Where the numbers come from (Bend's `bench/runtime/_pin_`):
- Bend 1 thread runs at 1.1–1.5x the time of C on similar code (bfs, nbody,
  queens, merkle).
- All-cores CPU gives 6–12x over 1 thread.
- On the GPU, divergent search (`queens`) is 2–3x slower than all-cores CPU;
  uniform flat loops (`gameoflife`, `mandelbrot`, `nbody`, `merkle`) are 6–14x
  faster.
- HoS sits between the two: its loop is flat and branch-free, but it allocates
  per event, so its GPU range is wide.

The interesting result on the GPU box is where each workload actually lands
inside, or outside, these ranges.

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

If a Bend build fails, send me `results/<name>_build.log`. The C twin defines
the intended semantics line by line.
