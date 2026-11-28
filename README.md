# Symbolic planning on GPUs with Bend: ideas from the Granada planning group

This repo ports the compute-heavy symbolic parts of the recent papers by Juan
Fernández-Olivares, Pablo Mesejo, Carlos Núñez-Molina and Israel Puerta-Merino
(University of Granada; Núñez-Molina is now also at RWTH Aachen) to
[Bend 2](https://github.com/bendlang/bend). Bend 2 is a pure, affine,
dependently typed language that compiles to C, so it runs across CPU threads
and, through `f!(x)` calls, on CUDA/Metal GPUs.

Each program comes with:
- a `main.c` twin (single thread / OpenMP),
- a pure-Python `ref.py`,
- the exact output line every version must print.

`./run_bench.sh` on the GPU machine runs and checks all of them.

> **Status: the Bend code has never been compiled.** In the session that wrote
> it, the sandbox blocked running the Bend toolchain. The C and Python twins
> were built and run, and they match bit for bit (outputs below). The Bend
> files follow the idioms in Bend's own `bench/runtime/*` (bool-helper matches,
> `+` reusable binders, parallel lets, one bang), but expect a round of
> compiler-error fixes on first build. `run_bench.sh` saves the build log in
> `results/`.

## 1. The research

| Paper | Authors | Date / venue | Core computation |
|---|---|---|---|
| **Automated planning instance generation with neuro-symbolic AI** (NeSIG; [arXiv 2301.10280](https://arxiv.org/abs/2301.10280)) | Núñez-Molina, Mesejo, Fernández-Olivares | *Artificial Intelligence* 2026 (online 1 Mar 2026), journal version of the ECAI-24 paper | An RL generator builds PDDL problems. Its reward is validity, diversity and **difficulty = the search effort of a planner on each generated problem**. Generated problems were 15.5x harder (geometric mean) than domain-specific generators. |
| **Towards a General Framework for HTN Modeling with LLMs** (L2HP; [arXiv 2511.18165](https://arxiv.org/abs/2511.18165)) | Puerta-Merino, Núñez-Molina, Mesejo, Fernández-Olivares | Nov 2025, ICAPS-25 LM4Plan + HPlan workshops | An LLM generates HTN models (an L2P extension). On PlanBench, parsing success is ~36% for both PDDL and HTN, but syntactic validity is 1% for HTN vs 20% for PDDL. |
| **A Roadmap to Guide the Integration of LLMs in Hierarchical Planning** ([arXiv 2501.08068](https://arxiv.org/abs/2501.08068)) | same four | Jan 2025, AAAI-25 workshop "Planning in the Era of LLMs" | A taxonomy of where LLMs fit in the HTN life cycle, plus a benchmark on the IPC-2023 total-order track. The LLM planner baseline gets 3% correct plans and 0 correct decompositions. |
| **From Next Token Prediction to (STRIPS) World Models** ([arXiv 2509.13389](https://arxiv.org/abs/2509.13389), v7 May 2026) | Núñez-Molina, Gómez, Geffner | 2025–26 | Transformers learn STRIPS action models from traces. Correctness is **checked exactly over exponentially many states** and used by off-the-shelf planners. |
| On Using Admissible Bounds for Learning Forward Search Heuristics ([2308.11905](https://arxiv.org/abs/2308.11905)) | Núñez-Molina, Asai, Mesejo, Fernández-Olivares | 2023 | Learns heuristics from **optimal-cost labels h\*** and admissible bounds. Producing those labels means many optimal searches. |
| Older: [review of symbolic/subsymbolic/hybrid sequential decision making](https://arxiv.org/abs/2304.10590), [unified SDM framework](https://arxiv.org/abs/2310.02167), [goal selection with DQN](https://arxiv.org/abs/2406.14779) | | 2020–2024 | |

Puerta-Merino also has [LLM Reasoner and Automated Planner: a new NPC approach](https://arxiv.org/abs/2501.10106) (with Sabater-Mir, Jan 2025). The name is Carlos Núñez-Molina, not "Carla".

## 2. What was implemented, and why these two

Bend wins on large, independent, purely symbolic workloads. Two of the group's
ideas have exactly that inner loop:

### `nesig_difficulty/`: NeSIG's difficulty reward, plus h\* labels
- 2^16 = 65,536 generated Blocksworld problems with 7 blocks. Each is a random
  walk of 30 moves from all-on-table, and its goal is 14 more moves.
- Each problem is solved optimally by IDA* with the admissible
  misplaced-blocks heuristic.
- Outputs per problem:
  - optimal length: the h\* label of the admissible-bounds paper;
  - total IDA* nodes: NeSIG's difficulty signal.
- Problems are forked as a balanced tree: one leaf per problem, joined by a sum,
  max and checksum.
- This is the step NeSIG repeats for every generated batch during RL training.
- Expected output:
  `problems=65536 sum_len=286585 sum_nodes=98674466 max_nodes=1094532 chk=3752752350`

### `strips_world_model/`: learn a STRIPS model from traces and verify it on every state
- 256 random-walk traces in the true 4-block Blocksworld (25 fluents in one
  U32, 32 ground actions).
- A symbolic learner (pre = ∩ of pre-states, add/del = ∪ of the deltas) runs at
  the leaves and merges up the tree.
- Then an **exact** check over all 2^25 states x 32 actions (1.07 billion
  state-action pairs), counting applicability and effect mismatches. This is the
  "evaluated exactly" methodology of the world-models paper.
- It is pure bit arithmetic in flat loops, the shape Bend's GPU backend is fast at.
- Expected output (enough data: the model is recovered exactly):
  `traces=256 steps=40 seen=32 exact=32 app_mismatch=0 eff_mismatch=0 true_app=234881024`
- With only 16 traces of 20 steps it is
  `seen=30 exact=17 app_mismatch=66060288`, a learning curve you can sweep.

### Not ported: the HTN/LLM papers (L2HP, Roadmap)
Their cost is dominated by LLM calls. The symbolic side (parsing, PANDA-style
planning and validation of a few hundred generated models) takes seconds, so a
GPU port would buy nothing measurable. The useful Bend angle there is **laws**:
a `LAWS.bend` stating "every primitive plan this decomposition yields is
executable" could act as a checker for LLM-generated HTN models. That is a
research idea, not a speed-up, so it is left as future work.

## 3. Expected gain

Measured in this sandbox (4 vCPU Xeon @ 2.1 GHz, no GPU):

| Workload | Python (ref.py) | C, 1 thread | C, 4 threads |
|---|---|---|---|
| NeSIG, 65,536 problems | ≈ 65 s (1.02 s per 1,024 problems, x64) | 1.09 s | 0.35 s |
| World-model check, 2^25 x 32 | ≈ 240 s (0.465 s per 2^16 states, x512) | 5.5 s | 1.9 s |

The Bend columns below are **predictions**, not measurements. They apply the
ratios in Bend's own pinned benchmarks (`bench/runtime/_pin_/apple_m4*.txt`)
to the C numbers:
- Bend 1 thread ≈ 1.1–1.5x the time of C 1 thread.
- Bend all-cores ≈ 0.6–0.85 × cores times faster than that.
- On the GPU, divergent search (their `queens`) runs **2–3x slower** than
  all-cores CPU, while uniform bit work (`merkle`, `nbody`, `mandelbrot`) runs
  **6–14x faster**.

The predictions assume a typical rental: 16+ vCPUs and one RTX 4090-class GPU.

| Workload | Bend SEQ | Bend PAR-CPU | Bend GPU | Expected gain |
|---|---|---|---|---|
| NeSIG difficulty (divergent IDA*) | 1.2–1.6 s | 0.10–0.15 s | 0.3–0.5 s (slower than CPU) | **~10x vs C 1 thread, ~400–650x vs the Python pipeline**, from multicore. **Run it with `--gpu off`.** |
| World-model exact check (uniform bits) | 6–8 s | 0.5–0.8 s | 0.05–0.15 s | **~40–100x vs C 1 thread, ~2,000–4,000x vs Python**, on the GPU. |

Caveats:
- Bend's repo pins Apple M4 runs only; there are no CUDA numbers.
- On CUDA, data built on the host faults across PCIe on first touch. Here the
  learned model is 32 entries, so this should not matter.
- If the GPU result for the world-model check lands outside the predicted range,
  that is the interesting finding.

## 4. Running on the GPU machine

```bash
curl -fsSL https://bend-lang.com/install.sh | sh   # Bend 2
# needs clang >= 19 for `!` GPU calls, CUDA 12/13, OpenMP, python3
git clone <this repo> && cd bend-isg
./run_bench.sh            # or: ./run_bench.sh nesig | ./run_bench.sh wm
```

Each line prints the median of 3 runs and **OK/FAIL** against the expected
output. The log goes to `results/`.
- Bend modes:
  - SEQ-CPU: `+RTS --threads 1 --gpu off`
  - PAR-CPU: `+RTS --threads N --gpu off`
  - GPU: the default.
- To change sizes, edit the config defs at the top of each `main.bend` (they are
  documented there) and pass the same numbers to `main.c` / `ref.py`. The
  Python and C versions take them as arguments: `D N K1 K2` and `DT STEPS DV SB`.

If the Bend build fails, the log in `results/*_build.log` shows the error.
Paste it back and fix it from there. The C twin defines the intended
semantics line by line.
