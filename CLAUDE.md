# CLAUDE.md — instructions for Claude Code on the GPU machine

Goal: measure the three workloads WITH and WITHOUT Bend on this machine
(ideally an NVIDIA GPU + many CPU cores), confirm every output is correct, and
write the results into README.md section "Measured results".

## 1. Setup (once)

```bash
nvidia-smi                      # must show the GPU; note name + driver
nvcc --version || ls /usr/local/cuda/include/nvrtc.h   # CUDA 12 or 13 toolkit needed
clang --version                 # Bend's GPU calls (`f!(x)`) need clang >= 19
curl -fsSL https://bend-lang.com/install.sh | sh       # installs `bend` (Bend 2)
bend --help | head -3
```

- No clang 19: install it (`apt-get install -y clang-19` or apt.llvm.org's
  `llvm.sh 19`), then make `clang` resolve to it (e.g. `update-alternatives`
  or a symlink earlier in PATH).
- No CUDA toolkit: `bend` prints "no CUDA toolkit ... so ! runs on the CPU".
  That run is valid, but the "Bend GPU" row then measures the CPU. Install the
  toolkit (cuda-toolkit-12-x) or set `CUDA_HOME`.
- If the install script is unavailable, clone https://github.com/bendlang/bend
  and use a wrapper: `printf '#!/bin/sh\nexec bun /path/to/bend/bend2/main.ts "$@"\n' > ~/bin/bend`
  (needs `bun`).

## 2. Run

```bash
./run_bench.sh            # all three, full-size Python (~10 min of Python)
./run_bench.sh --quick    # extrapolates Python from a scaled run
./run_bench.sh hos|nesig|wm
```

Every row prints `median-seconds OK|FAIL`. OK means the output line equals the
expected line, which is identical for Python, C and Bend. The log goes to
`results/results_<host>_<date>.txt`; the Bend build logs go to
`results/<name>_build.log`.

## 3. Rules

- **Never "fix" a FAIL by editing the expected line.** The expected lines were
  produced by the Python spec (`ref.py`), and the C twin matches it bit for bit.
  A FAIL means the run under test is wrong.
- Bend programs: `*/main.bend`. Sizes are the config defs at the top of each
  file, and each file's header comment lists the expected output for each size.
  If you change a size, change the C/Python arguments in `run_bench.sh` too, and
  regenerate the expected line with `ref.py` (or `main.c` for full sizes).
- The `?` defs in `nesig_difficulty/main.bend` skip Bend's termination check on
  purpose. "SOME PROOFS FAIL" naming only those is expected; any other error is
  a real one.
- Bend gotchas met so far:
  - a def may only call defs written **above** it (unless it is a `?` def);
  - `match` only scrutinises parameters;
  - a constructor literal sometimes needs an annotation: `{St{..} : St}`;
  - a variable used twice needs `+`.
- GPU expectations (from Bend's own benchmarks):
  - `nesig` is divergent search, so the GPU is **expected to be slower** than
    the all-cores CPU. Report it; don't treat it as a bug.
  - `wm` is uniform bit work, so the GPU should win by a lot.
  - `hos` is a flat loop but allocates per event, so its GPU result is uncertain.
  - If the GPU run of `wm` or `hos` is slower than `--gpu off`, look at the
    emitted C (`bend main.bend -o x.c`) for `term_keep` in device defs. See
    `bend guide shaders`.
- Bend runtime flags: `+RTS --threads N`, `+RTS --gpu off` (runs `!` on the
  CPU), `+RTS --gpu 8GB` (heap cap). An out-of-memory error on the GPU: raise
  the cap, or lower `dvn()` / `depth()`.

## 4. Report

Add a "Measured results (<GPU>, <CPU>, <date>)" subsection to README.md with,
for each workload:
- the table that `run_bench.sh` prints (times + OK);
- its speedup lines, versus Python and versus C 1 thread.

Then add one paragraph comparing them with the predicted ranges in README §3
and the 4-vCPU sandbox run (both in README §3). Commit `results/` logs only if asked.
