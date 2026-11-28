#!/usr/bin/env bash
# Benchmarks WITHOUT Bend (Python reference, C 1 thread, C OpenMP) and WITH
# Bend (1 CPU thread, all CPU threads, GPU), checks every output against the
# expected line, and prints the speedups.
# Needs: bend (curl -fsSL https://bend-lang.com/install.sh | sh), clang 19+
# (Bend's `!` GPU calls), CUDA 12 or 13 at $CUDA_HOME, /usr/local/cuda or
# /opt/cuda, a C compiler with OpenMP, python3, awk.
# Usage: ./run_bench.sh [all|hos|nesig|wm] [--quick]
#   --quick skips the full-size Python runs (minutes) and extrapolates instead.
set -u
cd "$(dirname "$0")"
ROOT=$PWD
OUT=$ROOT/results
mkdir -p "$OUT"
LOG=$OUT/results_$(hostname)_$(date +%Y%m%d_%H%M%S).txt
THREADS=$(nproc)
WHICH=${1:-all}
QUICK=0
for a in "$@"; do [ "$a" = --quick ] && QUICK=1; done

say() { echo "$@" | tee -a "$LOG"; }

# t <key> <label> <runs> <expected-line> <cmd...>: median time, checked output
declare -A T
t() {
  local key=$1 label=$2 runs=$3 want=$4; shift 4
  local times=() got="" a b
  for ((k = 0; k < runs; k++)); do
    a=$(date +%s.%N)
    got=$("$@" 2>&1 | tail -n 1)
    b=$(date +%s.%N)
    times+=("$(awk "BEGIN{print $b - $a}")")
  done
  T[$key]=$(printf '%s\n' "${times[@]}" | sort -n | sed -n "$(((runs + 1) / 2))p")
  local ok=FAIL
  [ "$got" = "$want" ] && ok=OK
  say "$(printf '  %-40s %10.3fs  %s' "$label" "${T[$key]}" "$ok")"
  [ "$ok" = OK ] || { say "      got:  $got"; say "      want: $want"; }
}

ratio() { awk "BEGIN{ if ($2 > 0) printf \"%.1fx\", $1 / $2; else print \"-\" }"; }

# summary <python-seconds>: speedup table for the keys of one section
summary() {
  local py=$1
  say "  -- speedup (higher is better)        vs Python     vs C 1-thread"
  for k in c1 cN b1 bN bG; do
    [ -n "${T[$k]:-}" ] || continue
    local name
    case $k in
      c1) name="C, 1 thread (no Bend)" ;; cN) name="C, OpenMP $THREADS threads (no Bend)" ;;
      b1) name="Bend, 1 thread" ;; bN) name="Bend, $THREADS threads" ;; bG) name="Bend, GPU" ;;
    esac
    say "$(printf '  %-36s %12s %16s' "$name" "$(ratio "$py" "${T[$k]}")" "$(ratio "${T[c1]}" "${T[$k]}")")"
  done
}

# bend_runs <name> <expected>: build and run the Bend program of the cwd
bend_runs() {
  local name=$1 want=$2
  if bend main.bend -o "$OUT/${name}_bend" >"$OUT/${name}_build.log" 2>&1; then
    t b1 "Bend SEQ-CPU (1 thread)" 3 "$want" "$OUT/${name}_bend" +RTS --threads 1 --gpu off
    t bN "Bend PAR-CPU ($THREADS threads)" 3 "$want" "$OUT/${name}_bend" +RTS --threads "$THREADS" --gpu off
    local gl="Bend PAR-GPU"; command -v nvidia-smi >/dev/null || gl="Bend \"GPU\" (no GPU: CPU fallback)"
    t bG "$gl" 3 "$want" "$OUT/${name}_bend"
  else
    say "  Bend build FAILED, see $OUT/${name}_build.log"
    tail -n 20 "$OUT/${name}_build.log" | sed 's/^/    /' | tee -a "$LOG"
  fi
}

say "host=$(hostname) cpus=$THREADS date=$(date -Is)"
say "cpu: $(lscpu | sed -n 's/^Model name: *//p' | head -1)"
command -v nvidia-smi >/dev/null && say "gpu: $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader)"
say "bend: $(command -v bend || echo 'NOT INSTALLED')"
say "clang: $(clang --version 2>/dev/null | head -1)"
say ""

run_hos() {
  T=()
  cd "$ROOT/hos_labelling"
  local want="drivers=262144 days=8398235 ndd=7783781 edd=86137 splits=186720 iseq=2130391 iday=528317 iedd=1530 irest=224354 iweek=0 weeks=1579546 chk=2497499241"
  local small="drivers=4096 days=131174 ndd=121592 edd=1336 splits=3015 iseq=33455 iday=8246 iedd=24 irest=3535 iweek=0 weeks=24690 chk=1428771472"
  say "== HoS tachograph labelling (Fernández-Olivares et al.), 262,144 drivers x 401 events"
  cc -O2 -fopenmp main.c -o "$OUT/hos_c" || return
  local py
  if [ $QUICK = 1 ]; then
    t pys "Python, 4,096 drivers (x64 = full)" 1 "$small" python3 ref.py 12 400
    py=$(awk "BEGIN{print ${T[pys]} * 64}")
  else
    t py "Python, full size" 1 "$want" python3 ref.py 18 400; py=${T[py]}
  fi
  t c1 "C, 1 thread" 3 "$want" env OMP_NUM_THREADS=1 "$OUT/hos_c" 18 400
  t cN "C, $THREADS threads" 3 "$want" env OMP_NUM_THREADS="$THREADS" "$OUT/hos_c" 18 400
  bend_runs hos "$want"
  summary "$py"; say ""
}

run_nesig() {
  T=()
  cd "$ROOT/nesig_difficulty"
  local want="problems=65536 sum_len=286585 sum_nodes=98674466 max_nodes=1094532 chk=3752752350"
  local small="problems=1024 sum_len=4133 sum_nodes=1073464 max_nodes=152943 chk=3988625866"
  say "== NeSIG difficulty + h* labels (Núñez-Molina, Mesejo, Fernández-Olivares), 65,536 problems"
  cc -O2 -fopenmp main.c -o "$OUT/nesig_c" || return
  local py
  if [ $QUICK = 1 ]; then
    # 1,024 problems at K2=12 are ~1/90 of the full node count; report per node
    t pys "Python, 1,024 problems (K2=12)" 1 "$small" python3 ref.py 10 7 30 12
    py=$(awk "BEGIN{print ${T[pys]} * 98674466 / 1073464}")
  else
    t py "Python, full size" 1 "$want" python3 ref.py 16 7 30 14; py=${T[py]}
  fi
  t c1 "C, 1 thread" 3 "$want" env OMP_NUM_THREADS=1 "$OUT/nesig_c" 16 7 30 14
  t cN "C, $THREADS threads" 3 "$want" env OMP_NUM_THREADS="$THREADS" "$OUT/nesig_c" 16 7 30 14
  bend_runs nesig "$want"
  summary "$py"; say ""
}

run_wm() {
  T=()
  cd "$ROOT/strips_world_model"
  local want="traces=256 steps=40 seen=32 exact=32 app_mismatch=0 eff_mismatch=0 true_app=234881024"
  local small="traces=256 steps=40 seen=32 exact=32 app_mismatch=0 eff_mismatch=0 true_app=458736"
  say "== STRIPS world model: learn + exact check on 2^25 states x 32 actions"
  cc -O2 -fopenmp main.c -o "$OUT/wm_c" || return
  local py
  if [ $QUICK = 1 ]; then
    t pys "Python, 2^16 states (x512 = full)" 1 "$small" python3 ref.py 8 40 8 16
    py=$(awk "BEGIN{print ${T[pys]} * 512}")
  else
    t py "Python, full size" 1 "$want" python3 ref.py 8 40 14 25; py=${T[py]}
  fi
  t c1 "C, 1 thread" 3 "$want" env OMP_NUM_THREADS=1 "$OUT/wm_c" 8 40 14 25
  t cN "C, $THREADS threads" 3 "$want" env OMP_NUM_THREADS="$THREADS" "$OUT/wm_c" 8 40 14 25
  bend_runs wm "$want"
  summary "$py"; say ""
}

case "$WHICH" in
  hos) run_hos ;;
  nesig) run_nesig ;;
  wm) run_wm ;;
  *) run_hos; run_nesig; run_wm ;;
esac
say "log: $LOG"
