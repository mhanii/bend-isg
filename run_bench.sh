#!/usr/bin/env bash
# Run every benchmark on the GPU box and check every output against the
# expected line. Needs: bend (curl -fsSL https://bend-lang.com/install.sh | sh),
# clang 19+ (Bend's `!` GPU calls), CUDA 12 or 13 at $CUDA_HOME, /usr/local/cuda
# or /opt/cuda, a C compiler with OpenMP, python3.
# Usage: ./run_bench.sh            (everything)
#        ./run_bench.sh nesig      (one program: nesig | wm)
set -u
cd "$(dirname "$0")"
ROOT=$PWD
OUT=$ROOT/results
mkdir -p "$OUT"
LOG=$OUT/results_$(hostname)_$(date +%Y%m%d_%H%M%S).txt
THREADS=$(nproc)

say() { echo "$@" | tee -a "$LOG"; }

# t <label> <expected-line> <cmd...>: time a command (median of 3), check output
t() {
  local label=$1 want=$2; shift 2
  local best="" times=() got=""
  for k in 1 2 3; do
    local a b
    a=$(date +%s.%N)
    got=$("$@" 2>&1 | tail -n 1)
    b=$(date +%s.%N)
    times+=("$(awk "BEGIN{print $b - $a}")")
  done
  best=$(printf '%s\n' "${times[@]}" | sort -n | sed -n 2p)
  local ok=FAIL
  [ "$got" = "$want" ] && ok=OK
  say "$(printf '%-34s %9.3fs  %s' "$label" "$best" "$ok")"
  [ "$ok" = OK ] || say "    got:  $got" "
    want: $want"
}

say "host=$(hostname) cpus=$THREADS date=$(date -Is)"
say "cpu: $(lscpu | sed -n 's/^Model name: *//p' | head -1)"
command -v nvidia-smi >/dev/null && say "gpu: $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader)"
say "bend: $(bend --version 2>&1 | head -1)"
say "clang: $(clang --version | head -1)"
say ""

run_nesig() {
  cd "$ROOT/nesig_difficulty"
  local want="problems=65536 sum_len=286585 sum_nodes=98674466 max_nodes=1094532 chk=3752752350"
  local small="problems=1024 sum_len=4133 sum_nodes=1073464 max_nodes=152943 chk=3988625866"
  say "== NeSIG difficulty evaluation (IDA*, 2^16 Blocksworld problems, N=7)"
  cc -O2 -fopenmp main.c -o "$OUT/nesig_c" || return
  t "C, 1 thread"            "$want" env OMP_NUM_THREADS=1 "$OUT/nesig_c" 16 7 30 14
  t "C, $THREADS threads"    "$want" env OMP_NUM_THREADS="$THREADS" "$OUT/nesig_c" 16 7 30 14
  t "Python, 1024 problems"  "$small" python3 ref.py 10 7 30 12
  t "C, 1 thread, 1024 problems" "$small" env OMP_NUM_THREADS=1 "$OUT/nesig_c" 10 7 30 12
  if bend main.bend -o "$OUT/nesig_bend" >"$OUT/nesig_build.log" 2>&1; then
    t "Bend SEQ-CPU (1 thread)"  "$want" "$OUT/nesig_bend" +RTS --threads 1 --gpu off
    t "Bend PAR-CPU ($THREADS threads)" "$want" "$OUT/nesig_bend" +RTS --threads "$THREADS" --gpu off
    t "Bend PAR-GPU"             "$want" "$OUT/nesig_bend"
  else
    say "Bend build FAILED, see $OUT/nesig_build.log"; tail -n 20 "$OUT/nesig_build.log" | tee -a "$LOG"
  fi
  say ""
}

run_wm() {
  cd "$ROOT/strips_world_model"
  local want="traces=256 steps=40 seen=32 exact=32 app_mismatch=0 eff_mismatch=0 true_app=234881024"
  local small="traces=256 steps=40 seen=32 exact=32 app_mismatch=0 eff_mismatch=0 true_app=458736"
  say "== STRIPS world model: learn + exact check on 2^25 states x 32 actions"
  cc -O2 -fopenmp main.c -o "$OUT/wm_c" || return
  t "C, 1 thread"            "$want" env OMP_NUM_THREADS=1 "$OUT/wm_c" 8 40 14 25
  t "C, $THREADS threads"    "$want" env OMP_NUM_THREADS="$THREADS" "$OUT/wm_c" 8 40 14 25
  t "Python, 2^16 states (x512 = full)" "$small" python3 ref.py 8 40 8 16
  if bend main.bend -o "$OUT/wm_bend" >"$OUT/wm_build.log" 2>&1; then
    t "Bend SEQ-CPU (1 thread)"  "$want" "$OUT/wm_bend" +RTS --threads 1 --gpu off
    t "Bend PAR-CPU ($THREADS threads)" "$want" "$OUT/wm_bend" +RTS --threads "$THREADS" --gpu off
    t "Bend PAR-GPU"             "$want" "$OUT/wm_bend"
  else
    say "Bend build FAILED, see $OUT/wm_build.log"; tail -n 20 "$OUT/wm_build.log" | tee -a "$LOG"
  fi
  say ""
}

case "${1:-all}" in
  nesig) run_nesig ;;
  wm) run_wm ;;
  *) run_nesig; run_wm ;;
esac
say "log: $LOG"
