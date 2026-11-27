#!/usr/bin/env bash
# Re-run every protocol-family-A arm (val_size=10000, train on 50k) with the
# original settings plus --eval-test-every-epoch, so each history entry also
# carries test_acc / test_loss. Evaluation draws no randomness, so the training
# trajectory (train_loss, val_acc, topology snapshots) reproduces the original
# runs bit-for-bit; only the per-epoch test entries are new.
#
# Outputs go to NEW folders under results_familyA_testcurve/<arm>/. The script
# never writes into an existing results folder: it refuses to start if any
# target folder already exists (unless --resume is given AND the folder carries
# the marker this script writes, i.e. it is one of this script's own outputs).
#
# Usage (from anywhere):
#   scripts/rerun_family_a.sh --dry-run          # print commands, run nothing
#   scripts/rerun_family_a.sh                    # launch all arms, JOBS at once
#   JOBS=4 scripts/rerun_family_a.sh             # fewer concurrent arms
#   scripts/rerun_family_a.sh set_eps1 inv_eps1  # only the named arms
#   scripts/rerun_family_a.sh --resume           # continue this script's own
#                                                # interrupted outputs
# Long-running: launch under nohup / caffeinate, e.g.
#   nohup caffeinate -i scripts/rerun_family_a.sh > results_familyA_testcurve.log 2>&1 &
#
# Do NOT set VECLIB_MAXIMUM_THREADS / OMP_NUM_THREADS here: the originals were
# run without them, and changing BLAS threading could change float summation
# order and break bit-identity with the original trajectories.

set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$REPO/env/bin/python"
OUT_ROOT="${OUT_ROOT:-$REPO/results_familyA_testcurve}"
JOBS="${JOBS:-8}"
MARKER=".rerun_family_a"

# arm name | runs | epsilon | growth | original folder (for the record)
# All arms: hidden 1000, zeta 0.3, dropout 0.3, lr 0.01, momentum 0.9,
# weight decay 2e-4, batch 100, 500 epochs, val_size 10000, Fashion-MNIST,
# seeds = run_id 0..runs-1, snapshot-freq 10, dense-early 20, final prune on.
# Ordered longest-first so the critical path starts immediately.
ARMS=(
  "uniform_eps20|14|20|uniform|results_paper_sparse_uniform_test_1"
  "set_eps50|3|50|uniform|results_density/set_eps50"
  "inv|3|20|inverse|results_growth/inv"
  "pref|3|20|preferential|results_growth/pref"
  "set_eps1|8|1|uniform|results_density/set_eps1"
  "inv_eps1|8|1|inverse|results_growth/inv_eps1"
  "pref_eps1|8|1|preferential|results_growth/pref_eps1"
  "set_eps10|3|10|uniform|results_density/set_eps10"
)

DRY_RUN=0
RESUME=0
SELECTED=()
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    --resume) RESUME=1 ;;
    -h|--help) sed -n '2,26p' "${BASH_SOURCE[0]}"; exit 0 ;;
    -*) echo "unknown option: $arg" >&2; exit 2 ;;
    *) SELECTED+=("$arg") ;;
  esac
done

is_selected() {
  [[ ${#SELECTED[@]} -eq 0 ]] && return 0
  local name
  for name in "${SELECTED[@]}"; do [[ "$name" == "$1" ]] && return 0; done
  return 1
}

# Validate selection and target folders BEFORE launching anything.
TODO=()
for spec in "${ARMS[@]}"; do
  IFS='|' read -r name runs eps growth original <<< "$spec"
  is_selected "$name" || continue
  target="$OUT_ROOT/$name"
  case "$target" in
    "$REPO/$original"|"$REPO/$original/"*) echo "refusing: $target is an original results folder" >&2; exit 1 ;;
  esac
  if [[ -e "$target" ]]; then
    if [[ $RESUME -eq 1 && -f "$target/$MARKER" ]]; then
      echo "resuming own output: $target"
    else
      echo "refusing: target already exists: $target" >&2
      echo "  (choose another OUT_ROOT, or --resume for this script's own interrupted output)" >&2
      exit 1
    fi
  fi
  TODO+=("$spec")
done
if [[ ${#SELECTED[@]} -gt 0 && ${#TODO[@]} -ne ${#SELECTED[@]} ]]; then
  echo "unknown arm in: ${SELECTED[*]}" >&2
  echo "known arms: $(printf '%s ' "${ARMS[@]%%|*}")" >&2
  exit 2
fi

command_for() {
  local name="$1" runs="$2" eps="$3" growth="$4"
  CMD=("$PY" -m sparse.experiments
    --dataset fashion --runs "$runs" --epochs 500
    --hidden 1000 --epsilon "$eps" --zeta 0.3 --growth "$growth"
    --dropout 0.3 --learning-rate 0.01 --momentum 0.9 --weight-decay 0.0002
    --batch-size 100 --val-size 10000
    --snapshot-freq 10 --dense-early 20 --final-prune
    --eval-test-every-epoch
    --results-dir "$OUT_ROOT/$name")
}

if [[ $DRY_RUN -eq 1 ]]; then
  for spec in "${TODO[@]}"; do
    IFS='|' read -r name runs eps growth original <<< "$spec"
    command_for "$name" "$runs" "$eps" "$growth"
    echo "# $name (original: $original, n=$runs)"
    echo "cd $REPO && ${CMD[*]}"
  done
  exit 0
fi

mkdir -p "$OUT_ROOT"
cd "$REPO"
echo "$(date '+%F %T') launching ${#TODO[@]} arm(s), up to $JOBS at once -> $OUT_ROOT"

PIDS=()
NAMES=()
running() {
  local n=0 pid
  for pid in "${PIDS[@]}"; do kill -0 "$pid" 2>/dev/null && n=$((n + 1)); done
  echo "$n"
}

for spec in "${TODO[@]}"; do
  IFS='|' read -r name runs eps growth original <<< "$spec"
  while [[ $(running) -ge $JOBS ]]; do sleep 30; done
  target="$OUT_ROOT/$name"
  mkdir -p "$target"
  printf 'original=%s\nruns=%s\nepsilon=%s\ngrowth=%s\nstarted=%s\n' \
    "$original" "$runs" "$eps" "$growth" "$(date '+%F %T')" > "$target/$MARKER"
  command_for "$name" "$runs" "$eps" "$growth"
  "${CMD[@]}" > "$target/train.log" 2>&1 &
  PIDS+=("$!")
  NAMES+=("$name")
  echo "$(date '+%F %T') started $name (pid $!, n=$runs) log: $target/train.log"
done

status=0
for i in "${!PIDS[@]}"; do
  if wait "${PIDS[$i]}"; then
    echo "$(date '+%F %T') finished ${NAMES[$i]}"
  else
    echo "$(date '+%F %T') FAILED ${NAMES[$i]} (see $OUT_ROOT/${NAMES[$i]}/train.log)" >&2
    status=1
  fi
done
exit $status
