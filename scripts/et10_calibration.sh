#!/bin/bash
# Round-1 calibration jobs for validation/rve/rve_et10.i (see validation/DETAILS.md, "ET-10 calibration").
# Run on the OSU HPC from anywhere:
#   bash scripts/et10_calibration.sh DATASET_V2 SIZE_CHECK RUNS [--dry-run]
#     DATASET_V2  dataset-v2 folder; its efactor/ must hold 0.5 um maps (gunnar_to_moose.py --grid-um 0.5)
#     SIZE_CHECK  folder with efactor/ for the 0.5 mm size-check samples
#     RUNS        new run folders are made here, one per job; existing folders are never touched
#     --dry-run   print what would be set and submitted, without creating or submitting anything
# Every job copies rve_et10.i and one stiffness map into its own folder, edits the parameters
# listed for it, and submits scripts/moose_container.sbatch. Ask the team before a large submission:
# the share/dgx2 partitions are a shared allocation.
set -euo pipefail
[ $# -ge 3 ] || { sed -n '2,13p' "$0"; exit 2; }
REPO=$(cd "$(dirname "$0")/.." && pwd)
DATA=$1; SIZE=$2; RUNS=$3; DRY=${4:-}
INPUT="$REPO/validation/rve/rve_et10.i"
SBATCH="$REPO/scripts/moose_container.sbatch"

# job NAME EFACTOR_FILE SEED TIME MEM [PARAM=VALUE ...]
job() {
  local name=$1 efactor=$2 seed=$3 time=$4 mem=$5; shift 5
  local dir="$RUNS/$name"
  [ -f "$efactor" ] || { echo "missing $efactor" >&2; exit 1; }
  if [ -e "$dir" ]; then echo "skip $name: $dir already exists"; return; fi
  echo "$name: seed=$seed $* ($time, $mem)"
  [ "$DRY" = "--dry-run" ] && return
  mkdir -p "$dir"
  cp "$INPUT" "$dir/rve_et10.i"
  cp "$efactor" "$dir/efactor_$seed.txt"
  for setting in "seed=$seed" "$@"; do
    local key=${setting%%=*} value=${setting#*=}
    grep -q "^$key *=" "$dir/rve_et10.i" || { echo "no parameter $key in rve_et10.i" >&2; exit 1; }
    sed -i "s|^$key *=[^#]*|$key = $value   |" "$dir/rve_et10.i"
  done
  sbatch -p share,dgx2 -c 12 --mem="$mem" -t "$time" -J "$name" -o "$dir/moose_%j.log" "$SBATCH" "$dir/rve_et10.i"
}

# E: elastic check, stopped at 0.05 um (strain 2e-4), for the RVE modulus
for s in 0 1 2; do job "E$s" "$DATA/efactor/efactor_$s.txt" $s 00:30:00 16G u_end=0.05; done
# F: full fracture runs with the starting values, for the peak stress
for s in 0 1 2; do job "F$s" "$DATA/efactor/efactor_$s.txt" $s 12:00:00 32G; done
# M: mesh convergence, h = 0.5 um (4x the elements)
job M0 "$DATA/efactor/efactor_0.txt" 0 24:00:00 64G h=0.5
# S: size check, 0.5 mm square (4x the elements), same strain and strain per step
job S0 "$SIZE/efactor/efactor_0.txt" 0 24:00:00 64G Lrve=500.0 u_end=2.0 du=0.01
