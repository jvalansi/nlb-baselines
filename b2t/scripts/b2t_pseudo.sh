#!/usr/bin/env bash
# Brain-to-Text '25: train the official baseline RNN on the training set plus the test
# split's trials, pseudo-labeled by the consensus transcript of already-trained baseline RNNs
# (b2t/b2t_pseudo.py; sequence-level ensemble teacher, plain CTC). Same data/setup path as
# b2t_baseline.sh. Outputs (checkpoint, training log, pseudo_labels.json) go to
# $B2T_VENDOR/data/runs/<B2T_TAG>/.
#
#   B2T_SEED=1 B2T_TEACHERS=1,2,3,4,5 KAGGLE_API_TOKEN=... b2t/scripts/b2t_pseudo.sh
# Runs on the box itself (tested on the AWS Deep Learning PyTorch AMI; set REMOTE_PY to the
# python to use elsewhere).
# Env: B2T_SEED (student seed), B2T_TEACHERS (comma-separated teacher seeds, checkpoints in
# $B2T_VENDOR/data/runs/baseline_s<seed>_b120000), B2T_BATCHES
# (default 120000), B2T_TAG.
set -euo pipefail
PY="${REMOTE_PY:-/opt/pytorch/bin/python}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENDOR="${B2T_VENDOR:-$HOME/b2t}"  # holds repo/ (upstream clone) and data/runs/ (checkpoints, logs)
mkdir -p "$VENDOR" && VENDOR="$(cd "$VENDOR" && pwd)"  # absolute: the script changes directory later
REPO=$VENDOR/repo
SEED="${B2T_SEED:?set B2T_SEED}"
TEACHERS="${B2T_TEACHERS:?set B2T_TEACHERS, e.g. 1,2,3,4,5}"
BATCHES="${B2T_BATCHES:-120000}"
TAG="${B2T_TAG:-pseudo_s${SEED}_t${TEACHERS//,/-}_b${BATCHES}}"
OUT=$VENDOR/data/runs/$TAG
log() { echo "[b2t-pseudo $(date -u +%H:%M:%S)] $*"; }
mkdir -p "$VENDOR/data/runs"
TDIRS=()
for t in ${TEACHERS//,/ }; do
  d=$VENDOR/data/runs/baseline_s${t}_b120000
  [[ -f $d/checkpoint/best_checkpoint ]] || { log "no teacher checkpoint in $d"; exit 1; }
  TDIRS+=("$d")
done

[[ -d $REPO/.git ]] || git clone -q --depth 1 https://github.com/Neuroprosthetics-Lab/nejm-brain-to-text.git "$REPO"
log "commit $(git -C "$REPO" rev-parse --short HEAD)"

log "installing deps into $PY ..."
$PY -m pip install -q omegaconf==2.3.0 g2p_en==2.1.0 editdistance==0.8.1 h5py scipy tqdm -e "$REPO"
# After the clone and h5py install: the selftest drives the upstream loader.
$PY "$HERE/../b2t_pseudo.py" --selftest "$REPO/model_training"

DATA=$REPO/data
if [[ ! -d $DATA/hdf5_data_final ]]; then
  # Dryad's file API returned 401 on 2026-11-28; Kaggle serves the same hdf5s (needs the
  # competition rules accepted on the account behind KAGGLE_USERNAME / KAGGLE_API_TOKEN).
  log "downloading neural data from Kaggle ..."
  $PY -m pip install -q kaggle
  $(dirname "$PY")/kaggle competitions download brain-to-text-25 -p "$DATA" -q
  (cd "$DATA" && unzip -q brain-to-text-25.zip && rm brain-to-text-25.zip)
  mv "$DATA/t15_copyTask_neuralData/hdf5_data_final" "$DATA/hdf5_data_final"
fi
log "sessions: $(ls "$DATA/hdf5_data_final" | wc -l)"

log "pseudo-labeling test with teachers=$TEACHERS -> student seed=$SEED batches=$BATCHES -> $OUT"
cd "$REPO/model_training"
$PY "$HERE/../b2t_pseudo.py" "$OUT" "$SEED" "$BATCHES" "$DATA/hdf5_data_final" "$DATA/hdf5_pseudo_$TAG" "${TDIRS[@]}"
log "done"
