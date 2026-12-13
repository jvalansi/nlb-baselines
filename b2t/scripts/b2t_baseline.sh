#!/usr/bin/env bash
# Brain-to-Text '25: train the official baseline RNN (Neuroprosthetics-Lab/nejm-brain-to-text)
# on a GPU box. Downloads the T15 neural data straight from Kaggle (13 GB) so nothing large
# passes through the server. Outputs (checkpoint + training log) go to
# $B2T_VENDOR/data/runs/<B2T_TAG>/.
#
#   B2T_SEED=10 KAGGLE_API_TOKEN=... b2t/scripts/b2t_baseline.sh
# Runs on the box itself (tested on the AWS Deep Learning PyTorch AMI; set REMOTE_PY to the
# python to use elsewhere).
# Env: B2T_SEED (default 10, the repo's), B2T_BATCHES (default 120000, the repo's), B2T_TAG.
set -euo pipefail
PY="${REMOTE_PY:-/opt/pytorch/bin/python}"
VENDOR="${B2T_VENDOR:-$HOME/b2t}"  # holds repo/ (upstream clone) and data/runs/ (checkpoints, logs)
mkdir -p "$VENDOR" && VENDOR="$(cd "$VENDOR" && pwd)"  # absolute: the script changes directory later
REPO=$VENDOR/repo
SEED="${B2T_SEED:-10}"
BATCHES="${B2T_BATCHES:-120000}"
TAG="${B2T_TAG:-baseline_s${SEED}_b${BATCHES}}"
OUT=$VENDOR/data/runs/$TAG
log() { echo "[b2t $(date -u +%H:%M:%S)] $*"; }
mkdir -p "$VENDOR/data/runs"

[[ -d $REPO/.git ]] || git clone -q --depth 1 https://github.com/Neuroprosthetics-Lab/nejm-brain-to-text.git "$REPO"
log "commit $(git -C "$REPO" rev-parse --short HEAD)"

log "installing deps into $PY ..."
$PY -m pip install -q omegaconf==2.3.0 g2p_en==2.1.0 editdistance==0.8.1 h5py scipy tqdm -e "$REPO"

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

log "training seed=$SEED batches=$BATCHES -> $OUT"
cd "$REPO/model_training"
$PY - "$OUT" "$SEED" "$BATCHES" "$DATA/hdf5_data_final" <<'EOF'
import sys
from omegaconf import OmegaConf
from rnn_trainer import BrainToTextDecoder_Trainer
out, seed, batches, data = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
args = OmegaConf.load("rnn_args.yaml")
args.gpu_number = "0"
args.output_dir, args.checkpoint_dir = out, f"{out}/checkpoint"
args.seed, args.num_training_batches = seed, batches
args.dataset.dataset_dir = data
trainer = BrainToTextDecoder_Trainer(args)
m = trainer.train()
print("best val PER:", trainer.best_val_PER)
EOF
log "done"
