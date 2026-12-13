#!/usr/bin/env bash
# Brain-to-Text '25: decode a trained RNN checkpoint to sentences with the repo's 1gram
# phoneme->word LM + OPT-6.7b rescoring (redis between the two processes, as upstream).
# Writes val (with WER in the log) and test prediction CSVs into the run dir; the test CSV
# is the Kaggle submission. Needs passwordless sudo (apt packages, Miniforge under /opt/mc).
#
#   B2T_RUN=baseline_s10_b120000 KAGGLE_API_TOKEN=... b2t/scripts/b2t_eval.sh
# Runs on the box itself (tested on the AWS Deep Learning PyTorch AMI; set REMOTE_PY to the
# python to use elsewhere).
# The checkpoint is $B2T_VENDOR/data/runs/$B2T_RUN/checkpoint.
set -euo pipefail
PY="${REMOTE_PY:-/opt/pytorch/bin/python}"
VENDOR="${B2T_VENDOR:-$HOME/b2t}"  # holds repo/ (upstream clone) and data/runs/ (checkpoints, logs)
mkdir -p "$VENDOR" && VENDOR="$(cd "$VENDOR" && pwd)"  # absolute: the script changes directory later
REPO=$VENDOR/repo
RUN=$VENDOR/data/runs/${B2T_RUN:?set B2T_RUN}
MC=/opt/mc
log() { echo "[b2t-eval $(date -u +%H:%M:%S)] $*"; }
[[ -f $RUN/checkpoint/best_checkpoint ]] || { log "no checkpoint in $RUN"; exit 1; }

[[ -d $REPO/.git ]] || git clone -q --depth 1 https://github.com/Neuroprosthetics-Lab/nejm-brain-to-text.git "$REPO"
log "commit $(git -C "$REPO" rev-parse --short HEAD)"
sudo apt-get update -qq && sudo apt-get install -y -qq redis-server cmake build-essential > /dev/null
$PY -m pip install -q omegaconf==2.3.0 g2p_en==2.1.0 editdistance==0.8.1 h5py pandas redis tqdm kaggle -e "$REPO"

DATA=$REPO/data
if [[ ! -d $DATA/hdf5_data_final ]]; then
  log "downloading neural data from Kaggle ..."
  $(dirname "$PY")/kaggle competitions download brain-to-text-25 -p "$DATA" -q
  (cd "$DATA" && unzip -q brain-to-text-25.zip && rm brain-to-text-25.zip)
  mv "$DATA/t15_copyTask_neuralData/hdf5_data_final" "$DATA/hdf5_data_final"
fi

# LM env, per upstream setup_lm.sh: py3.9 + torch 1.13.1, then build the Kaldi/WeNet decoder.
# Miniforge (conda-forge), not Miniconda: Anaconda channels need an interactive ToS accept.
if [[ ! -x $MC/envs/lm/bin/python ]]; then
  log "building LM env ..."
  [[ -x $MC/bin/conda ]] || { curl -fsSL -o /tmp/mc.sh https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh && sudo bash /tmp/mc.sh -b -p $MC && sudo chown -R "$(id -un)" $MC; }
  $MC/bin/conda create -y -q -n lm python=3.9 > /dev/null
  LMPY=$MC/envs/lm/bin/python
  $LMPY -m pip install -q torch==1.13.1 redis==5.0.6 numpy==1.24.4 scipy==1.11.1 tqdm==4.66.4 \
    g2p_en==2.1.0 omegaconf==2.3.0 huggingface-hub==0.23.4 transformers==4.40.0 tokenizers==0.19.1 \
    accelerate==0.33.0 bitsandbytes==0.41.1
  (cd "$REPO/language_model/runtime/server/x86" && $LMPY setup.py install > /tmp/lm_build.log 2>&1) \
    || { tail -30 /tmp/lm_build.log; exit 1; }
fi
LMPY=$MC/envs/lm/bin/python

redis-cli ping > /dev/null 2>&1 || redis-server --daemonize yes
cd "$REPO"
log "starting LM (1gram + OPT-6.7b) ..."
$LMPY language_model/language-model-standalone.py \
  --lm_path language_model/pretrained_language_models/openwebtext_1gram_lm_sil \
  --do_opt --nbest 100 --acoustic_scale 0.325 --blank_penalty 90 --alpha 0.55 \
  --redis_ip localhost --gpu_number 0 > /tmp/lm.log 2>&1 &
LM_PID=$!
trap 'kill $LM_PID 2>/dev/null || true' EXIT
for _ in $(seq 1 180); do  # OPT download + load can take a while
  grep -q "Successfully connected to redis server" /tmp/lm.log && break
  kill -0 $LM_PID 2>/dev/null || { log "LM died:"; tail -30 /tmp/lm.log; exit 1; }
  sleep 10
done
grep -q "Successfully connected to redis server" /tmp/lm.log || { log "LM not ready after 30 min"; tail -30 /tmp/lm.log; exit 1; }
log "LM ready"

cd "$REPO/model_training"
for split in val test; do
  log "decoding $split ..."
  $PY evaluate_model.py --model_path "$RUN" --data_dir "$DATA/hdf5_data_final" \
    --csv_path "$DATA/t15_copyTaskData_description.csv" --eval_type $split --gpu_number 0 \
    > /tmp/eval_$split.log 2>&1 || { tail -30 /tmp/eval_$split.log; exit 1; }
  grep -v -E "^WER: |it/s\]|s/it\]" /tmp/eval_$split.log | tail -15
done
ls -la "$RUN"/*.csv
log "done"
