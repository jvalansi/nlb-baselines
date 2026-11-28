"""Which NLB dataset the scripts run on: env NLB_DATASET (default mc_maze).

The run_*_mc_maze.py scripts predate this switch and keep their names; outputs are
named <dataset>_*_output_<phase>.h5 and data/<dataset>_5ms<NPZ_SUFFIX>.npz. Only prep_tensors,
run_masked_transformer, run_vq_ar_transformer and eval_all_mt read it; the other
runners are MC_Maze only.

Env NLB_PHASE (default val): val trains on train and predicts val; test trains on
train+val and predicts test, scored against the public test targets data/eval_data_test.h5
(from https://github.com/neurallatents/nlb_tools/tree/main/data, released Jan 2026).
"""
import os
from pathlib import Path

_DATA = Path(__file__).resolve().parents[1] / "data"
# name -> (NWB dir, NWBDataset prefix)
DATASETS = {
    "mc_maze": (_DATA / "000128" / "sub-Jenkins", "*full"),
    "mc_rtt": (_DATA / "000129" / "sub-Indy", ""),
}
DATASET_NAME = os.getenv("NLB_DATASET", "mc_maze")
if DATASET_NAME not in DATASETS:
    raise ValueError(f"unknown NLB_DATASET {DATASET_NAME}; choose from {list(DATASETS)}")
DATAPATH, NWB_PREFIX = DATASETS[DATASET_NAME]
PHASE = os.getenv("NLB_PHASE", "val")
if PHASE not in ("val", "test"):
    raise ValueError(f"unknown NLB_PHASE {PHASE}; choose val or test")
TRAIN_SPLIT = "train" if PHASE == "val" else ["train", "val"]
NPZ_SUFFIX = "" if PHASE == "val" else "_test"
TEST_TARGETS = _DATA / "eval_data_test.h5"

# Env NLB_TRAIN_FRAC (default 1): keep this fraction of the model's train and internal-val
# trials (a prefix of the fixed split permutation, so smaller fractions nest inside larger).
# Rates are still predicted for every train trial, so vel R2's ridge sees the same trials.
TRAIN_FRAC = float(os.getenv("NLB_TRAIN_FRAC", "1"))
if not (0 < TRAIN_FRAC <= 1 and abs(TRAIN_FRAC * 100 - round(TRAIN_FRAC * 100)) < 1e-9):
    raise ValueError(f"NLB_TRAIN_FRAC must be a whole percent in (0, 1], got {TRAIN_FRAC}")  # keeps FRAC_TAG unique
FRAC_TAG = "" if TRAIN_FRAC == 1 else f"_f{round(TRAIN_FRAC * 100)}"


def subsample(idx):
    """First TRAIN_FRAC of an already-shuffled index array (at least one trial)."""
    return idx[:max(1, round(len(idx) * TRAIN_FRAC))]


if __name__ == "__main__":
    import numpy as np
    perm = np.random.default_rng(0).permutation(100)
    assert len(subsample(perm)) == round(100 * TRAIN_FRAC) and (subsample(perm) == perm[:len(subsample(perm))]).all()
    print(f"ok TRAIN_FRAC={TRAIN_FRAC} tag={FRAC_TAG!r}")
