"""Brain-to-Text '25: sequence-level ensemble teacher via pseudo-labels on unlabeled trials.

Frame-averaging the teachers' posteriors makes a weak teacher (their CTC spike timings
differ; B2T.md section 1). Combining at the sequence level does not have that problem:
the consensus of the teachers' greedy transcripts (the one closest to the others by edit
distance) beats every member on val. On labeled trials a transcript teacher adds nothing
over the ground truth, so it is applied where there are no labels: the test split. Those
trials, with consensus pseudo-labels, are appended to the training set and the unchanged
upstream trainer runs on it (plain CTC, no KD term).

    python b2t_pseudo.py OUT SEED BATCHES DATA_DIR PL_DIR TEACHER_RUN_DIR [TEACHER_RUN_DIR ...]
    python b2t_pseudo.py --selftest [UPSTREAM_MODEL_TRAINING_DIR]   # no GPU, no data

Run from the upstream repo's model_training/ (imports rnn_trainer, reads rnn_args.yaml).
PL_DIR is built from DATA_DIR: per session, data_train.hdf5 = original + pseudo-labeled test
trials, data_val.hdf5 = symlink to the original. Before training it logs each teacher's and
the consensus val PER, and stops if the consensus is not better than the best teacher.
With a single TEACHER_RUN_DIR the labels are that teacher's own transcripts (the control for
"is it the consensus, or just more trials").
"""
import json
import os
import shutil
import sys

import numpy as np


def greedy(logits):
    """(T, C) logits -> CTC greedy phoneme ids (repeats collapsed, blank 0 removed)."""
    path = np.asarray(logits).argmax(-1)
    if path.size == 0:
        return []
    keep = np.r_[True, path[1:] != path[:-1]]
    return [int(p) for p in path[keep] if p != 0]


def edit(a, b):
    """Levenshtein distance between two id lists."""
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def consensus(hyps):
    """The hypothesis with the smallest total edit distance to the others (first on ties)."""
    tot = [sum(edit(a, b) for b in hyps) for a in hyps]
    return hyps[int(np.argmin(tot))]


def trial_keys(f):
    return sorted(k for k in f.keys() if k.startswith("trial_"))


def build_pl_dir(data_dir, pl_dir, sessions, label_fn):
    """Write pl_dir/<session>/data_{train,val}.hdf5. label_fn(day, features) -> phoneme ids
    for one unlabeled trial. Returns (records of the trials added, number skipped because
    nothing was decoded or the transcript exceeds the label padding)."""
    import h5py

    added, skipped = [], 0
    for day, s in enumerate(sessions):
        src, dst = os.path.join(data_dir, s), os.path.join(pl_dir, s)
        os.makedirs(dst, exist_ok=True)
        val = os.path.join(src, "data_val.hdf5")
        if os.path.exists(val) and not os.path.lexists(os.path.join(dst, "data_val.hdf5")):
            os.symlink(os.path.abspath(val), os.path.join(dst, "data_val.hdf5"))
        train, test = os.path.join(src, "data_train.hdf5"), os.path.join(src, "data_test.hdf5")
        if not os.path.exists(train):
            continue
        out = os.path.join(dst, "data_train.hdf5")
        shutil.copyfile(train, out + ".tmp")
        if os.path.exists(test):
            with h5py.File(out + ".tmp", "a") as fo, h5py.File(test, "r") as ft:
                keys = trial_keys(fo)
                n = len(keys)
                # The upstream loader addresses trials as trial_0000..trial_{n-1}.
                assert keys == [f"trial_{t:04d}" for t in range(n)], f"{train}: trial keys not contiguous"
                ref = fo[keys[0]]
                lab_shape, lab_dtype = ref["seq_class_ids"].shape, ref["seq_class_ids"].dtype
                for k in trial_keys(ft):
                    g = ft[k]
                    attrs = ("n_time_steps", "block_num", "trial_num")  # the loader reads all three
                    assert all(a in g.attrs for a in attrs), f"{test}:{k} lacks one of {attrs}"
                    feats = g["input_features"][:]
                    ids = label_fn(day, feats[: int(g.attrs["n_time_steps"])])
                    if not ids or len(ids) > lab_shape[0]:
                        skipped += 1
                        continue
                    lab = np.zeros(lab_shape, dtype=lab_dtype)
                    lab[: len(ids)] = ids
                    o = fo.create_group(f"trial_{n:04d}")
                    o.create_dataset("input_features", data=feats)
                    o.create_dataset("seq_class_ids", data=lab)
                    # Not used by the loss, but the loader stacks it, so shape must match.
                    o.create_dataset("transcription", data=np.zeros_like(ref["transcription"][:]))
                    for a in attrs:
                        o.attrs[a] = g.attrs[a]
                    o.attrs["seq_len"] = len(ids)
                    o.attrs["pseudo_label"] = True
                    added.append({"session": s, "block": int(g.attrs["block_num"]),
                                  "trial": int(g.attrs["trial_num"]), "ids": ids})
                    n += 1
        os.replace(out + ".tmp", out)
    return added, skipped


def selftest(upstream=None):
    import tempfile

    import h5py

    assert greedy(np.eye(4)[[0, 1, 1, 0, 1, 2, 2, 0]]) == [1, 1, 2]
    assert greedy(np.zeros((0, 4))) == []
    assert edit([1, 2, 3], [1, 3]) == 1 and edit([], [1, 2]) == 2 and edit([1, 2], [1, 2]) == 0
    assert consensus([[1, 2, 3], [1, 2, 3], [9, 9]]) == [1, 2, 3]
    assert consensus([[1, 2], [1, 3], [1, 2, 3]]) == [1, 2]  # tie -> first
    assert consensus([[5], [1, 2, 3], [1, 2, 4], [1, 2, 3], [7, 7, 7]]) == [1, 2, 3]

    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as tmp:
        data, pl = f"{tmp}/data", f"{tmp}/pl"
        sessions = ["t15.2023.08.11", "t15.2023.08.13", "t15.2023.08.18"]

        def write(path, n, labeled):
            with h5py.File(path, "w") as f:
                for t in range(n):
                    g = f.create_group(f"trial_{t:04d}")
                    T = 40 + 5 * t
                    g.create_dataset("input_features", data=rng.normal(size=(T, 8)).astype(np.float32))
                    g.attrs.update(n_time_steps=T, block_num=1 + labeled, trial_num=t, session="x")
                    if labeled:
                        lab = np.zeros(500, dtype=np.int32)
                        lab[:3] = [4, 5, 6]
                        g.create_dataset("seq_class_ids", data=lab)
                        g.create_dataset("transcription", data=np.zeros(500, dtype=np.int32))
                        g.attrs["seq_len"] = 3

        for i, s in enumerate(sessions):
            os.makedirs(f"{data}/{s}")
            if i < 2:  # third session has no files at all, as some upstream sessions lack splits
                write(f"{data}/{s}/data_train.hdf5", 4, True)
                write(f"{data}/{s}/data_val.hdf5", 2, True)
            if i == 0:
                write(f"{data}/{s}/data_test.hdf5", 3, False)

        seen = []

        def label_fn(day, feats):
            seen.append((day, feats.shape[0]))
            return [] if feats.shape[0] == 45 else [7, 8]  # second test trial decodes to nothing

        added, skipped = build_pl_dir(data, pl, sessions, label_fn)
        assert seen == [(0, 40), (0, 45), (0, 50)] and skipped == 1
        assert [a["trial"] for a in added] == [0, 2] and all(a["ids"] == [7, 8] for a in added)
        with h5py.File(f"{pl}/{sessions[0]}/data_train.hdf5") as f:
            assert trial_keys(f) == [f"trial_{t:04d}" for t in range(6)]
            g = f["trial_0005"]
            assert g.attrs["seq_len"] == 2 and list(g["seq_class_ids"][:3]) == [7, 8, 0]
            assert g["seq_class_ids"].shape == (500,) and g["input_features"].shape == (50, 8)
            assert f["trial_0000"].attrs["seq_len"] == 3  # originals untouched
        with h5py.File(f"{pl}/{sessions[1]}/data_train.hdf5") as f:
            assert len(f.keys()) == 4
        with h5py.File(f"{data}/{sessions[0]}/data_train.hdf5") as f:
            assert len(f.keys()) == 4  # source not modified
        assert os.path.islink(f"{pl}/{sessions[0]}/data_val.hdf5")
        assert not os.path.exists(f"{pl}/{sessions[2]}/data_train.hdf5")

        if upstream:  # the real upstream loader must be able to batch the pseudo-labeled trials
            sys.path.insert(0, upstream)
            from dataset import BrainToTextDataset, train_test_split_indicies

            paths = [f"{pl}/{s}/data_train.hdf5" for s in sessions[:2]]
            tr, _ = train_test_split_indicies(paths, test_percentage=0, seed=1)
            assert len(tr[0]["trials"]) == 6 and len(tr[1]["trials"]) == 4
            ds = BrainToTextDataset(tr, n_batches=20, split="train", batch_size=8, days_per_batch=2, random_seed=1)
            lens = set()
            for i in range(20):
                b = ds[i]
                assert b["input_features"].shape[0] == 8 == b["seq_class_ids"].shape[0]
                lens |= set(b["phone_seq_lens"].tolist())
            assert lens == {2, 3}, lens  # both true and pseudo labels were sampled
            print("upstream loader ok")
    print("selftest ok")


def main(out, seed, batches, data, pl_dir, teacher_dirs):
    sys.path.insert(0, os.getcwd())  # upstream model_training/
    import h5py
    import torch
    from omegaconf import OmegaConf

    from b2t_distill import load_teacher
    from data_augmentations import gauss_smooth

    args = OmegaConf.load("rnn_args.yaml")
    sessions = list(args.dataset.sessions)
    dev = torch.device("cuda:0")
    tf = args.dataset.data_transforms
    teachers = []
    for d in teacher_dirs:
        m, per, sess = load_teacher(d, len(sessions), dev)
        assert sess == sessions, "teacher/student session order differs"
        print(f"teacher {d}: best val PER {per:.5f}", flush=True)
        teachers.append(m)

    @torch.no_grad()
    def hyps(day, feats):  # one trial, same preprocessing as upstream validation
        x = torch.from_numpy(np.ascontiguousarray(feats)).float().to(dev)[None]
        with torch.autocast(device_type="cuda", enabled=bool(args.use_amp), dtype=torch.bfloat16):
            if tf.smooth_data:
                x = gauss_smooth(inputs=x, device=dev, smooth_kernel_std=tf.smooth_kernel_std,
                                 smooth_kernel_size=tf.smooth_kernel_size)
            di = torch.tensor([day], device=dev)
            return [greedy(m(x, di)[0].float().cpu().numpy()) for m in teachers]

    # Check the teacher on val, where there are labels, before trusting it on test.
    err = np.zeros(len(teachers) + 1)
    n_ref = 0
    for day, s in enumerate(sessions):
        p = os.path.join(data, s, "data_val.hdf5")
        if not os.path.exists(p):
            continue
        with h5py.File(p, "r") as f:
            for k in trial_keys(f):
                g = f[k]
                ref = [int(v) for v in g["seq_class_ids"][: int(g.attrs["seq_len"])]]
                h = hyps(day, g["input_features"][: int(g.attrs["n_time_steps"])])
                err += [edit(x, ref) for x in h + [consensus(h)]]
                n_ref += len(ref)
    assert n_ref, f"no data_val.hdf5 trials found under {data}"
    per = err / n_ref
    print("val PER teachers:", [round(float(v), 5) for v in per[:-1]], "consensus:", round(float(per[-1]), 5), flush=True)
    # One teacher is the control: its own transcripts as labels, nothing to beat.
    assert len(teachers) == 1 or per[-1] < per[:-1].min(), "consensus is not better than the best teacher"

    if os.path.exists(pl_dir):  # a previous build; never the source data or the run dir
        rp = os.path.realpath(pl_dir) + os.sep
        for keep in [data, out] + list(teacher_dirs):
            assert not (os.path.realpath(keep) + os.sep).startswith(rp), f"PL_DIR {pl_dir} contains {keep}"
        shutil.rmtree(pl_dir)
    stats = {"identical": 0}

    def label_fn(day, feats):
        h = hyps(day, feats)
        stats["identical"] += all(x == h[0] for x in h)
        return consensus(h)

    added, skipped = build_pl_dir(data, pl_dir, sessions, label_fn)
    summary = {"val_per_teachers": per[:-1].tolist(), "val_per_consensus": float(per[-1]),
               "pseudo_trials": len(added), "skipped_trials": skipped,
               "all_teachers_identical": stats["identical"],
               "mean_len": float(np.mean([len(a["ids"]) for a in added])) if added else 0.0}
    print("pseudo-labels:", summary, flush=True)
    assert added, "no test trials were pseudo-labeled"

    del teachers, m, hyps, label_fn
    torch.cuda.empty_cache()
    from rnn_trainer import BrainToTextDecoder_Trainer

    args.gpu_number = "0"
    args.output_dir, args.checkpoint_dir = out, f"{out}/checkpoint"
    args.seed, args.num_training_batches = seed, batches
    args.dataset.dataset_dir = pl_dir
    trainer = BrainToTextDecoder_Trainer(args)  # creates OUT, and refuses an existing one
    with open(os.path.join(out, "pseudo_labels.json"), "w") as f:
        json.dump({**summary, "trials": added}, f)
    trainer.logger.info(f"pseudo-label run: {summary}")
    trainer.train()
    print("consensus val PER:", float(per[-1]))
    print("best val PER:", trainer.best_val_PER)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--selftest"]:
        selftest(*sys.argv[2:3])
    elif len(sys.argv) < 7:
        sys.exit(__doc__)
    else:
        main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5], sys.argv[6:])
