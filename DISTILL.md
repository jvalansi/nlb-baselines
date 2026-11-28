# Prototype distillation helps most when data is scarce: quantized-teacher targets on MC_Maze and MC_RTT

> Rewritten 2026-11-28 around **test-set** scores (the NLB'21 test ground truth became public in January 2026) and a training-set-size ablation. The earlier validation-split version (final 2026-10-30) is kept as an appendix.

[TOKENS.md](TOKENS.md) started as a question about spike tokens and ended somewhere else: a plain continuous transformer trained on a tokenizer's **prototype rates** instead of the raw spike counts beat every token model. This page takes that result to the strongest model in the repo, the acausal masked transformer, and asks:

1. Does it hold on the held-out **test** split, not only on validation?
2. Is it the *prototype* teacher that matters, or would any soft target (the model's own rates, temporally smoothed counts) do the same?
3. How does the gain depend on the amount of training data?

Short answer: yes; the prototype teacher specifically; and the gain is about 4x larger with half the data or less. On the MC_Maze test split the masked transformer goes from **0.3310 to 0.3363 co-bps** (+0.005) and vel R² from 0.835 to 0.886. Trained on 50% of the trials the gain is **+0.023** (0.2908 → 0.3136), and on 25% it is +0.020. On MC_RTT, with configs carried over from MC_Maze, the test gain is **+0.018** (0.1506 → 0.1690). Self-distillation hurts on every split and dataset, and so do smoothed counts (run on MC_Maze only).

All numbers are mean ± std over 3 seeds (init, masks, batch order; the internal train/val split is held fixed), 5 ms bins, scored with `nlb_tools.evaluation.evaluate`. Test-phase models train on train+val and are scored locally against `eval_data_test.h5` from [nlb_tools](https://github.com/neurallatents/nlb_tools/tree/main/data); the EvalAI board no longer accepts submissions.

## Method

**Teacher (`aekmeans`, as in TOKENS.md).** A causal transformer autoencoder is trained heldin → heldin+heldout rates with Poisson NLL and coordinated dropout ([Keshtkaran & Pandarinath 2019](https://arxiv.org/abs/1908.07896)). k-means (K=256) runs on its 32-d latents, which assigns every 5 ms training bin a token `z_t`. The prototype rates `mu[k]` are the shrunk mean heldin+heldout counts of the training bins assigned to k. The teacher's target for bin t is `mu[z_t]`: one of 256 population rate vectors.

**Student.** The masked transformer v4 from [EXTENSION.md](EXTENSION.md), unchanged: same architecture, masking, hyperparameters and schedule. The only change is the training target. Wherever its loss compared rates to counts (masked heldin entries, all heldout entries), it now compares them to the teacher's rates. Checkpoints are still selected by internal-val Poisson NLL against the **real counts**.

**Targets compared** (all train the same student):
- `counts`: the spike counts (plain MT v4).
- `dist_mu_mt`: prototype rates `mu[z_t]`.
- `dist_ae_mt`: the unquantized autoencoder's rates (same teacher, before k-means).
- `self`: self-distillation. Train MT v4 on counts, then train a fresh MT v4 on that model's rates.
- `smooth50`: counts Gaussian-smoothed in time, σ = 50 ms (acausal).

## Results (test split)

**MC_Maze** (monkey Jenkins, delayed center-out reaching through a maze; 137 heldin / 45 heldout; 2295 train+val trials, 574 test):

| Masked transformer v4 trained on | co-bps (3 seeds) | vel R² |
|---|---:|---:|
| counts | 0.3310 ± 0.0020 | 0.835 |
| **prototype rates `mu[z_t]` (`dist_mu_mt`)** | **0.3363 ± 0.0005** | **0.886** |
| autoencoder rates (`dist_ae_mt`) | 0.3268 ± 0.0050 | 0.888 |
| own rates (self-distillation) | 0.3124 ± 0.0060 | 0.864 |
| counts smoothed, σ = 50 ms | 0.2837 ± 0.0081 | 0.724 |
| *teacher: autoencoder, unquantized* | *0.3065 ± 0.0035* | *0.847* |

**MC_RTT** (monkey Indy, continuous random-target reaching, no trial structure; 1080 train+val trials, 272 test; same configs, no retuning):

| Masked transformer v4 trained on | co-bps (3 seeds) | vel R² |
|---|---:|---:|
| counts | 0.1506 ± 0.0038 | 0.371 |
| **prototype rates `mu[z_t]` (`dist_mu_mt`)** | **0.1690 ± 0.0036** | **0.471** |
| autoencoder rates (`dist_ae_mt`) | 0.1544 ± 0.0030 | 0.446 |
| own rates (self-distillation) | 0.1284 ± 0.0065 | 0.381 |
| *teacher: autoencoder, unquantized* | *0.1486 ± 0.0019* | *0.363* |

**Training-set size** (MC_Maze test; `NLB_TRAIN_FRAC` keeps a nested random subset of the train+val trials for the student, its internal val split *and* the teacher; 100% row from the table above):

| Trials used | counts | `dist_mu_mt` | gain | vel R² counts → dist | teacher |
|---|---:|---:|---:|---:|---:|
| 25% (574) | 0.2264 ± 0.0028 | 0.2462 ± 0.0033 | **+0.020** | 0.709 → 0.754 | 0.2014 |
| 50% (1147) | 0.2908 ± 0.0030 | 0.3136 ± 0.0008 | **+0.023** | 0.788 → 0.865 | 0.2628 |
| 100% (2295) | 0.3310 ± 0.0020 | 0.3363 ± 0.0005 | +0.005 | 0.835 → 0.886 | 0.3065 |

Per-seed scores: [`results/`](results/) (`eval_mc_maze_test_2026-11-28.txt`, `eval_mc_rtt_test_2026-11-28.txt`, `eval_mc_maze_frac_test_2026-11-28.txt`).

## What it shows

1. **The gain holds on test, but its size depends on data.** With every MC_Maze trial the student gains +0.005 co-bps (seed spread ≤ 0.002) and +0.05 vel R². With half or a quarter of the trials it gains +0.020 to +0.023 co-bps and +0.05 to +0.08 vel R² (+0.046 at 25%). The validation-split gain (+0.016, appendix) sat in between, with 75% of the trials. Prototype distillation behaves like a regularizer for the data-limited regime, and its co-bps benefit mostly washes out at full MC_Maze size.

2. **The vel R² gain is the more robust effect.** It is about +0.05 or more at every data size and on both datasets (+0.046 at 25%, +0.10 on MC_RTT). At 50% of the data the student's vel R² (0.865) is above the full-data counts model's (0.835), while its co-bps reaches 95% of it.

3. **It is the prototype teacher, not soft targets in general.** Self-distillation costs 0.019 co-bps on MC_Maze test and 0.022 on MC_RTT; temporal smoothing costs 0.047. The unquantized autoencoder's rates land below counts on MC_Maze (−0.004) and well below the prototype rates on both datasets. Quantization is what turns the teacher from a worse target into a better one.

4. **The student beats its teacher** at every data size and on both datasets (0.336 vs 0.307 on MC_Maze, 0.169 vs 0.149 on MC_RTT). The student isn't copying a strong model; it learns from a better-conditioned target than raw 5 ms counts.

**Why quantized targets distill better is untested.** One candidate: a prototype is a mean over many training bins in the same population state, which averages out per-bin Poisson noise much more than one model's rate estimate does, while staying sharp across states, which temporal smoothing doesn't. That account would also predict the data-size result: denoised targets matter more when there are fewer bins to average over.

## Prior work and novelty

Literature check run 2026-10-27, after the checks behind TOKENS.md (2026-09-30, 2026-10-02).

- **Closest prior: BLEND** ([ICLR 2025](https://arxiv.org/abs/2410.13872)). This is teacher-student distillation on the same NLB'21 datasets (MC_Maze, MC_RTT, Area2_Bump), with NDT and LFADS as students, and it reports gains: NDT on MC_Maze goes from 0.275 to 0.310 co-bps and from 0.779 to 0.891 vel R². Its teacher is different, though. It sees **behavior (hand velocity) as privileged input**, and the student mixes its masked-modeling loss with an MSE/KL/feature distillation term. Here the teacher is **unsupervised** (spikes only, no behavior), it is **quantized** to 256 prototypes, and its rates *replace* the counts in an otherwise unchanged Poisson loss. The vel R² gain on MC_Maze is similar (+0.05 here on test, +0.06 on val; +0.11 there) without behavior ever reaching the teacher.
- **Self-distillation can beat the teacher** in general ML ([Revisiting Self-Distillation, 2022](https://arxiv.org/abs/2206.08491)), so "student beats teacher" is not new in itself. What is reported here is the negative result for *self*-distillation on spikes, and the contrast with a quantized teacher.
- **Distillation failing on Poisson counts:** [SpikeProphecy](https://arxiv.org/abs/2605.12992) reports that KL-on-rates distillation fails for ANN→SNN transfer in spike forecasting (Neuropixels, not NLB).
- **Discrete units as targets:** HuBERT ([Hsu et al. 2021](https://arxiv.org/abs/2106.07447)) is the template for the k-means-on-latents tokenizer. No HuBERT-style target for spiking data was found. The nearest are VQ codebooks in EEG models ([review](https://arxiv.org/abs/2504.20069)) and residual-VQ spike tokens on organoid MEAs ([Tanveer et al. 2026](https://arxiv.org/abs/2609.23907)).

Verdict: **narrow, not open.** BLEND already shows that distilling into NDT lifts co-bps on NLB. What still looks unreported:
- an unsupervised, quantized teacher;
- matched controls showing that generic soft targets (self-distillation, smoothing) don't do it;
- quantization as what makes the teacher's rates a good target;
- the gain's dependence on training-set size (largest at 25-50% of the trials).

Placement, for context ([EvalAI](https://eval.ai/web/challenges/challenge-page/1256/leaderboard) test board as of January 2026, queried 2026-10-27; same test split and metric, but our numbers are scored locally, not submitted):
- MC_Maze 5 ms: STNDT ensemble 0.3862, NDT 0.3229. Ours `dist_mu_mt` 0.3363.
- MC_RTT 5 ms: S5 0.2296, AutoLFADS 0.1868, NDT 0.1749. Ours `dist_mu_mt` 0.1690.

The claim is a relative gain over a matched baseline, not a state-of-the-art number.

## Limits

- Two datasets of the four NLB'21 ones (no Area2_Bump, DMFC_RSG); one bin size (5 ms); K = 256 only.
- The data-size ablation is MC_Maze only, with three points; the gain is not monotonic below 50% (+0.020 at 25% vs +0.023 at 50%). The epoch count is fixed, so smaller fractions also get fewer optimizer steps (same for both arms).
- In the data-size ablation, vel R²'s ridge decoder is still fit on rates for all train+val trials, so only the rate models, not the behavior decoder, see less data.
- MC_RTT configs are untuned: vel R² ≈ 0.37-0.47 for every model, and seed spread is wider.
- Two-stage training: the student's total budget includes the teacher's autoencoder run; the counts baseline gets no equivalent. Self-distillation is matched on this (two full runs) and still loses.
- The self-distillation teacher's rates are taken on unmasked input. At heldin positions they may partly track the observed count, which makes this a weaker control than intended. Untested.
- Absolute numbers stay below acausal state of the art (STNDT ensemble 0.3862 on MC_Maze test).

## Reproduce

After the README setup, plus the public test targets: download [`eval_data_test.h5`](https://github.com/neurallatents/nlb_tools/blob/main/data/eval_data_test.h5) (git-lfs) into `data/`. GPU recommended.

```bash
cd baselines
export NLB_PHASE=test   # unset for the validation-split appendix
for ds in mc_maze mc_rtt; do
  export NLB_DATASET=$ds  # mc_rtt needs DANDI 000129 under data/000129/sub-Indy
  python prep_tensors_mc_maze.py
  for s in 0 1 2; do
    MT_SEED=$s MT_CONFIG=v4 python run_masked_transformer_mc_maze.py                   # counts
    MT_SEED=$s MT_TARGET=self MT_CONFIG=v4 python run_masked_transformer_mc_maze.py    # self-distillation
    MT_SEED=$s MT_TARGET=smooth MT_CONFIG=v4 python run_masked_transformer_mc_maze.py  # smoothed counts
    VQ_TOKENIZER=aekmeans VQ_K=256 VQ_MODE=dist_mu_mt,dist_ae_mt VQ_SEED=$s \
      python run_vq_ar_transformer_mc_maze.py                                # writes the vq_cont teacher too
  done
  (cd .. && python eval_all_mt.py)
done
# training-set size (MC_Maze): add NLB_TRAIN_FRAC=0.25 or 0.5 to the counts and dist_mu_mt runs
```

The `run_*_mc_maze.py` names predate the dataset switch; `NLB_DATASET` selects the data and prefixes the output files.

## Appendix: validation split (2026-10-30 version)

Models trained on the NLB train split and scored on val (1721 / 574 trials on MC_Maze). `dist_*_mt` rows are from the rerun with the baseline's checkpoint criterion (2026-10-29).

**MC_Maze** (monkey Jenkins, delayed center-out reaching through a maze; 137 heldin / 45 heldout):

| Masked transformer v4 trained on | co-bps (3 seeds) | vel R² |
|---|---:|---:|
| counts | 0.3139 ± 0.0018 | 0.823 |
| **prototype rates `mu[z_t]` (`dist_mu_mt`)** | **0.3303 ± 0.0013** | **0.883** |
| autoencoder rates (`dist_ae_mt`) | 0.3064 ± 0.0038 | 0.881 |
| own rates (self-distillation) | 0.2961 ± 0.0032 | 0.853 |
| counts smoothed, σ = 50 ms | 0.2646 ± 0.0094 | 0.726 |
| *teacher: autoencoder, unquantized* | *0.2872 ± 0.0008* | *0.837* |

The same comparison on the small causal transformer (from TOKENS.md): counts 0.2703, `dist_ae` 0.2908, `dist_mu` 0.3117.

**MC_RTT** (monkey Indy, continuous random-target reaching, no trial structure; same configs, no retuning):

| Masked transformer v4 trained on | co-bps (3 seeds) | vel R² |
|---|---:|---:|
| counts | 0.1366 ± 0.0021 | 0.305 |
| **prototype rates `mu[z_t]` (`dist_mu_mt`)** | **0.1620 ± 0.0047** | **0.365** |
| own rates (self-distillation) | 0.1197 ± 0.0018 | 0.294 |
| *teacher: autoencoder, unquantized* | *0.1413 ± 0.0041* | *0.278* |

Per-seed scores: `results/eval_all_2026-10-15.txt`, `eval_all_2026-10-16.txt`, `eval_mc_rtt_2026-10-19.txt`, `eval_mc_maze_dist_rerun_2026-10-29.txt`, `eval_mc_rtt_dist_rerun_2026-10-29.txt`.
