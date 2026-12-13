# Ensembling speech-BCI decoders: frame averaging fails, transcript consensus works, and the gain transfers through pseudo-labels

> Written 2026-12-13. A side branch of this repo: same question as [DISTILL.md](DISTILL.md) (can an ensemble's knowledge be put into one model?), moved from spike-rate prediction to speech decoding on the [Brain-to-Text '25](https://www.kaggle.com/competitions/brain-to-text-25) data.

This page takes five seeds of the official Brain-to-Text '25 baseline and asks three things:

1. Does averaging the five models, or distilling that average into one model, beat a single model?
2. If not, is there any way of combining them that does?
3. Can that gain be put into a single model?

Short answer: no; yes; yes on validation, not shown on test.

- Averaging the five models' frame-level outputs is **worse than every one of them** (10.42% phoneme error against 10.04-10.23%), and a student distilled from that average is worse than its baseline (10.60% against 10.22%). The cause is measurable: the models place each phoneme at different frames.
- Combining at the transcript level works. The **consensus transcript** of the five (the one closest to the other four by edit distance, no language model) scores **9.22%**.
- Using the consensus transcript as the label for unlabeled sentences and retraining one baseline model gives **9.69% ± 0.07 against 10.11% ± 0.10** (three paired seeds, 4.1% relative, same size in every seed). A control that labels the same sentences with a single model's own transcript gives 9.97% ± 0.15, so about two thirds of the gain comes from the consensus and not from the extra sentences.
- On the Kaggle test set, with the official language-model decoder, the one seed scored shows **no gain** (word error 21.45% against 21.18% public, 22.93% against 21.88% private).

None of the ingredients is new. Spike-timing disagreement between CTC models and ensemble pseudo-labels are both established in speech recognition, and test-set pseudo-labeling was used in this competition (see [Related work](#related-work)). What this page adds is the measurement on intracortical speech data, with a single-model control.

## Setup

**Data.** Brain-to-Text '25: intracortical recordings from speech motor cortex of one participant (T15) attempting to speak sentences, from [Card et al. 2024](https://www.nejm.org/doi/full/10.1056/NEJMoa2314132). 45 sessions, 8,072 training sentences, 1,426 validation sentences, and 1,450 test sentences whose text is withheld.

**Model.** The official baseline from [Neuroprosthetics-Lab/nejm-brain-to-text](https://github.com/Neuroprosthetics-Lab/nejm-brain-to-text), unchanged: a 5-layer GRU (768 units) with a per-session input layer, one output every 80 ms over 41 classes (39 phonemes, silence, and a blank), trained with CTC for 120,000 batches. CTC (connectionist temporal classification) trains on the phoneme sequence without frame-level alignment: the model emits "blank" on most frames and a short spike for each phoneme, and is free to choose where the spikes go.

**Metric.** Phoneme error rate (PER) on the validation split, greedy decoding, no language model: edit distance between decoded and true phoneme sequences divided by the true length. Every run reports its best validation PER over training, which is also how upstream selects its checkpoint. That makes absolute numbers slightly optimistic and applies equally to every arm. Word error rate (WER) uses upstream's decoder: a 1-gram phoneme-to-word language model with OPT-6.7b rescoring.

**Seeds.** Five baseline models, seeds 1-5: 10.22%, 10.06%, 10.04%, 10.23%, 10.09% PER (the repo's README reports about 10.1%).

## 1. Averaging frame outputs fails

All numbers in this section come from `b2t/b2t_ensemble_diag.py`, which works on the validation outputs each run saved and first reproduces each model's own PER.

| Way of combining the 5 models | val PER |
|---|---:|
| single models | 10.04-10.23% |
| mean of frame posteriors | 10.42% |
| geometric mean of frame posteriors | 9.97% |
| **consensus transcript** (closest to the others by edit distance) | **9.22%** |
| *oracle: best of the 5 transcripts per sentence* | *7.02%* |

Why the mean is worse than its members:

- At the frames where model 1 emits a phoneme, another model emits the same phoneme at that same frame only **67%** of the time. Shifted by one frame the agreement is 41-60%, so the models mostly agree on the phoneme and disagree on its timing by about one frame.
- At those frames a single model's peak probability averages 0.96. The mean posterior's peak is 0.77. Where the spikes do not line up, the average drops below blank.
- The result is deletions: the mean posterior's transcripts are 97.2% of the reference length, against 99.2% for single models.

**Distillation from the average.** A student trained with CTC plus a frame-level KL term toward the mean posterior (`b2t/b2t_distill.py`, weight 1.0, seed 1) reaches 10.60%, against 10.22% for the same seed without the extra term. Its transcripts are 97.3% of the reference length: it inherits the teacher's deletions. One seed; the deficit is about four times the spread across baseline seeds.

## 2. Transcript-level consensus works

The consensus rule: decode each model greedily, then pick the transcript with the smallest total edit distance to the other four (ties go to the lowest seed). It needs no alignment between models and no language model. At 9.22% it is 8% better, relatively, than the best single model. The five models produce identical transcripts on 21% of the test sentences (302 of 1,450), so the rule is choosing among different candidates most of the time.

## 3. Putting the gain into one model

On the training sentences a transcript teacher has nothing to add, because the true labels are already there. It can only help on sentences without labels. This dataset has 1,450 of those: the test split. `b2t/b2t_pseudo.py` labels them with the consensus transcript, appends them to the training set (8,072 to 9,522 sentences, +18%), and runs the unchanged upstream trainer with plain CTC.

**Control.** The same script with a single teacher: the same 1,450 sentences, labeled by one baseline model's own greedy transcript (the model with the same seed as the student). This separates "the consensus is a better label source" from "more sentences help, whatever labels them".

| Seed | baseline | + test sentences, own labels | + test sentences, consensus labels |
|---|---:|---:|---:|
| 1 | 10.22% | 10.02% | **9.77%** |
| 2 | 10.06% | 9.80% | **9.66%** |
| 3 | 10.04% | 10.09% | **9.64%** |
| mean ± std | 10.11 ± 0.10% | 9.97 ± 0.15% | **9.69 ± 0.07%** |

Paired differences (percentage points of PER, mean ± std over seeds):

- consensus labels vs baseline: **-0.42 ± 0.03**, the same size in all three seeds.
- own labels vs baseline: -0.14 ± 0.16, worse than baseline in one seed.
- consensus labels vs own labels: -0.28 ± 0.15, consensus better in all three.

The single model recovers about half of the consensus's gain over a baseline model (10.11% to 9.69%, where the five-model consensus is at 9.22%), at the inference cost of one model.

## 4. Test set

Kaggle late submissions, seed 1, upstream decoder:

| Model | val WER | test WER, public | test WER, private |
|---|---:|---:|---:|
| baseline, seed 1 | 21.61% | 21.18% | 21.88% |
| consensus-label student, seed 1 | 20.70% | 21.45% | 22.93% |
| *baseline, seed 10 (stopped at 92k batches)* | *21.98%* | *21.94%* | *22.27%* |

The student is better on validation with the same decoder (0.9 points) and not better on test (0.3 points worse public, 1.0 worse private). Two baseline seeds differ by 0.4-0.8 points on test, so with one seed per arm the test difference cannot be separated from seed noise. What can be said is that the validation gain did not carry over.

A possible reason, not tested here: the student was trained on the test sentences themselves with pseudo-labels, and by the end of training it fits its training labels closely (CTC loss about 0.1 per sentence on training batches, against about 20 on validation). On those sentences its outputs are confident copies of the pseudo-labels, errors included, which leaves the language model little room to correct them. Validation sentences are not in the training set, so they show the ordinary benefit of more training data. Testing this needs unlabeled sentences that are not the evaluation set.

## Related work

- **Spike timing and CTC ensembles.** [Kurata & Audhkhasi 2019](https://arxiv.org/abs/1904.08311) show in speech recognition that CTC models' spike timings differ, which breaks posterior fusion and frame-level distillation, and fix it by guiding the timings during training. Section 1 is that effect measured on neural data.
- **Ensemble pseudo-labels.** Self-training with an ensemble of models in speech recognition: [Kahn et al. 2020](https://arxiv.org/abs/1909.09116); noisy student training: [Park et al. 2020](https://arxiv.org/abs/2005.09629).
- **Pseudo-labels in speech and handwriting BCIs.** Language-model-corrected outputs of a single decoder as labels for recalibration: [CORP](https://arxiv.org/abs/2311.03611) (Fan et al. 2023), [DietCORP](https://arxiv.org/abs/2507.02800), [ALIGN](https://arxiv.org/html/2603.18299v1). The [7th-place Brain-to-Text '25 entry](https://medium.com/@jackson3b04/7th-place-solution-mamba-gru-kenlm-with-code-brain-to-text-25-00f1c69dcd0d) fine-tuned on the test set with high-confidence predictions as labels. That write-up also reports that logit averaging helped within a model family restricted to models with about 90% agreement, the opposite direction from section 1.
- **Ensembles at inference.** The top Brain-to-Text '24 entries merged several decoders' sentences with a language model ([Willett et al. 2024](https://arxiv.org/abs/2412.17227)); see also [BIT](https://arxiv.org/abs/2511.21740).

A search on 2026-12-12 did not find, for intracortical speech decoding, a language-model-free consensus of seeds used as the pseudo-label source with a single-model control, or a measurement of the spike-timing effect. Competition discussion posts and the methods of the top six '25 entries could not be read, so they are not ruled out.

## Limits

- One participant, one architecture, one dataset.
- Three seeds for the main comparison; one seed for the distillation result and for the test scores.
- The unlabeled sentences are the test split of the same sessions, so the validation gain is measured under no distribution shift, and the test score is measured on sentences the student trained on (with pseudo-labels).
- Validation PER is each run's best over training, the upstream selection rule. It is applied to every arm equally, and it is not a held-out estimate.
- The consensus uses greedy transcripts. Whether a language-model-merged consensus gives better labels was not tried.
- The hypothesis carried over from DISTILL.md, that the gain grows when labeled data is scarce, was not tested.

## Reproduce

The scripts are the ones used, with paths made configurable. They run on the GPU box itself and were used on the AWS Deep Learning PyTorch AMI (A10G, 24 GB GPU memory, 32 GB RAM); elsewhere set `REMOTE_PY` to the python to use. They need a Kaggle API token with the competition rules accepted, and `B2T_VENDOR` pointing at a working directory (the upstream repo is cloned into `$B2T_VENDOR/repo`, runs go to `$B2T_VENDOR/data/runs`). `b2t_eval.sh` also needs passwordless sudo. Each training run takes about 8 hours.

```
export B2T_VENDOR=~/b2t KAGGLE_API_TOKEN=... PY=${REMOTE_PY:-/opt/pytorch/bin/python}
for s in 1 2 3 4 5; do B2T_SEED=$s b2t/scripts/b2t_baseline.sh; done            # the five baseline models
B2T_SEED=1 B2T_TEACHERS=1,2,3,4,5 b2t/scripts/b2t_distill.sh                    # section 1, distillation
$PY b2t/b2t_ensemble_diag.py > results/b2t_ensemble_diag.txt                    # section 1 (no GPU)
for s in 1 2 3; do
  B2T_SEED=$s B2T_TEACHERS=1,2,3,4,5 b2t/scripts/b2t_pseudo.sh                  # section 3, consensus labels
  B2T_SEED=$s B2T_TEACHERS=$s b2t/scripts/b2t_pseudo.sh                         # section 3, own-labels control
done
B2T_RUN=baseline_s1_b120000 b2t/scripts/b2t_eval.sh                             # section 4, WER + Kaggle CSV
B2T_RUN=pseudo_s1_t1-2-3-4-5_b120000 b2t/scripts/b2t_eval.sh
$PY b2t/b2t_pseudo.py --selftest $B2T_VENDOR/repo/model_training                # checks without GPU or data
```

Score dumps: `results/b2t_ensemble_diag_2026-12-11.txt` (section 1), `results/b2t_val_per_2026-12-10.txt` (baselines and distillation), `results/b2t_three_seeds_2026-12-13.txt` (sections 3 and 4).
