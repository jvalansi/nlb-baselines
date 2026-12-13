"""Brain-to-Text '25: why is the frame-averaged ensemble worse than its members?

Compares ways of combining the 5 baseline teachers on val, using the val logits each run
saved in checkpoint/val_metrics.pkl (no data, no GPU). Checks itself by recomputing each
teacher's saved avg_PER first. Needs `editdistance`. Runs live under $B2T_VENDOR/data/runs.
The distilled student's line is printed only if that run exists.

    python b2t_ensemble_diag.py > results/b2t_ensemble_diag_<date>.txt
"""
import os, pickle, numpy as np, editdistance
R = os.path.join(os.environ.get('B2T_VENDOR', os.path.expanduser('~/b2t')), 'data/runs/')
names = [f'baseline_s{s}_b120000' for s in (1, 2, 3, 4, 5)]

def load(n):
    m = pickle.load(open(R + n + '/checkpoint/val_metrics.pkl', 'rb'))
    out = []
    for i in range(len(m['logits'])):
        lg = np.asarray(m['logits'][i], dtype=np.float32)
        if lg.ndim == 2: lg = lg[None]
        nt = np.atleast_1d(np.asarray(m['n_time_steps'][i])).astype(int)
        ts = np.asarray(m['true_seq'][i]); ts = ts[None] if ts.ndim == 1 else ts
        pl = np.atleast_1d(np.asarray(m['phone_seq_lens'][i])).astype(int)
        for b in range(lg.shape[0]):
            out.append((lg[b], nt[b], ts[b][:pl[b]].astype(int)))
    return out, m['avg_PER']

def lsm(x):
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))

def collapse(path):
    keep = np.r_[True, path[1:] != path[:-1]]
    p = path[keep]
    return p[p != 0]

def per(hyps, refs):
    return sum(editdistance.eval(list(h), list(r)) for h, r in zip(hyps, refs)) / sum(len(r) for r in refs)

T = []
for n in names:
    d, p = load(n); T.append(d); print(n, 'saved avg_PER', round(p, 5), 'trials', len(d), flush=True)
N = len(T[0]); refs = [T[0][i][2] for i in range(N)]
for k in range(1, 5):  # every run must hold the same val trials in the same order
    assert len(T[k]) == N and all(np.array_equal(T[k][i][2], refs[i]) for i in range(N)), names[k]
print('logit shape ex', T[0][0][0].shape, 'n_time_steps ex', T[0][0][1])
def vlen(lg, nt):
    return int(min(lg.shape[0], nt))  # saved n_time_steps is already adjusted_lens (rnn_trainer.py:750)
lens = [vlen(*T[0][i][:2]) for i in range(N)]
lp = [[lsm(T[k][i][0][:lens[i]]) for i in range(N)] for k in range(5)]
del T
hyp = [[collapse(lp[k][i].argmax(-1)) for i in range(N)] for k in range(5)]
for k in range(5): print('teacher', k + 1, 'recomputed PER', round(per(hyp[k], refs), 5))
mean_p = [np.log(np.mean([np.exp(lp[k][i]) for k in range(5)], 0)) for i in range(N)]
geo = [np.mean([lp[k][i] for k in range(5)], 0) for i in range(N)]
h_mean = [collapse(x.argmax(-1)) for x in mean_p]; h_geo = [collapse(x.argmax(-1)) for x in geo]
print('ENSEMBLE mean-posterior PER', round(per(h_mean, refs), 5))
print('ENSEMBLE geometric-mean PER', round(per(h_geo, refs), 5))
# sequence-level combos
def medoid(i):
    hs = [hyp[k][i] for k in range(5)]
    d = [[editdistance.eval(list(a), list(b)) for b in hs] for a in hs]
    return hs[int(np.argmin(np.sum(d, 1)))]
print('SEQ-LEVEL consensus (medoid of 5 hyps) PER', round(per([medoid(i) for i in range(N)], refs), 5))
print('ORACLE best-of-5 PER', round(per([min((hyp[k][i] for k in range(5)), key=lambda h: editdistance.eval(list(h), list(refs[i]))) for i in range(N)], refs), 5))
# length / deletion bias
tot = sum(len(r) for r in refs)
print('hyp length / ref length: members', [round(sum(len(h) for h in hyp[k]) / tot, 4) for k in range(5)],
      'mean-post', round(sum(len(h) for h in h_mean) / tot, 4), 'geo', round(sum(len(h) for h in h_geo) / tot, 4))
# spike-timing agreement
nb = tot_f = agree_all = 0; cover = []
for i in range(N):
    A = np.stack([lp[k][i].argmax(-1) for k in range(5)])  # (5, T)
    tot_f += A.shape[1]
    agree_all += int((A == A[0]).all(0).sum())
    e = A[0] != 0
    nb += int(e.sum())
    for k in range(1, 5): cover.append(((A[k] == A[0]) & e).sum())
print('frames', tot_f, '| all-5 argmax agree', round(agree_all / tot_f, 4))
print('of teacher-1 non-blank frames, share where another teacher emits the same phoneme at that frame', round(sum(cover) / (4 * nb), 4))
print('mean blank prob: member', round(float(np.mean([np.exp(lp[0][i][:, 0]).mean() for i in range(N)])), 4),
      '| max non-blank prob at teacher-1 emission frames: member', round(float(np.mean([np.exp(lp[0][i][lp[0][i].argmax(-1) != 0].max(-1)).mean() for i in range(N) if (lp[0][i].argmax(-1) != 0).any()])), 4),
      'ensemble', round(float(np.mean([np.exp(mean_p[i][lp[0][i].argmax(-1) != 0][:, 1:].max(-1)).mean() for i in range(N) if (lp[0][i].argmax(-1) != 0).any()])), 4))
# shift test: does shifting teacher k by +-1 frame raise agreement with teacher 1?
for sh in (-2, -1, 0, 1, 2):
    c = n = 0
    for i in range(N):
        a = lp[0][i].argmax(-1); b = lp[1][i].argmax(-1); b2 = np.roll(b, sh)
        e = a != 0; c += int(((a == b2) & e).sum()); n += int(e.sum())
    print('  teacher2 shifted', sh, 'frames: agreement at teacher-1 emissions', round(c / n, 4))
# student
STUDENT = 'distill_s1_t1-2-3-4-5_l1_b120000'
if os.path.exists(R + STUDENT + '/checkpoint/val_metrics.pkl'):
    d, p = load(STUDENT)
    assert len(d) == N and all(np.array_equal(d[i][2], refs[i]) for i in range(N)), STUDENT
    slp = [lsm(d[i][0][:lens[i]]) for i in range(N)]; hs = [collapse(x.argmax(-1)) for x in slp]
    print('STUDENT saved', round(p, 5), 'recomputed', round(per(hs, refs), 5), 'len ratio', round(sum(len(h) for h in hs) / tot, 4))
