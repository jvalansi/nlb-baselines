"""Brain-to-Text '25: distill an ensemble of baseline RNNs into one baseline RNN.

The student is the unchanged upstream trainer (same model, data, augmentations, schedule).
The only change is the loss: per sequence, CTC + KD_LAMBDA * sum over valid frames of
KL(mean teacher posterior || student posterior). Teachers see the same augmented batch as
the student, in eval mode.

    python b2t_distill.py OUT SEED BATCHES DATA_DIR KD_LAMBDA TEACHER_RUN_DIR [TEACHER_RUN_DIR ...]
    python b2t_distill.py --selftest        # checks the KD term only; needs torch, no repo/data

Run from the upstream repo's model_training/ (imports rnn_trainer, reads rnn_args.yaml).
Before training it logs the val PER of the averaged teacher posteriors (the ensemble).
"""
import os
import sys

import torch


def kd_per_seq(student_logp, teacher_logp, lens):
    """Sum over valid frames of KL(teacher || student), one value per sequence.

    student_logp, teacher_logp: (B, T, C) log-probabilities. lens: (B,) valid frame counts.
    """
    kl = (teacher_logp.exp() * (teacher_logp - student_logp)).sum(-1)  # (B, T)
    mask = torch.arange(kl.shape[1], device=kl.device)[None, :] < lens[:, None]
    return (kl * mask).sum(1)


class Ensemble(torch.nn.Module):
    """Returns log of the mean teacher posterior; usable wherever the trainer expects logits."""

    def __init__(self, models):
        super().__init__()
        self.models = torch.nn.ModuleList(models)

    @torch.no_grad()
    def forward(self, x, day_idx):
        probs = [m(x, day_idx).float().softmax(-1) for m in self.models]
        return torch.stack(probs).mean(0).clamp_min(1e-8).log()


def selftest():
    torch.manual_seed(0)
    t = torch.randn(3, 7, 5).log_softmax(-1)
    s = torch.randn(3, 7, 5).log_softmax(-1)
    lens = torch.tensor([7, 4, 1])
    assert torch.allclose(kd_per_seq(t, t, lens), torch.zeros(3), atol=1e-6)
    kd = kd_per_seq(s, t, lens)
    assert (kd > 0).all()
    s2 = s.clone()
    s2[1, 4:] = torch.randn(3, 5).log_softmax(-1)  # padding frames must not count
    assert torch.allclose(kd_per_seq(s2, t, lens), kd)
    s3 = s.clone()
    s3[1, 3] = t[1, 3]  # a valid frame must count
    assert kd_per_seq(s3, t, lens)[1] < kd[1]

    class Const(torch.nn.Module):
        def __init__(self, logits):
            super().__init__()
            self.logits = logits

        def forward(self, x, day_idx):
            return self.logits

    a, b = torch.randn(2, 3, 5), torch.randn(2, 3, 5)
    ens = Ensemble([Const(a), Const(b)])(None, None)
    assert torch.allclose(ens.exp(), (a.softmax(-1) + b.softmax(-1)) / 2, atol=1e-6)
    print("selftest ok")


def load_teacher(run_dir, n_days_expected, device):
    from omegaconf import OmegaConf
    from rnn_model import GRUDecoder

    a = OmegaConf.load(f"{run_dir}/checkpoint/args.yaml")
    assert len(a.dataset.sessions) == n_days_expected, "teacher/student session lists differ"
    m = GRUDecoder(
        neural_dim=a.model.n_input_features, n_units=a.model.n_units, n_days=len(a.dataset.sessions),
        n_classes=a.dataset.n_classes, rnn_dropout=a.model.rnn_dropout,
        input_dropout=a.model.input_network.input_layer_dropout, n_layers=a.model.n_layers,
        patch_size=a.model.patch_size, patch_stride=a.model.patch_stride,
    )
    ck = torch.load(f"{run_dir}/checkpoint/best_checkpoint", weights_only=False, map_location="cpu")
    sd = {k.replace("module.", "").replace("_orig_mod.", ""): v for k, v in ck["model_state_dict"].items()}
    m.load_state_dict(sd)
    return m.to(device).eval().requires_grad_(False), float(ck["val_PER"]), list(a.dataset.sessions)


def main(out, seed, batches, data, kd_lambda, teacher_dirs):
    sys.path.insert(0, os.getcwd())  # upstream model_training/ (rnn_trainer, rnn_model)
    from omegaconf import OmegaConf
    from rnn_trainer import BrainToTextDecoder_Trainer

    class DistillTrainer(BrainToTextDecoder_Trainer):
        """Upstream train() is one long loop, so the KD term is attached at its two seams:
        transform_data (sees the augmented features) and ctc_loss (sees the student output)."""

        def attach(self, ensemble, lam):
            self.ensemble, self.lam = ensemble, lam
            self._feat = self._days = None
            self.kd_log = []
            base_ctc, loader = self.ctc_loss, self.train_loader

            class Loader:  # records each train batch's day indices on its way to train()
                def __iter__(_):
                    for b in loader:
                        self._days = b["day_indicies"].to(self.device)
                        yield b

                def __len__(_):
                    return len(loader)

            self.train_loader = Loader()

            def loss_fn(log_probs, targets, input_lengths, target_lengths):
                ctc = base_ctc(log_probs=log_probs, targets=targets,
                               input_lengths=input_lengths, target_lengths=target_lengths)
                if self._feat is None:  # validation
                    return ctc
                t_logp = self.ensemble(self._feat, self._days)
                kd = kd_per_seq(log_probs.permute(1, 0, 2).float(), t_logp, input_lengths)
                self._feat = None
                self.kd_log.append((ctc.mean().item(), kd.mean().item()))
                if len(self.kd_log) == self.args["batches_per_train_log"]:
                    c, k = (sum(v) / len(v) for v in zip(*self.kd_log))
                    self.logger.info(f"distill: mean ctc {c:.3f} | mean kd {k:.3f} | lambda {self.lam}")
                    self.kd_log = []
                return ctc + self.lam * kd

            self.ctc_loss = loss_fn

        def transform_data(self, features, n_time_steps, mode="train"):
            features, n_time_steps = super().transform_data(features, n_time_steps, mode)
            self._feat = features if mode == "train" else None
            return features, n_time_steps

    args = OmegaConf.load("rnn_args.yaml")
    args.gpu_number = "0"
    args.output_dir, args.checkpoint_dir = out, f"{out}/checkpoint"
    args.seed, args.num_training_batches = seed, batches
    args.dataset.dataset_dir = data
    trainer = DistillTrainer(args)

    teachers = []
    for d in teacher_dirs:
        m, per, sessions = load_teacher(d, len(args.dataset.sessions), trainer.device)
        assert sessions == list(args.dataset.sessions), "teacher/student session order differs"
        trainer.logger.info(f"teacher {d}: best val PER {per:.5f}")
        teachers.append(m)
    ensemble = Ensemble(teachers)

    # Ensemble val PER (greedy, averaged posteriors) through the trainer's own validation().
    student = trainer.model
    trainer.model = ensemble
    ens = trainer.validation(trainer.val_loader)
    trainer.model = student
    trainer.logger.info(f"ensemble of {len(teachers)} val PER: {ens['avg_PER']:.5f}")

    trainer.attach(ensemble, kd_lambda)
    trainer.train()
    print("ensemble val PER:", ens["avg_PER"])
    print("best val PER:", trainer.best_val_PER)


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        selftest()
    elif len(sys.argv) < 7:
        sys.exit(__doc__)
    else:
        main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], float(sys.argv[5]), sys.argv[6:])
