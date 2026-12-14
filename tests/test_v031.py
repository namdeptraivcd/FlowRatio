"""CPU regression checks for the single-adapter v0.3.1 experiment."""
import json

import pytest
import torch

import train
from pv01 import v031
from pv01.losses import fr_objective
import run_sd3m_v031 as experiment
from eval_sd3m_pnapo import render_args, sampling_config


def test_independent_paired_trajectories():
    t, rows = v031.trajectory_draws(128, torch.Generator().manual_seed(1), torch.Generator().manual_seed(2), 0.)
    t, rows = t.view(2, 2, -1), rows.view(2, 2, -1)
    assert (t[:, 0] < .5).all() and (t[:, 1] >= .5).all()
    assert torch.equal(rows[:, 0], rows[:, 1])
    assert not torch.equal(rows[0], rows[1]) and not torch.equal(t[0], t[1])
    m = torch.tensor([[0., 2.], [0., 2.], [4., 6.], [4., 6.]])
    assert torch.equal(fr_objective(m, torch.tensor([2., 4.]), "sq", "traj"), torch.zeros(2))


def test_winner_gradient_cap_and_sign():
    p = torch.nn.Parameter(torch.tensor([1., 2.]))
    p.grad = torch.tensor([3., 4.])
    control = v031.WinnerControl([p], 100, .15, .9)
    control.collect(p[0], 2)
    control.collect(p[1], 2)
    before = p.grad.clone()
    metrics = control.combine()
    assert metrics["winner_grad_ratio"] == pytest.approx(.15)
    assert metrics["winner_gap"] == pytest.approx(1.5)
    assert torch.linalg.norm(p.grad - before).item() == pytest.approx(.75)
    before = p.grad.clone()
    control.collect(-p[0], 1)
    assert control.combine()["winner_grad_ratio"] == 0
    assert torch.equal(p.grad, before)


def test_cosine_and_defaults():
    lr = lambda n: v031.learning_rate(n, 3e-5, 50, 460, 1380, 5e-6)
    assert [lr(i) for i in (1, 50, 460, 920, 1380)] == pytest.approx([6e-7, 3e-5, 3e-5, 1.75e-5, 5e-6])
    assert train.METHODS["v031"] == train.METHODS["v03"]


def test_select_uses_candidate_wins_and_exact_tiebreaks(tmp_path):
    paths = {step: tmp_path / str(step) for step in (230, 460, 690, 920)}
    rates = [[.49, .80, .80, .80, .80], [.57] * 5, [.57, .58, .59, .60, .61], [.57, .58, .59, .60, .61]]
    results = {f"v031_{s} vs pnapo": {m: {"wr": v} for m, v in zip(experiment.PAPER_METRICS, row)}
               for s, row in zip(paths, rates)}
    summary = dict(n_images_per_method=512, metrics=experiment.PAPER_METRICS, win_rate={"all": results})
    assert experiment.choose(summary, paths)["step"] == 690
    summary["n_images_per_method"] -= 1
    with pytest.raises(ValueError):
        experiment.choose(summary, paths)


def test_cfg1_render_protocol(tmp_path):
    config = sampling_config("test", reference=experiment.ARM)
    methods = {experiment.ARM: "adapter", "base": "base", "pnapo": "PNAPO"}
    cfg = render_args(tmp_path, "opdv1_2000.txt", methods, config)
    assert cfg.strict and cfg.require_cuda and cfg.table_reference == experiment.ARM
    assert cfg.cfg == 1 and cfg.resolution == 1024 and cfg.steps == 50 and cfg.precision == "bf16"
    assert cfg.seeds == [0] and cfg.n == 0 and cfg.max_sequence_length == 256
    assert tuple(cfg.table_metrics) == experiment.PAPER_METRICS


def test_report_counts_ties_and_direction(tmp_path, monkeypatch):
    import numpy as np
    ours = np.array([[1.], [1.], [0.], [-1.]]) * np.ones((4, 5))
    scores = {experiment.ARM: ours, "pnapo": np.zeros_like(ours)}
    monkeypatch.setattr(experiment, "load_scores", lambda folder: (None, None, scores))
    results = {m: dict(wr=.625, ci=[0., 1.]) for m in experiment.PAPER_METRICS}
    experiment.comparison_report(tmp_path, {"step": 460}, results)
    assert "62.5%" in (tmp_path / "vs-pnapo.md").read_text(encoding="utf-8")
    assert all("family_ci95" in result for result in results.values())


def test_end_to_end_resume(tmp_path, monkeypatch):
    """Interrupt in the middle of an epoch. The retried run must give the same LoRA."""
    from safetensors.torch import load_file
    import smoke_gen
    from tiny import CFG, fake_encode, tiny_pipe
    from pv01.rewards import FakeReward

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(smoke_gen, "WORK", str(tmp_path))
    data, _ = smoke_gen.generate(20, out=str(tmp_path / "pairs"))
    cfg = tmp_path / "tiny.json"
    cfg.write_text(json.dumps(CFG))
    out = tmp_path / "run"
    args = ["--data", f"{data}/shard_*", "--out", str(out), "--transformer_config", str(cfg),
            "--methods", "v031", "--max_epochs", "2", "--n_t", "4", "--grad_accum", "3",
            "--batch_pairs", "2", "--rank", "4", "--lora_alpha", "4", "--lr", "1e-3", "--beta", "50",
            "--warmup", "1", "--val_permille", "200", "--val_pairs", "2", "--val_every", "2",
            "--num_workers", "0", "--wt_pairs", "2", "--wt_bins", "2", "--save_every", "2",
            "--gradient_checkpointing", "--log_every", "1", "--resume"]
    train.main(args)
    root = out / "v031"
    meta = json.loads((out / "args.json").read_text())
    assert meta["n_train"] > 6 and meta["planned_pair_exposures"] == meta["pairs_per_epoch"] * 2
    assert (root / f"checkpoint-{meta['max_steps']}" / "training_state.pt").is_file()
    weights = "pytorch_lora_weights.safetensors"
    expected = load_file(str(root / "final" / weights))
    assert any(t.abs().sum() > 0 for name, t in expected.items() if "lora_B" in name)
    for path in root.glob("checkpoint-*"):
        if path.name != "checkpoint-2":
            path.rename(tmp_path / path.name)
    (root / "final").rename(tmp_path / "first-final")
    train.main(args)
    actual = load_file(str(root / "final" / weights))
    assert all(torch.equal(t, actual[k]) for k, t in expected.items())
    records = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
    assert records[-1]["pairs_seen"] == meta["planned_pair_exposures"]
    assert all(0 <= row["v031"]["winner_grad_ratio"] <= .15 for row in records if "v031" in row)

    # Exercise the same multi-adapter loader with optimizer files alongside each LoRA.
    prompts = tmp_path / "opdv1_2.txt"
    prompts.write_text("red roof\nblue umbrella\n")
    paths = {2: root / "checkpoint-2", meta["max_steps"]: root / f"checkpoint-{meta['max_steps']}"}
    methods = {f"v031_{s}": path for s, path in paths.items()}
    methods["pnapo"] = root / "final"
    cfg = render_args(tmp_path / "dev", prompts, methods, sampling_config("dev", seed=1), report=False)
    cfg.require_cuda, cfg.resolution, cfg.steps = False, 64, 2
    def encode(text):
        pe, po = fake_encode(text)
        return dict(prompt_embeds=pe, pooled_prompt_embeds=po)
    experiment.ev.generate_and_score(cfg, pipe=tiny_pipe(), device="cpu", encode_fn=encode,
                                     scorers={k: FakeReward() for k in experiment.PAPER_METRICS})
    summary = experiment.ev.summarize(cfg)
    monkeypatch.setattr(experiment, "N_DEV", 2)
    assert experiment.choose(summary, paths)["step"] in paths
    assert summary["win_rate"]["all"][f"v031_{meta['max_steps']} vs pnapo"]["pickscore"]["wr"] == .5
