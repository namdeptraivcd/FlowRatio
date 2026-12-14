"""Balanced tracked starts, batch winner protection and fixed-endpoint publication."""
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

import run_sd3m_v032 as run
import train
from pv01 import v031
from pv01.losses import shared_start_noises


def test_balanced_noise_and_independent_times():
    n = 128
    t, rows = v031.trajectory_draws(n, torch.Generator().manual_seed(0),
                                    torch.Generator().manual_seed(1), 0., balanced=True)
    times = t.view(2, 2, n)
    assert (times[:, 0] < .5).all() and (times[:, 1] >= .5).all()
    assert not torch.equal(times[0], times[1])
    a, b, c, d = rows.view(4, n)
    assert a.any() and (~a).any()
    assert torch.equal(a, b) and torch.equal(c, d) and torch.equal(a, ~c)
    x = torch.ones(4 * n, 1)
    ew, el, shared, cross_w, cross_l = shared_start_noises(x, -x, t, 0., "row", choose_w=rows)
    assert shared.all() and torch.equal(ew, el)
    assert torch.equal(cross_w, ~rows) and torch.equal(cross_l, rows)
    assert (ew.view(4, n).sum(0) == 0).all()


def test_recipe(tmp_path):
    args = run.training_args(tmp_path, tmp_path, epochs=2, method="v033")
    a = train.parse(args)
    assert train.METHODS["v033"] == train.METHODS["v03"]
    assert run.epoch_checkpoints(a.max_epochs) == (460, 920)
    assert a.batch_pairs * a.grad_accum == 32 and a.val_every == 920 and a.require_cuda
    assert a.val_pairs == 32 and a.val_permille == 20 and a.beta == 5000
    assert [v031.learning_rate(i, a.lr, a.warmup, 460, 920, a.min_lr)
            for i in (1, 50, 460, 690, 920)] == pytest.approx([6e-7, 3e-5, 3e-5, 1.75e-5, 5e-6])
    with pytest.raises(ValueError):
        run.training_args(tmp_path, tmp_path, 7, 2, "v033")
    for invalid in (["--n_t", "2"], ["--winner_cfg", "7"], ["--methods", "v033,v03"]):
        with pytest.raises(SystemExit):
            train.parse(args + invalid)


def test_epoch_checkpoint_recovery_and_publication(tmp_path, monkeypatch):
    import smoke_gen
    from tiny import CFG
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(smoke_gen, "WORK", str(tmp_path))
    data, _ = smoke_gen.generate(20, out=str(tmp_path / "pairs"))
    cfg = tmp_path / "tiny.json"
    cfg.write_text(json.dumps(CFG))
    out = tmp_path / "train" / run.V033_ARM / "attempt_00"
    args = ["--data", f"{data}/shard_*", "--out", str(out), "--transformer_config", str(cfg),
            "--methods", "v033", "--max_epochs", "2", "--n_t", "4", "--grad_accum", "3",
            "--batch_pairs", "2", "--rank", "4", "--lora_alpha", "4", "--lr", "1e-3", "--beta", "50",
            "--warmup", "1", "--min_lr", "1e-4", "--val_permille", "150", "--val_pairs", "2",
            "--val_every", "100", "--num_workers", "0", "--wt_pairs", "2", "--wt_bins", "2",
            "--save_every", "100", "--save_each_epoch", "--gradient_checkpointing", "--log_every", "1", "--resume"]
    train.main(args)
    meta = json.loads((out / "args.json").read_text())
    assert meta["draws"] == 2 and meta["strata_per_draw"] == 2
    assert meta["hold_steps"] * 2 == meta["max_steps"]
    logs = [json.loads(x) for x in (out / "log.jsonl").read_text().splitlines()]
    assert [x["step"] for x in logs if "val" in x] == [meta["max_steps"]]
    assert logs[-1]["pairs_seen"] == 2 * meta["n_train"]
    assert all(0 <= x["v033"]["winner_grad_ratio"] <= .15 for x in logs if "v033" in x)
    assert "row_gap_sq" in logs[-2]["v033"] and "margin_var_est" not in logs[-2]["v033"]
    assert logs[-2]["lr"] == pytest.approx(1e-4)
    adapter = out / "v033"
    assert len(list(adapter.glob("checkpoint-*"))) == 2
    first = adapter / f"checkpoint-{meta['hold_steps']}"
    state = torch.load(first / "training_state.pt", weights_only=True)
    assert state["micro"] * 2 == meta["n_train"] and state["winner_ema"] is not None
    weights = adapter / "final/pytorch_lora_weights.safetensors"
    expected = load_file(str(weights))
    assert any(t.abs().sum() for name, t in expected.items() if "lora_B" in name)
    (adapter / "final").unlink()
    (adapter / f"checkpoint-{meta['max_steps']}").rename(tmp_path / "original")
    monkeypatch.setattr(run, "TRAIN_PAIRS", meta["n_train"])
    monkeypatch.setattr(run, "GRAD_ACCUM", 3)
    calls = []

    def command(job, script, *argv):
        calls.append(script)
        train.main(list(argv))

    monkeypatch.setattr(run, "run_command", command)
    for _ in range(2):
        assert run.train(tmp_path, {"args": args}) == adapter / "final"
    assert calls == ["train.py"]
    actual = load_file(str(weights))
    assert all(torch.equal(t, actual[k]) for k, t in expected.items())
    bad = Path(data) / "shard_01/info.json"
    bad.write_text(json.dumps(dict(json.loads(bad.read_text()), cfg=7.)))
    with pytest.raises(ValueError, match="expected CFG 1"):
        train.main(args)
