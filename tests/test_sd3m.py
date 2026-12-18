"""Exercise the SD3-Medium v0.3.3 path with a real tiny transformer and deterministic fake text and rewards."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file

import eval as ev
import gen_pairs
import report_opdv1_ci as ci
import run_sd3m_v033 as run
import train
from pv01 import sd3
from pv01.rewards import FakeReward
from tiny import CFG, fake_encode, tiny_pipe


def test_fresh_sd3m_package(tmp_path, monkeypatch):
    """A clean checkout must plan the full SD3-M experiment without access to any previous runs."""
    monkeypatch.setattr(run, "check_assets", lambda *args, **kwargs: None)
    monkeypatch.setattr(sys, "argv", ["run_sd3m_v033.py", "--runs", str(tmp_path), "--prepare-only"])
    run.main()
    out = tmp_path / run.RUN
    config = json.loads((out / "plan.json").read_text())
    pairs = gen_pairs.parse(config["generate"])
    assert (pairs.n_prompts, pairs.k, pairs.offset, pairs.save_png_first) == (15000, 2, 0, 15000)
    assert (pairs.model, pairs.cfg, pairs.steps, pairs.resolution) == (sd3.MODEL, 1., 50, 512)
    assert config["train_pairs"] == 14718 and config["updates_per_epoch"] == 460
    for name, n_t in (("pnapo", 1), ("v033", 4)):
        args = train.parse(config["train"][name])
        assert args.data == str(out / "pairs/shard_00")
        assert (args.n_t, args.max_epochs, args.rank, args.beta) == (n_t, 2, 32, 5000)
        assert (args.lr, args.min_lr, args.warmup) == (3e-5, 5e-6, 50)
        assert (args.batch_pairs, args.grad_accum) == (2, 16)
    assert len(ev.load_eval_prompts(ev.parse(config["evaluate"]))) == 2000
    assert not (out / "pairs").exists()


def test_sd3m_h200_profile_changes_only_throughput(tmp_path):
    """The H200 plan may only differ from the H100 reference in batch sizes, never in training."""
    out = tmp_path / run.RUN
    out.mkdir()
    _, prompts, test = run.freeze_inputs(out)
    h100, h200 = (run.plan(out, prompts, test, name) for name in ("h100", "h200"))
    assert h200["train"] == h100["train"]
    assert {k: v for k, v in h200.items() if k not in ("generate", "evaluate")} == \
        {k: v for k, v in h100.items() if k not in ("generate", "evaluate")}
    fields = ("batch_images", "text_batch", "vae_batch")
    ref, fast = gen_pairs.parse(h100["generate"]), gen_pairs.parse(h200["generate"])
    assert [getattr(ref, f) for f in fields] == [16, 32, 16] and [getattr(fast, f) for f in fields] == [32, 64, 32]
    for name in vars(ref):
        if name not in fields:
            assert getattr(ref, name) == getattr(fast, name), name
    ref, fast = ev.parse(h100["evaluate"]), ev.parse(h200["evaluate"])
    assert (ref.batch, ref.score_batch, fast.batch, fast.score_batch) == (2, 8, 4, 16)
    for name in vars(ref):
        if name not in ("batch", "score_batch"):
            assert getattr(ref, name) == getattr(fast, name), name


def test_sd3m_profile_switch_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "check_assets", lambda *args, **kwargs: None)
    monkeypatch.setattr(sys, "argv", ["run_sd3m_v033.py", "--runs", str(tmp_path), "--prepare-only"])
    run.main()
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--profile", "h200"])
    with pytest.raises(ValueError, match="Resume with the profile"):
        run.main()


def test_sd3m_h200_profile_requires_large_gpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda i: SimpleNamespace(name="NVIDIA H100 80GB HBM3", total_memory=80 * 2**30))
    run.check_gpu("h100")
    with pytest.raises(RuntimeError, match="--profile h100"):
        run.check_gpu("h200")


def test_sd3m_pair_train_resume_and_eval(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    prompts = tmp_path / "train.txt"
    prompts.write_text("".join(f"A drawing of object {i}\n" for i in range(20)))
    common = ["--model", sd3.MODEL, "--revision", sd3.REVISION]
    args = gen_pairs.parse(common + ["--prompts", str(prompts), "--steps", "2", "--resolution", "64",
                                     "--out", str(tmp_path / "pairs"), "--batch_images", "4"])
    data = gen_pairs.run(args, pipe=tiny_pipe(), device="cpu", encode_fn=fake_encode,
                         scorers={"hpsv2": FakeReward()})
    assert gen_pairs.run(args, device="cpu") == data
    cfg = tmp_path / "tiny.json"
    cfg.write_text(json.dumps(CFG))
    paths = {}
    for method in ("pnapo", "v033"):
        out = tmp_path / "train" / method
        argv = common + ["--data", data, "--out", str(out), "--methods", method, "--transformer_config",
                         str(cfg), "--max_epochs", "2", "--batch_pairs", "1", "--grad_accum", "4",
                         "--rank", "4", "--lora_alpha", "4", "--lr", "1e-3", "--min_lr", "1e-4",
                         "--warmup", "1", "--save_each_epoch", "--resume", "--gradient_checkpointing",
                         "--beta", "50", "--n_t", "4" if method == "v033" else "1", "--t_mode", "uniform",
                         "--num_workers", "0", "--wt_pairs", "2", "--wt_bins", "2", "--val_pairs", "2",
                         "--val_every", "100", "--log_every", "1", "--val_permille", "150"]
        train.main(argv)
        link = out / method / "final"
        weights = link / "pytorch_lora_weights.safetensors"
        full = load_file(str(weights))
        assert any(w.count_nonzero() for k, w in full.items() if "lora_B" in k)
        link.resolve().rename(out / "uninterrupted")
        link.unlink()
        meta = json.loads((out / "args.json").read_text())
        monkeypatch.setattr(run, "TRAIN", meta["n_train"])
        monkeypatch.setattr(run, "END", meta["max_steps"])
        monkeypatch.setattr(run, "UPDATES", meta["hold_steps"])
        monkeypatch.setattr(run, "launch", lambda script, cmd: train.main(cmd))
        run.train_arm(tmp_path, method, argv)
        run.train_arm(tmp_path, method, argv)
        resumed = load_file(str(weights))
        assert full.keys() == resumed.keys() and all(torch.equal(full[k], resumed[k]) for k in full)
        paths[method] = str(link)
    test = tmp_path / "opdv1_2.txt"
    test.write_text("a cat\na dog\n")
    metrics = ",".join(ci.PAPER_METRICS)
    eval_args = ev.parse(common + ["--prompts", str(test), "--steps", "2", "--resolution", "64", "--batch", "2",
                                   "--methods", paths["v033"], "base", paths["pnapo"], "--names", "flowratio_v033",
                                   "base", "pnapo", "--scorers", metrics, "--table-metrics", metrics, "--strict",
                                   "--report-means", "--table-reference", "flowratio_v033", "--bootstrap", "10",
                                   "--out", str(tmp_path / "eval")])

    def encode(ps):
        pe, po = fake_encode(ps)
        return dict(prompt_embeds=pe, pooled_prompt_embeds=po)

    ev.generate_and_score(eval_args, pipe=tiny_pipe(), device="cpu", encode_fn=encode,
                          scorers=dict.fromkeys(ci.PAPER_METRICS, FakeReward()))
    ev.summarize(eval_args)
    root = Path(ev.proto_dir(eval_args))
    ci.run(root, repetitions=10)
    assert len({ev.image_path(root / name, 0, 0).read_bytes() for name in eval_args.names}) == 3
