"""Exercise the FLUX path with a real tiny transformer and deterministic fake text and rewards."""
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
import run_flux_v033 as run
import train
from pv01 import flux, v031
from pv01.losses import shared_start_noises
from pv01.rewards import FakeReward
from tiny import fake_encode, tiny_pipe


CFG = dict(patch_size=1, in_channels=64, num_layers=1, num_single_layers=1,
           attention_head_dim=16, num_attention_heads=2, joint_attention_dim=32,
           pooled_projection_dim=16, guidance_embeds=True, axes_dims_rope=(4, 6, 6))


def test_fresh_package(tmp_path, monkeypatch):
    """A clean checkout must plan the full experiment without access to any previous runs."""
    monkeypatch.setattr(run, "check_assets", lambda *args, **kwargs: None)
    monkeypatch.setattr(sys, "argv", ["run_flux_v033.py", "--runs", str(tmp_path), "--prepare-only"])
    run.main()
    out = tmp_path / run.RUN
    config = json.loads((out / "plan.json").read_text())
    pairs = gen_pairs.parse(config["generate"])
    assert (pairs.n_prompts, pairs.k, pairs.offset, pairs.save_png_first) == (15000, 2, 0, 15000)
    assert (pairs.model, pairs.cfg, pairs.steps, pairs.resolution) == (flux.MODEL, 1., 50, 512)
    assert config["train_pairs"] == 14718 and config["updates_per_epoch"] == 1840
    for name, n_t, peak, floor in (("pnapo", 1, 1e-6, 2e-7), ("v033", 4, 2e-6, 4e-7)):
        args = train.parse(config["train"][name])
        assert args.data == str(out / "pairs/shard_00")
        assert (args.n_t, args.max_epochs, args.rank, args.beta) == (n_t, 2, 32, 2000)
        assert (args.lr, args.min_lr, args.warmup) == (peak, floor, 500)
    assert len(ev.load_eval_prompts(ev.parse(config["evaluate"]))) == 2000
    assert not (out / "pairs").exists()
    (out / "train_prompts.jsonl").write_text("wrong inputs")
    with pytest.raises(ValueError, match="Unexpected training file"):
        run.main()


def test_h200_profile_changes_only_throughput(tmp_path):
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
    assert [getattr(ref, f) for f in fields] == [8, 8, 4] and [getattr(fast, f) for f in fields] == [16, 16, 8]
    for name in vars(ref):
        if name not in fields:
            assert getattr(ref, name) == getattr(fast, name), name
    ref, fast = ev.parse(h100["evaluate"]), ev.parse(h200["evaluate"])
    assert (ref.batch, ref.score_batch, fast.batch, fast.score_batch) == (2, 8, 4, 16)
    for name in vars(ref):
        if name not in ("batch", "score_batch"):
            assert getattr(ref, name) == getattr(fast, name), name


def test_profile_switch_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "check_assets", lambda *args, **kwargs: None)
    monkeypatch.setattr(sys, "argv", ["run_flux_v033.py", "--runs", str(tmp_path), "--prepare-only"])
    run.main()
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--profile", "h200"])
    with pytest.raises(ValueError, match="Resume with the profile"):
        run.main()


def test_h200_profile_requires_large_gpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda i: SimpleNamespace(name="NVIDIA H100 80GB HBM3", total_memory=80 * 2**30))
    run.check_gpu("h100")
    with pytest.raises(RuntimeError, match="--profile h100"):
        run.check_gpu("h200")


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


def tiny_flux():
    from diffusers import FluxPipeline, FluxTransformer2DModel, FlowMatchEulerDiscreteScheduler
    vae = tiny_pipe().vae
    torch.manual_seed(1234)
    return FluxPipeline(transformer=FluxTransformer2DModel(**CFG), vae=vae,
                        scheduler=FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True),
                        text_encoder=None, tokenizer=None, text_encoder_2=None, tokenizer_2=None)


def test_flux_velocity_matches_euler():
    pipe = tiny_flux()
    pipe.set_progress_bar_config(disable=True)
    x = torch.randn(2, 16, 8, 8)
    pe, po = fake_encode(["a", "b"])
    with torch.no_grad():
        y = pipe(prompt_embeds=pe, pooled_prompt_embeds=po, latents=flux.pack(x),
                 num_inference_steps=1, guidance_scale=1., height=64, width=64, output_type="latent").images
        v = flux.velocity(pipe.transformer, x, torch.ones(2), pe, po, x.dtype)
    torch.testing.assert_close(flux.unpack(y, 8, 8), x - v)


def test_flux_bf16_pair_audit(tmp_path):
    prompts = ["A cat", "A dog"]
    path = tmp_path / "prompts.txt"
    path.write_text("\n".join(prompts))
    args = gen_pairs.parse(["--model", flux.MODEL, "--revision", flux.REVISION,
                            "--prompts", str(path), "--steps", "3", "--resolution", "64",
                            "--out", str(tmp_path / "pairs"), "--batch_images", "4"])
    pipe = tiny_flux().to(dtype=torch.bfloat16)
    gen_pairs.run(args, pipe=pipe, device="cpu", encode_fn=fake_encode, scorers={"hpsv2": FakeReward()})
    audit = run.check_shard(tmp_path, {"generation": vars(args)}, prompts, 0)
    assert audit["pairs"] == 2 and len(audit["t_grid"]) == 3


def test_flux_pair_train_resume_and_eval(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    prompts = tmp_path / "train.txt"
    prompts.write_text("".join(f"A drawing of object {i}\n" for i in range(20)))
    common = ["--model", flux.MODEL, "--revision", flux.REVISION]
    args = gen_pairs.parse(common + ["--prompts", str(prompts), "--steps", "2", "--resolution", "64",
                                     "--out", str(tmp_path / "pairs"), "--batch_images", "4"])
    data = gen_pairs.run(args, pipe=tiny_flux(), device="cpu", encode_fn=fake_encode,
                         scorers={"hpsv2": FakeReward()})
    assert gen_pairs.run(args, device="cpu") == data
    cfg = tmp_path / "tiny.json"
    cfg.write_text(json.dumps(CFG))
    paths = {}
    for method in ("pnapo", "v033"):
        out = tmp_path / "train" / method
        args = common + ["--data", data, "--out", str(out), "--methods", method, "--transformer_config",
                         str(cfg), "--max_epochs", "2", "--batch_pairs", "1", "--grad_accum", "4",
                         "--rank", "4", "--lora_alpha", "4", "--lr", "1e-3", "--min_lr", "1e-4",
                         "--warmup", "1", "--save_each_epoch", "--resume", "--gradient_checkpointing",
                         "--beta", "50", "--n_t", "4" if method == "v033" else "1", "--t_mode", "uniform",
                         "--num_workers", "0", "--wt_pairs", "2", "--wt_bins", "2", "--val_pairs", "2",
                         "--val_every", "100", "--log_every", "1", "--val_permille", "150"]
        train.main(args)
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
        monkeypatch.setattr(run, "launch", lambda script, argv: train.main(argv))
        run.train_arm(tmp_path, method, args)
        run.train_arm(tmp_path, method, args)
        resumed = load_file(str(weights))
        assert full.keys() == resumed.keys() and all(torch.equal(full[k], resumed[k]) for k in full)
        paths[method] = str(link)
    test = tmp_path / "opdv1_2.txt"
    test.write_text("a cat\na dog\n")
    metrics = ",".join(ci.PAPER_METRICS)
    args = ev.parse(common + ["--prompts", str(test), "--steps", "2", "--resolution", "64", "--batch", "2",
                              "--methods", paths["v033"], "base", paths["pnapo"], "--names", "flowratio_v033",
                              "base", "pnapo", "--scorers", metrics, "--table-metrics", metrics, "--strict",
                              "--report-means", "--table-reference", "flowratio_v033", "--bootstrap", "10",
                              "--out", str(tmp_path / "eval")])

    def encode(ps):
        pe, po = fake_encode(ps)
        return dict(prompt_embeds=pe, pooled_prompt_embeds=po)

    ev.generate_and_score(args, pipe=tiny_flux(), device="cpu", encode_fn=encode,
                          scorers=dict.fromkeys(ci.PAPER_METRICS, FakeReward()))
    ev.summarize(args)
    root = Path(ev.proto_dir(args))
    ci.run(root, repetitions=10)
    assert len({ev.image_path(root / name, 0, 0).read_bytes() for name in args.names}) == 3
