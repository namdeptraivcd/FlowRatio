"""CPU tests for one-pass CFG 1 training and the legacy CFG 7 protocol."""
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import pytest

import eval as ev
import run_sd3m_v032 as run
import train
from pv01.artifacts import checkpoint_identity, read_json, write_json


@pytest.mark.parametrize("guidance,epochs,end", [(1, 1, 460), (7, 1, 460), (1, 3, 1380)])
def test_recipe_and_recovery(tmp_path, monkeypatch, guidance, epochs, end):
    group = tmp_path / "train" / run.ARM
    group.mkdir(parents=True)
    args = run.training_args(tmp_path, group, guidance, epochs)
    a = train.parse(args)
    assert list(train.parse_methods(a.methods, a)) == ["v032"]
    assert (a.n_t, a.max_epochs, a.save_every, a.val_every, a.val_pairs) == (2, epochs, end, end, 32)
    assert a.require_cuda and a.resume and a.batch_pairs * a.grad_accum == 32
    assert a.save_each_epoch
    assert (a.lr, a.min_lr, a.warmup, a.hold_steps) == (2e-5, 4e-6, 30, 230)
    assert (a.winner_cap, a.winner_cfg, a.winner_huber) == (.20, guidance, 2.)
    if guidance == 1 and epochs == 1:
        assert args == run.training_args(tmp_path, group)
    if guidance == 1:
        assert "--null_condition" not in args and not a.null_condition
    calls = []
    attempt = group / "attempt_00"
    checkpoint = attempt / "v032" / f"checkpoint-{end}"

    def fake_command(job, script, *argv):
        calls.append(script)
        if script == "-m":
            assert argv[0] == "pv01.v032_condition" and Path(argv[2]) == tmp_path / "pairs"
            Path(argv[-1]).write_bytes(b"cached condition")
            return
        assert list(argv) == args
        epoch_dirs = [checkpoint.parent / f"checkpoint-{460 * epoch}" for epoch in range(1, epochs + 1)]
        for folder in (*epoch_dirs, checkpoint.parent / "final"):
            folder.mkdir(parents=True)
            (folder / "pytorch_lora_weights.safetensors").write_bytes(b"adapter")
        for folder in epoch_dirs:
            (folder / "training_state.pt").write_bytes(b"state")
        write_json(attempt / "args.json", dict(n_train=14718, max_epochs=epochs, max_steps=end))
        (attempt / "log.jsonl").write_text(json.dumps(dict(step=end, pairs_seen=14718 * epochs)) + "\n")

    monkeypatch.setattr(run, "run_command", fake_command)
    inputs = dict(args=args, dataset_sha256="frozen")
    for _ in range(2):
        assert run.train(tmp_path, inputs) == checkpoint.parent / "final"
    assert calls == (["train.py"] if guidance == 1 else ["-m", "train.py"])
    (checkpoint / "training_state.pt").unlink()
    with pytest.raises(ValueError, match="changed"):
        run.train(tmp_path, inputs)


@pytest.mark.parametrize("guidance,steps,precision,epochs,end,method",
                         [(1, 50, "bf16", 1, 460, "v032"), (7, 28, "fp16", 1, 460, "v032"),
                          (1, 50, "bf16", 3, 1380, "v032"), (1, 50, "bf16", 2, 920, "v033")])
def test_prepare_and_evaluate_only_one_arm(tmp_path, monkeypatch, guidance, steps, precision, epochs, end, method):
    """Exercise cache import, strict paired reporting, and the CPU-only exit on a tiny panel."""
    monkeypatch.setattr(run, "N_EVAL", 4)
    monkeypatch.setattr(run, "REPETITIONS", 200)
    source = tmp_path / "sd3m_flowratio_v04_opdv1_2k"
    previous = tmp_path / "sd3m_flowratio_v03_15k_3ep_opdv1_2k"
    old = tmp_path / "sd3m_flowratio_v031_15k_opdv1_2k"
    arm = f"flowratio_{method}"
    suffix = f"_{epochs}ep" if epochs > 1 else ""
    out = tmp_path / f"sd3m_{arm}_15k_cfg{guidance}_opdv1_2k{suffix}"
    test_dir = "eval_pnapo_opdv1_2k" if guidance == 1 else "eval_cfg7_opdv1_2k"
    (source / "train" / "pnapo").mkdir(parents=True)
    (source / "dataset-complete.json").write_bytes(b"{}")
    write_json(source / "train" / "pnapo" / "complete.json",
               dict(inputs=dict(dataset_sha256=sha256(b"{}").hexdigest())))
    pairs = []
    monkeypatch.setattr(run, "check_dataset", lambda p, expected_pairs: pairs.append((p, expected_pairs)))
    monkeypatch.setattr(run, "method_path", lambda a, name: name)
    monkeypatch.setattr(run, "v031_checkpoints", lambda a: {690: "v031_690", 1150: "v031_1150"})
    monkeypatch.setattr(run, "run_command", lambda *args: pytest.fail("unexpected training"))

    def prompts(a):
        a.out.mkdir(parents=True, exist_ok=True)
        path = a.out / "opdv1_4.txt"
        path.write_text("one\ntwo\nthree\nfour\n")
        return path, sha256(path.read_bytes()).hexdigest()

    monkeypatch.setattr(run, "evaluation_prompts", prompts)
    path, digest = prompts(SimpleNamespace(out=out / test_dir))
    config = run.sampling_config(digest, cfg=guidance, steps=steps, precision=precision,
                                 reference="flowratio_v031" if guidance == 1 else "pnapo")
    image = Image.new("RGB", (1024, 1024))

    def cache(cfg, values):
        root = Path(ev.proto_dir(cfg))
        root.mkdir(exist_ok=True)
        items = ev.load_eval_prompts(cfg)
        write_json(root / "prompts.json", items)
        write_json(root / "protocol.json", ev.protocol_identity(cfg, items))
        for name, spec in zip(cfg.names, cfg.methods):
            folder = root / name
            folder.mkdir()
            write_json(folder / "checkpoint.json", checkpoint_identity(spec))
            rows = {}
            for i, value in enumerate(values):
                image.save(ev.image_path(folder, i, 0))
                rows[i, 0] = {"i": i, "s": 0, "set": items[i][0], **dict.fromkeys(run.PAPER_METRICS, value)}
            ev.write_score_rows(folder / "scores.shard0.jsonl", rows)

    if guidance == 1:
        old.mkdir()
        write_json(old / "selection.json", dict(step=1150, identity=checkpoint_identity("v031_1150")))
        caches = [(old / test_dir, {**{n: n for n in run.NAMES}, "flowratio_v031": "v031_1150"})]
    else:
        caches = [(previous / "eval_sd3m_default_1ep_opdv1_2k", {n: n for n in (*run.NAMES, run.FIRST_EPOCH_NAME)}),
                  (old / test_dir, {n: n for n in ("v031_690", "v031_1150")})]
    for folder, methods in caches:
        folder.mkdir(parents=True)
        (folder / path.name).write_bytes(path.read_bytes())
        write_json(folder / "eval_config.json", config)
        cache(run.render_args(folder, path, methods, config, report=False), [0.] * 4)

    flags = [] if guidance == 1 else ["--cfg", "7"]
    if epochs > 1:
        flags.extend(["--epochs", str(epochs)])
    if method == "v033":
        flags.extend(["--method", method])
    run.main(["--runs", str(tmp_path), "--prepare-only", *flags])
    assert pairs == [(source, 15000)] and not (out / "complete.json").exists()
    assert (out / test_dir / "eval_config.json").exists()
    inputs, path, config, baselines = run.prepare(tmp_path, out, guidance, epochs, method)
    parsed = train.parse(inputs["args"])
    assert config["reference"] == arm and parsed.methods == method
    if method == "v033":
        assert (parsed.n_t, parsed.warmup, parsed.lr, parsed.min_lr) == (4, 50, 3e-5, 5e-6)
        assert parsed.val_every == end and parsed.save_each_epoch and parsed.resume
        assert not parsed.reward_mix and parsed.winner_cap == .15 and parsed.winner_decay == .9
    else:
        assert parsed.winner_cfg == guidance
    assert baselines == {k: v for _, methods in caches for k, v in methods.items()}

    def render(cfg):
        assert cfg.names == [arm] and cfg.seeds == [0]
        assert cfg.strict and cfg.require_cuda and (cfg.cfg, cfg.steps, cfg.precision) == (guidance, steps, precision)
        assert cfg.resolution == 1024 and cfg.max_sequence_length == 256
        cache(cfg, [1., 1., 0., -1.])

    monkeypatch.setattr(ev, "generate_and_score", render)
    run.evaluate(out, "new_adapter", path, config, baselines, epochs)
    result = read_json(out / "complete.json")
    assert (result["step"], result["epochs"]) == (end, epochs)
    assert result["average_wr"] == result["minimum_wr"] == .625
    assert result["all_above_50"] and not result["all_lower_bounds_above_50"]
    for metric in result["wr_vs_pnapo"].values():
        assert metric["wr"] == .625 and len(metric["family_ci95"]) == 2
    for key in ("comparison", "summary", "mean_ci", "median_ci"):
        assert Path(result[key]).is_file()
    report = Path(result["comparison"]).read_text(encoding="utf-8")
    if method == "v033":
        assert result["goal_met"] and len(result["metrics_above_60"]) == 5
        assert result["average_wr_vs_v03"] == .625
        assert "FlowRatio v0.3.3 vs FlowRatio v0.3 (3 epochs)" in report
        assert not (out / "selection.json").exists() and not list(out.glob("dev*"))
    assert f"Fixed update {end}" in report
    assert f"CFG {guidance}, Euler {steps} steps" in report and precision.upper() in report
    write_json(old / test_dir / "eval_config.json", {**config, "steps": steps + 1})
    with pytest.raises(ValueError, match=f"CFG {guidance}"):
        run.prepare(tmp_path, out, guidance, epochs, method)
    if guidance == 1:
        write_json(old / "selection.json", dict(step=690, identity=checkpoint_identity("v031_690")))
        with pytest.raises(ValueError, match="1150"):
            run.prepare(tmp_path, out, guidance, epochs, method)
