"""End-to-end generation on CPU with a tiny random SD3 pipeline: seeds, resume, tracked-pair property, dataset.
   python tests/smoke_gen.py"""
import json
import os
import shutil
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(__file__))
import gen_pairs  # noqa: E402
from pv01.data import PairDataset  # noqa: E402
from pv01.noise import make_noise  # noqa: E402
from pv01.rewards import FakeReward  # noqa: E402
from tiny import fake_encode, tiny_pipe  # noqa: E402

WORK = os.path.join(tempfile.gettempdir(), "pv01_smoke")


def test_default_encoder_can_write_numpy():
    class TrainableEncoder:
        def __init__(self):
            self.weight = torch.nn.Parameter(torch.ones(1))

        def encode_prompt(self, **kwargs):
            value = self.weight * 2
            return value, None, value, None

    encode = gen_pairs.default_encode_fn(TrainableEncoder(), SimpleNamespace(max_sequence_length=10), "cpu")
    prompt_embeds, pooled = encode(["A test prompt"])
    assert prompt_embeds.numpy().item() == pooled.numpy().item() == 2


def generate(n_prompts=40, out=None, shards=2):
    os.makedirs(WORK, exist_ok=True)
    with open(f"{WORK}/prompts.txt", "w") as f:
        for i in range(n_prompts):
            f.write(f"prompt number {i} with a {['cat', 'dog', 'house', 'tree'][i % 4]} in the snow\n")
    out = out or f"{WORK}/pairs"
    for sh in range(shards):
        a = gen_pairs.parse(["--prompts", f"{WORK}/prompts.txt", "--n_prompts", str(n_prompts), "--k", "2",
                             "--steps", "4", "--resolution", "64", "--batch_images", "6", "--text_batch", "4",
                             "--vae_batch", "4", "--label_reward", "fake", "--save_png_first", "2",
                             "--shard", str(sh), "--num_shards", str(shards), "--out", out])
        gen_pairs.run(a, pipe=tiny_pipe(), encode_fn=fake_encode, scorers={"fake": FakeReward()}, device="cpu")
    return out, a


def main():
    test_default_encoder_can_write_numpy()
    shutil.rmtree(WORK, ignore_errors=True)
    out, a = generate(10, shards=2)
    d = f"{out}/shard_00"
    ref = {k: np.load(f"{d}/{k}.npy").copy() for k in ("x0_w", "x0_l", "seed_w", "seed_l", "delta_r")}
    assert (ref["delta_r"] >= 0).all() and json.load(open(f"{d}/progress.json"))["done"] == 5
    # A real interruption resumes at a batch boundary (three pairs per batch here).
    json.dump({"text_done": 5, "done": 3}, open(f"{d}/progress.json", "w"))
    np.load(f"{d}/x0_w.npy", mmap_mode="r+")[3:] = 0
    a.shard = 0
    a.steps = 7
    try:
        gen_pairs.run(a, pipe=tiny_pipe(), encode_fn=fake_encode, scorers={"fake": FakeReward()}, device="cpu")
    except ValueError as exc:
        assert "generation settings" in str(exc)
    else:
        raise AssertionError("changed sampling steps must invalidate resume")
    a.steps = 4
    gen_pairs.run(a, pipe=tiny_pipe(), encode_fn=fake_encode, scorers={"fake": FakeReward()}, device="cpu")
    for k, v in ref.items():
        assert np.array_equal(np.load(f"{d}/{k}.npy"), v), f"resume changed {k}"
    print("ok  resume reproduces the shard exactly")
    # tracked pair: x0_w is the ODE image of the noise regenerated from seed_w
    pipe = tiny_pipe()
    prompts = [json.loads(l)["prompt"] for l in open(f"{d}/prompts.jsonl")]
    pe, po = fake_encode(prompts[:3])
    info = json.load(open(f"{d}/info.json"))
    nd = getattr(torch, info["noise_dtype"])
    xT = torch.stack([make_noise(int(s), (16, 8, 8), nd) for s in ref["seed_w"][:3]])
    with torch.no_grad():
        x0 = pipe(prompt_embeds=pe, pooled_prompt_embeds=po, latents=xT, num_inference_steps=4, guidance_scale=1.0,
                  height=64, width=64, output_type="latent").images
    err = float((x0.float() - torch.from_numpy(ref["x0_w"][:3]).float()).abs().max())
    assert err < 2e-3, err                      # fp16 storage of x0
    print(f"ok  x0_w == ODE(make_noise(seed_w)) (max err {err:.1e}, fp16 storage)")
    info = json.load(open(f"{d}/info.json"))
    assert len(info["t_grid"]) == 4 and info["complete"] and info["reward_names"] == ["fake"]
    ds = PairDataset(f"{out}/shard_*", "train", val_permille=0, check_noise=10)
    it = ds[0]
    assert it["xT_w"].shape == (16, 8, 8) and it["prompt_embeds"].shape == (10, 32) and len(ds) == 10
    print("ok  dataset: 10 pairs, noise regenerated from seeds and verified")
    print("SMOKE GEN PASSED")


if __name__ == "__main__":
    main()
