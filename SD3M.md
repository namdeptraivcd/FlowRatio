# SD3-Medium · PNAPO and FlowRatio v0.3.3

Each fresh run generates **15,000 pairs (30,000 images)** with the base Stable Diffusion 3 Medium model (`stabilityai/stable-diffusion-3-medium-diffusers`, revision `ea42f8cef0f178587cf766dc8129abd379c90671`). Two LoRAs start independently from the same base weights and train on the same pairs. By default the run stops once both LoRAs have their end-of-epoch-2 checkpoint. Use `--stage all` to also run the OPDv1 evaluation.

The runner has two GPU profiles. Both use identical training hyperparameters.

| Profile | GPU | Slurm script | What changes |
|---|---|---|---|
| `h100` (default) | H100 80 GB | [h100_sd3m_v033.sbatch](scripts/h100_sd3m_v033.sbatch) | Reference settings |
| `h200` | H200 141 GB | [h200_sd3m_v033.sbatch](scripts/h200_sd3m_v033.sbatch) | Larger batches for pair generation, evaluation rendering and scoring |

## 1. Prepare a new machine

Use the same environment as [FLUX.md](FLUX.md) (`bash scripts/setup_flux.sh`). Your Hugging Face account needs access to [Stable Diffusion 3 Medium](https://huggingface.co/stabilityai/stable-diffusion-3-medium-diffusers).

~~~bash
export WORK="$HOME/floww-work"
export HF_HOME="$WORK/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export TORCH_HOME="$WORK/torch"
export RUNS="$WORK/sd3m-experiment-01"
mkdir -p "$WORK" "$RUNS"
hf auth login
python run_sd3m_v033.py --runs "$RUNS" --stage train --profile h200 --download
python run_sd3m_v033.py --runs "$RUNS" --stage train --profile h200 --prepare-only
~~~

Expected output: `15000 pairs, 14718 train, 282 held out, 920 updates per arm, 2000 test prompts`. Use `--stage all` for download, check and run if you also want the OPDv1 evaluation.

## 2. Train

**Directly on a GPU machine:**

~~~bash
CUDA_VISIBLE_DEVICES=0 python -u run_sd3m_v033.py --runs "$RUNS" --stage train --profile h200
~~~

**On a Slurm cluster:**

~~~bash
sbatch scripts/h200_sd3m_v033.sbatch --runs "$RUNS" --stage train
~~~

For an H100 80 GB card, use `scripts/h100_sd3m_v033.sbatch` (or `--profile h100`).

### What the H200 profile changes

| Setting | `h100` | `h200` |
|---|---:|---:|
| Pair generation: images per sampling batch (`--batch_images`) | 16 | 32 |
| Pair generation: prompts per text-encoder batch (`--text_batch`) | 32 | 64 |
| Pair generation: latents per VAE decode (`--vae_batch`) | 16 | 32 |
| Evaluation: 1024 px images per sampling batch (`--batch`) | 2 | 4 |
| Evaluation: images per reward-model batch (`--score-batch`) | 8 | 16 |
| Training arguments, LR schedule, seeds, prompts, noise | same | same |

## 3. Training and evaluation settings

Both arms train on the same 14,718 pairs (from the frozen 15,000 DiffusionDB prompts in `assets/flux1dev/`):

| Shared setting | Value |
|---|---|
| LoRA rank / alpha | 32 / 32 |
| Precision | BF16, LoRA parameters in FP32, gradient checkpointing |
| Optimizer | AdamW, β₁ 0.9, β₂ 0.999, weight decay 0, clip norm 1 |
| Loss β | 5,000 |
| LR schedule | Peak `3e-5`, cosine floor `5e-6`, linear warmup 50 steps, hold until step 460, cosine decay to step 920 |
| Batch | 2 pairs per microbatch, 16 accumulation steps (32 pairs per update) |
| Budget per LoRA | 2 epochs, 460 steps per epoch (920 total), seed 0 |
| FlowRatio v0.3.3 extras | `--n_t 4`, balanced shared tracked starts, `--winner_cap 0.15`, `--winner_decay 0.9` |

## 4. Monitor, resume and collect checkpoints

~~~bash
export RUN="$RUNS/sd3m_fresh_15k_v033_pnapo_cfg1_2ep"
cat "$RUN/plan.json"
cat "$RUN/pairs/shard_00/progress.json"
tail -n 3 "$RUN/train/pnapo/log.jsonl"
tail -n 3 "$RUN/train/v033/log.jsonl"
~~~

Checkpoints are written at `checkpoint-460` (epoch 1) and `checkpoint-920` (epoch 2, linked from `final`):
- `train/pnapo/pnapo/final/pytorch_lora_weights.safetensors`
- `train/v033/v033/final/pytorch_lora_weights.safetensors`

To evaluate on the 2,000 frozen OPDv1 prompts (1024×1024, BF16, 50 Euler steps, guidance 1, 256 T5 tokens, 5 metrics + 10,000 bootstrap CIs), run with `--stage all`. The report is written to `$RUN/eval_pnapo_opdv1_2k/cfg1_steps50_res1024/summary.md`.
