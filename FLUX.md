# FLUX.1-dev · PNAPO and FlowRatio v0.3.3

Each fresh run generates **15,000 pairs (30,000 images)** with the base FLUX.1-dev model. Two LoRAs start independently from the same base weights and train on the same pairs. By default the run stops once both LoRAs have their end-of-epoch-2 checkpoint. Use `--stage all` to also run the OPDv1 evaluation.

The runner has two GPU profiles. Both use identical training hyperparameters.

| Profile | GPU | Slurm script | What changes |
|---|---|---|---|
| `h100` (default) | H100 80 GB | [h100_flux_v033.sbatch](scripts/h100_flux_v033.sbatch) | Reference settings of the original run |
| `h200` | H200 141 GB | [h200_flux_v033.sbatch](scripts/h200_flux_v033.sbatch) | Larger batches for pair generation, evaluation rendering and scoring |

## 1. Prepare a new machine

Target setup: Linux x86-64, Python 3.10, one NVIDIA GPU with BF16 support, and a driver compatible with PyTorch 2.6.0 + CUDA 12.4. The Slurm scripts request one GPU, 6–8 CPUs and 112–128 GB of RAM. Plan for about 120 GB of disk for the environment, caches, dataset, checkpoints and evaluation images; the exact size depends on PNG compression. Use persistent storage that is writable from both the login node and the GPU node.

Your Hugging Face account needs access to [FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev). Accept the license on the model page and log in with a read token. The script downloads only the Diffusers components it needs, pinned to revision `45d95c497444bbaebe766e1528792fc9158c0c3a`.

~~~bash
git clone https://github.com/namdeptraivcd/FlowRatio.git
cd FlowRatio
bash scripts/setup_flux.sh
source .venv/bin/activate
~~~

If you received an archive instead, extract it, `cd` into the folder that contains `run_flux_v033.py`, and run the same two commands. Pick the interpreter with `PYTHON=python3.10 bash scripts/setup_flux.sh`. H200 needs no extra packages: the CUDA 12.4 wheels support Hopper, so use a driver that supports CUDA 12.4.

Run every command below from the repo root. Put `WORK` on your data drive and export the same values in every new terminal. Log in after setting `HF_HOME` so the token and cache land in the right place.

~~~bash
export WORK="$HOME/floww-work"
export HF_HOME="$WORK/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export TORCH_HOME="$WORK/torch"
export RUNS="$WORK/experiment-01"
mkdir -p "$WORK" "$RUNS"
hf auth login
python run_flux_v033.py --runs "$RUNS" --stage train --profile h200 --download
python run_flux_v033.py --runs "$RUNS" --stage train --profile h200 --prepare-only
~~~

On an H100, use `--profile h100` or leave the flag out. `--download` fetches FLUX and HPSv2.1, then exits. `--prepare-only` checks the cache, the checksums, the train/test overlap and the update plan on CPU. Expected output: `15000 pairs, 14718 train, 282 held out, 3680 updates per arm, 2000 test prompts`. GPU processes read the cache in offline mode. If you want the evaluation, use `--stage all` for the download, the check and the run.

> **Choose the profile once per run.** The profile is part of the frozen `plan.json`. Resuming with a different profile stops with an error instead of mixing batch settings. To switch GPU type, start a new `RUNS` directory.

## 2. Train

**Directly on a GPU machine.** Select the card with `CUDA_VISIBLE_DEVICES` if the machine has several.

~~~bash
CUDA_VISIBLE_DEVICES=0 python -u run_flux_v033.py --runs "$RUNS" --stage train --profile h200
~~~

With `--profile h200` the runner checks the GPU memory before it starts. If the card has less than 120 GiB, it stops and tells you to use `--profile h100`.

**On a Slurm cluster.** Use this to run the whole pipeline as one job. Submit from the repo root, in a shell where the cache variables from step 1 are set. If the cluster needs a partition or GPU type, put those options before the script name.

~~~bash
sbatch scripts/h200_flux_v033.sbatch --runs "$RUNS" --stage train
~~~

The H200 script passes `--profile h200` for you. Example with a partition and a named GRES (use your cluster's names, e.g. from `sinfo -o "%P %G"`):

~~~bash
sbatch --partition=main --gres=gpu:nvidia_h200:1 scripts/h200_flux_v033.sbatch --runs "$RUNS" --stage train
~~~

For the H100 reference setup, submit `scripts/h100_flux_v033.sbatch` the same way (for example with `--gres=gpu:nvidia_h100_80gb_hbm3:1`). Pick one of these commands per run. The Slurm log is `slurm-flux-v033-h200-<job_id>.log` (or `slurm-flux-v033-15k-<job_id>.log` for H100). Both scripts ask for one GPU for up to 7 days.

| Mode | Stops after |
|---|---|
| `--stage pairs` | Generating, labeling and verifying all 15,000 pairs |
| `--stage train` (default) | The pairs, then PNAPO training, then FlowRatio v0.3.3 training |
| `--stage all` | Training plus evaluation of base FLUX, PNAPO and FlowRatio v0.3.3 |

### What the H200 profile changes

| Setting | `h100` | `h200` |
|---|---:|---:|
| Pair generation: images per sampling batch (`--batch_images`) | 8 | 16 |
| Pair generation: prompts per text-encoder batch (`--text_batch`) | 8 | 16 |
| Pair generation: latents per VAE decode (`--vae_batch`) | 4 | 8 |
| Evaluation: 1024 px images per sampling batch (`--batch`) | 2 | 4 |
| Evaluation: images per reward-model batch (`--score-batch`) | 8 | 16 |
| Training arguments, LR schedule, seeds, prompts, noise | same | same |

Every image still starts from the same per-image seed, so the noise, prompts, pair order and training plan are identical across profiles. BF16 kernels can round slightly differently at a different batch size, so the images and HPS labels are not guaranteed to be bit-identical to an H100 run. Treat an H200 run as a replicate, not as a byte-for-byte copy. The H200 batch sizes are conservative, but they have not yet been profiled on a real H200. If you hit an out-of-memory error, start a new `RUNS` directory with `--profile h100`.

## 3. Data and implementation

The repo contains [15,000 DiffusionDB prompts](assets/flux1dev/train_prompts.jsonl) with their IDs for the 100 clusters, [2,000 OPDv1 prompts](assets/flux1dev/opdv1_2000.txt) and the [selection indices](assets/flux1dev/prompt_selection.json). The line order is fixed, and the runner checks SHA-256 before use. These prompt files are all you need to rebuild the full training data on a new GPU.

1. [gen_pairs.py](gen_pairs.py) renders two images for prompt `i` (counting from 0) from the noise of seeds `2*i` and `2*i+1`. FLUX runs in BF16 at 512×512 with 50 Euler steps and 128 T5 tokens. `--cfg 1` passes `guidance_scale=1.0` to FLUX.1-dev. [pv01/flux.py](pv01/flux.py) uses the same value for the guidance embedding during training, packs 2×2 latent cells into tokens, and maps velocity predictions back onto the latent grid.
2. HPSv2.1 picks the higher-scoring image as the winner. Each pair stores PNGs, latents, seeds, a noise checksum, the embeddings, the scores and the reward gap. On a tie, the first image comes first and the gap is 0. [pv01/data.py](pv01/data.py) rebuilds the noise from the seeds and splits the data by CRC32 of the prompt index. Both methods train on exactly the same 14,718 pairs. Of the 282 held-out pairs, 32 are used for the final validation check.
3. [train.py](train.py) applies LoRA to the attention projections and disables the adapter to compute the reference prediction. PNAPO compares velocity errors on the chord between each image and its own prior noise. Its β depends on the HPS gap ×100 and on an update schedule with milestones at 1,840 and 3,680.
4. FlowRatio v0.3.3 uses each of the two prior noises in turn as a shared start for winner and loser, with two stratified timesteps per start. The loss matches the mean margin to a target calibrated from the reward gap, with `kl=0.35` and `amul=0.5`. [WinnerControl](pv01/v031.py) tracks the winner error against the base model over the batch. When the error grows and its EMA is positive, a guard branch adds a gradient whose norm is capped at 15% of the main gradient norm. The EMA decay is 0.9.

| Shared setting | Value |
|---|---|
| LoRA rank / alpha | 32 / 32 |
| Precision | BF16, LoRA parameters trained in FP32, gradient checkpointing |
| Optimizer | AdamW, β₁ 0.9, β₂ 0.999, weight decay 0, clip norm 1 |
| Loss β | 2,000 |
| LR schedule | Linear warmup for 500 steps, hold the peak until step 1,840, cosine decay to step 3,680 |
| Batch | 1 pair per microbatch, 8 accumulation steps; the last update of each epoch uses 6 pairs |
| Budget per LoRA | 2 epochs, 1,840 steps per epoch, seed 0 |

| Method | Peak LR | LR at end of epoch 2 |
|---|---:|---:|
| PNAPO | `1e-6` | `2e-7` |
| FlowRatio v0.3.3 | `2e-6` | `4e-7` |

The PNAPO peak LR, rank, β, warmup and guidance follow [PNAPO, Section 5](https://arxiv.org/html/2605.09433v1#S5) and [Appendix E.1](https://arxiv.org/html/2605.09433v1#A5.SS1). The FlowRatio LR is an experimental choice for FLUX. Report the LR of each method alongside the results.

If a `plan.json` was created with an older LR, replace `experiment-01` in step 1 with a new folder name such as `experiment-02`. The runner checks the saved plan so it never mixes checkpoints from two LR schedules.

## 4. Monitor, resume and collect checkpoints

~~~bash
export RUN="$RUNS/flux1dev_fresh_15k_v033_pnapo_cfg1_2ep"
cat "$RUN/plan.json"
cat "$RUN/pairs/shard_00/progress.json"
tail -n 3 "$RUN/train/pnapo/log.jsonl"
tail -n 3 "$RUN/train/v033/log.jsonl"
~~~

`text_done` counts encoded prompts and `done` counts written pairs. Each LoRA log appears when that training run starts. Before writing `pairs_verified.json`, the runner checks the PNG files, prompt order, array shapes, seeds, Euler schedule and HPS labels.

| Output | Path relative to `$RUN` |
|---|---|
| 30,000 images and training data | `pairs/shard_00/` |
| PNAPO | `train/pnapo/pnapo/final/pytorch_lora_weights.safetensors` |
| FlowRatio v0.3.3 | `train/v033/v033/final/pytorch_lora_weights.safetensors` |
| Training state and per-epoch LoRA | `train/<method>/<method>/checkpoint-1840/` and `checkpoint-3680/` |

`final` is a symlink to checkpoint 3,680. To move only the LoRA, copy the `.safetensors` file from the target checkpoint folder. Keep each file in its own folder because they share the same name.

**Start over** by picking a new `RUNS` directory, e.g. `export RUNS="$WORK/experiment-02"`, then rerun the command from step 2. The package's default run folder is separate from the partial H100 generation.

**Resume after an interruption** by rerunning exactly the same command with the same absolute path, environment, configuration and `--profile`. Pair generation continues after the last written batch. Training reloads the latest end-of-epoch checkpoint, including the LoRA, the optimizer, the RNG state and the FlowRatio EMA. If the job stopped before the first checkpoint, that training run restarts from step 0. The runner checks both checkpoints and the completion receipt before it skips a finished method.

## 5. Optional evaluation

Reuse the same `RUNS` to evaluate the two trained LoRAs. For a run from scratch, these commands prepare and run the full pipeline in one go.

~~~bash
python run_flux_v033.py --runs "$RUNS" --stage all --profile h200 --download
python run_flux_v033.py --runs "$RUNS" --stage all --profile h200 --prepare-only
sbatch scripts/h200_flux_v033.sbatch --runs "$RUNS" --stage all
~~~

On a direct GPU machine, replace the `sbatch` line with `python -u run_flux_v033.py --runs "$RUNS" --stage all --profile h200`. The three models render the same 2,000 prompts with the same seeds: 6,000 images at 1024×1024, BF16, 256 T5 tokens, guidance 1, 50 Euler steps. The five metrics are PickScore, HPSv2.1, ImageReward, Aesthetic and CLIP ViT-H/14.

The report is in `$RUN/eval_pnapo_opdv1_2k/cfg1_steps50_res1024/`. Read `summary.md` for mean, median and paired win rate (WR). WR in the main table counts FlowRatio wins against each opponent, with ties as half a win. `mean-ci.md` and `median-ci.md` give 95% confidence intervals from 10,000 prompt-level bootstrap resamples.
