# PNAPO và FlowRatio trên cặp noise-tracked

## FLUX.1-dev trên một GPU

[Hướng dẫn cài đặt và chạy FLUX.1-dev](FLUX.md) dùng 15.000 prompt DiffusionDB có sẵn trong repo. Lệnh mặc định sinh mới 30.000 ảnh ở guidance 1, gán nhãn 15.000 cặp bằng HPSv2.1 và train hai LoRA PNAPO và FlowRatio v0.3.3 trong 2 epoch. Thêm `--stage all` để đánh giá cả ba mô hình trên 2.000 prompt OPDv1.

## FlowRatio v0.3.3 trên SD3-M

v0.3.3 dùng cả hai noise đã lưu của mỗi cặp ảnh. Mỗi noise được dùng làm điểm bắt đầu chung cho winner và loser, với hai timestep phân tầng. Loss khớp margin trung bình với chênh lệch reward HPSv2.1 đã hiệu chuẩn. Nhánh bảo vệ winner giới hạn norm gradient bổ sung ở 15% norm gradient matching.

Entrypoint của thí nghiệm 2 epoch là `run_sd3m_v032.py --method v033`. Runner dùng lại dataset và checkpoint đối chứng từ các lần chạy trước, sau đó đánh giá checkpoint cuối (bước 920) trên 2.000 prompt OPDv1. `PNAPO_DATA_ROOT` trỏ đến thư mục chứa `runs/` và cache mô hình. Dữ liệu, checkpoint và cache cần được chuẩn bị riêng.

~~~bash
python run_sd3m_v032.py --method v033 --cfg 1 --epochs 2 --runs /path/to/runs --prepare-only
PNAPO_DATA_ROOT=/path/to/experiment-root sbatch scripts/h100_v033.sbatch
~~~

Script Slurm dùng `.venv/bin/python` và cần cache SD3-M cùng các mô hình chấm điểm. Tùy cụm, chỉnh partition và tên GPU trong lệnh `sbatch`.

## Ghi chú về các phiên bản trước

Các mục dưới đây ghi lại workflow của repo nghiên cứu đầy đủ. Một số runner, script Slurm và tài liệu của các phiên bản trước chỉ có trong workspace gốc.

Codebase độc lập, bám sát PNAPO (Lu et al., ICML 2026): dữ liệu tự sinh có lưu prior noise `x_T`, loss interpolation
`x_t = (1-t) x_0 + t x_T`, dynamic β. FlowRatio v0.1 dùng **cùng dữ liệu, cùng pipeline**, chỉ khác ở margin và nhãn.
Cả hai phương pháp được **train trong cùng một run** (mỗi phương pháp một LoRA adapter), dùng chung batch, `t` và
forward của reference. Sau đó cả hai được đánh giá trên cùng prompt và noise ban đầu.
Toán và chi phí: xem `docs/PNAPO_v01_method.pdf`.

## Cài đặt
```bash
pip install -r requirements.txt
huggingface-cli login                                   # SD3.5 là gated repo
python tests/test_losses.py && python tests/test_noise_prompts.py
python tests/smoke_gen.py && python tests/smoke_train.py && python tests/smoke_eval.py   # CPU, ~3 phút
```

## Pilot SD3 Medium với 5.000 ảnh

```bash
python run_sd3m_pilot.py --dry-run --gpus 4
python run_sd3m_pilot.py --out runs/sd3m_pilot_5k
```

Chạy lệnh thứ hai trên máy có CUDA PyTorch, GPU hỗ trợ BF16 và đủ VRAM để nạp cả SD3 Medium cùng các text encoder. Nhiều GPU cần bản PyTorch có NCCL. Runner dùng tất cả GPU nhìn thấy qua `CUDA_VISIBLE_DEVICES` theo mặc định. Có thể giới hạn bằng `--gpus N`. Chấp nhận quyền truy cập [checkpoint SD3 Medium](https://huggingface.co/stabilityai/stable-diffusion-3-medium-diffusers) và đăng nhập bằng `hf auth login` trước khi chạy.

- **Prompt.** Chọn đúng 2.500 prompt DiffusionDB từ metadata. Lọc `prompt_nsfw < 0.1`, loại prompt trùng với HPDv2/OPDv1, dùng Jaccard và CLIP ViT-H ngưỡng 0.8. Pilot lấy pool 25.000, dùng spherical k-means 100 cụm với mục tiêu 25 prompt/cụm và dedup trong cụm. Phần chọn prompt là xấp xỉ của Phụ lục E.1. CLIP và phân cụm dùng một GPU. Metadata và danh sách prompt benchmark được đọc dưới dạng văn bản.
- **Sinh cặp.** SD3 Medium sinh 2 ảnh/prompt bằng Euler 28 bước, CFG 1, 512px. HPSv2.1 gán nhãn, mỗi cặp giữ latent, seed và prompt embeddings. Mặc định lưu đủ 5.000 PNG. Dùng `--previews-only` để giảm dung lượng chỉ lưu 8 cặp PNG đầu mỗi shard và giữ toàn bộ dữ liệu train. Các GPU chia shard theo prompt.
- **Train.** Mặc định chạy chung hai LoRA `pnapo` và `v01` trên cùng cặp, cùng initialization, cùng timestep và cùng reference. Pilot dùng 300 optimizer step, khoảng 16 cặp/update, learning rate `3e-5`, warmup 75 bước và ngưỡng β động `(150, 300)`. Dùng `--finetune full` để train lần lượt hai transformer với `lr=1e-6`. Dùng `--flowratio v01_dyn` để so riêng tác động của số hạng bậc hai.
- **Eval.** Base, PNAPO và FlowRatio dùng cùng 100 prompt HPDv2 và 100 prompt OPDv1, cùng seed, Euler 50 bước và CFG 1. Báo HPSv2.1 và PickScore, kèm win rate ghép cặp và bootstrap CI. Xem dòng `flowratio vs pnapo` trong `eval/cfg1_steps50_res512/summary.md` bên dưới thư mục run.

Có thể chạy từng bước bằng `--stage prompts`, `--stage pairs`, `--stage train` và `--stage eval`. Dùng `--stage fit` để chạy từ prompt đến hết train. Chạy lại lệnh sau khi bị ngắt để tiếp tục sinh cặp hoặc eval. Train đã hoàn tất được dùng lại. Train bị ngắt chạy lại từ bước 0 trong một thư mục attempt mới. Đổi cấu hình tạo dữ liệu hoặc train thì chọn `--out` mới. Đổi tập prompt eval thì chọn `--eval-subdir` mới. Log từng tiến trình nằm trong `logs/` của lượt chạy.

### Chạy trên cụm Slurm H100

Từ thư mục repo trên cụm, cài môi trường cho pilot bằng Python 3.10 trở lên.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cu124 torch==2.6.0 torchvision==0.21.0
.venv/bin/python -m pip install -r requirements-h100.txt
.venv/bin/python -B scripts/prepare_hpsv2_headless.py
.venv/bin/hf auth login
sbatch scripts/h100.sbatch --out runs/sd3m_pilot_5k
```

Job mặc định xin một H100 80 GB ở partition `main`. Xem trạng thái bằng `squeue --me` và log điều phối ở `slurm-pnapo-sd3m-<jobid>.log`. Các cụm dùng tên GPU hoặc partition khác có thể truyền `--gres` và `--partition` vào `sbatch`.

Khi thư mục chính đã có prompt, có thể chạy kiểm tra đầu cuối với 32 ảnh và HPSv2.1 trước. Đặt job đầy đủ phụ thuộc vào kết quả của job kiểm tra.

```bash
check=$(sbatch --parsable --time=00:25:00 scripts/h100.sbatch --out runs/sd3m_preflight \
  --prepared-from runs/sd3m_pilot_5k --images 32 --train-steps 3 --eval-per-set 2 --eval-scorers hpsv2)
sbatch --dependency="afterok:${check%%;*}" --kill-on-invalid-dep=yes scripts/h100.sbatch \
  --out runs/sd3m_pilot_5k --eval-scorers hpsv2
```

Nếu login node giới hạn tài nguyên cho cài đặt, `sbatch scripts/h100_setup.sbatch` cài cùng môi trường bằng một job CPU. Dùng `--out /đường/dẫn/dữ/liệu/runs/sd3m_pilot_5k` để lưu dữ liệu và checkpoint ra ổ riêng. Có thể truyền `--export=ALL,HF_HUB_CACHE=/đường/dẫn/dữ/liệu/huggingface/hub` vào `sbatch` để đặt cache model và metadata trên ổ đó. Token HF vẫn dùng cấu hình đăng nhập của tài khoản.

### Eval toàn bộ OPDv1 theo Table 2

Chuẩn bị cache của năm metric trước khi chạy trên GPU bằng `.venv/bin/python -m scripts.prepare_h100_metrics`. Dùng cùng `HF_HUB_CACHE` và `TORCH_HOME` cho bước tải và job eval. Lượt dưới đây sinh 5.000 ảnh train và eval toàn bộ 7.459 prompt OPDv1 với SD3-M, PNAPO, FlowRatio.

```bash
fit=$(sbatch --parsable --time=03:00:00 scripts/h100.sbatch --stage fit --out runs/sd3m_pilot_5k)
sbatch --dependency="afterok:${fit%%;*}" --kill-on-invalid-dep=yes --time=10:00:00 scripts/h100.sbatch \
  --stage eval --out runs/sd3m_pilot_5k --eval-sets opdv1 --eval-per-set 0 --eval-subdir eval_opdv1 \
  --eval-scorers pickscore,hpsv2,imagereward,aesthetic,clip
```

Báo cáo `eval_opdv1/cfg1_steps50_res512/summary.md` ghi median và WR của PNAPO trước phương pháp ở mỗi hàng. Phần so sánh trực tiếp FlowRatio với PNAPO có khoảng tin cậy bootstrap 95%.

## FlowRatio v0.2 trên SD3 Medium

`train.py` hỗ trợ margin với `lam` từ 0 đến 1, mục tiêu hữu hạn `delta_r / alpha`, hiệu chỉnh `alpha` theo pair-KL của tập train, và loss `logistic`, `sba` hoặc `sq`. `--n_t 2` lấy một timestep trong mỗi nửa khoảng huấn luyện. `agg=traj` gộp margin trước khi tính loss và `agg=per_t` tính loss ở từng timestep rồi lấy trung bình. `wt=1` hiệu chỉnh trọng số từ residual của reference. Xem `alpha`, `pair_kl` và `wt_table` trong `args.json`, cùng `lin`, `quad`, `target` và `fit` trong `log.jsonl`. `inspect_pairs.py` in bảng hiệu chỉnh KL từ dữ liệu thực.

Runner mới dùng bộ **5.000 ảnh, 2.500 cặp** đã sinh trên SD3 Medium. Bộ train của pilot có 2.461 cặp sau khi tách validation. Runner train riêng LoRA `fr:kl=0.35:loss=sq:agg=traj` với hai timestep, 16 cặp mỗi update, 600 bước và warmup 30. Đây là một cấu hình trong đề xuất Phase 1b. Có thể chọn `--checkpoint checkpoint-300` để so tại số bước tương ứng với LoRA PNAPO cũ. Lịch warmup và số timestep vẫn theo từng phương pháp.

Eval dùng đủ **7.459 prompt OPDv1** và cùng nhiễu cho SD3-M, PNAPO và FlowRatio v0.2. Runner dùng lại PNG của Base và PNAPO từ `eval_opdv1/cfg1_steps50_res512` của pilot. FlowRatio v0.2 sinh thêm 7.459 ảnh với cùng **512 × 512, CFG 1, Euler 50 bước, BF16 và độ dài T5 128**.

Profile `--linear-dpo-five` báo điểm trung bình của PickScore cosine, HPSv2.0 FP32, Aesthetic, CLIP ViT-H/14 và ImageReward, kèm số cặp thắng, WR và CI theo prompt. Markdown hiển thị PickScore ×100, còn `summary.json` lưu cosine gốc. ImageReward v1.0 dùng điểm chuẩn hóa có dấu. HPSv2.0 FP32 có khóa cache riêng `hpsv2_0_fp32` để cập nhật điểm trên PNG đã lưu. Runner dùng lại Aesthetic và ImageReward của Base và PNAPO từ cache gốc.

Validator của Linear-DPO sinh ảnh SD3-M ở **1024 × 1024, CFG 7, FP16, T5 256** và dùng tập prompt riêng, gồm HPDv2 400 prompt. `eval.py --linear-dpo-five` dùng các tham số sinh này theo mặc định, còn runner OPDv1 giữ thiết lập 512px/CFG 1 của cache. Đối chiếu điểm tuyệt đối với bài báo cần cùng tập prompt và cấu hình sinh. [Validator Linear-DPO](https://github.com/Whynot0101/Linear-DPO/blob/main/validation/validate.py) · [Linear-DPO, phụ lục D/F](https://arxiv.org/html/2605.21123v1#A6)

### Chuẩn bị trên H100

Chạy từ checkout mới với `.venv` H100 đã có. Lệnh dry-run kiểm tra bộ cặp và checkpoint nguồn, rồi in lệnh train và eval.

```bash
data=/mnt/data/dongnv/pnapo_sd3m_h100
source_run="$data/runs/sd3m_pilot_5k"
out="$data/runs/sd3m_flowratio_v02_opdv1"
.venv/bin/python run_sd3m_v02.py --source "$source_run" --out "$out" --dry-run
```

Train chạy độc lập với bước chuẩn bị scorer. `scripts/h100_v02.sbatch` dùng các đường dẫn trên theo mặc định và nhận `PNAPO_DATA_ROOT` để đổi thư mục gốc.

```bash
sbatch --time=06:00:00 scripts/h100_v02.sbatch --stage train
```

Chuẩn bị cache HPSv2.0 và CLIP ViT-H/14 trên máy có mạng. Với cache pilot đầy đủ, hai weight mới chiếm khoảng 6 GB.

```bash
export HF_HUB_CACHE="$data/huggingface/hub"
export HF_XET_CACHE="$data/huggingface/xet"
export TORCH_HOME="$data/torch"
HF_HUB_OFFLINE=0 .venv/bin/python -m scripts.prepare_h100_metrics --linear-dpo
.venv/bin/python -m scripts.prepare_h100_metrics --linear-dpo --local-files-only
```

Sau khi train hoàn tất, `--stage eval` dùng checkpoint FlowRatio đã chọn và cache ảnh Base/PNAPO. Xem `summary.md` và `summary.json` trong `$out/eval/final/cfg1_steps50_res512`. Runner tiếp tục dùng lại ảnh và điểm đã ghi nếu Slurm ngắt job.
Khi cập nhật scorer cho một lượt đã sinh ảnh đầy đủ, `eval.py --score-only` yêu cầu đủ PNG theo đúng protocol và chỉ tính điểm còn thiếu.

```bash
sbatch scripts/h100_v02.sbatch --stage eval
```

## FlowRatio v0.3 trên 5.000 ảnh

Preset `--methods v03 --n_t 2` dùng nhánh R1 trong đề xuất. Với mỗi cặp, nó chọn ngẫu nhiên một trong hai noise đã lưu làm điểm xuất phát chung. `tsw` cho phép chỉ dùng điểm chung khi `t >= tsw` và `start=fresh` dùng một noise mới chung. `tsw=1` giữ dây cung riêng ở mọi timestep. Khi bật `wt=1`, hai loại dây cung dùng nghịch đảo năng lượng residual riêng và chung một hệ số chuẩn hóa.

Runner v0.3 chọn λ = 0, pair-KL 0,35, loss bình phương trên margin trung bình của hai timestep và `amul=0.5`, tức đích lớn gấp đôi. Mỗi LoRA chạy 600 bước với warmup 30 và 16 cặp mỗi update. Nó dùng lại cặp gắn nhãn HPSv2.1 từ pilot SD3-M. `args.json` ghi `effective_alpha` và bảng trọng số, còn log ghi `shared_frac`, `cross_frac` và `val_acc_row`.

Eval lấy 7.459 prompt OPDv1 với 512 × 512, CFG 1, Euler 50 bước và seed 0. Runner ưu tiên ảnh Base và PNAPO từ cache v0.2 đã đối chiếu checkpoint, prompt và protocol. Các điểm có cùng scorer được dùng lại. Chỉ FlowRatio v0.3 sinh ảnh mới, rồi báo PickScore ×100, HPSv2.0 FP32, Aesthetic, CLIP ViT-H/14 và ImageReward có dấu.

```bash
.venv/bin/python run_sd3m_v03.py --source "$source_run" --out "$data/runs/sd3m_flowratio_v03_opdv1" --dry-run
fit=$(sbatch --parsable --time=05:00:00 scripts/h100_v03.sbatch --stage train)
sbatch --dependency="afterok:${fit%%;*}" --kill-on-invalid-dep=yes scripts/h100_v03.sbatch --stage eval
```

Để thử nhãn trộn, `rescore_pairs.py` chấm trực tiếp PNG winner/loser đã lưu. Truyền thư mục điểm vào `train.py` với `--reward_scores` và `--reward_mix hpsv2:1,pickscore:1,imagereward:1`. Độ trải được hiệu chuẩn theo RMS trên tập train. Khi nhãn trộn đổi dấu, trainer đổi vai cả latent ảnh và seed của cặp. Lượt R1 mặc định dùng HPSv2.1 đơn reward.

## FlowRatio v0.4 trên 15.000 cặp

`scripts/submit_h100_v04.sh` chạy trên H100 với môi trường `.venv` đã có. Thư mục mặc định là
`/mnt/data/dongnv/pnapo_sd3m_h100/runs/sd3m_flowratio_v04_opdv1_2k`. Pipeline lấy metadata DiffusionDB, loại các prompt trùng
với benchmark, rồi sinh 15.000 cặp bằng SD3-M Base ở 512 × 512, CFG 1, Euler 50 bước. `pairs/shard_*` lưu cả 30.000 PNG,
latent, seed và embedding. `dataset-complete.json` xác nhận đủ cặp để train và dùng lại sau này.

PNAPO và v0.4 dùng cùng tập 15.000 cặp và lịch 600 update, 32 cặp mỗi update, warmup 30, LoRA rank 32. PNAPO giữ nhãn HPSv2.1
và giảm beta theo lịch ở nửa sau (bước 300–600). `plan_mix.py` chọn reward mix và `amul` cho v0.4 từ cặp train và lượt v0.3
trên 5.459 prompt ngoài tập eval mới. Đây là hiệu chuẩn từ cấu hình CFG 1 trước đó. Lượt chính dùng timesteps đều có phân tầng.

Eval dùng một danh sách 2.000 prompt OPDv1 cố định và cùng nhiễu cho Base, PNAPO, v0.4 ở 512 × 512, CFG 7, Euler 50 bước,
BF16 và T5 128. `eval/prompt_selection.json` ghi chỉ số và hash của danh sách. Báo cáo `eval/cfg7_steps50_res512/summary.md`
gồm điểm trung vị, điểm trung bình và WR theo cặp, với HPSv2.1 ở bảng chính và HPSv2.0 FP32 bổ sung.

```bash
bash scripts/submit_h100_v04.sh
```

Các file `jobs/*.jobid` ghi ID Slurm của từng giai đoạn. Hai file `train/{pnapo,flowratio_v04}/complete.json` trỏ đến checkpoint cuối;
mỗi lượt cũng lưu checkpoint bước 150, 300 và 450.

## Một turn (prompt -> cặp -> train 2 phương pháp -> đánh giá)
```bash
bash scripts/sanity_g0.sh       # G0, 1 GPU ~20 phút: sinh 48 cặp, kiểm tra HPS parity, 20 bước train chung
bash scripts/pilot.sh           # 5k prompt, 28 bước sinh, 600 bước train: ~5-8 GPU-giờ H100 (ước lượng)
bash scripts/run_turn.sh        # bản PNAPO: 20k prompt, 50 bước, 2000 bước train: ~22-33 GPU-giờ (512px, ước lượng)
```
Sinh cặp và đánh giá có thể chạy tiếp với cùng cấu hình sau khi job bị preempt. Training khởi tạo từ bước 0. Eval lưu cache
theo prompt, protocol và phương pháp. Khi kiểm tra checkpoint khác, dùng tên phương pháp chưa dùng trong thư mục eval đó.

| Bước | Script | Ghi chú |
|---|---|---|
| Prompt | `prepare_prompts.py` | DiffusionDB, `prompt_nsfw < 0.1` (cột Detoxify có sẵn), dedup exact, loại mọi prompt đánh giá (HPDv2, OPDv1), CLIP ViT-H + k-means 100 cụm, chọn tham lam 200 prompt/cụm với Jaccard ≤ 0.8 và cosine ≤ 0.8 |
| Cặp | `gen_pairs.py` | guidance 1, Euler, K=2 ảnh/prompt, HPSv2.1; lưu **seed** thay cho `x_T`; text encoder chạy một lần rồi giải phóng |
| Kiểm tra | `inspect_pairs.py` | phân bố δr, f(δr) của PNAPO, τ và nhãn mềm của v0.1, kiểm tra seed tái tạo đúng noise |
| Train | `train.py --methods pnapo,v01` | chạy với `torchrun`; mỗi method có một adapter và một AdamW, all-reduce gradient thủ công |
| Đánh giá | `eval.py` | giao thức PNAPO (guidance 1, 50 bước); median, win rate so với base và giữa hai method, CI bootstrap theo prompt |

## Dữ liệu (một thư mục mỗi shard)
`x0_w.npy, x0_l.npy` (latent đã scale, fp16) · `seed_w.npy, seed_l.npy` (int64) · `noise_sum_*.npy` (để kiểm tra) ·
`prompt_embeds.npy, pooled.npy` (fp16, `max_sequence_length` 128, **dùng lại khi train**) · `rewards.npy, delta_r.npy` ·
`prompts.jsonl` · `info.json` (độ phân giải, số bước, `t_grid` của sampler, `noise_dtype`) · `progress.json` (resume).
`x_T` được định nghĩa là `torch.randn` của một CPU generator với seed đó, làm tròn về bf16. Đó đúng là tensor đưa vào
`pipe(latents=...)`. `PairDataset` tái tạo `x_T` và so `noise_sum` với lúc sinh; nếu lệch thì báo lỗi (khác phiên bản PyTorch).

## Hai phương pháp (cùng ký hiệu, trung bình theo chiều)
`g = vbar - v_ref`, `D = v_theta - v_ref`, `vbar = x_T - x_0`, với `x_t` nằm trên dây cung nối `x_0` và `x_T`.
* **PNAPO** (`pnapo`): `s = |D|^2 - 2<g, D>`, margin `-beta(dr,n)(s_w - s_l)`, loss `-log sigmoid(margin)`,
  `beta(dr,n) = beta (2 sigmoid(dr) - 1) g(n)`, với `g(n)` giảm theo cos từ 1 (n ≤ n1=1000) xuống 1/2 (n ≥ n2=2000).
* **FlowRatio v0.1** (`v01`): `M = 2 beta(<g,D>_w - <g,D>_l)` (margin của PNAPO bỏ phần `-beta(|D_w|^2 - |D_l|^2)`),
  nhãn mềm `p = sigmoid(dr / tau)` (τ tự chọn để median p = 0.8), loss `p l(M) + (1-p) l(-M)`.
* Ablation có sẵn: `pnapo_fixed` (β cố định), `v01_dyn` (margin v0.1 với β động của PNAPO, p = 1), `v01_r` (noise bridge
  `rho < 1`, noise làm mới dùng chung cho winner và loser), `dpo` (Diffusion/Flow-DPO: noise mới, rho = 0).
* Override theo method (mỗi cái một adapter): `--methods "pnapo,v01,pnapo:lr=1e-5,v01:lr=1e-5"`; khoá hợp lệ: `lr, beta, rho, tau`.

## Mặc định và chỗ khác PNAPO
| | PNAPO (SD3-M) | Codebase (mặc định) |
|---|---|---|
| Prompt | DiffusionDB, 20k, NSFW/Jaccard/CLIP dedup, KNN 100×200 | như vậy, chọn tham lam trong cụm trên pool 200k |
| Sinh | Euler, guidance 1, 50 bước, 2 ảnh/prompt, HPSv2.1 | như vậy; `--resolution 512` cho thử nghiệm (PNAPO không ghi rõ) |
| `t` | `t ~ U(0, T)` | `uniform` trên [1e-3, 1]; `--t_mode grid` dùng lưới của sampler |
| β | 5000 | 5000, quy ước trung bình theo chiều, margin `-β(s_w - s_l)` như Eq. (10) (code Diffusion-DPO có thêm hệ số 0.5) |
| δr trong f(δr) | không ghi đơn vị | HPSv2.1 × 100 (`--dr_scale 100`, cùng thang với bảng của PNAPO) |
| Fine-tune | full, lr 1e-6, warmup 500, batch 64, 8 GPU | LoRA r=32, lr 3e-5, warmup 500, batch 64; `--finetune full --lr 1e-6` để giống hệt (một method mỗi run) |

## Log cần xem (`log.jsonl`)
* Mỗi method: `loss`, `margin`, `acc`, `beta_eff` (PNAPO), `p` (v0.1), `dv_rms`, `s_w`, `s_l`, `free_term`, `grad_norm`.
* `val`: `val_acc_dpo` và `val_acc_adv` (độ chính xác của implicit reward trên cặp giữ ngoài, t ∈ {.1,...,.9}), `val_s_w`,
  `val_s_l`. Nếu `s_l` tăng nhanh hơn nhiều so với `-s_w` thì method đang "đẩy loser đi" (likelihood displacement); đây là
  phần mà v0.1 loại bỏ.

## Ghi chú
* Mã mới được kiểm tra trên CPU với SD3 tí hon ngẫu nhiên (pipeline thật của diffusers, LoRA, torchrun 2 tiến trình với gloo).
  Chưa chạy với SD3.5-M thật, nên G0 là bước bắt buộc.
* `hpsv2.score()` nạp lại toàn bộ checkpoint ở **mỗi lần gọi** (hpsv2 1.2.0). `pv01/rewards.py` nạp một lần rồi chấm theo
  batch; kiểm tra với `python -m pv01.rewards --parity img.png "prompt"`.
* LoRA được lưu không kèm alpha, nên giữ `lora_alpha == rank`.
