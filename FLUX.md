# FLUX.1-dev · PNAPO và FlowRatio v0.3.3

Mỗi lượt chạy mới sinh **15.000 cặp, tương đương 30.000 ảnh** từ FLUX.1-dev gốc. Hai LoRA bắt đầu độc lập từ cùng trọng số gốc và học trên cùng bộ cặp. Chế độ mặc định dừng khi cả hai LoRA đã có checkpoint cuối epoch 2. Chọn `--stage all` để chạy thêm đánh giá OPDv1.

## 1. Chuẩn bị máy mới

Cấu hình mục tiêu là Linux x86-64, Python 3.10, một GPU NVIDIA hỗ trợ BF16, driver tương thích với PyTorch 2.6.0 CUDA 12.4. Cấu hình Slurm dành cho GPU 80 GB, 6 CPU và 112 GB RAM. Dự trù khoảng 120 GB ổ đĩa cho môi trường, cache, dataset, checkpoint và ảnh đánh giá. Dung lượng thực tế phụ thuộc độ nén PNG. Chọn ổ đĩa lưu lâu dài có quyền ghi từ cả máy đăng nhập lẫn máy GPU.

Tài khoản Hugging Face cần quyền tải [FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev). Chấp nhận điều khoản trên trang mô hình và đăng nhập bằng token có quyền đọc. Script chỉ tải các thành phần Diffusers cần dùng tại revision `45d95c497444bbaebe766e1528792fc9158c0c3a`.

~~~bash
git clone https://github.com/t1winter/floww.git
cd floww
bash scripts/setup_flux.sh
source .venv/bin/activate
~~~

Nếu dùng bản nén, giải nén rồi vào thư mục chứa `run_flux_v033.py` và chạy hai lệnh cài đặt, kích hoạt môi trường như trên. Có thể chọn trình thông dịch bằng `PYTHON=python3.10 bash scripts/setup_flux.sh`.

Chạy các lệnh sau từ thư mục gốc repo. Đặt `WORK` trên ổ lưu dữ liệu của bạn. Giữ cùng các giá trị này khi mở terminal mới. Đăng nhập sau khi đặt `HF_HOME` để dùng đúng cache.

~~~bash
export WORK="$HOME/floww-work"
export HF_HOME="$WORK/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export TORCH_HOME="$WORK/torch"
export RUNS="$WORK/experiment-01"
mkdir -p "$WORK" "$RUNS"
hf auth login
python run_flux_v033.py --runs "$RUNS" --stage train --download
python run_flux_v033.py --runs "$RUNS" --stage train --prepare-only
~~~

`--download` tải FLUX và HPSv2.1 rồi thoát. `--prepare-only` kiểm tra cache, checksum, giao giữa tập train và test, cùng kế hoạch cập nhật trên CPU. Kết quả dự kiến là `15000 pairs, 14718 train, 282 held out, 3680 updates per arm, 2000 test prompts`. Các tiến trình GPU dùng cache ở chế độ offline. Nếu cần eval, dùng `--stage all` ở cả bước tải, kiểm tra và chạy.

## 2. Chạy training

**Máy GPU trực tiếp**. Chọn GPU bằng `CUDA_VISIBLE_DEVICES` nếu máy có nhiều card.

~~~bash
CUDA_VISIBLE_DEVICES=0 python -u run_flux_v033.py --runs "$RUNS" --stage train
~~~

**Cụm Slurm**. Chọn cách này khi cần đưa toàn bộ lượt chạy vào một job. Submit từ thư mục repo, trong shell đã đặt biến cache ở bước 1. Nếu cụm yêu cầu chỉ định partition hay loại GPU, thêm các tham số của cụm trước tên script.

~~~bash
sbatch scripts/h100_flux_v033.sbatch --runs "$RUNS" --stage train
~~~

Ví dụ trên cụm H100 dùng partition `main` và tên GRES như máy gốc

~~~bash
sbatch --partition=main --gres=gpu:nvidia_h100_80gb_hbm3:1 scripts/h100_flux_v033.sbatch --runs "$RUNS" --stage train
~~~

Chọn một trong các lệnh trên cho mỗi lượt chạy. Log Slurm nằm ở `slurm-flux-v033-15k-<job_id>.log`. Script yêu cầu một GPU trong tối đa 7 ngày.

| Chế độ | Điểm dừng |
|---|---|
| `--stage pairs` | Sinh ảnh, gán nhãn và kiểm tra đủ 15.000 cặp |
| `--stage train` (mặc định) | Hoàn thành bộ cặp, train PNAPO rồi train FlowRatio v0.3.3 |
| `--stage all` | Hoàn thành train và đánh giá FLUX gốc, PNAPO, FlowRatio v0.3.3 |

## 3. Dữ liệu và cách triển khai

Repo chứa [15.000 prompt DiffusionDB](assets/flux1dev/train_prompts.jsonl) kèm ID của 100 cụm, [2.000 prompt OPDv1](assets/flux1dev/opdv1_2000.txt) và [chỉ số chọn mẫu](assets/flux1dev/prompt_selection.json). Các dòng có thứ tự cố định. Runner kiểm tra SHA-256 trước khi dùng. Chỉ cần bộ prompt này để tạo toàn bộ dữ liệu train trên GPU mới.

1. [gen_pairs.py](gen_pairs.py) sinh hai ảnh cho prompt thứ `i`, đếm từ 0, bằng noise từ seed `2*i` và `2*i+1`. FLUX chạy BF16, 512×512, Euler 50 bước, T5 128 token, 8 ảnh mỗi batch. Tham số `--cfg 1` truyền `guidance_scale=1.0` cho FLUX.1-dev. [pv01/flux.py](pv01/flux.py) dùng cùng giá trị cho guidance embedding lúc train, đóng gói các ô latent 2×2 thành token, rồi chuyển dự đoán vận tốc về lưới latent.
2. HPSv2.1 chọn ảnh có điểm cao hơn làm winner. Mỗi cặp lưu PNG, latent, seed, tổng kiểm tra noise, embedding, điểm và chênh lệch reward. Trường hợp bằng điểm, ảnh thứ nhất được xếp trước và chênh lệch bằng 0. [pv01/data.py](pv01/data.py) tái tạo noise từ seed và chia tập theo CRC32 của chỉ số prompt. Cả hai phương pháp dùng đúng 14.718 cặp train. Trong 282 cặp giữ lại, 32 cặp được dùng để kiểm tra ở bước cuối.
3. [train.py](train.py) dùng LoRA cho các phép chiếu attention và tắt adapter khi tính dự đoán tham chiếu. PNAPO so sánh sai số vận tốc trên đường nối từng ảnh với noise gốc của nó. Hệ số β phụ thuộc vào chênh lệch HPS nhân 100 và lịch cập nhật với hai mốc 1.840 và 3.680.
4. FlowRatio v0.3.3 lần lượt dùng cả hai noise gốc làm điểm xuất phát chung cho winner và loser. Mỗi điểm xuất phát có hai timestep phân tầng. Loss khớp margin trung bình với mục tiêu đã hiệu chuẩn từ chênh lệch reward, dùng `kl=0.35` và `amul=0.5`. [WinnerControl](pv01/v031.py) theo dõi sai số winner so với mô hình gốc trên cả batch. Khi sai số tăng và EMA dương, nhánh bảo vệ bổ sung gradient với norm tối đa bằng 15% norm gradient chính. EMA dùng hệ số 0,9.

| Thiết lập chung | Giá trị |
|---|---|
| LoRA rank / alpha | 32 / 32 |
| Precision | BF16, tham số LoRA train ở FP32, gradient checkpointing |
| Optimizer | AdamW, β₁ 0,9, β₂ 0,999, weight decay 0, clip norm 1 |
| β của loss | 2.000 |
| Lịch learning rate | Warmup tuyến tính trong 500 bước, giữ mức đỉnh đến bước 1.840, giảm theo cosine đến bước 3.680 |
| Batch | 1 cặp mỗi microbatch, tích lũy 8 lần, lần cập nhật cuối mỗi epoch dùng 6 cặp |
| Ngân sách mỗi LoRA | 2 epoch, 1.840 bước mỗi epoch, seed 0 |

| Phương pháp | LR đỉnh | LR cuối epoch 2 |
|---|---:|---:|
| PNAPO | `1e-6` | `2e-7` |
| FlowRatio v0.3.3 | `2e-6` | `4e-7` |

LR đỉnh của PNAPO, rank, β, warmup và guidance tham khảo [PNAPO, mục 5](https://arxiv.org/html/2605.09433v1#S5) và [phụ lục E.1](https://arxiv.org/html/2605.09433v1#A5.SS1). LR của FlowRatio là lựa chọn thử nghiệm trên FLUX. Khi báo cáo kết quả, ghi rõ LR của mỗi phương pháp.

Nếu đã tạo `plan.json` với LR cũ, hãy thay `experiment-01` ở bước 1 bằng tên thư mục mới, ví dụ `experiment-02`. Runner kiểm tra kế hoạch đã lưu để tránh ghép checkpoint từ hai lịch LR khác nhau.

## 4. Theo dõi, tiếp tục và lấy checkpoint

~~~bash
export RUN="$RUNS/flux1dev_fresh_15k_v033_pnapo_cfg1_2ep"
cat "$RUN/plan.json"
cat "$RUN/pairs/shard_00/progress.json"
tail -n 3 "$RUN/train/pnapo/log.jsonl"
tail -n 3 "$RUN/train/v033/log.jsonl"
~~~

`text_done` là số prompt đã mã hóa, `done` là số cặp đã ghi. Log từng LoRA xuất hiện khi lượt train đó bắt đầu. Runner kiểm tra file PNG, thứ tự prompt, kích thước mảng, seed, lịch Euler và nhãn HPS trước khi tạo `pairs_verified.json`.

| Kết quả | Đường dẫn tương đối trong `$RUN` |
|---|---|
| 30.000 ảnh và dữ liệu train | `pairs/shard_00/` |
| PNAPO | `train/pnapo/pnapo/final/pytorch_lora_weights.safetensors` |
| FlowRatio v0.3.3 | `train/v033/v033/final/pytorch_lora_weights.safetensors` |
| Trạng thái train và LoRA từng epoch | `train/<method>/<method>/checkpoint-1840/` và `checkpoint-3680/` |

`final` là symlink tới checkpoint 3.680. Khi chuyển riêng LoRA, chép file `.safetensors` từ thư mục checkpoint đích. Giữ mỗi file trong một thư mục riêng vì chúng trùng tên.

**Chạy lại từ đầu** bằng cách chọn thư mục `RUNS` mới, ví dụ `export RUNS="$WORK/experiment-02"`, sau đó chạy lại lệnh ở bước 2. Tên thư mục mặc định của package tách riêng với lần sinh dở trên H100.

**Tiếp tục sau gián đoạn** bằng cách chạy lại đúng lệnh với cùng đường dẫn tuyệt đối, môi trường và cấu hình. Phần sinh ảnh tiếp tục sau batch đã ghi. Phần train đọc checkpoint cuối epoch gần nhất, gồm LoRA, optimizer, trạng thái RNG và EMA của FlowRatio. Nếu gián đoạn trước checkpoint đầu, lượt train tương ứng bắt đầu lại từ bước 0. Runner kiểm tra hai checkpoint và trạng thái hoàn tất trước khi bỏ qua một phương pháp đã train xong.

## 5. Đánh giá tùy chọn

Dùng lại cùng `RUNS` để đánh giá hai LoRA đã train. Nếu chạy từ đầu, các lệnh sau chuẩn bị và chạy toàn bộ pipeline trong một lượt.

~~~bash
python run_flux_v033.py --runs "$RUNS" --stage all --download
python run_flux_v033.py --runs "$RUNS" --stage all --prepare-only
sbatch scripts/h100_flux_v033.sbatch --runs "$RUNS" --stage all
~~~

Trên máy GPU trực tiếp, thay lệnh `sbatch` bằng `python -u run_flux_v033.py --runs "$RUNS" --stage all`. Ba mô hình sinh cùng 2.000 prompt và seed, tổng 6.000 ảnh 1024×1024, BF16, T5 256, guidance 1, Euler 50 bước. Năm metric gồm PickScore, HPSv2.1, ImageReward, Aesthetic và CLIP ViT-H/14.

Báo cáo nằm trong `$RUN/eval_pnapo_opdv1_2k/cfg1_steps50_res1024/`. Đọc `summary.md` để xem mean, median và WR ghép cặp. WR trong bảng chính tính theo chiều FlowRatio thắng từng đối thủ, hòa tính nửa điểm. Các file `mean-ci.md` và `median-ci.md` chứa khoảng tin cậy 95% với 10.000 lượt bootstrap theo prompt.
