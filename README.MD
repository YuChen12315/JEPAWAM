# DECO: Decoupled Multimodal Diffusion Transformer for Bimanual Dexterous Manipulation with a Plugin Tactile Adapter
<p>
  <a href="https://arxiv.org/pdf/2602.05513">
    <img src="https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv">
  </a>
  <a href="https://baai-humanoid.github.io/DECO-webpage/">
    <img src="https://img.shields.io/badge/Project-Website-blue">
  </a>
  <a href="https://huggingface.co/datasets/BAAI-Humanoid/DECO-50">
    <img src="https://img.shields.io/badge/HuggingFace-Data-yellow?logo=huggingface">
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-Apache--2.0-green">
  </a>
</p>

# Quick start Example
## 1. Installation

Training and inference are tested on Linux with **Python 3.10**, **PyTorch 2.11.0**, and **CUDA 12.8** (`torch==2.11.0+cu128`, `torchvision==0.26.0+cu128`). This single CUDA 12.8 build covers RTX 4090 and RTX 5090. The NVIDIA driver must support CUDA 12.8 (driver >= 570).

```bash
conda create -n deco_wm python=3.10 -y
conda activate deco_wm
pip install -r requirements.txt
```

`requirements.txt` installs PyTorch from the CUDA 12.8 wheel index, then the libraries used by training, datasets, and the websocket policy server: NumPy, SciPy, pandas, einops, PyYAML, timm, Transformers (T5), sentencepiece, Hugging Face Hub, safetensors, OpenCV (headless), PyArrow, h5py, matplotlib, and websockets. Tactile VQ-VAE training also pulls in `accelerate`, `wandb`, and `imageio`.

Two stacks stay outside this file:

- **Tabero closed-loop eval** (Isaac Lab 2.3 / Isaac Sim 5.1) and the **LeRobot** dataset loader. Environment snapshots live in [`eval/tabero/envs/`](eval/tabero/envs/).
- **On-robot deployment** on H1-2. Follow [xr_teleoperate](https://github.com/unitreerobotics/xr_teleoperate) for `teleimager`, `logging_mp`, `sshkeyboard`, and the Dynamixel SDK. See [Deploy](#5-deploy).

`tools/robot_simulator` needs Playwright. Uncomment `playwright` in `requirements.txt`, then run `playwright install chromium`.

If OpenCV or offscreen rendering fails to import, install the system libraries:

```bash
sudo apt-get update && sudo apt-get install -y libgl1 libegl1 libglib2.0-0 ffmpeg
```

## 2. Prepare for Dataset
### Using the DECO-50 Dataset
- Download the dataset
```bash
hf download BAAI-Humanoid/DECO-50 --repo-type dataset --local-dir ./
```
- Batch unzip files

<details>
<summary><b>Click to expand full command for unzip</b></summary>

```bash
#!/usr/bin/env bash
set -euo pipefail

SRC_ROOT="./BAAI-Humanoid/DECO-50"
DST_ROOT="./BAAI-Humanoid/DECO-50-unpack"

PARALLEL_JOBS=8


mkdir -p "$DST_ROOT"

unpack_one() {
    tar_file="$1"
    rel="${tar_file#$SRC_ROOT/}"
    rel_dir="${rel%.tar.gz}"

    out_dir="$DST_ROOT/$rel_dir"

    if [[ -d "$out_dir" ]]; then
        echo "Skip existing $rel_dir"
        return
    fi

    mkdir -p "$(dirname "$out_dir")"
    echo "Unpacking $rel_dir"

    tar -xzf "$tar_file" -C "$(dirname "$out_dir")"
}

export -f unpack_one
export SRC_ROOT DST_ROOT

find "$SRC_ROOT" -type f -name "*.tar.gz" -print0 \
| xargs -0 -n 1 -P "$PARALLEL_JOBS" bash -c 'unpack_one "$@"' _

echo "All episodes unpacked."
```
</details>

- Merge the dataset
```bash
# This will combine all sub-tasks under a task into a single directory.
python utils/merge.py
```
- Computing dataset statistics
```bash
python utils/cal_mean_std.py --data-path ./Deco-50/task1_merged --save-path ./Deco-50/task1_statistics
```
- Transfer the computed statistics to the corresponding fields in [`config/`](https://github.com/1343744768/IL_training_codebase/blob/master/config/deco.yaml#L25).
- Alternatively, you may use the precomputed statistics provided with the DECO-50 dataset.
### Using Your Custom Dataset. 
- If tactile data is unavailable, please modify [`dataset.py`](https://github.com/1343744768/IL_training_codebase/blob/master/dataset.py#L98) by assigning dummy values to `tac1` and `tac2` before returning them. Additionally, set [`use_tactile`](https://github.com/1343744768/IL_training_codebase/blob/master/config/deco.yaml#L8) to `False`.
- Your own dataset should follow the structure below:
```
DECO Dataset/
├── episode_000000/
│   ├── colors/
│   │   ├── 000_color_0.jpg        # left cam
│   │   ├── 000_color_1.jpg        # right cam
│   │   └── ...
│   ├── tactiles/
│   │   ├── 000_left_ee_tactile.npy    # left tactile sensor
│   │   ├── 000_right_ee_tactile.npy   # right tactile sensor
│   │   └── ...
│   └── data.pkl
├── episode_000001/
└── ...
```
- `data.pkl` should contain the following keys:
```python
index: int,           # Index of the data sample
left_action: list,    # Left arm or hand action sequence
right_action: list,   # Right arm or hand action sequence
head_action: list,    # Active head action sequence
left_obs: list,       # Left arm or hand observation sequence
right_obs: list,      # Right arm or hand observation sequence
head_obs: list,       # Active head observation sequence
condition_indx: int,  # Index of the task condition
```

```
UniVTAC Dataset/
├── episode_000000/
│   ├── img1/
│   │   ├── frame_000000.png        # left cam
│   │   └── ...
│   ├── img2/ 
│   │   ├── frame_000000.png        # right cam
│   │   └── ...
│   ├── tac1/
│   │   ├── frame_000000.png        # left tac cam
│   │   └── ...
│   ├── tac2/ 
│   │   ├── frame_000000.png        # right tac cam
│   │   └── ...
│   └── eposide_info.pkl
├── episode_000001/
└── ...
```

## 3. Hyperparameters for models
- Configuration files for different models (e.g., ACT, DP, DECO) are provided in the [`config`](https://github.com/1343744768/IL_training_codebase/tree/master/config) directory.
- Below we describe the key configuration parameters for DECO.
<details>
<summary><b>Click to expand full YAML configuration for DECO</b></summary>

```yaml
model_name: deco              # Importlib module name for model definition
model:
  action_dim: 28              # Action dimension
  chunk_size: 32              # Temporal chunk size
  obs_state: True             # Whether to use proprioceptive observation states
  use_task_condition: False   # Whether to enable one-hot task conditioning
  num_tasks: 10               # Number of tasks for one-hot embedding
  use_tactile: False          # Whether to use tactile observations
  plugin: False               # Enable plugin tactile adapter for vision-based pretrained policy. If True, specify `pretrain_model_path`
  num_attn_blocks: 6          # Number of transformer attention blocks
  inf_step: 5                 # Number of flow-matching inference steps
  heads: 8                    # Number of attention heads
  dim: 512                    # Model hidden dimension
  rope_axes_dim: [256, 256]   # Rotary positional embedding dimensions for [height, width]
  img_pretrain: /root/.cache/torch/hub/checkpoints/resnet34-b627a593.pth  # ImageNet-pretrained backbone path
  freeze_backbone: False      # Whether to freeze the image encoder
  pretrain_model_path: False  # Path to vision-based pretrained policy
  adapter_model_path: False   # Path to plugin tactile adapter (for deployment)

data:
  chunk_size: 32              # Temporal chunk size
  tac_left_max: 3486.0        # Maximum value of left tactile sensor
  tac_right_max: 4050.0       # Maximum value of right tactile sensor
  norm_type: 'mean_std'       # Normalization type: mean_std or min_max
  observation_mean: [...]     # Observation mean (computed via utils/cal_mean_std.py)
  observation_std: [...]      # Observation standard deviation
  observation_min: [...]      # Observation minimum (for min-max normalization)
  observation_max: [...]      # Observation maximum (for min-max normalization)
  action_mean: [...]          # Action mean
  action_std: [...]           # Action standard deviation
  action_min: [...]           # Action minimum
  action_max: [...]           # Action maximum

img:
  img_size: [256, 256]        # [height, width]. Resize input images to this resolution
  img_mean: [0.485, 0.456, 0.406]  # ImageNet mean
  img_std: [0.229, 0.224, 0.225]   # ImageNet standard deviation
```
</details>

## 4. Training
- 独立节点训练前设置
```bash
unset RANK WORLD_SIZE LOCAL_RANK MASTER_ADDR MASTER_PORT
unset PET_NODE_RANK PET_WORLD_SIZE PET_MASTER_ADDR PET_MASTER_PORT
unset TORCHELASTIC_RUN_ID TORCHELASTIC_RESTART_COUNT
torchrun --nproc_per_node 8 --nnodes 1 --standalone train.py
```

- 多节点训练前设置
```bash
export GLOO_SOCKET_IFNAME=eth0
export NCCL_SOCKET_IFNAME=eth0
export NCCL_IB_HCA=mlx5_101,mlx5_102,mlx5_103,mlx5_104,mlx5_105,mlx5_106,mlx5_107,mlx5_108
ulimit -n 1048576  #增大可打开文件描述符
# node1
torchrun --nnodes 2 --node_rank 0 --nproc_per_node 8 --master_addr node1-ip --master_port 65535 train.py
# node2
torchrun --nnodes 2 --node_rank 1 --nproc_per_node 8 --master_addr node1-ip --master_port 65535 train.py
```

- **Multi-GPU training**
```bash
HF_ENDPOINT=https://hf-mirror.com
torchrun --nproc_per_node 8 \
  train.py \
  --distributed True \
  --amp True \
  --device_id '0,1,2,3,4,5,6,7' \
  --config ./config/deco.yaml \
  --lr 1e-4 \
  --lr_f 5e-6 \
  --batch_size 1024 \
  --num-workers 16 \
  --epochs 200 \
  --logs ./logs/deco_task1/ \
  --save_period 10
```
- ** FOR stage2
```bash
 HF_ENDPOINT=https://hf-mirror.com 
 torchrun --nproc_per_node 8 \
  train_stage2.py \
  --distributed False \
  --amp False \
  --device_id '0' \
  --config ./config/deco.yaml \
  --lr 1e-4 \
  --lr_f 5e-6 \
  --batch_size 128 \
  --num-workers 16 \
  --epochs 200 \
  --logs ./logs/deco_task1 \
  --save_period 10
```

- **Single-GPU training**
```bash

 HF_ENDPOINT=https://hf-mirror.com python train.py \
  --distributed False \
  --amp False \
  --device_id '0' \
  --config ./config/deco.yaml \
  --lr 1e-4 \
  --lr_f 5e-6 \
  --batch_size 128 \
  --num_workers 16 \
  --epochs 200 \
  --logs ./logs/deco_task1 \
  --save_period 20
```

- **Finetune training**
```bash

 HF_ENDPOINT=https://hf-mirror.com python train.py \
  --distributed False \
  --amp False \
  --device_id '0' \
  --config ./config/deco.yaml \
  --lr 1e-5 \
  --lr_f 1e-6 \
  --batch_size 128*8 \
  --num_workers 16 \
  --epochs 200 \
  --logs ./logs/deco_task1 \
  --save_period 20
```

## jepawm训练参数建议
预训练 (pretrain)	    后训练 (posttrain / target)
data_dir        .../pretrain          .../target
train_stage      pretrain              posttrain
ema_mode          follow                fixed
pretrain_model_path  —              预训练 best.pth
lr / lr_f       1e-4 / 1e-6         1e-5～5e-5 / 1e-6
epochs      50～100（全量 200 极重）       30～80
batch_size      256（8×A100）           128～256
lambda_jepa         0.2               0.05～0.1
freeze_backbone     true                true

常见做法：

训练：control_mode 仍当连续维一起学（和现在一样，flow / MSE 即可）。数据里本来就是 ±1，模型会学到往两端靠。
推理 / 进环境前：只对第 5 维做硬映射，例如：
action[..., 4] = 1.0 if action[..., 4] >= 0 else -1.0
# 可选：按 mode 清零另一半，更稳
if action[..., 4] > 0:   # base
    action[..., 5:12] = 0
else:                    # arm
    action[..., 0:4] = 0
这是 RoboCasa / GR00T 类评测里很常见的 action adapter，不是另写一套 policy，只是环境接口前加一层后处理。
# Citation
If you find this project useful for your research, please consider citing our paper:

```bibtex
@article{li2026deco,
  title={DECO: Decoupled Multimodal Diffusion Transformer for Bimanual Dexterous Manipulation with a Plugin Tactile Adapter},
  author={Xukun Li and Yu Sun and Lei Zhang and Bosheng Huang and Yibo Peng and Yuan Meng and Haojun Jiang and Shaoxuan Xie and Guacai Yao and Alois Knoll and Zhenshan Bing and Xinlong Wang and Zhenguo Sun},
  journal={arXiv preprint arXiv:2602.05513},
  year={2026}
}
```
# License
This project is released under the Apache 2.0 license.