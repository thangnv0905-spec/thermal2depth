> README gốc bằng tiếng Anh: phần của nhóm tác giả bài báo, cộng ghi chú về các công cụ chạy trên dataset. Giới thiệu đồ án: [`README.md`](README.md).

# RBs-thermal2depth

Thermal Image Refinement and Depth Estimation using Recurrent Networks for Monocular ORB-SLAM3

This repository contains the monocular thermal-to-depth component of our ICRA 2026 paper:

Thermal Image Refinement with Depth Estimation using Recurrent Networks for Monocular ORB-SLAM3

The goal is to estimate dense metric depth from monocular thermal image sequences using recurrent neural networks and to improve thermal-only ORB-SLAM3 through refined thermal frames and depth priors.

<table align="center">
  <tr>
    <td align="center">
      <b>Results for Vivid++</b><br>
      <img src="vivid_gif_low.gif" height="250">
    </td>
    <td align="center">
      <b>Results for our dataset</b><br>
      <img src="rat_gif.gif" height="340">
    </td>
  </tr>
</table>

## Dataset

The training and evaluation dataset used in this work is publicly available on Kaggle:

https://www.kaggle.com/datasets/bab5526b08d7023b20b28947c31b9e8f9f71d9ec6fc6aa55debcce221a08c305

You can download the dataset from Kaggle.
## Overview

Monocular thermal SLAM is challenging due to low texture, AGC-related intensity changes, and temporal instability. This repository implements a pipeline consisting of:

- Thermal image refinement network (T-RefNet)
- Recurrent depth estimation network (RB-based)
- Integration into monocular ORB-SLAM3

The system operates on sequential thermal frames and enforces temporal consistency through recurrent blocks such as ConvGRU.

---

## Thermal Camera

For FLIR Boson+ thermal camera integration, driver setup, streaming, and raw data acquisition, please refer to:

https://github.com/hurkansah/flir_boson

This repository focuses only on refinement and depth estimation. Camera interfacing and acquisition are handled separately in the FLIR Boson+ repository.

---

## Method

At each timestep:

- raw thermal frame is refined using the T-RefNet
- features are encoded using a lightweight backbone
- recurrent block (e.g., ConvGRU) propagates temporal information
- decoder predicts dense depth
- training is performed with a composite loss including scale-invariant and structural constraints

The refined thermal image is also converted into a stable 8-bit representation suitable for ORB feature extraction.

---

## Data Format

The dataset follows a VIVID++-like structure.

You can directly use the thermal-to-depth pairs for supervised training.

Some sequences additionally contain VICON ground truth pose data, which can be used for evaluation or SLAM benchmarking.

## Environment

This repository has been tested on:

- Ubuntu 20.04
- Python 3.9

## Usage

### Training and Testing

Before running the training or testing scripts, you must update the dataset root directory inside `train.sh` and `test.sh`.

Edit the following section:

```bash
# Dataset root directory
#ROOT_DEFAULT="${HOME}/thermaldepth_ws/src/vivid_dataset/train"
ROOT_DEFAULT="${HOME}/thermaldepth_ws/src/dataset/train"
#ROOT_DEFAULT="${HOME}/thermaldepth_ws/src/MS2-MultiSpectralStereoDataset/MS2dataset/train"

---

## Quick start: depth images from the dataset (Windows or Linux)

```bash
python -m venv .venv && . .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements-inference.txt
export T2D_DATA=/path/to/thermal-to-depth-image-dataset/versions/2/dataset/train   # or pass --root

python predict_dataset.py --split test --stride 20     # test sequences
python predict_dataset.py --split all  --stride 20 --save_refined   # every sequence, + T-RefNet output
python eval_weak.py --ckpt ema=checkpoints/eff_liq_rat_64/best_model_ema.pt   # metrics on the weak sequences
```

`predict_dataset.py` writes to `predictions_out/`:

| Output | Content |
|---|---|
| `overview_<seq>.jpg` | 8 panels spread over the sequence: thermal, GT depth, predicted depth, \|error\| |
| `<seq>/panels/<frame>.jpg` | one panel every `--stride` frames (tracked in git, ~340 MB in total) |
| `<seq>/depth_pred/<frame>.npy` | predicted depth, float32, metres (not tracked in git) |
| `<seq>/refined/<frame>.png` | `--save_refined`: T-RefNet output saved exactly like the author's `results/*/thermal_prenorm` |
| `<seq>/refined_stretched/<frame>.png` | `--save_refined`: same image with a 2–98 % contrast stretch; also added as a panel column |
| `<seq>/metrics.csv`, `summary.csv` | AbsRel, RMSE, MAE, δ1 per frame / per sequence |

**Checkpoint:** use `checkpoints/eff_liq_rat_64/best_model_ema.pt` (now the default everywhere).
The raw `best_model.pt` of the same run is clearly worse (weak test sequences AbsRel 0.239 vs 0.173).

## ROS 2 / RViz2 simulation

See [`ros2_ws/README.md`](ros2_ws/README.md): the `thermal_depth_sim` package replays a sequence through the
network and publishes thermal / refined / depth images, `CameraInfo`, `PointCloud2`, TF and the ground-truth path
for RViz2 (Ubuntu 24.04, ROS 2 Jazzy).

## Changes in this fork

See [`CHANGES.md`](CHANGES.md) for every fix made during the review (checkpoint default, temporal frame order in
`gru/dataset.py`, `predict_dataset.py` memory/speed, demo naming, augmentation options, data caveats), the
depth-based visual odometry evaluated against VICON on all 15 posed sequences (`eval_odometry.py`), the
geometric fine-tuning experiment (`liquid_network/finetune_geo.py`), the reproduction of the paper's Table II
(`eval_table2.py`) and an overview of every script in the repo.
