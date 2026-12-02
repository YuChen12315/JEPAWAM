import argparse
import os

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image
from tqdm import tqdm


def list_representer(dumper, data):
    return dumper.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=True)


def iter_episode_info_files(data_root):
    data_dir = os.path.join(data_root, "data")
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Expected converted dataset at: {data_dir}")
    episodes = sorted([d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))])
    files = [os.path.join(data_dir, ep, "episode_info.pkl") for ep in episodes]
    files = [f for f in files if os.path.exists(f)]
    if len(files) == 0:
        raise FileNotFoundError(f"No episode_info.pkl found under: {data_dir}")
    return files


def cal_obs_action_stats(data_root):
    obs_all, act_all = [], []
    for pkl_path in tqdm(iter_episode_info_files(data_root), desc="Reading episode_info"):
        df = pd.read_pickle(pkl_path)
        obs = np.stack(df["state"].values, axis=0).astype(np.float32)
        act = np.stack(df["action"].values, axis=0).astype(np.float32)
        obs_all.append(obs)
        act_all.append(act)

    obs_all = np.concatenate(obs_all, axis=0)
    act_all = np.concatenate(act_all, axis=0)

    obs_mean = obs_all.mean(axis=0)
    obs_std = np.clip(obs_all.std(axis=0), 1e-8, np.inf)
    obs_min = obs_all.min(axis=0)
    obs_max = obs_all.max(axis=0)

    act_mean = act_all.mean(axis=0)
    act_std = np.clip(act_all.std(axis=0), 1e-8, np.inf)
    act_min = act_all.min(axis=0)
    act_max = act_all.max(axis=0)

    return {
        "observation_mean": obs_mean.tolist(),
        "observation_std": obs_std.tolist(),
        "observation_min": obs_min.tolist(),
        "observation_max": obs_max.tolist(),
        "action_mean": act_mean.tolist(),
        "action_std": act_std.tolist(),
        "action_min": act_min.tolist(),
        "action_max": act_max.tolist(),
    }


def cal_img_mean_std_from_converted(data_root, max_images=5000):
    data_dir = os.path.join(data_root, "data")
    episodes = sorted([d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))])
    img_paths = []
    for ep in episodes:
        for cam in ["img1", "img2"]:
            cam_dir = os.path.join(data_dir, ep, cam)
            if not os.path.isdir(cam_dir):
                continue
            for name in sorted(os.listdir(cam_dir)):
                if name.endswith(".png") or name.endswith(".jpg"):
                    img_paths.append(os.path.join(cam_dir, name))
                    if len(img_paths) >= max_images:
                        break
            if len(img_paths) >= max_images:
                break
        if len(img_paths) >= max_images:
            break

    if len(img_paths) == 0:
        raise RuntimeError("No images found for computing image stats.")

    imgs = []
    for p in tqdm(img_paths, desc="Reading images"):
        arr = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0
        imgs.append(arr.reshape(-1, 3))
    imgs = np.concatenate(imgs, axis=0)
    mean = imgs.mean(axis=0).tolist()
    std = np.clip(imgs.std(axis=0), 1e-8, np.inf).tolist()
    return mean, std


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", type=str, default="/ssd/yusun/datasets/univtac")
    parser.add_argument("--save-path", type=str, default="./")
    parser.add_argument(
        "--recompute-image-stats",
        action="store_true",
        help="If set, compute image mean/std from converted img1/img2; otherwise use ImageNet defaults.",
    )
    parser.add_argument("--max-images", type=int, default=5000, help="Max images used when recomputing image stats.")
    args = parser.parse_args()

    stats = cal_obs_action_stats(args.data_path)

    if args.recompute_image_stats:
        img_mean, img_std = cal_img_mean_std_from_converted(args.data_path, max_images=args.max_images)
    else:
        # DINO models are commonly trained with ImageNet normalization.
        img_mean = [0.485, 0.456, 0.406]
        img_std = [0.229, 0.224, 0.225]

    stats["img_mean"] = img_mean
    stats["img_std"] = img_std

    yaml.add_representer(list, list_representer)
    os.makedirs(args.save_path, exist_ok=True)
    out_path = os.path.join(args.save_path, "data_statistics.yaml")
    with open(out_path, "w", encoding="utf-8") as f:
        yaml.dump({"data": stats}, f, allow_unicode=True)

    print(f"Saved stats to: {out_path}")
    print("observation_mean:", stats["observation_mean"])
    print("action_mean:", stats["action_mean"])
    print("img_mean:", stats["img_mean"])