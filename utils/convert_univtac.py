import argparse
import io
import json
import os
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm


CONFIG_NAMES = {"clean", "demo", "contact", "train", "val", "test"}


def derive_task_name_from_hdf5(hdf5_path: Path):
    parts = hdf5_path.parts
    if len(parts) >= 3 and hdf5_path.parent.name == "hdf5":
        return hdf5_path.parent.parent.parent.name
    if hdf5_path.stem.startswith("episode_") and len(parts) >= 3:
        return hdf5_path.parent.parent.name
    if hdf5_path.stem.isdigit() and len(parts) >= 3:
        return hdf5_path.parent.parent.name
    if hdf5_path.parent.name in CONFIG_NAMES and len(parts) >= 3:
        return hdf5_path.parent.parent.name
    if len(parts) >= 2:
        return hdf5_path.parent.name
    return "default_task"


def _decode_rgb_frame(raw):
    if isinstance(raw, (bytes, bytearray, np.bytes_)):
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        return np.asarray(img)
    if isinstance(raw, np.ndarray):
        if raw.ndim == 3 and raw.shape[-1] == 3:
            return raw
        if raw.ndim == 1 and raw.dtype == np.uint8:
            img = Image.open(io.BytesIO(raw.tobytes())).convert("RGB")
            return np.asarray(img)
    raise TypeError(f"Unsupported image payload type: {type(raw)}")


def read_rgb_sequence(h5_file, key_candidates):
    key = None
    for k in key_candidates:
        if k in h5_file:
            key = k
            break
    if key is None:
        raise KeyError(f"No valid RGB key found among: {key_candidates}")

    data = h5_file[key][()]
    if isinstance(data, np.ndarray) and data.ndim == 4 and data.shape[-1] == 3:
        return data, key

    frames = [_decode_rgb_frame(item) for item in data]
    return np.stack(frames, axis=0), key


def read_numeric_sequence(h5_file, key_candidates):
    for k in key_candidates:
        if k in h5_file:
            return np.asarray(h5_file[k][()]), k
    raise KeyError(f"No valid numeric key found among: {key_candidates}")


def save_episode(
    hdf5_path,
    episode_id,
    task_idx,
    output_data_dir,
    obs_dim,
    action_dim,
):
    with h5py.File(hdf5_path, "r") as f:
        img1, img1_key = read_rgb_sequence(f, ["observation/head/rgb", "/observation/head/rgb", "/observations/images/cam_high"])
        img2, img2_key = read_rgb_sequence(f, ["observation/wrist/rgb", "/observation/wrist/rgb", "/observations/images/cam_wrist"])
        tac1, tac1_key = read_rgb_sequence(
            f,
            [
                "tactile/left_tactile/rgb_marker",
                "/tactile/left_tactile/rgb_marker",
                "tactile/left_gsmini/rgb_marker",
                "/tactile/left_gsmini/rgb_marker",
                "tactile/left_tactile/rgb",
            ],
        )
        tac2, tac2_key = read_rgb_sequence(
            f,
            [
                "tactile/right_tactile/rgb_marker",
                "/tactile/right_tactile/rgb_marker",
                "tactile/right_gsmini/rgb_marker",
                "/tactile/right_gsmini/rgb_marker",
                "tactile/right_tactile/rgb",
            ],
        )
        # UniVTAC setting:
        # state  = current embodiment/joint (first 8 dims)
        # action = next-step embodiment/joint (first 8 dims)
        state_seq, state_key = read_numeric_sequence(f, ["embodiment/joint", "/embodiment/joint", "/observations/qpos"])
        action_seq, action_key = read_numeric_sequence(f, ["embodiment/joint", "/embodiment/joint", "/observations/qpos"])

    t = min(len(img1), len(img2), len(tac1), len(tac2), len(state_seq), len(action_seq))
    if t < 2:
        return None

    save_episode_dir = output_data_dir / f"{str(episode_id).zfill(6)}"
    (save_episode_dir / "img1").mkdir(parents=True, exist_ok=True)
    (save_episode_dir / "img2").mkdir(parents=True, exist_ok=True)
    (save_episode_dir / "tac1").mkdir(parents=True, exist_ok=True)
    (save_episode_dir / "tac2").mkdir(parents=True, exist_ok=True)

    rows = []
    for i in range(t - 1):
        frame_name = f"frame_{str(i).zfill(6)}.png"
        Image.fromarray(img1[i]).save(save_episode_dir / "img1" / frame_name)
        Image.fromarray(img2[i]).save(save_episode_dir / "img2" / frame_name)
        Image.fromarray(tac1[i]).save(save_episode_dir / "tac1" / frame_name)
        Image.fromarray(tac2[i]).save(save_episode_dir / "tac2" / frame_name)

        rows.append(
            {
                "state": np.asarray(state_seq[i], dtype=np.float32)[:obs_dim],
                "action": np.asarray(action_seq[i + 1], dtype=np.float32)[:action_dim],
                "task": int(task_idx),
            }
        )

    pd.DataFrame(rows).to_pickle(save_episode_dir / "episode_info.pkl")
    return {
        "episode_id": str(episode_id).zfill(6),
        "source_hdf5": str(hdf5_path),
        "img1_key": img1_key,
        "img2_key": img2_key,
        "tac1_key": tac1_key,
        "tac2_key": tac2_key,
        "state_key": state_key,
        "action_key": action_key,
        "frames_saved": t - 1,
        "task_idx": int(task_idx),
    }


def main():
    parser = argparse.ArgumentParser(description="Convert UniVTAC hdf5 dataset to training format.")
    parser.add_argument("--input-root", type=str, default="/home/yu/.cache/modelscope/hub/datasets/byml2024/UniVTAC")
    parser.add_argument("--output-root", type=str, default="/home/yu/yu_workspace/datasets/UniVTAC")
    parser.add_argument("--obs-dim", type=int, default=8)
    parser.add_argument("--action-dim", type=int, default=8)
    args = parser.parse_args()

    input_root = Path(args.input_root)
    output_root = Path(args.output_root)
    output_data_dir = output_root / "data"
    output_data_dir.mkdir(parents=True, exist_ok=True)

    hdf5_files = sorted(input_root.rglob("*.hdf5"))
    if len(hdf5_files) == 0:
        raise FileNotFoundError(f"No hdf5 files found under: {input_root}")

    task_names = sorted({derive_task_name_from_hdf5(p) for p in hdf5_files})
    task_name_to_idx = {name: idx for idx, name in enumerate(task_names)}

    metadata = []
    episode_id = 0
    for hdf5_path in tqdm(hdf5_files, total=len(hdf5_files), desc="Converting UniVTAC"):
        task_name = derive_task_name_from_hdf5(hdf5_path)
        task_idx = task_name_to_idx[task_name]
        info = save_episode(
            hdf5_path=hdf5_path,
            episode_id=episode_id,
            task_idx=task_idx,
            output_data_dir=output_data_dir,
            obs_dim=args.obs_dim,
            action_dim=args.action_dim,
        )
        if info is not None:
            info["task_name"] = task_name
            metadata.append(info)
            episode_id += 1

    with open(output_root / "task_name_to_idx.json", "w", encoding="utf-8") as f:
        json.dump(task_name_to_idx, f, ensure_ascii=False, indent=2)

    with open(output_root / "tasks.json", "w", encoding="utf-8") as f:
        prompt_map = {str(v).zfill(4): f"Perform task: {k.replace('_', ' ')}." for k, v in task_name_to_idx.items()}
        json.dump(prompt_map, f, ensure_ascii=False, indent=2)

    with open(output_root / "convert_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print(f"Converted episodes: {len(metadata)}")
    print(f"Output root: {output_root}")
    print(f"Task mapping: {output_root / 'task_name_to_idx.json'}")


if __name__ == "__main__":
    main()
