from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Load tokenizer.py directly. Importing models.DECO_WM pulls DECO and timm,
# which this script does not need.
_TOKENIZER_PATH = _REPO_ROOT / "models" / "DECO_WM" / "tokenizer.py"
_spec = importlib.util.spec_from_file_location("deco_wm_tokenizer", _TOKENIZER_PATH)
if _spec is None or _spec.loader is None:
    raise ImportError(f"Cannot load tokenizer module: {_TOKENIZER_PATH}")
_tokenizer = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_tokenizer)
HFEmbedder = _tokenizer.HFEmbedder


def load_lerobot_tasks(dataset_root: Path) -> dict[str, str]:
    """Read prompts straight from a LeRobot dataset's ``meta/tasks.jsonl``.

    Returns ``{"0000": prompt, ...}`` keyed by zero-padded ``task_index``.
    """
    tasks_path = Path(dataset_root) / "meta" / "tasks.jsonl"
    if not tasks_path.is_file():
        raise FileNotFoundError(f"LeRobot tasks file not found: {tasks_path}")

    tasks: dict[str, str] = {}
    with open(tasks_path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if "task_index" not in record or "task" not in record:
                raise KeyError(f"{tasks_path}:{line_no} missing task_index/task: {record}")
            key = f"{int(record['task_index']):04d}"
            if key in tasks:
                raise ValueError(f"Duplicate task_index {key} in {tasks_path}")
            tasks[key] = str(record["task"])
    if not tasks:
        raise ValueError(f"No tasks in {tasks_path}")
    return tasks


def iter_lerobot_datasets(root: Path):
    """Yield ``root`` if it is a dataset, otherwise each nested LeRobot root.

    Supports flat children (Tabero/Deco200) and nested RoboCasa layouts
    (``Task/date/lerobot/meta/tasks.jsonl``).
    """
    root = Path(root)
    if (root / "meta" / "tasks.jsonl").is_file():
        yield root
        return
    children = sorted(
        p for p in root.iterdir() if p.is_dir() and (p / "meta" / "tasks.jsonl").is_file()
    )
    if children:
        yield from children
        return
    # ``.../lerobot/meta/tasks.jsonl`` -> LeRobot root is ``.../lerobot``.
    nested = sorted(
        {
            p.parent.parent
            for p in root.rglob("tasks.jsonl")
            if p.parent.name == "meta" and (p.parent.parent / "meta" / "tasks.jsonl").is_file()
        }
    )
    if not nested:
        raise FileNotFoundError(f"No LeRobot dataset (meta/tasks.jsonl) under {root}")
    yield from nested


def encode_lerobot_prompts(
    dataset_root,
    t5_model_path: str,
    token_max_length: int = 128,
    save_dir=None,
    device=None,
    embedder: HFEmbedder | None = None,
) -> Path:
    """Encode one LeRobot dataset's task prompts into ``<dataset>/t5_latent``.

    Each task is saved as ``{task_index:04d}.pt`` with keys ``tokens`` and ``mask``,
    matching ``TaberoLeRobotDataset._load_prompt``.
    """
    dataset_root = Path(dataset_root)
    save_dir = Path(save_dir) if save_dir is not None else dataset_root / "t5_latent"
    save_dir.mkdir(parents=True, exist_ok=True)

    tasks = load_lerobot_tasks(dataset_root)
    own_embedder = embedder is None
    if own_embedder:
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            device = torch.device(device)
        embedder = HFEmbedder(
            t5_model_path,
            max_length=token_max_length,
            torch_dtype=torch.bfloat16,
        ).to(device)

    with torch.inference_mode():
        for idx in sorted(tasks):
            prompt = tasks[idx]
            outputs, mask = embedder([prompt])
            save_dict = {
                "tokens": outputs.squeeze(0).detach().cpu(),
                "mask": mask.squeeze(0).detach().cpu(),
            }
            out_path = save_dir / f"{idx}.pt"
            torch.save(save_dict, out_path)
            print(f"Saved {out_path} | prompt: {prompt}")

    if own_embedder:
        del embedder
    return save_dir


def load_tasks(tasks_json: Path, data_root: Path):
    # Priority 1: explicit tasks.json mapping {idx: prompt}
    if tasks_json.exists():
        with open(tasks_json, "r", encoding="utf-8") as f:
            tasks = json.load(f)
        return {str(k).zfill(4): str(v) for k, v in tasks.items()}

    # Priority 2: task_name_to_idx.json mapping {task_name: idx}
    name_to_idx = data_root / "task_name_to_idx.json"
    if name_to_idx.exists():
        with open(name_to_idx, "r", encoding="utf-8") as f:
            mapping = json.load(f)
        tasks = {
            str(idx).zfill(4): f"Perform task: {task_name.replace('_', ' ')}."
            for task_name, idx in mapping.items()
        }
        return dict(sorted(tasks.items(), key=lambda kv: kv[0]))

    # Priority 3: infer task names by folder names under raw dataset root
    task_folders = [p.name for p in data_root.iterdir() if p.is_dir()]
    if len(task_folders) == 0:
        raise FileNotFoundError(f"No tasks found in {data_root}")
    tasks = {
        str(i).zfill(4): f"Perform task: {name.replace('_', ' ')}."
        for i, name in enumerate(sorted(task_folders))
    }
    return tasks


def main():
    parser = argparse.ArgumentParser(description="Encode task prompts to T5 latents.")
    parser.add_argument(
        "--dataset-root",
        type=str,
        default=None,
        help="LeRobot dataset root, or a parent directory of per-task datasets. "
        "Reads meta/tasks.jsonl and writes <dataset>/t5_latent/{task_index:04d}.pt.",
    )
    parser.add_argument("--data-root", type=str, default="/home/yu/yu_workspace/datasets/Tabero_Lerobot/tabero_libero_object/")
    parser.add_argument("--tasks-json", type=str, default="/home/yu/yu_workspace/datasets/Tabero_Lerobot/tabero_libero_object/tasks.json")
    parser.add_argument("--save-dir", type=str, default="/home/yu/yu_workspace/datasets/Tabero_Lerobot/tabero_libero_object/t5_latent")
    parser.add_argument("--t5-model-path", type=str, default="/home/yu/yu_workspace/Omega-Touch/encoder/t5-base")
    parser.add_argument("--token-max-length", type=int, default=128)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    if args.dataset_root is not None:
        datasets = list(iter_lerobot_datasets(Path(args.dataset_root)))
        device = torch.device(args.device) if args.device else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        embedder = HFEmbedder(
            args.t5_model_path,
            max_length=args.token_max_length,
            torch_dtype=torch.bfloat16,
        ).to(device)
        for dataset_root in datasets:
            encode_lerobot_prompts(
                dataset_root,
                t5_model_path=args.t5_model_path,
                token_max_length=args.token_max_length,
                embedder=embedder,
            )
        return

    data_root = Path(args.data_root)
    tasks_json = Path(args.tasks_json)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    tasks = load_tasks(tasks_json, data_root)
    if not tasks_json.exists():
        # Save inferred tasks for reproducibility
        with open(tasks_json, "w", encoding="utf-8") as f:
            json.dump(tasks, f, ensure_ascii=False, indent=2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t5 = HFEmbedder(
        args.t5_model_path,
        max_length=args.token_max_length,
        torch_dtype=torch.bfloat16,
    ).to(device)

    with torch.inference_mode():
        for idx in sorted(tasks.keys()):
            prompt = [tasks[idx]]
            outputs, mask = t5(prompt)
            outputs = outputs.squeeze().detach().cpu()
            mask = mask.squeeze().detach().cpu()
            save_dict = {"tokens": outputs, "mask": mask}
            torch.save(save_dict, save_dir / f"{str(idx).zfill(4)}.pt")
            print(f"Saved {str(idx).zfill(4)}.pt | prompt: {tasks[idx]}")


if __name__ == "__main__":
    main()
