# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to run local DECO_WM / Stage2 policy evaluation on Libero task suites."""

import json
import os
import re
import subprocess
import sys
import time
import tyro
from contextlib import suppress
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Literal, Optional


TABERO_ROOT = Path(__file__).resolve().parent
OMEGA_ROOT = TABERO_ROOT.parent.parent


DEFAULT_ADVERB_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("firm", ("firmly", "tightly")),
    ("gentle", ("gently", "softly")),
)


def _result_model_dir(policy_model: str, stage2_arch: str = "stage2_transformer") -> str:
    """Folder name under eval_result/ for success tables and full_record."""
    if policy_model == "stage2":
        return stage2_arch
    return policy_model

def _load_tabero_task_subset(tabero_root: Path) -> dict[str, list[int]]:
    """Load Tabero task subset mapping from JSON.

    Expected path:
      benchmarks/datasets/tabero/config/tabero_tasks.json
    """
    path = tabero_root / "benchmarks" / "datasets" / "tabero" / "config" / "tabero_tasks.json"
    if not path.exists():
        return {}
    try:
        with open(path, "r") as f:
            data = json.load(f)
        # Normalize values to list[int]
        out: dict[str, list[int]] = {}
        if isinstance(data, dict):
            for k, v in data.items():
                if isinstance(k, str) and isinstance(v, list):
                    out[k] = [int(x) for x in v]
        return out
    except Exception:
        return {}


def get_task_suites_and_tasks() -> dict[str, list[int]]:
    """Get all available task suites and their task IDs."""
    return {
        # "libero_10": list(range(10)),
        # "libero_spatial": list(range(10)),
        "libero_object": list(range(10)),
        # "libero_goal": list(range(10)),
    }


def get_task_name_and_instruction(task_suite: str, task_id: int, config_base_path: Path) -> tuple[str, str]:
    """Get task name and language instruction from config file."""
    config_path = config_base_path / f"{task_suite}.json"
    if not config_path.exists():
        return f"task_{task_id}", f"Task {task_id}"

    with open(config_path) as f:
        config = json.load(f)

    for task in config["tasks"]:
        if task["task_id"] == task_id:
            return task["task_name"], task["language_instruction"]

    return f"task_{task_id}", f"Task {task_id}"


def _should_auto_use_tabero_tasks(hdf5_folder: Optional[Path], replayed_demos_dir: str) -> bool:
    """Infer Tabero subset mode from dataset directory names, not parent checkout names."""
    for raw_path in (hdf5_folder, replayed_demos_dir):
        if not raw_path:
            continue
        parts = [part.lower() for part in Path(raw_path).parts]
        if "tabero_force" in parts:
            return True
        for idx, part in enumerate(parts[:-1]):
            if part == "datasets" and parts[idx + 1] in {"tabero", "tabero_force"}:
                return True
    return False


@dataclass
class EvaluationConfig:
    """Configuration for running task evaluations with local mymodel client."""

    policy_model: Literal["deco_wm", "stage2", "deco_wm_pro", "jepawm"] = "deco_wm_pro"
    control_mode: str = "tactile"
    # tactile 消融：透传到 inference client 的 `--abs7d`
    abs7d: bool = False
    # 任务环境 ID：
    # - 默认留空：由 `benchmarks/mymodel/inference_client.py` 根据 control_mode 自动选择
    # - 如需自定义环境，可通过 CLI 显式传入 `--task xxx`
    task: str = ""

    model_config: Path = OMEGA_ROOT / "config" / "DACO_WM_tabero.yaml"
    checkpoint: Path = ""
    stage2_checkpoint: Optional[Path] = None
    stage2_config: Path = OMEGA_ROOT / "config" / "tabero_stage2_transformer.yaml"
    # Stage2 decoder branch: stage2_transformer / stage2_mlp / stage2_rnn.
    stage2_arch: Literal["stage2_transformer", "stage2_mlp", "stage2_rnn"] = "stage2_transformer"

    num_total_experiments: int = 50
    num_success_steps: int = 8
    replan_steps: int = 8

    camera_names: tuple[str, ...] = ("agentview_cam", "eye_in_hand_cam")
    target_image_size: tuple[int, int, int] = (224, 224, 3)
    num_steps_wait: int = 5

    task_suites: tuple[str, ...] = ("libero_object")
    task_ids: tuple[int, ...] = (0, 1, 2, 3, 5, 6, 7, 8, 9)

    hdf5_folder: Optional[Path] = None
    config_path: Optional[Path] = None

    output_dir: Path = TABERO_ROOT / "eval_result" / policy_model
    output_format: str = "txt"

    # headless: bool = True
    visualize: bool = True
    randomize_light: bool = False
    debug_mode: int = 0
    debug_path: str = ""
    seed: int = 11

    inference_script: str = "benchmarks/mymodel/inference_client.py"

    # 是否使用 Tabero 任务子集（True: 只评估 Tabero 固定列表中的任务；False: 使用原版 Libero 全任务）
    use_tabero_tasks: bool = False

    # Tabero firm vs gentle protocol (default):
    # Run two full task sweeps. Within each sweep, sample adverbs from that group only.
    # Total experiments = num_tasks * 2 * num_total_experiments (e.g. 9*2*50).
    # When False, fall back to single-pass prompt_adverb / prompt_adverbs below.
    compare_firm_gentle: bool = True
    firm_adverbs: tuple[str, ...] = ("firmly", "tightly")
    gentle_adverbs: tuple[str, ...] = ("gently", "softly")

    # Single-pass adverb knobs (used only when compare_firm_gentle=False).
    prompt_adverb: str = "firmly"
    prompt_adverbs: tuple[str, ...] = ()
    prompt_seed: int = 0

    # If True, only evaluate tasks that have matching HDF5 files under hdf5_folder
    require_hdf5: bool = False


def _effective_max_inference_steps(task_suite: str, config: EvaluationConfig) -> int:
    if task_suite == "libero_10":
        return 50
    if task_suite in ("libero_goal", "libero_spatial", "libero_object"):
        if config.policy_model == "stage2":
            return 250
        else:
            return 30
    return 30


def _effective_replan_steps(config: EvaluationConfig) -> int:
    if config.policy_model == "stage2":
        return 1
    return config.replan_steps


def build_command(config: EvaluationConfig, task_suite: str, task_id: int) -> list[str]:
    """Build command line arguments for subprocess."""
    python_script = str(TABERO_ROOT / config.inference_script)
    max_inference_steps = _effective_max_inference_steps(task_suite, config)
    replan_steps = _effective_replan_steps(config)

    cmd = [
        sys.executable,
        python_script,
        "--policy-model",
        config.policy_model,
        "--model-config",
        str(config.model_config),
        "--checkpoint",
        str(config.checkpoint),
        "--num_total_experiments",
        str(config.num_total_experiments),
        "--num_success_steps",
        str(config.num_success_steps),
        "--max_inference_steps",
        str(max_inference_steps),
        "--task_suite",
        task_suite,
        "--task_id",
        str(task_id),
        "--seed",
        str(config.seed),
    ]

    if config.policy_model == "stage2":
        if config.stage2_checkpoint is None:
            raise ValueError("--stage2-checkpoint is required when --policy-model stage2")
        cmd.extend(["--stage2-checkpoint", str(config.stage2_checkpoint)])
        cmd.extend(["--stage2-config", str(config.stage2_config)])
        cmd.extend(["--stage2-arch", config.stage2_arch])

    cmd.extend(
        [
            "--control_mode",
            config.control_mode,
            "--replan_steps",
            str(replan_steps),
            "--camera_names",
        ]
        + list(config.camera_names)
        + [
            "--target_image_size",
        ]
        + [str(x) for x in config.target_image_size]
        + [
            "--num_steps_wait",
            str(config.num_steps_wait),
        ]
    )
    if config.abs7d:
        cmd.append("--abs7d")
    if config.task:
        cmd.extend(["--task", config.task])

    cmd.extend(["--prompt_seed", str(config.prompt_seed)])
    # Client: non-empty --prompt_adverbs takes precedence over --prompt_adverb.
    if config.prompt_adverbs:
        cmd.append("--prompt_adverbs")
        cmd.extend([str(x) for x in config.prompt_adverbs])
    elif config.prompt_adverb:
        cmd.extend(["--prompt_adverb", str(config.prompt_adverb)])
    if config.randomize_light:
        cmd.append("--randomize_light")

    if config.visualize:
        cmd.append("--no-headless")
    else:
        cmd.append("--headless")

    if config.debug_mode > 0:
        cmd.extend(["--debug_mode", str(config.debug_mode)])
        debug_path = str(config.debug_path or "").strip()
        if not debug_path:
            model_dir = _result_model_dir(config.policy_model, config.stage2_arch)
            debug_path = str(TABERO_ROOT / "eval_result" / model_dir / "full_record")
        cmd.extend(["--debug_path", debug_path])

    if config.hdf5_folder:
        cmd.extend(["--hdf5_folder", str(config.hdf5_folder)])

    return cmd


_AVG_PATTERN = re.compile(
    r"squeeze_pred=([+-]?(?:\d+\.?\d*|\d*\.?\d+))(?:[eE][+-]?\d+)?\s*,\s*"
    r"squeeze_meas=([+-]?(?:\d+\.?\d*|\d*\.?\d+))(?:[eE][+-]?\d+)?"
)
_KEYVAL_PATTERN = re.compile(
    r"([a-zA-Z0-9_]+)\s*=\s*([+-]?(?:\d+\.?\d*|\d*\.?\d+))(?:[eE][+-]?\d+)?"
)


def parse_success_metrics(
    output_lines: list[str],
) -> tuple[
    Optional[float],
    Optional[int],
    Optional[int],
    Optional[float],
    Optional[float],
    Optional[float],
    Optional[float],
    Optional[float],
    Optional[float],
    Optional[float],
    Optional[float],
]:
    """从 mymodel inference client 子进程 stdout 中解析成功率和 Hybrid 相关力学指标."""

    success_rate: Optional[float] = None
    successful_experiments: Optional[int] = None
    total_experiments: Optional[int] = None

    # 9 个 metrics，按字典暂存，最后统一取出
    metrics: dict[str, float] = {}

    for line in output_lines:
        if "Success rate:" in line:
            # Success rate: 68.00%
            with suppress(Exception):
                success_rate = float(line.split("Success rate:", 1)[1].strip().replace("%", ""))
            continue

        if "Successful experiments:" in line:
            with suppress(Exception):
                successful_experiments = int(line.split("Successful experiments:", 1)[1].strip())
            continue

        if "Total experiments:" in line:
            with suppress(Exception):
                total_experiments = int(line.split("Total experiments:", 1)[1].strip())
            continue

        if "[Hybrid] Task avg squeeze_pred=" in line:
            # 例子：
            # [Hybrid] Task avg squeeze_pred=0.1234, squeeze_meas=0.5678 over 10 successes
            match = _AVG_PATTERN.search(line)
            if match:
                with suppress(Exception):
                    metrics["squeeze_avg_pred"] = float(match.group(1))
                with suppress(Exception):
                    metrics["squeeze_avg_meas"] = float(match.group(2))
            continue

        if "[Hybrid-Metrics] Task contact_metrics" in line:
            # 例子：
            # [Hybrid-Metrics] Task contact_metrics squeeze_max_mean=0.1, app_max_mean=0.2, ...
            for m in _KEYVAL_PATTERN.finditer(line):
                key, val = m.group(1), m.group(2)
                with suppress(Exception):
                    metrics[key] = float(val)

    return (
        success_rate,
        successful_experiments,
        total_experiments,
        metrics.get("squeeze_avg_pred"),
        metrics.get("squeeze_avg_meas"),
        metrics.get("squeeze_max_mean"),
        metrics.get("app_max_mean"),
        metrics.get("app_mean_mean"),
        metrics.get("squeeze_max_meas_mean"),
        metrics.get("ap_max_meas_mean"),
        metrics.get("ap_mean_meas_mean"),
    )


def parse_adverb_metrics(output_lines: list[str]) -> dict[str, dict]:
    """Parse per-adverb SR + AG/MG lines emitted by inference_client."""

    by_adverb: dict[str, dict] = {}

    def _float_val(raw: str | None) -> Optional[float]:
        if raw is None:
            return None
        with suppress(Exception):
            return float(raw)
        return None

    def _int_val(raw: str | None) -> Optional[int]:
        if raw is None:
            return None
        with suppress(Exception):
            return int(float(raw))
        return None

    for line in output_lines:
        if "[Adverb-Metrics]" not in line:
            continue
        content = line.split("[Adverb-Metrics]", 1)[1].strip()
        fields: dict[str, str] = {}
        for part in content.split(","):
            part = part.strip()
            if "=" not in part:
                continue
            key, val = part.split("=", 1)
            fields[key.strip()] = val.strip()

        adv = fields.get("adverb")
        if not adv:
            continue
        by_adverb[str(adv)] = {
            "success_rate": _float_val(fields.get("success_rate")),
            "n_total": _int_val(fields.get("n_total")),
            "n_success": _int_val(fields.get("n_success")),
            "squeeze_avg_pred": _float_val(fields.get("squeeze_avg_pred")),
            "squeeze_avg_meas": _float_val(fields.get("squeeze_avg_meas")),
            "squeeze_max_pred": _float_val(fields.get("squeeze_max_pred")),
            "squeeze_max_meas": _float_val(fields.get("squeeze_max_meas")),
        }
    return by_adverb


def aggregate_by_adverb(results: list[dict]) -> dict[str, dict]:
    """Aggregate per-adverb counts/metrics across tasks (suite-level Tabero summary)."""

    agg: dict[str, dict] = {}

    for result in results:
        if result.get("status") != "completed":
            continue
        for adv, stats in (result.get("by_adverb") or {}).items():
            bucket = agg.setdefault(
                adv,
                {
                    "n_total": 0,
                    "n_success": 0,
                    "squeeze_pred_sum": 0.0,
                    "squeeze_meas_sum": 0.0,
                    "squeeze_succ_count": 0,
                    "squeeze_max_pred_sum": 0.0,
                    "squeeze_max_meas_sum": 0.0,
                    "metrics_succ_count": 0,
                },
            )
            n_total = stats.get("n_total") or 0
            n_success = stats.get("n_success") or 0
            bucket["n_total"] += int(n_total)
            bucket["n_success"] += int(n_success)

            if stats.get("squeeze_avg_pred") is not None and n_success > 0:
                bucket["squeeze_pred_sum"] += float(stats["squeeze_avg_pred"]) * n_success
                bucket["squeeze_succ_count"] += int(n_success)
            if stats.get("squeeze_avg_meas") is not None and n_success > 0:
                bucket["squeeze_meas_sum"] += float(stats["squeeze_avg_meas"]) * n_success

            if stats.get("squeeze_max_pred") is not None and n_success > 0:
                bucket["squeeze_max_pred_sum"] += float(stats["squeeze_max_pred"]) * n_success
                bucket["metrics_succ_count"] += int(n_success)
            if stats.get("squeeze_max_meas") is not None and n_success > 0:
                bucket["squeeze_max_meas_sum"] += float(stats["squeeze_max_meas"]) * n_success

    out: dict[str, dict] = {}
    for adv, bucket in agg.items():
        n_total = bucket["n_total"]
        n_success = bucket["n_success"]
        sr = (100.0 * n_success / n_total) if n_total > 0 else None
        squeeze_succ_count = bucket["squeeze_succ_count"]
        metrics_succ_count = bucket["metrics_succ_count"]
        out[adv] = {
            "success_rate": sr,
            "n_total": n_total,
            "n_success": n_success,
            "squeeze_avg_pred": (
                bucket["squeeze_pred_sum"] / squeeze_succ_count if squeeze_succ_count > 0 else None
            ),
            "squeeze_avg_meas": (
                bucket["squeeze_meas_sum"] / squeeze_succ_count if squeeze_succ_count > 0 else None
            ),
            "squeeze_max_pred": (
                bucket["squeeze_max_pred_sum"] / metrics_succ_count if metrics_succ_count > 0 else None
            ),
            "squeeze_max_meas": (
                bucket["squeeze_max_meas_sum"] / metrics_succ_count if metrics_succ_count > 0 else None
            ),
        }
    return out


def run_single_evaluation(
    config: EvaluationConfig,
    task_suite: str,
    task_id: int,
    tabero_root: Path,
) -> dict:
    """Run a single task evaluation and return results."""
    config_base_path = config.config_path or (tabero_root / "benchmarks/datasets/libero/config")
    task_name, language_instruction = get_task_name_and_instruction(task_suite, task_id, config_base_path)

    print(f"\n{'='*80}")
    print(f"Running evaluation for {task_suite} - Task {task_id}")
    print(f"Task Name: {task_name}")
    print(f"Language Instruction: {language_instruction}")
    print(f"{'='*80}")

    effective_max_inference_steps = _effective_max_inference_steps(task_suite, config)
    cmd = build_command(config, task_suite, task_id)
    
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    if "USE_RELATIVE_MODE" not in env:
        env["USE_RELATIVE_MODE"] = "False"

    start_time = time.time()
    try:
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            cwd=tabero_root,
            env=env,
        )
        
        output_lines = []
        for line in iter(process.stdout.readline, ''):
            if line:
                output_lines.append(line)
                # 屏蔽 client 内部的部分统计行，只在本脚本里做表格展示
                stripped = line.strip()
                if (
                    stripped.startswith("[Hybrid-Metrics] Task contact_metrics")
                    or stripped.startswith("[Hybrid] Task avg squeeze_pred=")
                    or stripped.startswith("[Adverb-Metrics]")
                    or stripped.startswith("Adverb-grouped results")
                    or stripped.startswith("Evaluation Results:")
                    or stripped.startswith("Total experiments:")
                    or stripped.startswith("Successful experiments:")
                    or stripped.startswith("Success rate:")
                ):
                    continue
                print(line, end='')
        
        process.wait(timeout=3600)
        end_time = time.time()

        (
            success_rate,
            successful_experiments,
            total_experiments,
            avg_squeeze_pred,
            avg_squeeze_meas,
            task_squeeze_max_mean,
            task_app_max_mean,
            task_app_mean_mean,
            task_squeeze_max_meas_mean,
            task_ap_max_meas_mean,
            task_ap_mean_meas_mean,
        ) = parse_success_metrics(output_lines)
        by_adverb = parse_adverb_metrics(output_lines)
        
        # Some subprocesses may print the final evaluation stats successfully but still exit with
        # a non-zero return code (e.g., teardown issues when closing IsaacSim). For reporting,
        # treat the task as "completed" if we could reliably parse success stats for the full
        # requested number of experiments.
        parsed_full_eval = (
            (success_rate is not None)
            and (successful_experiments is not None)
            and (total_experiments is not None)
            and (total_experiments == config.num_total_experiments)
        )
        status = "completed" if parsed_full_eval else ("completed" if process.returncode == 0 else "failed")
        
        print(f"\n{'='*80}")
        print(f"TASK COMPLETED: {task_suite} - Task {task_id}")
        print(f"{'='*80}")
        if success_rate is not None:
            print(f"✓ Success Rate: {success_rate:.2f}% ({successful_experiments}/{total_experiments} experiments)")
        else:
            print(f"✗ Failed to extract success rate (return code: {process.returncode})")
        print(f"Execution Time: {end_time - start_time:.1f}s")
        print(f"{'='*80}\n")
        
        return {
            "task_suite": task_suite,
            "task_id": task_id,
            "task_name": task_name,
            "language_instruction": language_instruction,
            "success_rate": success_rate,
            "successful_experiments": successful_experiments,
            "total_experiments": total_experiments,
            "max_inference_steps": effective_max_inference_steps,
            "avg_squeeze_pred": avg_squeeze_pred,
            "avg_squeeze_meas": avg_squeeze_meas,
            "task_squeeze_max_mean": task_squeeze_max_mean,
            "task_app_max_mean": task_app_max_mean,
            "task_app_mean_mean": task_app_mean_mean,
            "task_squeeze_max_meas_mean": task_squeeze_max_meas_mean,
            "task_ap_max_meas_mean": task_ap_max_meas_mean,
            "task_ap_mean_meas_mean": task_ap_mean_meas_mean,
            "by_adverb": by_adverb,
            "return_code": process.returncode,
            "execution_time": end_time - start_time,
            "status": status,
        }

    except subprocess.TimeoutExpired:
        print(f"\n{'='*80}")
        print(f"✗ TASK TIMEOUT: {task_suite} - Task {task_id}")
        print(f"{'='*80}\n")
        return {
            "task_suite": task_suite,
            "task_id": task_id,
            "task_name": task_name,
            "language_instruction": language_instruction,
            "success_rate": None,
            "successful_experiments": None,
            "total_experiments": None,
            "max_inference_steps": effective_max_inference_steps,
            "return_code": -1,
            "execution_time": 3600,
            "status": "timeout",
        }
    except Exception as e:
        print(f"\n{'='*80}")
        print(f"✗ TASK ERROR: {task_suite} - Task {task_id}")
        print(f"Error: {e}")
        print(f"{'='*80}\n")
        return {
            "task_suite": task_suite,
            "task_id": task_id,
            "task_name": task_name,
            "language_instruction": language_instruction,
            "success_rate": None,
            "successful_experiments": None,
            "total_experiments": None,
            "max_inference_steps": effective_max_inference_steps,
            "return_code": -1,
            "execution_time": 0,
            "status": "error",
            "error": str(e),
        }


def save_success_rates_json(
    results: list[dict],
    output_file: Path,
    config: EvaluationConfig,
    *,
    adverb_group: str | None = None,
    group_adverbs: tuple[str, ...] | None = None,
):
    """Save success rates to a JSON file.

    When ``adverb_group`` is set, results are nested under ``groups[adverb_group]``
    so firm/gentle passes can share one file (caller merges). For a standalone
    single-pass dump, leave ``adverb_group`` as None.
    """
    if not results:
        return

    output_file.parent.mkdir(parents=True, exist_ok=True)

    result_block = {}
    for result in results:
        task_key = f"{result['task_suite']}_task{result['task_id']}"
        result_block[task_key] = {
            "task_suite": result["task_suite"],
            "task_id": result["task_id"],
            "task_name": result["task_name"],
            "language_instruction": result["language_instruction"],
            "adverb_group": result.get("adverb_group") or adverb_group,
            "success_rate": result["success_rate"],
            "successful_experiments": result["successful_experiments"],
            "total_experiments": result["total_experiments"],
            "execution_time": result["execution_time"],
            "status": result["status"],
            "avg_squeeze_pred": result.get("avg_squeeze_pred"),
            "avg_squeeze_meas": result.get("avg_squeeze_meas"),
            "task_squeeze_max_mean": result.get("task_squeeze_max_mean"),
            "task_app_max_mean": result.get("task_app_max_mean"),
            "task_app_mean_mean": result.get("task_app_mean_mean"),
            "task_squeeze_max_meas_mean": result.get("task_squeeze_max_meas_mean"),
            "task_ap_max_meas_mean": result.get("task_ap_max_meas_mean"),
            "task_ap_mean_meas_mean": result.get("task_ap_mean_meas_mean"),
            "by_adverb": result.get("by_adverb") or {},
        }

    group_payload = {
        "prompt_adverbs": list(group_adverbs) if group_adverbs is not None else list(config.prompt_adverbs),
        "results": result_block,
        "by_adverb_suite": aggregate_by_adverb(results),
        "suite_summary": _suite_summary(results),
    }

    if adverb_group is None:
        output_data = {
            "metadata": _build_metadata(config),
            "results": result_block,
            "by_adverb_suite": group_payload["by_adverb_suite"],
        }
    else:
        # Merge into existing file if present (second adverb-group pass).
        if output_file.exists():
            try:
                output_data = json.loads(output_file.read_text(encoding="utf-8"))
            except Exception:
                output_data = {"metadata": _build_metadata(config), "groups": {}}
        else:
            output_data = {"metadata": _build_metadata(config), "groups": {}}
        output_data.setdefault("groups", {})
        output_data["groups"][adverb_group] = group_payload
        output_data["metadata"] = _build_metadata(config)
        output_data["metadata"]["compare_firm_gentle"] = bool(config.compare_firm_gentle)
        output_data["metadata"]["firm_adverbs"] = list(config.firm_adverbs)
        output_data["metadata"]["gentle_adverbs"] = list(config.gentle_adverbs)

    with open(output_file, "w") as f:
        json.dump(output_data, f, indent=2)

    print(f"Success rates saved to: {output_file}")


def _build_metadata(config: EvaluationConfig) -> dict:
    return {
        "policy_model": config.policy_model,
        "control_mode": config.control_mode,
        "abs7d": bool(config.abs7d),
        "model_config": str(config.model_config),
        "checkpoint": str(config.checkpoint),
        "stage2_checkpoint": str(config.stage2_checkpoint) if config.stage2_checkpoint else None,
        "stage2_config": str(config.stage2_config),
        "stage2_arch": config.stage2_arch,
        "task_environment": config.task if config.task else "auto",
        "num_total_experiments": config.num_total_experiments,
        "num_success_steps": config.num_success_steps,
        "replan_steps_policy": {
            "deco_wm": config.replan_steps,
            "deco_wm_pro": config.replan_steps,
            "jepawm": config.replan_steps,
            "stage2": 1,
        },
        "max_inference_steps_policy": {
            "libero_10": 50,
            "libero_goal": 30,
            "libero_spatial": 30,
            "libero_object": 50,
            "default": config.max_inference_steps,
        },
        "compare_firm_gentle": bool(config.compare_firm_gentle),
        "firm_adverbs": list(config.firm_adverbs),
        "gentle_adverbs": list(config.gentle_adverbs),
        "prompt_adverb": config.prompt_adverb,
        "prompt_adverbs": list(config.prompt_adverbs),
        "prompt_seed": config.prompt_seed,
        "timestamp": datetime.now().isoformat(),
    }


def _suite_summary(results: list[dict]) -> dict:
    completed = [r for r in results if r.get("status") == "completed" and r.get("success_rate") is not None]
    if not completed:
        return {"mean_success_rate": None, "num_tasks": len(results), "num_completed": 0}
    mean_sr = sum(float(r["success_rate"]) for r in completed) / len(completed)
    return {
        "mean_success_rate": mean_sr,
        "num_tasks": len(results),
        "num_completed": len(completed),
        "mean_squeeze_avg_meas": _mean_of(completed, "avg_squeeze_meas"),
        "mean_squeeze_max_meas": _mean_of(completed, "task_squeeze_max_meas_mean"),
    }


def _mean_of(results: list[dict], key: str) -> Optional[float]:
    vals = [float(r[key]) for r in results if r.get(key) is not None]
    if not vals:
        return None
    return sum(vals) / len(vals)


def save_success_rates_txt(results: list[dict], output_file: Path, config: EvaluationConfig):  # noqa: C901
    """Save success rates to a TXT file."""
    if not results:
        return

    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, "w") as f:
        f.write("=" * 60 + "\n")
        f.write("POLICY EVALUATION SUMMARY\n")
        f.write("=" * 60 + "\n\n")

        f.write("Configuration:\n")
        f.write(f"  Policy Model: {config.policy_model}\n")
        f.write(f"  Model Config: {config.model_config}\n")
        f.write(f"  Checkpoint: {config.checkpoint}\n")
        if config.policy_model == "stage2":
            f.write(f"  Stage2 Checkpoint: {config.stage2_checkpoint}\n")
            f.write(f"  Stage2 Config: {config.stage2_config}\n")
            f.write(f"  Stage2 Arch: {config.stage2_arch}\n")
        f.write(f"  Control Mode: {config.control_mode}\n")
        f.write(f"  abs7d: {config.abs7d}\n")
        f.write(f"  Prompt adverb: {config.prompt_adverb}\n")
        f.write(f"  Prompt adverbs: {list(config.prompt_adverbs)}\n")
        f.write(f"  Prompt seed: {config.prompt_seed}\n")
        f.write(f"  Experiments per task: {config.num_total_experiments}\n")
        f.write(f"  Success steps required: {config.num_success_steps}\n")
        f.write(f"  Max inference steps: {config.max_inference_steps}\n")
        f.write(f"  Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("\n" + "=" * 60 + "\n\n")

        suites = {}
        for result in results:
            suite = result["task_suite"]
            if suite not in suites:
                suites[suite] = []
            suites[suite].append(result)

        suite_averages = {}
        for suite, suite_results in suites.items():
            valid_results = [r for r in suite_results if r["status"] == "completed" and r["success_rate"] is not None]
            suite_averages[suite] = sum(r["success_rate"] for r in valid_results) / len(valid_results) if valid_results else None

        for suite, suite_results in sorted(suites.items()):
            f.write(f"{suite.upper()}:\n")
            f.write("-" * 40 + "\n")
            suite_results.sort(key=lambda x: x["task_id"])

            for result in suite_results:
                task_id = result["task_id"]
                task_name = result["task_name"]
                success_rate = result["success_rate"]
                successful = result["successful_experiments"]
                total = result["total_experiments"]
                status = result["status"]
                exec_time = result["execution_time"]
                avg_squeeze_pred = result.get("avg_squeeze_pred")
                avg_squeeze_meas = result.get("avg_squeeze_meas")
                task_squeeze_max_mean = result.get("task_squeeze_max_mean")
                task_app_max_mean = result.get("task_app_max_mean")
                task_app_mean_mean = result.get("task_app_mean_mean")
                task_squeeze_max_meas_mean = result.get("task_squeeze_max_meas_mean")
                task_ap_max_meas_mean = result.get("task_ap_max_meas_mean")
                task_ap_mean_meas_mean = result.get("task_ap_mean_meas_mean")

                if success_rate is not None:
                    f.write(f"  Task {task_id} ({task_name}): {success_rate:.2f}% ({successful}/{total}) [{exec_time:.1f}s]\n")
                    # 9 个 Hybrid metric（与终端表头保持一致的命名）
                    # - squeeze_avg_pred / squeeze_avg_meas
                    # - squeeze_max_pred / squeeze_max_meas
                    # - ap_avg_pred / ap_avg_meas
                    # - ap_max_pred / ap_max_meas
                    has_any_hf_metric = any(
                        v is not None
                        for v in [
                            avg_squeeze_pred,
                            avg_squeeze_meas,
                            task_squeeze_max_mean,
                            task_squeeze_max_meas_mean,
                            task_app_mean_mean,
                            task_ap_mean_meas_mean,
                            task_app_max_mean,
                            task_ap_max_meas_mean,
                        ]
                    )
                    if has_any_hf_metric:
                        f.write("    Hybrid metrics (success only, task-level mean over experiments):\n")
                        if avg_squeeze_pred is not None or avg_squeeze_meas is not None:
                            f.write("      ")
                            if avg_squeeze_pred is not None:
                                f.write(f"squeeze_avg_pred={avg_squeeze_pred:.4f} ")
                            else:
                                f.write("squeeze_avg_pred=N/A ")
                            if avg_squeeze_meas is not None:
                                f.write(f"squeeze_avg_meas={avg_squeeze_meas:.4f}")
                            else:
                                f.write("squeeze_avg_meas=N/A")
                            f.write("\n")

                        if (
                            task_squeeze_max_mean is not None
                            or task_squeeze_max_meas_mean is not None
                        ):
                            f.write("      ")
                            if task_squeeze_max_mean is not None:
                                f.write(f"squeeze_max_pred={task_squeeze_max_mean:.4f} ")
                            else:
                                f.write("squeeze_max_pred=N/A ")
                            if task_squeeze_max_meas_mean is not None:
                                f.write(f"squeeze_max_meas={task_squeeze_max_meas_mean:.4f}")
                            else:
                                f.write("squeeze_max_meas=N/A")
                            f.write("\n")

                        if task_app_mean_mean is not None or task_ap_mean_meas_mean is not None:
                            f.write("      ")
                            if task_app_mean_mean is not None:
                                f.write(f"ap_avg_pred={task_app_mean_mean:.4f} ")
                            else:
                                f.write("ap_avg_pred=N/A ")
                            if task_ap_mean_meas_mean is not None:
                                f.write(f"ap_avg_meas={task_ap_mean_meas_mean:.4f}")
                            else:
                                f.write("ap_avg_meas=N/A")
                            f.write("\n")

                        if task_app_max_mean is not None or task_ap_max_meas_mean is not None:
                            f.write("      ")
                            if task_app_max_mean is not None:
                                f.write(f"ap_max_pred={task_app_max_mean:.4f} ")
                            else:
                                f.write("ap_max_pred=N/A ")
                            if task_ap_max_meas_mean is not None:
                                f.write(f"ap_max_meas={task_ap_max_meas_mean:.4f}")
                            else:
                                f.write("ap_max_meas=N/A")
                            f.write("\n")
                    by_adverb = result.get("by_adverb") or {}
                    if by_adverb:
                        f.write("    Adverb metrics (per task):\n")
                        for adv in sorted(by_adverb.keys()):
                            s = by_adverb[adv]
                            sr = s.get("success_rate")
                            n_success = s.get("n_success")
                            n_total = s.get("n_total")
                            f.write(
                                f"      {adv}: SR={sr:.2f}% ({n_success}/{n_total}) "
                                f"AG_pred={_fmt_adverb_cell(s.get('squeeze_avg_pred'))} "
                                f"AG_meas={_fmt_adverb_cell(s.get('squeeze_avg_meas'))} "
                                f"MG_pred={_fmt_adverb_cell(s.get('squeeze_max_pred'))} "
                                f"MG_meas={_fmt_adverb_cell(s.get('squeeze_max_meas'))}\n"
                                if sr is not None
                                else f"      {adv}: N/A\n"
                            )
                else:
                    f.write(f"  Task {task_id} ({task_name}): N/A ({status})\n")

            avg_sr = suite_averages[suite]
            if avg_sr is not None:
                completed_count = len([r for r in suite_results if r["status"] == "completed"])
                f.write(f"\n  Suite Average: {avg_sr:.2f}% ({completed_count}/{len(suite_results)} tasks completed)\n")
            else:
                f.write("\n  Suite Average: N/A (no completed tasks)\n")
            f.write("\n")

        f.write("=" * 60 + "\n")
        f.write("OVERALL SUMMARY\n")
        f.write("=" * 60 + "\n")

        for suite, avg_sr in sorted(suite_averages.items()):
            f.write(f"  {suite}: {avg_sr:.2f}%\n" if avg_sr is not None else f"  {suite}: N/A\n")

        valid_averages = [sr for sr in suite_averages.values() if sr is not None]
        if valid_averages:
            overall_avg = sum(valid_averages) / len(valid_averages)
            f.write(f"\n  Overall Average: {overall_avg:.2f}% ({len(valid_averages)}/{len(suite_averages)} suites)\n")
        else:
            f.write("\n  Overall Average: N/A\n")

        f.write("=" * 60 + "\n")

        suite_adverb = aggregate_by_adverb(results)
        if suite_adverb:
            f.write("\nADVERB SUMMARY (suite aggregate, Tabero-style SR + AG/MG)\n")
            f.write("-" * 60 + "\n")
            for adv in sorted(suite_adverb.keys()):
                s = suite_adverb[adv]
                sr = s.get("success_rate")
                n_success = s.get("n_success")
                n_total = s.get("n_total")
                if sr is None:
                    f.write(f"  {adv}: N/A\n")
                    continue
                f.write(
                    f"  {adv}: SR={sr:.2f}% ({n_success}/{n_total}), "
                    f"AG_pred={_fmt_adverb_cell(s.get('squeeze_avg_pred'))}, "
                    f"AG_meas={_fmt_adverb_cell(s.get('squeeze_avg_meas'))}, "
                    f"MG_pred={_fmt_adverb_cell(s.get('squeeze_max_pred'))}, "
                    f"MG_meas={_fmt_adverb_cell(s.get('squeeze_max_meas'))}\n"
                )
            f.write("\n")

        # 在 TXT 文件最后附上「所有任务」的大表（与终端 print_metrics_ascii_table 一致）
        _write_metrics_ascii_table(f, results, title="metric (all tasks)")

    print(f"Success rates saved to: {output_file}")


def save_grouped_success_rates_txt(
    grouped_results: dict[str, list[dict]],
    output_file: Path,
    config: EvaluationConfig,
) -> None:
    """Write firm/gentle (or custom) group sections into one TXT report."""
    if not grouped_results:
        return

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        f.write("=" * 60 + "\n")
        f.write("POLICY EVALUATION SUMMARY (FIRM vs GENTLE)\n")
        f.write("=" * 60 + "\n\n")
        f.write("Configuration:\n")
        f.write(f"  Policy Model: {config.policy_model}\n")
        f.write(f"  Model Config: {config.model_config}\n")
        f.write(f"  Checkpoint: {config.checkpoint}\n")
        if config.policy_model == "stage2":
            f.write(f"  Stage2 Checkpoint: {config.stage2_checkpoint}\n")
            f.write(f"  Stage2 Config: {config.stage2_config}\n")
            f.write(f"  Stage2 Arch: {config.stage2_arch}\n")
        f.write(f"  Control Mode: {config.control_mode}\n")
        f.write(f"  compare_firm_gentle: {config.compare_firm_gentle}\n")
        f.write(f"  firm_adverbs: {list(config.firm_adverbs)}\n")
        f.write(f"  gentle_adverbs: {list(config.gentle_adverbs)}\n")
        f.write(f"  Experiments per task (per group): {config.num_total_experiments}\n")
        f.write(f"  Prompt seed: {config.prompt_seed}\n")
        f.write(f"  Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("\n")

        # Prefer firm then gentle ordering when present.
        ordered_groups = [g for g in ("firm", "gentle") if g in grouped_results]
        ordered_groups.extend(g for g in grouped_results if g not in ordered_groups)

        for group_name in ordered_groups:
            results = grouped_results[group_name]
            summary = _suite_summary(results)
            f.write("=" * 60 + "\n")
            f.write(f"GROUP: {group_name.upper()}\n")
            f.write("=" * 60 + "\n")
            sample_adverbs = results[0].get("group_adverbs") if results else None
            if sample_adverbs:
                f.write(f"  Sampling pool: {sample_adverbs}\n")
            if summary.get("mean_success_rate") is not None:
                f.write(
                    f"  Suite mean SR: {summary['mean_success_rate']:.2f}% "
                    f"({summary['num_completed']}/{summary['num_tasks']} tasks)\n"
                )
                f.write(f"  Suite mean AG_meas (squeeze_avg_meas): {_fmt_adverb_cell(summary.get('mean_squeeze_avg_meas'))}\n")
                f.write(f"  Suite mean MG_meas (squeeze_max_meas): {_fmt_adverb_cell(summary.get('mean_squeeze_max_meas'))}\n")
            f.write("\n")

            for result in sorted(results, key=lambda r: (r.get("task_suite", ""), r.get("task_id", -1))):
                task_suite = result.get("task_suite")
                task_id = result.get("task_id")
                task_name = result.get("task_name")
                status = result.get("status")
                sr = result.get("success_rate")
                successful = result.get("successful_experiments")
                total = result.get("total_experiments")
                if sr is not None:
                    f.write(
                        f"  [{task_suite} task {task_id}] {task_name}: "
                        f"{sr:.2f}% ({successful}/{total})\n"
                    )
                    f.write(
                        f"    AG_pred={_fmt_adverb_cell(result.get('avg_squeeze_pred'))} "
                        f"AG_meas={_fmt_adverb_cell(result.get('avg_squeeze_meas'))} "
                        f"MG_pred={_fmt_adverb_cell(result.get('task_squeeze_max_mean'))} "
                        f"MG_meas={_fmt_adverb_cell(result.get('task_squeeze_max_meas_mean'))}\n"
                    )
                else:
                    f.write(f"  [{task_suite} task {task_id}] {task_name}: N/A ({status})\n")
            f.write("\n")
            # Full metrics ASCII table for this group (same format as single-pass TXT / terminal).
            _write_metrics_ascii_table(f, results, title=f"{group_name} group metrics")
            f.write("\n")

        if config.compare_firm_gentle and "firm" in grouped_results and "gentle" in grouped_results:
            f.write("=" * 60 + "\n")
            f.write("FIRM vs GENTLE COMPARISON\n")
            f.write("=" * 60 + "\n")
            for group_name in ("firm", "gentle"):
                summary = _suite_summary(grouped_results[group_name])
                f.write(
                    f"  {group_name}: SR={_fmt_adverb_cell(summary.get('mean_success_rate'))}%  "
                    f"AG_meas={_fmt_adverb_cell(summary.get('mean_squeeze_avg_meas'))}  "
                    f"MG_meas={_fmt_adverb_cell(summary.get('mean_squeeze_max_meas'))}\n"
                )
            f.write("\n")

    print(f"Grouped success rates saved to: {output_file}")


def _write_metrics_ascii_table(f, results: list[dict], title: str = "metric") -> None:
    """Write the standard all-tasks metrics ASCII table into an open text file handle."""
    rows: list[list[str]] = []
    for result in results:
        if result.get("status") != "completed":
            continue

        task_suite = result.get("task_suite", "")
        task_id = result.get("task_id", -1)
        success_rate_val = result.get("success_rate")
        avg_squeeze_pred = result.get("avg_squeeze_pred")
        avg_squeeze_meas = result.get("avg_squeeze_meas")
        task_squeeze_max_mean = result.get("task_squeeze_max_mean")
        task_squeeze_max_meas_mean = result.get("task_squeeze_max_meas_mean")
        task_ap_mean_mean = result.get("task_app_mean_mean")
        task_ap_mean_meas_mean = result.get("task_ap_mean_meas_mean")
        task_app_max_mean = result.get("task_app_max_mean")
        task_ap_max_meas_mean = result.get("task_ap_max_meas_mean")

        if isinstance(task_suite, str) and task_suite.startswith("libero_"):
            suite_short = task_suite.split("libero_")[1]
        else:
            suite_short = task_suite
        task_label = f"{suite_short} {task_id}"

        def _fmt(value: Optional[float], digits: int) -> str:
            if value is None:
                return "N/A"
            return f"{value:.{digits}f}"

        sr_display = (success_rate_val / 100.0) if success_rate_val is not None else None
        rows.append(
            [
                task_label,
                _fmt(sr_display, 2),
                _fmt(avg_squeeze_pred, 4),
                _fmt(avg_squeeze_meas, 4),
                _fmt(task_squeeze_max_mean, 4),
                _fmt(task_squeeze_max_meas_mean, 4),
                _fmt(task_ap_mean_mean, 4),
                _fmt(task_ap_mean_meas_mean, 4),
                _fmt(task_app_max_mean, 4),
                _fmt(task_ap_max_meas_mean, 4),
            ]
        )

    if not rows:
        return

    headers = [
        "task id",
        "success_rate",
        "squeeze_avg_pred",
        "squeeze_avg_meas",
        "squeeze_max_pred",
        "squeeze_max_meas",
        "ap_avg_pred",
        "ap_avg_meas",
        "ap_max_pred",
        "ap_max_meas",
    ]
    cols = list(zip(headers, *rows))
    col_widths = [max(len(str(cell)) for cell in col) + 2 for col in cols]

    def _hline() -> str:
        return "+" + "+".join("-" * w for w in col_widths) + "+"

    def _format_row(cells: list[str]) -> str:
        padded: list[str] = []
        for cell, width in zip(cells, col_widths):
            cell_str = str(cell)
            space = width - len(cell_str)
            left = space // 2
            right = space - left
            padded.append(" " * left + cell_str + " " * right)
        return "|" + "|".join(padded) + "|"

    f.write(f"\n=== {title} ===\n\n")
    f.write(_hline() + "\n")
    f.write(_format_row(headers) + "\n")
    f.write(_hline() + "\n")
    for row in rows:
        f.write(_format_row(row) + "\n")
    f.write(_hline() + "\n")


def print_summary(results: list[dict]):
    """Print a summary to console."""
    if not results:
        return

    suites = {}
    for result in results:
        suite = result["task_suite"]
        if suite not in suites:
            suites[suite] = []
        suites[suite].append(result)

    completed_results = [r for r in results if r["status"] == "completed" and r["success_rate"] is not None]

    print(f"\n{'='*60}")
    print("EVALUATION SUMMARY")
    print(f"{'='*60}")
    print(f"Total tasks: {len(results)}")
    print(f"Completed tasks: {len(completed_results)}")
    print(f"Failed tasks: {len([r for r in results if r['status'] == 'failed'])}")
    print(f"Timeout tasks: {len([r for r in results if r['status'] == 'timeout'])}")

    if completed_results:
        success_rates = [r["success_rate"] for r in completed_results]
        avg_success_rate = sum(success_rates) / len(success_rates)
        min_success_rate = min(success_rates)
        max_success_rate = max(success_rates)
        print(f"\nOverall average success rate: {avg_success_rate:.2f}%")
        print(f"Success rate range: {min_success_rate:.2f}% - {max_success_rate:.2f}%")

    print(f"\n{'='*60}")
    print("SUITE AVERAGES")
    print(f"{'='*60}")

    for suite, suite_results in sorted(suites.items()):
        valid_results = [r for r in suite_results if r["status"] == "completed" and r["success_rate"] is not None]
        if valid_results:
            suite_avg = sum(r["success_rate"] for r in valid_results) / len(valid_results)
            print(f"{suite}: {suite_avg:.2f}% ({len(valid_results)}/{len(suite_results)} tasks)")
        else:
            print(f"{suite}: N/A ({len(suite_results)} tasks, none completed)")

    print(f"{'='*60}\n")


def print_metrics_ascii_table(results: list[dict], title: str = "metric"):
    """打印符合用户模板的整体 metrics 表."""
    if not results:
        return

    # 收集已完成任务的核心指标
    rows: list[list[str]] = []
    for result in results:
        if result.get("status") != "completed":
            continue

        task_suite = result.get("task_suite", "")
        task_id = result.get("task_id", -1)
        success_rate = result.get("success_rate")  # 单位：百分比
        avg_squeeze_pred = result.get("avg_squeeze_pred")
        avg_squeeze_meas = result.get("avg_squeeze_meas")
        task_squeeze_max_mean = result.get("task_squeeze_max_mean")
        task_squeeze_max_meas_mean = result.get("task_squeeze_max_meas_mean")
        # 注意：结果字典中统一使用 "task_app_mean_mean" / "task_app_max_mean" 作为 key
        # 这里读取后赋值给 task_ap_* 变量，仅用于表格展示字段名（ap_*）
        task_ap_mean_mean = result.get("task_app_mean_mean")
        task_ap_mean_meas_mean = result.get("task_ap_mean_meas_mean")
        task_ap_max_mean = result.get("task_app_max_mean")
        task_ap_max_meas_mean = result.get("task_ap_max_meas_mean")

        # 任务标签：如 libero_goal -> goal 0
        if isinstance(task_suite, str) and task_suite.startswith("libero_"):
            suite_short = task_suite.split("libero_")[1]
        else:
            suite_short = task_suite
        task_label = f"{suite_short} {task_id}"

        def _fmt(value: Optional[float], digits: int) -> str:
            if value is None:
                return "N/A"
            return f"{value:.{digits}f}"

        # 成功率按 0.x 形式展示：success_rate 本身是百分比
        if success_rate is not None:
            sr_display = success_rate / 100.0
        else:
            sr_display = None

        rows.append(
            [
                task_label,
                _fmt(sr_display, 2),
                _fmt(avg_squeeze_pred, 4),
                _fmt(avg_squeeze_meas, 4),
                _fmt(task_squeeze_max_mean, 4),
                _fmt(task_squeeze_max_meas_mean, 4),
                _fmt(task_ap_mean_mean, 4),
                _fmt(task_ap_mean_meas_mean, 4),
                _fmt(task_ap_max_mean, 4),
                _fmt(task_ap_max_meas_mean, 4),
            ]
        )

    if not rows:
        return

    headers = [
        "task id",
        "success_rate",
        "squeeze_avg_pred",
        "squeeze_avg_meas",
        "squeeze_max_pred",
        "squeeze_max_meas",
        "ap_avg_pred",
        "ap_avg_meas",
        "ap_max_pred",
        "ap_max_meas",
    ]

    cols = list(zip(headers, *rows))
    col_widths = [max(len(str(cell)) for cell in col) + 2 for col in cols]

    def _hline() -> str:
        return "+" + "+".join("-" * w for w in col_widths) + "+"

    def _format_row(cells: list[str]) -> str:
        padded = []
        for cell, width in zip(cells, col_widths):
            cell_str = str(cell)
            space = width - len(cell_str)
            left = space // 2
            right = space - left
            padded.append(" " * left + cell_str + " " * right)
        return "|" + "|".join(padded) + "|"

    print(f"\n=== {title} ===\n")
    print(_hline())
    print(_format_row(headers))
    print(_hline())
    for row in rows:
        print(_format_row(row))
    print(_hline())

    summary = _suite_summary(results)
    if summary.get("mean_success_rate") is not None:
        print(
            f"\n[{title}] mean SR={summary['mean_success_rate']:.2f}% "
            f"({summary['num_completed']}/{summary['num_tasks']} tasks), "
            f"mean AG_meas={_fmt_adverb_cell(summary.get('mean_squeeze_avg_meas'))}, "
            f"mean MG_meas={_fmt_adverb_cell(summary.get('mean_squeeze_max_meas'))}"
        )


def print_adverb_summary_table(
    results: list[dict],
    focus_adverbs: tuple[str, ...] = ("firmly", "gently"),
) -> None:
    """Print suite-level SR + AG/MG grouped by adverb (Tabero-style)."""
    suite_agg = aggregate_by_adverb(results)
    if not suite_agg:
        return

    ordered = [a for a in focus_adverbs if a in suite_agg]
    ordered.extend(a for a in sorted(suite_agg.keys()) if a not in ordered)

    rows: list[list[str]] = []
    for adv in ordered:
        stats = suite_agg[adv]
        n_total = stats.get("n_total") or 0
        n_success = stats.get("n_success") or 0
        sr = stats.get("success_rate")
        rows.append(
            [
                adv,
                f"{sr:.2f}%" if sr is not None else "N/A",
                f"{n_success}/{n_total}",
                _fmt_adverb_cell(stats.get("squeeze_avg_pred")),
                _fmt_adverb_cell(stats.get("squeeze_avg_meas")),
                _fmt_adverb_cell(stats.get("squeeze_max_pred")),
                _fmt_adverb_cell(stats.get("squeeze_max_meas")),
            ]
        )

    headers = [
        "adverb",
        "success_rate",
        "n_success/n_total",
        "AG_pred",
        "AG_meas",
        "MG_pred",
        "MG_meas",
    ]
    cols = list(zip(headers, *rows))
    col_widths = [max(len(str(cell)) for cell in col) + 2 for col in cols]

    def _hline() -> str:
        return "+" + "+".join("-" * w for w in col_widths) + "+"

    def _format_row(cells: list[str]) -> str:
        padded = []
        for cell, width in zip(cells, col_widths):
            cell_str = str(cell)
            space = width - len(cell_str)
            left = space // 2
            right = space - left
            padded.append(" " * left + cell_str + " " * right)
        return "|" + "|".join(padded) + "|"

    print("\n=== adverb metrics (suite aggregate) ===\n")
    print(_hline())
    print(_format_row(headers))
    print(_hline())
    for row in rows:
        print(_format_row(row))
    print(_hline())


def _fmt_adverb_cell(value: Optional[float]) -> str:
    if value is None:
        return "N/A"
    return f"{value:.4f}"


def _fmt_float(value: Optional[float], precision: int = 3) -> str:
    """Format float value for pretty table output."""
    if value is None:
        return "   N/A   "
    return f"{value:.{precision}f}".rjust(9)


def print_live_force_table_header():
    """Print table header for per-task Hybrid metrics."""
    header = [
        "Task",
        "Succ(%)",
        "SqPred",
        "SqMeas",
        "SqMaxPred",
        "SqMaxMeas",
        "ApPred",
        "ApMeas",
        "ApMaxPred",
        "ApMaxMeas",
    ]
    line = " | ".join(h.center(12) for h in header)
    print("\n" + "=" * len(line))
    print(line)
    print("-" * len(line))


def print_live_force_table_row(result: dict):
    """Print one row of Hybrid metrics for a single task.

    列约定（从左到右）：
    - Task: 任务名（形如 "goal task 0"）
    - Succ(%): 成功率
    - SqPred / SqMeas: 预测 / 实测 挤压力平均值（来自 [Hybrid] Task avg ...）
    - SqMaxPred: 预测最大挤压力（单条 demo 内 Top5% 帧均值，再在 task 级取平均）
    - SqMaxMeas: 实测最大挤压力（同样的 Top5% 规则）
    - ApPred: 预测加持力平均值（task 级别）
    - ApMeas: 实测加持力平均值（task 级别）
    - ApMaxPred: 预测最大加持力（单条 demo 内 Top5% 帧均值，再在 task 级取平均）
    - ApMaxMeas: 实测最大加持力（同样的 Top5% 规则）
    """
    task_suite = result.get("task_suite", "")
    task_id = result.get("task_id", -1)

    # 任务标签：优先使用 Libero 风格的简写（例如 "goal task 0"）
    if isinstance(task_suite, str) and task_suite.startswith("libero_"):
        suite_short = task_suite.split("libero_")[1]
    else:
        suite_short = task_suite
    task_label = f"{suite_short} task {task_id}"

    success_rate = result.get("success_rate")
    avg_squeeze_pred = result.get("avg_squeeze_pred")
    avg_squeeze_meas = result.get("avg_squeeze_meas")
    task_squeeze_max_mean = result.get("task_squeeze_max_mean")
    task_squeeze_max_meas_mean = result.get("task_squeeze_max_meas_mean")
    task_ap_mean_mean = result.get("task_app_mean_mean")
    task_ap_mean_meas_mean = result.get("task_ap_mean_meas_mean")
    task_ap_max_mean = result.get("task_app_max_mean")
    task_ap_max_meas_mean = result.get("task_ap_max_meas_mean")

    cols = [
        task_label.ljust(12),
        _fmt_float(success_rate, precision=2),
        _fmt_float(avg_squeeze_pred, precision=4),
        _fmt_float(avg_squeeze_meas, precision=4),
        _fmt_float(task_squeeze_max_mean, precision=4),
        _fmt_float(task_squeeze_max_meas_mean, precision=4),
        _fmt_float(task_ap_mean_mean, precision=4),
        _fmt_float(task_ap_mean_meas_mean, precision=4),
        _fmt_float(task_ap_max_mean, precision=4),
        _fmt_float(task_ap_max_meas_mean, precision=4),
    ]

    print(" | ".join(cols))


def main():
    """Main entry point."""
    config = tyro.cli(EvaluationConfig)
    config.output_dir = TABERO_ROOT / "eval_result" / _result_model_dir(
        config.policy_model, config.stage2_arch
    )
    config.output_dir.mkdir(parents=True, exist_ok=True)

    if config.policy_model == "stage2":
        if config.stage2_checkpoint is None:
            print("Error: --stage2-checkpoint is required when --policy-model stage2")
            return
        if config.control_mode not in ("tactile", "binary"):
            print(
                "Warning: stage2 requires tactile observations; "
                f"control_mode={config.control_mode!r} may fail without tactile_image."
            )

    # 如果用户没有显式传 --hdf5_folder，则尝试从 set_replay_env.sh 导出的 HDF5_TRAJ_SOURCE_DIR 读取
    if config.hdf5_folder is None:
        env_hdf5 = os.environ.get("HDF5_TRAJ_SOURCE_DIR", "").strip()
        if env_hdf5:
            config.hdf5_folder = Path(env_hdf5)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_name = f"{config.policy_model}_{config.control_mode}"
    if config.abs7d:
        model_name += "_abs7d"

    all_task_suites = get_task_suites_and_tasks()

    # 1) 先按 task_suites 过滤 suite
    if config.task_suites:
        task_suites = {k: v for k, v in all_task_suites.items() if k in config.task_suites}
        if not task_suites:
            print(f"Error: No valid task suites found in {config.task_suites}")
            print(f"Available task suites: {list(all_task_suites.keys())}")
            return
    else:
        task_suites = all_task_suites
    # 2) Tabero 子集（默认：只要数据路径是 tabero/tabero_force，就启用；也可用 --use_tabero_tasks 强制启用）
    subset_map = _load_tabero_task_subset(TABERO_ROOT)
    auto_tabero = False
    with suppress(Exception):
        auto_tabero = _should_auto_use_tabero_tasks(
            config.hdf5_folder,
            os.environ.get("REPLAYED_DEMOS_DIR", ""),
        )

    if config.use_tabero_tasks or auto_tabero:
        if not subset_map:
            print("⚠️  [run_task_evaluations] Tabero subset enabled but tabero_tasks.json not found or invalid.")
        for suite, tasks in list(task_suites.items()):
            if suite in subset_map:
                task_suites[suite] = [tid for tid in subset_map[suite] if tid in tasks]
            else:
                task_suites[suite] = tasks

    # 3) 可选：再与 CLI 传入的 task_ids 取交集
    if config.task_ids:
        for suite in task_suites:
            task_suites[suite] = [tid for tid in task_suites[suite] if tid in config.task_ids]

    total_task_count = sum(len(tasks) for tasks in task_suites.values())
    print(f"\n{'='*60}")
    print(f"Starting evaluation with {config.policy_model.upper()}")
    print(f"Control mode: {config.control_mode}")
    print(f"Model config: {config.model_config}")
    print(f"Checkpoint: {config.checkpoint}")
    if config.policy_model == "stage2":
        print(f"Stage2 checkpoint: {config.stage2_checkpoint}")
        print(f"Stage2 arch: {config.stage2_arch}")
        print(f"Stage2 config: {config.stage2_config}")
    if config.abs7d:
        print("abs7d: True")
    print(f"Replan steps: {_effective_replan_steps(config)}")
    print(f"{'='*60}")
    print(f"Will evaluate {total_task_count} tasks across {len(task_suites)} task suites")
    print(f"Task suites: {list(task_suites.keys())}")
    print(f"Experiments per task (per adverb group): {config.num_total_experiments}")
    if config.compare_firm_gentle:
        print(
            "Adverb protocol: FIRM then GENTLE "
            f"(pools {list(config.firm_adverbs)} / {list(config.gentle_adverbs)}); "
            f"total ≈ {total_task_count * 2 * config.num_total_experiments} experiments"
        )
    else:
        print(
            f"Adverb protocol: single pass "
            f"(prompt_adverb={config.prompt_adverb!r}, prompt_adverbs={list(config.prompt_adverbs)})"
        )
    print(f"{'='*60}\n")

    # 4) 可选：按 assembled HDF5 实际存在的任务文件过滤（避免无 HDF5 时退化为默认 reset）
    if config.require_hdf5:
        if config.hdf5_folder is None:
            print("Error: --require_hdf5 requires --hdf5_folder to be set.")
            return
        hdf5_root = Path(config.hdf5_folder)
        if not hdf5_root.exists():
            print(f"Error: hdf5_folder does not exist: {hdf5_root}")
            return
        for suite in list(task_suites.keys()):
            keep: list[int] = []
            for tid in task_suites[suite]:
                pattern = f"{suite}_task{tid}_*_demo.hdf5"
                if list(hdf5_root.glob(pattern)):
                    keep.append(tid)
            task_suites[suite] = keep
        total_task_count = sum(len(tasks) for tasks in task_suites.values())
        print(f"[require_hdf5] After filtering: {total_task_count} tasks\n")

    # Adverb-group protocol:
    # - compare_firm_gentle=True (default): two full sweeps
    #     firm   -> sample from ("firmly", "tightly")
    #     gentle -> sample from ("gently", "softly")
    #   Total = num_tasks * 2 * num_total_experiments
    # - compare_firm_gentle=False: single pass using prompt_adverb / prompt_adverbs
    if config.compare_firm_gentle:
        adverb_group_specs: list[tuple[str, tuple[str, ...]]] = [
            ("firm", tuple(config.firm_adverbs)),
            ("gentle", tuple(config.gentle_adverbs)),
        ]
    else:
        if config.prompt_adverbs:
            adverb_group_specs = [("custom", tuple(config.prompt_adverbs))]
        else:
            adverb_group_specs = [("custom", ())]

    n_passes = len(adverb_group_specs)
    print(
        f"Adverb protocol: {'firm vs gentle (2 passes)' if config.compare_firm_gentle else 'single pass'}\n"
        f"  Passes: {[(name, list(advs) if advs else [config.prompt_adverb or '(none)']) for name, advs in adverb_group_specs]}\n"
        f"  Total task-evals: {total_task_count * n_passes} "
        f"(~{total_task_count * n_passes * config.num_total_experiments} experiments)\n"
    )

    grouped_results: dict[str, list[dict]] = {}
    json_file = config.output_dir / f"success_rates_{model_name}_{timestamp}.json"
    txt_file = config.output_dir / f"success_rates_{model_name}_{timestamp}.txt"

    global_completed = 0
    global_total = total_task_count * n_passes

    for group_name, group_adverbs in adverb_group_specs:
        if group_adverbs:
            group_config = replace(
                config,
                prompt_adverb="",
                prompt_adverbs=group_adverbs,
            )
        else:
            group_config = config

        print(f"\n{'#'*60}")
        print(f"# ADVERB GROUP: {group_name.upper()}")
        print(f"# Sampling pool: {list(group_adverbs) if group_adverbs else [group_config.prompt_adverb]}")
        print(f"{'#'*60}\n")

        group_results: list[dict] = []
        for task_suite, task_ids in sorted(task_suites.items()):
            for task_id in task_ids:
                result = run_single_evaluation(group_config, task_suite, task_id, TABERO_ROOT)
                result["adverb_group"] = group_name
                result["group_adverbs"] = list(group_adverbs) if group_adverbs else [group_config.prompt_adverb]
                group_results.append(result)
                global_completed += 1

                print_metrics_ascii_table(
                    [result],
                    title=f"{group_name} | {task_suite} task {task_id}",
                )
                print(
                    f"\nProgress: {global_completed}/{global_total} task-evals completed "
                    f"(group={group_name})"
                )

        grouped_results[group_name] = group_results

        # Persist after each group so a crash mid-run still keeps finished groups.
        if config.output_format in ["json", "both"]:
            save_success_rates_json(
                group_results,
                json_file,
                config,
                adverb_group=group_name,
                group_adverbs=group_adverbs if group_adverbs else None,
            )

        print_summary(group_results)
        print_metrics_ascii_table(group_results, title=f"{group_name} group metrics")
        print_adverb_summary_table(group_results)

    # Final combined TXT with firm / gentle sections
    if config.output_format in ["txt", "both"]:
        save_grouped_success_rates_txt(grouped_results, txt_file, config)

    # Side-by-side suite means for firm vs gentle
    if config.compare_firm_gentle and len(grouped_results) >= 2:
        print("\n" + "=" * 60)
        print("FIRM vs GENTLE COMPARISON (suite means over completed tasks)")
        print("=" * 60)
        for group_name in ("firm", "gentle"):
            if group_name not in grouped_results:
                continue
            summary = _suite_summary(grouped_results[group_name])
            print(
                f"  {group_name:7s}: SR={_fmt_adverb_cell(summary.get('mean_success_rate'))}%  "
                f"AG_meas={_fmt_adverb_cell(summary.get('mean_squeeze_avg_meas'))}  "
                f"MG_meas={_fmt_adverb_cell(summary.get('mean_squeeze_max_meas'))}  "
                f"({summary.get('num_completed')}/{summary.get('num_tasks')} tasks)"
            )
        print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
