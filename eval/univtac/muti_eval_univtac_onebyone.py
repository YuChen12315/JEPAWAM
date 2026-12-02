#!/usr/bin/env python3
"""顺序评测多个 UniVTAC 任务。每个任务重复 n 次，汇总 SR 的均值和方差。"""
import argparse
import os
import statistics
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from utils.sr_result import load_sr

SCRIPT_DIR = Path(__file__).resolve().parent

# 改这里切换模型。命令行 --runner 会覆盖这项。
DEFAULT_RUNNER = "task1"
DEFAULT_N = 3
DEFAULT_TOTAL_NUM = 100
DEFAULT_SUMMARY = SCRIPT_DIR / "summary.txt"


@dataclass
class RunRecord:
    task: str
    repeat: int
    start_seed: int
    returncode: int
    succ_num: int | None
    test_num: int | None
    sr: float | None


def command_task0(task_name: str, start_seed: int, total_num: int) -> list[str]:
    checkpoint = "/home/ps/yu/Omega-Touch/logs/univtac_DECO_WM_dino_80m_nolatent/univtac_DECO_WM_dino_80m_nolatent_epoch_200_loss_0.072360.pth"
    model_config = "/home/ps/yu/Omega-Touch/config/DACO_WM.yaml"
    return [
        sys.executable,
        "eval_univtac.py",
        "--task_name", task_name,
        "--checkpoint", checkpoint,
        "--model-config", model_config,
        "--select-action", "16",
        "--start-seed", str(start_seed),
        "--total-num", str(total_num),
    ]

def command_task1(task_name: str, start_seed: int, total_num: int) -> list[str]:
    checkpoint = "/home/ps/yu/Omega-Touch/logs/univtac_DECO_WM_dino_0.5b/univtac_DECO_WM_dino_0.5b_epoch_200_loss_6.087295.pth"
    model_config = "/home/ps/yu/Omega-Touch/config/DACO_WM_Large.yaml"
    return [
        sys.executable,
        "eval_univtac.py",
        "--task_name", task_name,
        "--checkpoint", checkpoint,
        "--model-config", model_config,
        "--select-action", "16",
        "--start-seed", str(start_seed),
        "--total-num", str(total_num),
    ]

def command_task2(task_name: str, start_seed: int, total_num: int) -> list[str]:
    """执行单个任务的函数"""
    checkpoint1 = "/home/ps/yu/Omega-Touch/logs/univtac_DECO_WM_dino_0.5b/univtac_DECO_WM_dino_0.5b_epoch_200_loss_6.087295.pth"
    checkpoint2 = "/home/ps/yu/Omega-Touch/logs/univtac_stage2_dino_0.5b_sparsh_base/epoch_0100_loss_0.000012.pth"
    model1_config = "/home/ps/yu/Omega-Touch/config/DACO_WM_Large.yaml"
    return [
        sys.executable,
        "eval_stage2_AR_univtac.py",
        "--task_name", task_name,
        "--checkpoint", checkpoint1,
        "--model-config", model1_config,
        "--stage2-checkpoint", checkpoint2,
        "--start-seed", str(start_seed),
        "--total-num", str(total_num),
    ]

def command_task3(task_name: str, start_seed: int, total_num: int) -> list[str]:
    """执行单个任务的函数"""
    checkpoint1 = "/home/ps/yu/Omega-Touch/logs/univtac_DECO_WM_dino_0.5b/univtac_DECO_WM_dino_0.5b_epoch_200_loss_6.087295.pth"
    checkpoint2 = "/home/ps/yu/Omega-Touch/logs/univtac_stage2_rnn_dino_0.5b_sparsh/best_stage2.pth"
    model1_config = "/home/ps/yu/Omega-Touch/config/DACO_WM_Large.yaml"
    return [
        sys.executable,
        "eval_stage2_RNN_univtac.py",
        "--task_name", task_name,
        "--checkpoint", checkpoint1,
        "--model-config", model1_config,
        "--stage2-checkpoint", checkpoint2,
        "--start-seed", str(start_seed),
        "--total-num", str(total_num),
    ]

def command_task4(task_name: str, start_seed: int, total_num: int) -> list[str]:
    """执行单个任务的函数"""
    checkpoint1 = "/home/ps/yu/Omega-Touch/logs/univtac_DECO_WM_dino_0.5b/univtac_DECO_WM_dino_0.5b_epoch_200_loss_6.087295.pth"
    checkpoint2 = "/home/ps/yu/Omega-Touch/logs/univtac_stage2_tf_dino_0.5b_sparsh_base/epoch_0100_loss_action_0.000004.pth"
    model1_config = "/home/ps/yu/Omega-Touch/config/DACO_WM_Large.yaml"
    return [
        sys.executable,
        "eval_stage2_TF_univtac.py",
        "--task_name", task_name,
        "--checkpoint", checkpoint1,
        "--model-config", model1_config,
        "--stage2-checkpoint", checkpoint2,
        "--start-seed", str(start_seed),
        "--total-num", str(total_num),
    ]

def command_task5(task_name: str, start_seed: int, total_num: int) -> list[str]:
    """执行单个任务的函数"""
    checkpoint1 = "/home/ps/yu/Omega-Touch/logs/univtac_DECO_WM_dino_0.5b/univtac_DECO_WM_dino_0.5b_epoch_200_loss_6.087295.pth"
    checkpoint2 = "/home/ps/yu/Omega-Touch/logs/univtac_stage2_mlp_dino_0.5b_sparsh/best_stage2.pth"
    model1_config = "/home/ps/yu/Omega-Touch/config/DACO_WM_Large.yaml"
    return [
        sys.executable,
        "eval_stage2_MLP_univtac.py",
        "--task_name", task_name,
        "--checkpoint", checkpoint1,
        "--model-config", model1_config,
        "--stage2-checkpoint", checkpoint2,
        "--start-seed", str(start_seed),
        "--total-num", str(total_num),
    ]

def command_task6(task_name: str, start_seed: int, total_num: int) -> list[str]:
    """执行单个任务的函数"""
    checkpoint1 = "/home/ps/yu/Omega-Touch/logs/univtac_DECO_WM_dino_0.5b/univtac_DECO_WM_dino_0.5b_epoch_200_loss_6.087295.pth"
    checkpoint2 = "/home/ps/yu/Omega-Touch/logs/univtac_stage2_wm_dino_0.5b_resnet/best_stage2.pth"
    model1_config = "/home/ps/yu/Omega-Touch/config/DACO_WM_Large.yaml"
    return [
        sys.executable,
        "eval_stage2_WM_univtac.py",
        "--task_name", task_name,
        "--checkpoint", checkpoint1,
        "--model-config", model1_config,
        "--stage2-checkpoint", checkpoint2,
        "--start-seed", str(start_seed),
        "--total-num", str(total_num),
    ]

RUNNERS = {
    "task0": command_task0,
    "task1": command_task1,
    "task2": command_task2,
    "task3": command_task3,
    "task4": command_task4,
    "task5": command_task5,
    "task6": command_task6,
}


def run_once(command: list[str]) -> int:
    """阻塞跑完一次评测。日志由评测脚本自己写，这里只等待它结束。"""
    print(f"命令: {' '.join(command)}")
    return subprocess.run(command, cwd=SCRIPT_DIR).returncode


def _stats(values: list[float]) -> tuple[float | None, float | None, float | None]:
    if not values:
        return None, None, None
    mean = statistics.fmean(values)
    if len(values) < 2:
        return mean, None, None
    variance = statistics.variance(values)
    return mean, variance, variance ** 0.5


def _fmt(value: float | None, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def append_summary(path: Path, text: str) -> None:
    """只追加，不改动文件里已有的汇总。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(text)
        if not text.endswith("\n"):
            handle.write("\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="每个任务重复 n 次，汇总 SR 均值和方差。")
    parser.add_argument("--n", type=int, default=DEFAULT_N, help="每个任务重复次数")
    parser.add_argument("--total-num", type=int, default=DEFAULT_TOTAL_NUM, help="每次评测的 episode 数")
    parser.add_argument("--runner", choices=sorted(RUNNERS), default=DEFAULT_RUNNER)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY, help="汇总文件路径")
    parser.add_argument(
        "--same-seed",
        action="store_true",
        help="每次重复使用相同的 start_seed=0。默认各次使用不重叠的种子区间",
    )
    args = parser.parse_args()
    if args.n < 1:
        parser.error("--n 至少为 1")
    if args.total_num < 1:
        parser.error("--total-num 至少为 1")
    return args


def main() -> None:
    args = parse_args()
    # error_task = ["insert_tube"]
    task_list = ["insert_HDMI", "grasp_classify", "lift_can", "lift_bottle", "pull_out_key", "put_bottle_in_shelf", "insert_hole", "insert_tube"]
    # task_list = ["put_bottle_in_shelf", "insert_HDMI", "lift_can"]

    build_command = RUNNERS[args.runner]
    records: list[RunRecord] = []

    print(
        f"runner={args.runner}  任务数={len(task_list)}  "
        f"每个任务重复={args.n}  每次 episode={args.total_num}"
    )
    print(f"汇总文件: {args.summary.resolve()}（追加，不覆盖已有内容）")
    append_summary(
        args.summary,
        "\n".join(
            [
                "",
                f"========== {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ==========",
                f"runner: {args.runner}",
                f"每个任务重复次数: {args.n}",
                f"每次评测 episode 数: {args.total_num}",
                (
                    "种子: 每次重复都从 start_seed=0 开始。"
                    if args.same_seed
                    else "种子: 第 k 次（k 从 0 起）使用 start_seed = k * episode数，各次种子区间不重叠。"
                ),
                "SR 单位: %。方差和标准差是各次 SR 的样本统计（除以 n-1）；只成功解析到 1 次时方差为 n/a。",
                "",
            ]
        ),
    )

    for task in task_list:
        for repeat in range(args.n):
            start_seed = 0 if args.same_seed else repeat * args.total_num
            print(f"\n正在启动任务: {task}  第 {repeat + 1}/{args.n} 次  start_seed={start_seed}")
            fd, result_name = tempfile.mkstemp(prefix="univtac_sr_", suffix=".json")
            os.close(fd)
            result_path = Path(result_name)
            command = build_command(task, start_seed, args.total_num)
            command += ["--result-json", str(result_path)]
            returncode = run_once(command)
            try:
                parsed = load_sr(result_path)
            finally:
                result_path.unlink(missing_ok=True)
            if parsed is None:
                succ_num, test_num, sr = None, None, None
                print(f"任务 {task} 第 {repeat + 1} 次没有返回成功率，returncode={returncode}\n")
            else:
                succ_num, test_num, sr = parsed
                print(f"任务 {task} 第 {repeat + 1} 次 SR={sr:.2f}% ({succ_num}/{test_num})\n")
            record = RunRecord(
                task=task,
                repeat=repeat + 1,
                start_seed=start_seed,
                returncode=returncode,
                succ_num=succ_num,
                test_num=test_num,
                sr=sr,
            )
            records.append(record)
            if record.sr is None:
                detail = f"未返回成功率 (returncode={record.returncode})"
            else:
                detail = (
                    f"{record.succ_num}/{record.test_num} ({record.sr:.2f}%) "
                    f"returncode={record.returncode}"
                )
            append_summary(
                args.summary,
                f"{record.task}  repeat={record.repeat}  start_seed={record.start_seed}  {detail}",
            )

        task_records = [item for item in records if item.task == task]
        srs = [item.sr for item in task_records if item.sr is not None]
        mean, variance, std = _stats(srs)
        run_text = ", ".join("FAIL" if item.sr is None else f"{item.sr:.2f}" for item in task_records)
        append_summary(
            args.summary,
            (
                f"{task}  valid={len(srs)}  mean={_fmt(mean)}  "
                f"var={_fmt(variance, 4)}  std={_fmt(std)}  runs={run_text}"
            ),
        )

    task_means = []
    for task in task_list:
        srs = [item.sr for item in records if item.task == task and item.sr is not None]
        mean, _, _ = _stats(srs)
        if mean is not None:
            task_means.append(mean)
    overall = f"{statistics.fmean(task_means):.2f}" if task_means else "n/a"
    append_summary(args.summary, f"各任务 SR 均值的平均: {overall}\n")

    print(f"所有任务已顺序执行完毕。汇总已追加到 {args.summary.resolve()}")


if __name__ == "__main__":
    main()
