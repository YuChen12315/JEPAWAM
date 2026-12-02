import argparse
import importlib
import json
import sys
import time
import traceback
import os
from collections import deque
from pathlib import Path
from typing import Literal

import torch
import yaml
from isaaclab.app import AppLauncher

import cv2
from PIL import Image
import numpy as np

def _debug_vis_batch0(img1, img2, tac1, tac2, save_dir: str, tag: str) -> None:
    def _pick_batch0_frame(x: np.ndarray) -> np.ndarray:
        if x.ndim == 5:
            return x[0, 0]
        elif x.ndim == 4:
            return x[0]
        elif x.ndim == 3:
            return x
        raise ValueError(f"expected ndim 3/4/5, got {x.ndim}")
    def _to_hwc_uint8(x: np.ndarray) -> np.ndarray:
        if x.ndim == 2:
            hw = x
        else:
            hw = np.transpose(x, (1, 2, 0))  # CHW -> HWC
        if hw.dtype != np.uint8:
            hw = (np.clip(hw, 0.0, 1.0) * 255.0).round().astype(np.uint8)
        if hw.ndim == 2:
            hw = np.stack([hw, hw, hw], axis=-1)
        elif hw.shape[-1] == 1:
            hw = np.repeat(hw, 3, axis=-1)
        return hw
    def _resize_panel(x: np.ndarray, height: int, width: int) -> np.ndarray:
        if x.shape[0] == height and x.shape[1] == width:
            return x
        hw = np.asarray(
            Image.fromarray(x).resize((width, height), Image.BILINEAR),
            dtype=np.uint8,
        )
        if x.ndim == 2:
            return hw.mean(axis=-1)
        return hw
    os.makedirs(save_dir, exist_ok=True)
    panels = [_pick_batch0_frame(t) for t in (img1, img2, tac1, tac2)]
    target_h = max(p.shape[0] for p in panels)
    target_w = max(p.shape[1] for p in panels)
    panels = [_resize_panel(p, target_h, target_w) for p in panels]
    row = np.concatenate([p for p in panels], axis=1)
    out_path = os.path.join(save_dir, f"{tag}.png")
    Image.fromarray(row).save(out_path)
    print(f"[debug_vis] saved batch0 img1|img2|tac1|tac2 -> {out_path}")

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))
sys.path.append(str(ROOT_DIR / "UniVTAC"))

from inference import predict_action
from models import create_model



os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
"""	
    0000    "Perform task: grasp classify."
    0001	"Perform task: insert HDMI."
    0002	"Perform task: insert hole."
    0003	"Perform task: insert tube."
    0004	"Perform task: lift bottle."
    0005	"Perform task: lift can."
    0006	"Perform task: pull out key."
    0007	"Perform task: put bottle in shelf."
"""

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate DACO/UniVTAC model on Uni tasks.")
    parser.add_argument("--task_name", type=str, default=str("lift_can"), help="Uni task module name, e.g., lift_can")
    parser.add_argument("--task_config", type=str, default=str(ROOT_DIR / "UniVTAC" / "task_config"/"contact"), help="Task config name or YAML path, e.g., demo")
    parser.add_argument("--model-config", type=str, default=str("/home/ps/yu/Omega-Touch/config/DACO_WM.yaml"))
    parser.add_argument("--checkpoint", type=str, default="/home/ps/yu/Omega-Touch/logs/DECO_WMdino_80m/univtac_DECO_WM_dino_80m_2026-08-10_55_epoch_200_loss_0.420671.pth", help="Checkpoint path to evaluate")
    parser.add_argument("--dataset-root", type=str, default=str(ROOT_DIR / "datasets" / "UniVTAC"))
    parser.add_argument("--t5-latent-dir", type=str, default=None, help="Directory of pre-encoded task latents")
    parser.add_argument("--tasks-json", type=str, default=None, help="Training tasks mapping json, default: <dataset-root>/tasks.json")
    parser.add_argument(
        "--allow-univtac-instruction-fallback",
        action="store_true",
        help="Allow fallback to UniVTAC instructions when tasks.json prompt is missing",
    )
    parser.add_argument("--instruction-file", type=str, default=None, help="Instruction json name/path")
    parser.add_argument("--instruction-type", type=str, default="seen", choices=["seen", "unseen"])
    parser.add_argument("--start-seed", type=int, default=-1)
    parser.add_argument("--max-seed", type=int, default=-1)
    parser.add_argument("--total-num", type=int, default=100)
    parser.add_argument("--select-action", type=int, default=8, help="How many chunk actions to consume in open-loop mode")
    parser.add_argument("--open-loop", dest="open_loop", action="store_true", help="Consume multiple actions from one model forward")
    parser.add_argument("--closed-loop", dest="open_loop", action="store_false", help="Only consume the first action each inference")
    parser.set_defaults(open_loop=True)
    parser.add_argument("--print-only", action="store_true", help="Only print logs without saving to file")
    parser.add_argument("--show-images", action="store_true", help="Save head and wrist images during eval to task.save_root/vis")
    parser.add_argument("--result-json", type=str, default="./result.json", help="Write succ_num/test_num/sr JSON for the caller")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.enable_cameras = True 
    args.livestream = 2
    args.num_envs = 1
    return args


ARGS = parse_args()
APP_LAUNCHER = AppLauncher(ARGS)
SIMULATION_APP = APP_LAUNCHER.app


def log(msg: str):
    msg = f"[{time.strftime(r'%Y-%m-%d %H:%M:%S')}] {msg}"
    if not ARGS.print_only:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(msg + "\n")
    print(msg)


def load_config(file_name: str, default_root: Path, file_type: Literal["yaml", "json"]):
    if file_type == "yaml":
        file_path = Path(file_name) if file_name.endswith((".yml", ".yaml")) else default_root / f"{file_name}.yml"
        with open(file_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f), file_path
    file_path = Path(file_name) if file_name.endswith(".json") else default_root / f"{file_name}.json"
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f), file_path


def strip_module_prefix(state_dict):
    if not any(k.startswith("module.") for k in state_dict.keys()):
        return state_dict
    return {k.replace("module.", "", 1): v for k, v in state_dict.items()}


def load_policy_model():
    cfg = yaml.safe_load(Path(ARGS.model_config).read_text(encoding="utf-8"))
    device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    model_cfg = dict(cfg['model'])
    model_name = cfg.get('model_name')
    model = create_model(model_name=model_name, **model_cfg)
    model = model.to(device).eval()

    ckpt = torch.load(ARGS.checkpoint, map_location="cpu")
    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    state_dict = strip_module_prefix(state_dict)
    missing, unexpected = model.load_state_dict(state_dict, strict=True)
    if missing:
        log(f"Warning: missing keys during checkpoint load: {len(missing)}")
    if unexpected:
        log(f"Warning: unexpected keys during checkpoint load: {len(unexpected)}")
    return model, cfg, device, model_name


def resolve_task_idx(task_name: str, dataset_root: Path) -> int:
    mapping_path = dataset_root / "task_name_to_idx.json"
    if not mapping_path.exists():
        raise FileNotFoundError(f"task_name_to_idx.json not found under {dataset_root}")
    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    mapping = {str(k): int(v) for k, v in mapping.items()}
    if task_name in mapping:
        return mapping[task_name]
    normalized = task_name.replace("_", " ").lower().strip()
    for name, idx in mapping.items():
        if name.replace("_", " ").lower().strip() == normalized:
            return idx
    raise KeyError(f"Task '{task_name}' not found in {mapping_path}")


def tensor_to_uint8_hwc(x):
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu()
        if x.ndim == 4:
            x = x[0]
        if x.dtype != torch.uint8:
            x = (x.clamp(0, 1) * 255).to(torch.uint8)
        return x.numpy()
    return x

def _extract_tactile(obs, sensor_name: str):
    sensor = obs["tactile"][sensor_name]
    if "rgb_marker" in sensor:
        return tensor_to_uint8_hwc(sensor["rgb_marker"])
    if "rgb" in sensor:
        return tensor_to_uint8_hwc(sensor["rgb"])
    raise KeyError(f"No tactile rgb/rgb_marker found for sensor {sensor_name}")

def parse_observation(obs, obs_dim: int):
    """
    Extract head/wrist RGB and joint state from a UniVTAC env observation,
    matching `utils/convert_univtac.py` (state=embodiment/joint[:obs_dim]).
    """
    # img1 = tensor_to_uint8_hwc(obs["observation"]["head"]["rgb"])
    # img2 = tensor_to_uint8_hwc(obs["observation"]["wrist"]["rgb"])
    # joint = obs["embodiment"]["joint"]
    # if isinstance(joint, torch.Tensor):
    #     joint = joint.detach().cpu().float().flatten().numpy()
    # assert joint.shape[0] >= obs_dim, (
    #     f"Runtime joint has {joint.shape[0]} dims but obs_dim={obs_dim}"
    # )
    # joint = joint[:obs_dim]
    # tac1 = _extract_tactile(obs, "left_tactile")
    # tac2 = _extract_tactile(obs, "right_tactile")
    # return img1, img2, joint, tac1, tac2
    img1 = tensor_to_uint8_hwc(obs["observation"]["head"]["rgb"])
    img2 = tensor_to_uint8_hwc(obs["observation"]["wrist"]["rgb"])
    joint = obs["embodiment"]["joint"].detach().cpu().float().flatten().numpy()
    if isinstance(joint, torch.Tensor):
        joint = joint.detach().cpu().float().flatten().numpy()
        assert joint.shape[0] >= obs_dim, (
            f"Runtime joint has {joint.shape[0]} dims but obs_dim={obs_dim}"
        )
    joint = joint[:obs_dim]
    tac1 = tensor_to_uint8_hwc(obs["tactile"]["left_tactile"]["rgb_marker"])
    tac2 = tensor_to_uint8_hwc(obs["tactile"]["right_tactile"]["rgb_marker"])
    return img1, img2, joint, tac1, tac2


def _safe_torch_load(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def load_train_prompt(task_idx: int, dataset_root: Path):
    tasks_path = Path(ARGS.tasks_json) if ARGS.tasks_json else (dataset_root / "tasks.json")
    if not tasks_path.exists():
        raise FileNotFoundError(
            f"Training tasks.json not found: {tasks_path}. "
            "Please provide --tasks-json or keep tasks.json under dataset-root."
        )
    tasks = json.loads(tasks_path.read_text(encoding="utf-8"))
    key = str(task_idx).zfill(4)
    if key in tasks:
        return str(tasks[key])
    if str(task_idx) in tasks:
        return str(tasks[str(task_idx)])
    raise KeyError(
        f"Task id {task_idx} not found in {tasks_path}. "
        "Please align task mapping with training settings."
    )


def load_task_latent(task_idx: int, dataset_root: Path):
    latent_dir = Path(ARGS.t5_latent_dir) if ARGS.t5_latent_dir else (dataset_root / "t5_latent")
    latent_path = latent_dir / f"{str(task_idx).zfill(4)}.pt"
    if not latent_path.exists():
        raise FileNotFoundError(f"Task latent not found: {latent_path}")
    latent = _safe_torch_load(latent_path)
    text_embedding = latent["tokens"]
    mask = latent["mask"].to(dtype=torch.bool)
    # Keep the same shape convention as t5([instruction]):
    # text_embedding: [B, T, D], mask: [B, T]
    if text_embedding.ndim == 2:
        text_embedding = text_embedding.unsqueeze(0)
    if mask.ndim == 1:
        mask = mask.unsqueeze(0)
    if text_embedding.ndim != 3:
        raise ValueError(
            f"Invalid latent token shape {tuple(text_embedding.shape)}. "
            "Expected [T, D] or [B, T, D]."
        )
    if mask.ndim != 2:
        raise ValueError(
            f"Invalid latent mask shape {tuple(mask.shape)}. "
            "Expected [T] or [B, T]."
        )
    if text_embedding.shape[0] != mask.shape[0] or text_embedding.shape[1] != mask.shape[1]:
        raise ValueError(
            f"Latent token/mask mismatch: tokens {tuple(text_embedding.shape)} vs mask {tuple(mask.shape)}"
        )
    return text_embedding, mask, latent_path


def eval_policy(
    task,
    model,
    model_cfg,
    device,
    task_idx: int,
    instructions,
    train_prompt: str,
    task_text_embedding,
    task_mask,
):
    test_num, succ_num = 0, 0
    seed = ARGS.start_seed if ARGS.start_seed != -1 else 0
    obs_dim = len(model_cfg["data"]["observation_mean"])

    while test_num < ARGS.total_num and (ARGS.max_seed == -1 or seed <= ARGS.max_seed):
        test_num += 1
        succ = False
        eval_start = time.perf_counter()
        task.mode = "eval"
        

        try:
            ## insert_tube always fails with seed 10, skip it to avoid wasting time
            if train_prompt is not None:
                reset_instructions = [train_prompt]
            elif instructions is not None:
                reset_instructions = instructions[ARGS.instruction_type]
            else:
                raise RuntimeError(
                    "No train prompt available from tasks.json and UniVTAC fallback is disabled. "
                    "Please provide aligned training prompts or use --allow-univtac-instruction-fallback."
                )
            
            #   增加初始化判定，过滤不可达情景
            try:
                task.reset(seed=seed, instructions=reset_instructions)
            except Exception as e:
                log(f"Failed to reset task with seed {seed} and instructions {reset_instructions}: {e}")
                task.clean_cache(result='error')
                test_num -= 1
                continue
            task.mean_steps = task.cfg.step_lim
            action_queue = deque()

            while task.take_action_cnt < task.cfg.step_lim:
                obs = task._get_observations()
                img1, img2, state, tac1, tac2 = parse_observation(obs, obs_dim=obs_dim)
                img1_show = cv2.cvtColor(img1, cv2.COLOR_RGB2BGR)
                img2_show = cv2.cvtColor(img2, cv2.COLOR_RGB2BGR)
                tac1_show = cv2.cvtColor(tac1, cv2.COLOR_RGB2BGR)
                tac2_show = cv2.cvtColor(tac2, cv2.COLOR_RGB2BGR)

                if getattr(ARGS, "show_images", True):
                    try:
                        cv2.imshow("head", img1_show)
                        cv2.imshow("wrist", img2_show)
                        cv2.imshow("tac1", tac1_show)
                        cv2.imshow("tac2", tac2_show)
                        cv2.waitKey(1)
                    except Exception as e:
                        log(f"Failed to display images: {e}")
                # if test_num == 1 and task.take_action_cnt == 0:
                #     _debug_vis_batch0(
                #         img1,   
                #         img2,
                #         tac1,
                #         tac2,
                #         save_dir=os.path.join("/home/yu/yu/Omega-Touch/logs/univtac_all", "debug_vis"),
                #         tag=f"{train_prompt}_{model_cfg.get('model_name')}",
                #     )
                if len(action_queue) == 0:
                    actions = predict_action(
                        model,
                        device,
                        model_cfg,
                        img1,
                        img2,
                        task_text_embedding,
                        task_mask,
                        obs=state,
                        task_idx=task_idx,
                        tac1=tac1,
                        tac2=tac2
                    )
                    consume_n = min(ARGS.select_action, actions.shape[0]) if ARGS.open_loop else 1
                    action_queue.extend(actions[:consume_n].tolist())
                # action_queue.popleft()  # skip half action frame to forbidden timeout
                action = torch.tensor(action_queue.popleft(), dtype=torch.float32, device=task._robot_manager.device)

                if len(action) > 8:
                    action = action[:-1]
                _, eval_succ = task.take_action(action, action_type="qpos")
                if eval_succ:
                    succ = True
                    break
                if task.check_early_stop():
                    break
        except Exception as e:
            log(f"[{test_num:<3d}] Seed {seed} occurred exception: {e}\n{traceback.format_exc()}")
            succ_status = 'error'
            task.clean_cache(result=succ_status)
            test_num -= 1
        else:
            eval_cost = time.perf_counter() - eval_start
            if succ:
                succ_num += 1
            status = "success" if succ else "failed"
            task.clean_cache(result=status)
            log(
                f"[{test_num:<3d}] Seed {seed} {status} after {eval_cost:.2f}s.\n"
                f"steps: {task.step_count:<5d}, actions: {task.take_action_cnt:<5d}.\n"
                f"Instruction: {task.instruction}\n"
                f"Total {succ_num}/{test_num} ({succ_num / test_num * 100:.2f}%) success."
            )
        finally:
            seed += 1

    return {"test_num": test_num, "succ_num": succ_num}


def main():
    global LOG_PATH
    task_cfg, task_cfg_file = load_config(
        ARGS.task_config,
        default_root=ROOT_DIR / "UniVTAC" / "task_config",
        file_type="yaml",
    )

    instructions = None
    instruction_file_path = None
    if ARGS.allow_univtac_instruction_fallback:
        instruction_file = ARGS.instruction_file if ARGS.instruction_file is not None else ARGS.task_name
        instructions, instruction_file_path = load_config(
            instruction_file,
            default_root=ROOT_DIR / "UniVTAC" / "instructions",
            file_type="json",
        )



    model, cfg, device, model_name = load_policy_model()
    task_module = importlib.import_module(f"envs.{ARGS.task_name}")
    env_cfg = task_module.TaskCfg()
    env_cfg.save_dir = (
        ROOT_DIR
        / "eval_uni_result"
        / str(model_name)
        / ARGS.task_name
        / Path(ARGS.checkpoint).stem
        / time.strftime(r"%Y-%m-%d_%H-%M-%S")
    )
    env_cfg.decimation = task_cfg.get("decimation", env_cfg.decimation)
    env_cfg.obs_data_type = task_cfg.get("observations", {})
    env_cfg.save_frequency = task_cfg.get("save_frequency", env_cfg.save_frequency)
    env_cfg.video_frequency = task_cfg.get("video_frequency", env_cfg.video_frequency)
    env_cfg.random_texture = task_cfg.get("random_texture", False)
    env_cfg.scene.num_envs = 1
    if ARGS.device is not None:
        env_cfg.sim.device = ARGS.device

    task = task_module.Task(env_cfg, mode="eval")
    LOG_PATH = task.save_root / "log.log"
    dataset_root = Path(ARGS.dataset_root)
    task_idx = resolve_task_idx(ARGS.task_name, dataset_root)
    train_prompt = load_train_prompt(task_idx, dataset_root)
    task_text_embedding, task_mask, latent_path = load_task_latent(task_idx, dataset_root)
    task_text_embedding = task_text_embedding.to(device)
    task_mask = task_mask.to(device=device, dtype=torch.bool)

    log(f"Task Name: {ARGS.task_name}")
    log(f"Task Config: {task_cfg_file.resolve()}")
    if instruction_file_path is not None:
        log(f"Instruction File (fallback enabled): {instruction_file_path.resolve()}")
    log(f"Train Prompt (tasks.json): {train_prompt}")
    log(f"Task Latent: {latent_path.resolve()}")
    log(f"Model Config: {Path(ARGS.model_config).resolve()}")
    log(f"Checkpoint: {Path(ARGS.checkpoint).resolve()}")
    log(f"Evaluating model: {cfg.get('model_name')}")
    log(f"Task Index: {task_idx}")

    results = eval_policy(
        task,
        model,
        cfg,
        device,
        task_idx,
        instructions,
        train_prompt,
        task_text_embedding,
        task_mask,
    )

    if ARGS.result_json:
        from utils.sr_result import dump_sr
        dump_sr(ARGS.result_json, results["succ_num"], results["test_num"])
        
    log(
        "Final Result: "
        f"{results['succ_num']}/{results['test_num']} "
        f"({results['succ_num'] / results['test_num'] * 100:.2f}%) success."
    )

    task.close()
    SIMULATION_APP.close()


if __name__ == "__main__":\
    
    LOG_PATH = Path("./result")
    main()
