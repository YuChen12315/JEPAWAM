import argparse
import importlib
import json
import os
import sys
import time
import traceback
from contextlib import nullcontext
from pathlib import Path
from typing import Literal
import cv2
from collections import deque


from isaaclab.app import AppLauncher

from PIL import Image
import numpy as np

# Import torch / vision / models only after Isaac Sim is launched.
import torch
import yaml
from PIL import Image
from torchvision.transforms import v2 as transforms

from inference import letterbox
from models.DECO_WM import modeling
from models.stage2_ar import LightweightAutoregressiveTactileCorrector, Omega_Tac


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


os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Stage2 close-loop model on UniVTAC tasks.")
    parser.add_argument("--task_name", type=str, default=str("lift_can"), help="Uni task module name, e.g., lift_can")
    parser.add_argument("--task_config", type=str, default=str(ROOT_DIR / "UniVTAC" / "task_config"/"contact"), help="Task config name or YAML path, e.g., demo")
    parser.add_argument("--model-config", type=str, default=str("/home/ps/yu/Omega-Touch/config/DACO_WM_Large.yaml"))
    parser.add_argument("--checkpoint", type=str, default="/home/ps/yu/Omega-Touch/logs/univtac_DECO_WM_dino_0.5b/univtac_DECO_WM_dino_0.5b_epoch_200_loss_6.087295.pth", help="Stage1 checkpoint path")
    parser.add_argument("--stage2-checkpoint", type=str, default="/home/ps/yu/Omega-Touch/logs/univtac_stage2_dino_0.5b_sparsh_base/epoch_0100_loss_0.000012.pth", help="Stage2 checkpoint path")
    parser.add_argument("--dataset-root", type=str, default=str(ROOT_DIR / "datasets" / "UniVTAC"))
    parser.add_argument("--t5-latent-dir", type=str, default=None, help="Directory of pre-encoded task latents")
    parser.add_argument("--tasks-json", type=str, default=None, help="Training tasks mapping json")
    parser.add_argument("--start-seed", type=int, default=-1)
    parser.add_argument("--max-seed", type=int, default=-1)
    parser.add_argument("--total-num", type=int, default=100)
    parser.add_argument("--print-only", action="store_true")
    parser.add_argument("--show-images", action="store_true", help="Save head and wrist images during eval to task.save_root/vis")
    parser.add_argument("--result-json", type=str, default="./result.json", help="Write succ_num/test_num/sr JSON for the caller")
    
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    # Headless server defaults to no livestream. If user explicitly passes
    # a livestream value, keep the user setting.
    args.enable_cameras = True 
    # args.livestream = 2
    args.livestream = 2
    args.num_envs = 1
    return args

ARGS = parse_args()
if getattr(ARGS, "headless", False):
    os.environ.setdefault("UNIVTAC_DISABLE_UI", "1")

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


def _safe_torch_load(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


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


def build_test_transform(model_cfg, stage2_cfg):
    img_size = stage2_cfg.get("img_size", model_cfg["data"]["img_size"])
    tac_size = stage2_cfg.get("tac_size", img_size)
    resize_transform = letterbox(size=img_size[0])
    img_transform = transforms.Compose(
        [
            resize_transform,
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Normalize(mean=model_cfg["data"]["img_mean"], std=model_cfg["data"]["img_std"]),
        ]
    )
    tac_resize_transform = letterbox(size=tac_size[0])
    tac_transform = transforms.Compose(
        [
            tac_resize_transform,
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Normalize(mean=model_cfg["data"]["img_mean"], std=model_cfg["data"]["img_std"]),
        ]
    )
    return img_transform, tac_transform


def load_models(device):
    stage1_cfg = yaml.safe_load(Path(ARGS.model_config).read_text(encoding="utf-8"))
    stage1 = modeling(**stage1_cfg["model"]).to(device).eval()
    ckpt = torch.load(ARGS.checkpoint, map_location="cpu")
    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    state_dict = strip_module_prefix(state_dict)
    missing, unexpected = stage1.load_state_dict(state_dict, strict=True)
    if missing:
        log(f"Warning: missing keys during stage1 checkpoint load: {len(missing)}")
    if unexpected:
        log(f"Warning: unexpected keys during stage1 checkpoint load: {len(unexpected)}")

    stage2_ckpt = _safe_torch_load(Path(ARGS.stage2_checkpoint))
    if "cfg" not in stage2_ckpt:
        raise KeyError("stage2 checkpoint does not contain 'cfg'")
    stage2_cfg = dict(stage2_ckpt["cfg"])
    stage2 = LightweightAutoregressiveTactileCorrector(stage2_cfg).to(device).eval()
    stage2_state = stage2_ckpt["stage2_model"] if isinstance(stage2_ckpt, dict) and "stage2_model" in stage2_ckpt else stage2_ckpt
    stage2_state = strip_module_prefix(stage2_state)
    missing, unexpected = stage2.load_state_dict(stage2_state, strict=True)
    if missing:
        log(f"Warning: missing keys during stage1 checkpoint load: {len(missing)}")
    if unexpected:
        log(f"Warning: unexpected keys during stage1 checkpoint load: {len(unexpected)}")
    stage1_cfg["data"]["tac_size"] = stage2_cfg["tac_size"]
    return stage1, stage1_cfg, stage2, stage2_cfg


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
    img1 = tensor_to_uint8_hwc(obs["observation"]["head"]["rgb"])
    img2 = tensor_to_uint8_hwc(obs["observation"]["wrist"]["rgb"])
    tac1 = _extract_tactile(obs, "left_tactile")
    tac2 = _extract_tactile(obs, "right_tactile")
    joint = obs["embodiment"]["joint"]
    if isinstance(joint, torch.Tensor):
        joint = joint.detach().cpu().float().flatten().numpy()
    assert joint.shape[0] >= obs_dim, (
        f"Runtime joint has {joint.shape[0]} dims but training obs_dim={obs_dim}"
    )
    return img1, img2, tac1, tac2, joint[:obs_dim]


def eval_policy(task, model: Omega_Tac, stage1_cfg, stage2_cfg, device, train_prompt, task_text_embedding, task_mask):
    """
    Args:
        model: Omega_Tac 实例，已包含 stage1 和 stage2
    """
    test_num, succ_num = 0, 0
    seed = ARGS.start_seed if ARGS.start_seed != -1 else 0
    obs_dim = len(stage1_cfg["data"]["observation_mean"])

    while test_num < ARGS.total_num and (ARGS.max_seed == -1 or seed <= ARGS.max_seed):
        test_num += 1
        succ = False
        eval_start = time.perf_counter()
        task.mode = "eval"

        try:
            if train_prompt is not None:
                reset_instructions = [train_prompt]
            else:
                raise RuntimeError(
                    "No train prompt available from tasks.json and UniVTAC fallback is disabled. "
                    "Please provide aligned training prompts or use --allow-univtac-instruction-fallback."
                )
            #   增加初始化判定，过滤不可达情景
            try:
                task.reset(seed=seed, instructions=reset_instructions)
                tac1_hist = deque(maxlen=5)
                tac2_hist = deque(maxlen=5)
            except Exception as e:
                log(f"Failed to reset task with seed {seed} and instructions {reset_instructions}: {e}")
                task.clean_cache(result='error')
                test_num -= 1
                continue
            task.mean_steps = task.cfg.step_lim
            
            # 每个 episode 开始前重置模型历史状态
            model._reset()

            # ========== 正式推理阶段 ==========
            cnt = 0
            while task.take_action_cnt < task.cfg.step_lim:
                cnt += 1
                obs = task._get_observations()
                img1, img2, tac1, tac2, state = parse_observation(obs, obs_dim=obs_dim)
                if len(tac1_hist) == 0:
                    for _ in range(5):
                        tac1_hist.append(tac1)
                        tac2_hist.append(tac2)
                    tac1_t_5 = tac1
                    tac2_t_5 = tac2
                else:
                    tac1_t_5 = tac1_hist.popleft()
                    tac2_t_5 = tac2_hist.popleft()
                    tac1_hist.append(tac1)
                    tac2_hist.append(tac2)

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
                #         img1_np,   
                #         img2_np,
                #         tac1_np,
                #         tac2_np,
                #         save_dir=os.path.join("./logs/univtac_all_stage2_ar_2026-06-27_11", "debug_vis"),
                #         tag=f"task: {train_prompt}_AR_batch0",
                #     )
                # 调用封装好的推理接口
                action = model.predict_action(
                    img1=img1,
                    img2=img2,
                    obs_state=state,
                    tac1_np=tac1,
                    tac2_np=tac2,
                    tac1_t_5_np=tac1_t_5, 
                    tac2_t_5_np=tac2_t_5, 
                    task_text_embedding=task_text_embedding,
                    task_mask=task_mask,
                )

                action_sim = action.detach().clone().squeeze().to(dtype=torch.float32, device=task._robot_manager.device)
                _, eval_succ = task.take_action(action_sim, action_type="qpos")
                if eval_succ:
                    succ = True
                    break
                if task.check_early_stop():
                    break

        except Exception as e:
            log(f"[{test_num:<3d}] Seed {seed} exception: {e}\n{traceback.format_exc()}")
            task.clean_cache(result="error")
            test_num -= 1
            
        finally:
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
            seed += 1

    return {"test_num": test_num, "succ_num": succ_num}

def main():
    global LOG_PATH
    task_cfg, task_cfg_file = load_config(
        ARGS.task_config,
        default_root=ROOT_DIR / "UniVTAC" / "task_config",
        file_type="yaml",
    )

    task_module = importlib.import_module(f"envs.{ARGS.task_name}")
    env_cfg = task_module.TaskCfg()
    env_cfg.save_dir = (
        ROOT_DIR
        / "eval_uni_result"
        / "stage2_ar"
        / ARGS.task_name
        / Path(ARGS.stage2_checkpoint).stem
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

    device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    stage1, stage1_cfg, stage2, stage2_cfg = load_models(device)
    task_text_embedding = task_text_embedding.to(device)
    task_mask = task_mask.to(device=device, dtype=torch.bool)

    log(f"Task Name: {ARGS.task_name}")
    log(f"Task Config: {task_cfg_file.resolve()}")
    log(f"Headless: {getattr(ARGS, 'headless', False)}, livestream: {getattr(ARGS, 'livestream', None)}")
    log(
        "Tactile update: eval uses lazy refresh by default "
        "(set UNIVTAC_TAC_FORCE_RECOMPUTE=1 to force every step)."
    )
    log(f"Train Prompt (tasks.json): {train_prompt}")
    log(f"Task Latent: {latent_path.resolve()}")
    log(f"Stage1 Config: {Path(ARGS.model_config).resolve()}")
    log(f"Stage1 Checkpoint: {Path(ARGS.checkpoint).resolve()}")
    log(f"Stage2 Checkpoint: {Path(ARGS.stage2_checkpoint).resolve()}")
    log(f"Task Index: {task_idx}")
    log(
        f"Preprocess alignment: norm_type={stage1_cfg['data']['norm_type']}, "
        f"obs_dim={len(stage1_cfg['data']['observation_mean'])}, "
        f"action_dim={len(stage1_cfg['data']['action_mean'])}, "
        f"img_size={stage1_cfg['data']['img_size']}"
    )
    log(f"Stage2 config: {stage2_cfg}")

    model = Omega_Tac(stage1_cfg, stage1, stage2, device=device)

    results = eval_policy(
        task=task,
        model=model, 
        stage1_cfg=stage1_cfg,
        stage2_cfg=stage2_cfg,
        device=device,
        train_prompt=train_prompt,
        task_text_embedding=task_text_embedding,
        task_mask=task_mask,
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


if __name__ == "__main__":
    LOG_PATH = Path("./log")
    main()
