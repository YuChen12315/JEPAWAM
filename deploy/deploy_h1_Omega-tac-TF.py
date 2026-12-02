import os
import sys
import time
import cv2
import json
import yaml
import torch
import argparse
import numpy as np
import threading
from pathlib import Path
from multiprocessing import Lock, Array, Lock
import logging_mp
from collections import deque
logger_mp = logging_mp.get_logger(__name__)
logger_mp.setLevel(logging_mp.INFO)

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from teleimager.image_client import ImageClient
from deploy.robot_control.robot_arm_ik import H1_2_ArmIK
from deploy.robot_control.robot_arm import H1_2_ArmController
from deploy.robot_control.robot_hand_inspire_deploy import Inspire_Controller_FTP
from deploy.utils.motion_switcher import MotionSwitcher, LocoClientWrapper
from deploy.dynamixel.active_cam import DynamixelAgent, DynamixelRobotConfig
from sshkeyboard import listen_keyboard, stop_listening

from models.DECO_WM import modeling
from models.stage2_transformer import DECO_WM_Transformer, FastTactileCorrectorTransformer





START          = False  # Enable to start robot policy
STOP           = False  # Enable to begin system exit procedure
RESETING       = False  # During RESETING, robot goes to initial position, otherwise it use the action from policy


def load_episode_actions(json_path):
    """
    read episode actions from json file
    and flatten it to [left_arm(7) + right_arm(7) + left_ee(6) + right_ee(6) + head_cam(2)] 28 dimensions
    """
    # episode_dir = os.path.join(data_dir, f"episode_{str(episode_id).zfill(4)}")
    # json_path = os.path.join(episode_dir, "data.json")

    if not os.path.exists(json_path):
        raise FileNotFoundError(f"Episode json not found: {json_path}")

    with open(json_path, "r", encoding="utf-8") as f:
        episode_data = json.load(f)

    data_items = episode_data.get("data", [])
    data_items = sorted(data_items, key=lambda x: x.get("idx", 0))

    actions_seq = []
    for item in data_items:
        act_dict = item.get("actions", {})
        left_arm = act_dict.get("left_arm", {}).get("qpos", [])
        right_arm = act_dict.get("right_arm", {}).get("qpos", [])
        left_ee = act_dict.get("left_ee", {}).get("qpos", [])
        right_ee = act_dict.get("right_ee", {}).get("qpos", [])
        head = act_dict.get("head", {}).get("qpos", [])
        # 預期長度：7 + 7 + 6 + 6 + 2 = 28
        action = left_arm + right_arm + left_ee + right_ee + head
        actions_seq.append(np.array(action, dtype=np.float64))

    logger_mp.info(f"Loaded {len(actions_seq)} actions from {json_path}")
    return actions_seq

def on_press(key):
    global STOP, START, RESETING
    if key == 'r':
        START = True
    elif key == 'q':
        STOP = True
    elif key == 's':
        RESETING = not RESETING
    else:
        logger_mp.warning(f"[on_press] {key} was pressed, but no action is defined for this key.")

def log(msg: str):
    msg = f"[{time.strftime(r'%Y-%m-%d %H:%M:%S')}] {msg}"
    print(msg)

def strip_module_prefix(state_dict):
    if not any(k.startswith("module.") for k in state_dict.keys()):
        return state_dict
    return {k.replace("module.", "", 1): v for k, v in state_dict.items()}

def _safe_torch_load(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")
    
def load_models(device, ARGS):
    stage1_cfg = yaml.safe_load(Path(ARGS.model_config).read_text(encoding="utf-8"))
    stage1 = modeling(**stage1_cfg["model"]).to(device).eval()
    ckpt = torch.load(ARGS.checkpoint, map_location="cpu")
    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    state_dict = strip_module_prefix(state_dict)
    missing, unexpected = stage1.load_state_dict(state_dict, strict=False)
    if missing:
        log(f"Warning: missing keys during stage1 checkpoint load: {len(missing)}")
    if unexpected:
        log(f"Warning: unexpected keys during stage1 checkpoint load: {len(unexpected)}")

    stage2_ckpt = _safe_torch_load(Path(ARGS.stage2_checkpoint))
    if "cfg" not in stage2_ckpt:
        raise KeyError("stage2 checkpoint does not contain 'cfg'")
    stage2_cfg = dict(stage2_ckpt["cfg"])
    stage2 = FastTactileCorrectorTransformer(stage2_cfg).to(device).eval()
    stage2_state = stage2_ckpt["stage2_model"] if "stage2_model" in stage2_ckpt else stage2_ckpt
    stage2_state = strip_module_prefix(stage2_state)
    stage2.load_state_dict(stage2_state, strict=False)
    return stage1, stage1_cfg, stage2, stage2_cfg

def load_train_prompt(task_idx: int, tasks_json: str):
    tasks_path = Path(tasks_json)
    if not tasks_path.exists():
        raise FileNotFoundError(
            f"Training tasks.json not found: {tasks_path}. "
            "Please provide --tasks-json."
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
    
def load_task_latent(task_idx: int, t5_latent_dir: str):
    latent_dir = Path(t5_latent_dir) 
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

def resolve_task_idx(task_name: str, json_path: str) -> int:
    mapping_path = Path(json_path)
    if not mapping_path.exists():
        raise FileNotFoundError(f"task_name_to_idx.json not found under {json_path}")
    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    mapping = {str(k): int(v) for k, v in mapping.items()}
    if task_name in mapping:
        return mapping[task_name]
    normalized = task_name.replace("_", " ").lower().strip()
    for name, idx in mapping.items():
        if name.replace("_", " ").lower().strip() == normalized:
            return idx
    raise KeyError(f"Task '{task_name}' not found in {mapping_path}")
        
def main(args):
    listen_keyboard_thread = threading.Thread(target=listen_keyboard, 
                                                kwargs={"on_press": on_press, "until": None, "sequential": False,}, 
                                                daemon=True)
    listen_keyboard_thread.start()

    try:
        record_video = args.record_video
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        stage1, stage1_cfg, stage2, stage2_cfg = load_models(device, ARGS=args)
        model = DECO_WM_Transformer(stage1_cfg, stage1, stage2, device=device)
        model.to(device)
    
        task_idx = resolve_task_idx(args.task_name, args.task_to_idx_json)
        train_prompt = load_train_prompt(task_idx, args.tasks_json)
        task_text_embedding, task_mask, latent_path = load_task_latent(task_idx, t5_latent_dir=args.t5_latent_dir)
        task_text_embedding = task_text_embedding.to(device)
        task_mask = task_mask.to(device=device, dtype=torch.bool)
        
        log(f"Task Name: {args.task_name}")
        log(f"Train Prompt (tasks.json): {train_prompt}")
        log(f"Task Latent: {latent_path.resolve()}")
        print("*"*50)
        log(f"Stage1 Config: {Path(args.model_config).resolve()}")
        log(f"Stage1 Checkpoint: {Path(args.checkpoint).resolve()}")
        log(f"Stage2 Checkpoint: {Path(args.stage2_checkpoint).resolve()}")
        log(f"Task Index: {task_idx}")
        log(
            f"Preprocess alignment: norm_type={stage1_cfg['data']['norm_type']}, "
            f"obs_dim={len(stage1_cfg['data']['observation_mean'])}, "
            f"action_dim={len(stage1_cfg['data']['action_mean'])}, "
            f"img_size={stage1_cfg['data']['img_size']}, letterbox=True"
        )
        log(f"Stage2 config: {stage2_cfg}")

        if record_video:
            videowriter = cv2.VideoWriter(args.save_video, cv2.VideoWriter_fourcc(*"XVID"), 25, (1280, 360), True)

        img_client = ImageClient(host=args.img_server_ip)
        camera_config = img_client.get_cam_config()
        logger_mp.debug(f"Camera config: {camera_config}")

        if args.motion:
            loco_wrapper = LocoClientWrapper(networkInterface=args.network_interface)
            logger_mp.info(f"运行在运动模式(Motion Mode)，下肢将保持站立")
        else:
            motion_switcher = MotionSwitcher(networkInterface=args.network_interface)
            status, result = motion_switcher.Enter_Debug_Mode()
            logger_mp.info(f"进入调试模式(Debug Mode): {'成功' if status == 0 else '失败'}，下肢将进入阻尼状态")

        # arm 
        arm_ik = H1_2_ArmIK()
        arm_ctrl = H1_2_ArmController(motion_mode=args.motion, networkInterface=args.network_interface)

        # end-effector
        dual_hand_data_lock = Lock()
        dual_hand_state_array = Array('d', 12, lock = False)   # [output] current left, right hand state(12) data.
        dual_hand_action_array = Array('d', 12, lock = False)  # [output] current left, right hand action(12) data.
        dual_hand_action_array[:] = [0.0] * 12
        hand_ctrl = Inspire_Controller_FTP(dual_hand_data_lock, dual_hand_state_array, dual_hand_action_array, networkInterface=args.network_interface)

        # active camera
        # first is yaw, second is pitch, no roll
        config = DynamixelRobotConfig(
            joint_ids=(1, 2),
            joint_offsets=(
                np.pi * 1.5, 
                np.pi * 1.5, 
            ),
            joint_signs=(1, 1),
            gripper_config=None,
        )
        active_cam = DynamixelAgent(port="/dev/ttyUSB0", dynamixel_config=config)
        active_cam._robot.set_torque_mode(True)
        active_cam._robot.command_joint_state([0, 0])

        ## --initialize robot states-- ##
        episode_actions = load_episode_actions(json_path=args.json_path)
        action = episode_actions[0]
        # arm
        current_lr_arm_q  = arm_ctrl.get_current_dual_arm_q()
        current_lr_arm_dq = arm_ctrl.get_current_dual_arm_dq()
        tau = arm_ik.solve_tau(current_lr_arm_q, current_lr_arm_dq)
        action_arm = action[:14]
        arm_ctrl.ctrl_dual_arm(action_arm, tau)
        # hand
        action_hand = action[14:26]
        dual_hand_action_array[:] = action_hand
        # head
        action_head = action[26:28]
        active_cam._robot.command_joint_state(action_head)
        time.sleep(3)
        arm_ctrl.speed_gradual_max()
        index = 0

        logger_mp.info("---------------------🚀press r to start program🚀-------------------------")
        while not START:
            if STOP:
                raise Exception("Stop program")
            if camera_config['head_camera']['enable_zmq']:
                head_img, head_img_fps = img_client.get_head_frame()

            img1 = head_img[:, :camera_config['head_camera']['image_shape'][1]//2]
            img2 = head_img[:, camera_config['head_camera']['image_shape'][1]//2:]  
            img_show = cv2.hconcat([img1, img2])
            cv2.imshow("Head Camera", img_show)
            cv2.waitKey(1)
            time.sleep(0.01)

        while not STOP:
            index += 1
            start_time = time.time()
            # get image
            if camera_config['head_camera']['enable_zmq']:
                head_img, head_img_fps = img_client.get_head_frame()

            ## all observations
            states = torch.zeros(28)

            img1 = head_img[:, :camera_config['head_camera']['image_shape'][1]//2]
            img2 = head_img[:, camera_config['head_camera']['image_shape'][1]//2:]  
            
            if index < 10:
                loop_time = time.time() - start_time
                time.sleep(max(0, (1 / args.fps) - loop_time))
                continue
            

            img1_in = cv2.cvtColor(img1, cv2.COLOR_BGR2RGB)
            img2_in = cv2.cvtColor(img2, cv2.COLOR_BGR2RGB)

            # states
            with dual_hand_data_lock:
                # hand state
                left_hand_state = dual_hand_state_array[:6]
                right_hand_state = dual_hand_state_array[-6:]
                states[7:13] = torch.tensor(left_hand_state)
                states[20:26] = torch.tensor(right_hand_state)
                # tactile
                left_tac = np.array(hand_ctrl.left_hand_tactile_array)
                right_tac = np.array(hand_ctrl.right_hand_tactile_array)

            current_lr_arm_q  = arm_ctrl.get_current_dual_arm_q()
            left_arm_state = current_lr_arm_q[:7].tolist()
            right_arm_state = current_lr_arm_q[-7:].tolist()
            states[:7] = torch.tensor(left_arm_state)
            states[13:20] = torch.tensor(right_arm_state)
            head_state = active_cam._robot.get_joint_state().tolist()
            states[26:28] = torch.tensor(head_state)

            if RESETING:
                # use first action
                initial_action = episode_actions[0]
                # left arm
                action[:7] = initial_action[:7]
                # left hand
                action[7:13] = initial_action[14:20]
                # right arm
                action[13:20] = initial_action[7:14]
                # right hand
                action[20:26] = initial_action[20:26]
                # head
                action[26:28] = initial_action[26:28]
                model._reset()
            else:
                #use policy
                # action : 28-dim, left arm(7), left hand(6), right arm(7), right hand(6) head_cam(2)
                action = model.predict_action(
                img1=img1_in,
                img2=img2_in,
                obs_state=states,
                tac1_np=left_tac,
                tac2_np=right_tac,
                tac1_t_5_np=None,
                tac2_t_5_np=None,
                task_text_embedding=task_text_embedding,
                task_mask=task_mask,
                )
                action = action[0, 0].numpy()
            
            ## show
            img_show = cv2.hconcat([img1, img2])
            cv2.imshow("Head Camera", img_show)
            cv2.waitKey(1)

            ## control
            # arm
            current_lr_arm_q  = arm_ctrl.get_current_dual_arm_q()
            current_lr_arm_dq = arm_ctrl.get_current_dual_arm_dq()
            tau = arm_ik.solve_tau(current_lr_arm_q, current_lr_arm_dq)
            left_arm_action = action[:7].tolist()
            right_arm_action = action[13:20].tolist()
            action_arm = left_arm_action + right_arm_action
            # print("action_arm: ", action_arm, "\n")
            arm_ctrl.ctrl_dual_arm(action_arm, tau)
            # hand
            left_hand_action = action[7:13].tolist()
            right_hand_action = action[20:26].tolist()
            dual_hand_action_array[:] = left_hand_action + right_hand_action

            # head
            head_action = action[26:28].tolist()
            # print("head_action: ", head_action)
            active_cam._robot.command_joint_state(head_action) 
            ## fps control
            loop_time = time.time() - start_time
            if loop_time > 1 / args.fps:
                logger_mp.warning(f"Loop time is greater than fps: {1/loop_time}Hz > {args.fps}Hz")
            time.sleep(max(0.0, (1 / args.fps) - loop_time))
            

    except Exception as e:
        logger_mp.error(f"Error: {e}")
        raise e

    finally:
        if record_video:
            videowriter.release()


if __name__ == "__main__":
    ROOT_DIR = Path("./")
    parser = argparse.ArgumentParser()
    parser.add_argument('--motion', action='store_true', help='enable motion control')
    parser.add_argument('--network-interface', type=str, default='enx207bd2d6d7cc', help='Network interface for DDS communication')
    parser.add_argument('--img-server-ip', type=str, default='192.168.123.167', help='IP address of image server, used by teleimager and televuer')
    parser.add_argument('--fps', type=float, default=30, help='fps of the program')
    parser.add_argument('--yaml', type=str, default='/home/mani2/yu/OmegaTac/logs/DECO_WM/task4/deco_DECO_WM_dino_0.5b_.yaml', help='path to the trained model file, set pretrain_model_path in yaml to your trained model path')
    parser.add_argument('--json_path', type=str, default='/home/mani2/yusun/icml_models/task2/dp/data.json', help='initalize the robot state from the recorded data')
    parser.add_argument('--record-video', type=bool, default=False, help='whether to record video')
    parser.add_argument('--save-video', type=str, default='/home/mani2/deploy_record/save.avi', help='path to save video')
    parser.add_argument("--task_name", type=str, default=str("Mount_the_left_red_apple_into_the_white_garvage_can"), help="Uni task module name, e.g.")
    parser.add_argument("--model-config", type=str, default=str("/home/mani2/yu/OmegaTac/config/DACO_WM_deco3.yaml"))
    parser.add_argument("--checkpoint", type=str, default="/home/mani2/yu/OmegaTac/logs/DECO_WM/task3/epoch_160_loss_7.655131.pth", help="Stage1 checkpoint path")
    parser.add_argument("--stage2-checkpoint", type=str, default="/home/mani2/yu/OmegaTac/logs/AR/task3/epoch_0140_loss_0.158573.pth", help="Stage2 checkpoint path")
    parser.add_argument("--t5-latent-dir", type=str, default="/home/mani2/yu/OmegaTac/dataset/task3/t5_latent", help="Directory of pre-encoded task latents")
    parser.add_argument("--tasks-json", type=str, default="/home/mani2/yu/OmegaTac/dataset/task3/tasks.json", help="Training tasks mapping json")
    parser.add_argument("--task-to-idx-json", type=str, default="/home/mani2/yu/OmegaTac/dataset/task3/task_name_to_idx.json", help="Training task to idx json")
    args = parser.parse_args()

    main(args)