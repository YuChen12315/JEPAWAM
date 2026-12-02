"""WebSocket policy server for deployment.

The server owns model loading and inference only.  Camera acquisition, robot
control, receding-horizon execution, recording and keyboard handling remain on
the robot-side client.

Wire format
-----------
Handshake (UTF-8 JSON text, identical to the DECO policy server):
    client -> {"obs": [...], "act": [...]}
    server -> {"ok": true, "contract": {"state_channels": ...,
               "action_channels": ..., "image_channels": ...,
               "tactile_channels": ..., "chunk_size": ...,
               "action_dim": ...}}

Inference request (binary):
    pack_frame(
        {"task_idx": 1,
         "buffers": [jpeg_bytes, state_bytes, tac1_bytes, tac2_bytes]},
        [stereo_jpeg, state, left_tactile, right_tactile],
    )

``stereo_jpeg`` is a side-by-side BGR image as produced by OpenCV.  ``state``
must use the same 28-D order as deploy_h1_save_v2.py:
    left_arm(7), left_hand(6), right_arm(7), right_hand(6), head(2)

Response (binary):
    pack_frame({"shape": [chunk, 28], "buffers": [n]},
               [action_bytes])

Example:
    python deploy/policy_server.py \
        --model-config config/v2/DACO_ft.yaml --host 127.0.0.1 --port 8765
"""

import argparse
import asyncio
import csv
import json
import os
import struct
import sys
from datetime import datetime
from typing import Iterable
from functools import wraps
from time import perf_counter

import cv2
import numpy as np
import torch
import websockets
import yaml
from pathlib import Path
import threading


_CODEBASE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CODEBASE_ROOT not in sys.path:
    sys.path.insert(0, _CODEBASE_ROOT)

from models.DECO_WM import modeling
from models.stage2_transformer import DECO_WM_Transformer, FastTactileCorrectorTransformer


MAX_HEADER_BYTES = 64 * 1024

TIMING_LOG_PATH = Path("/home/main3/yu/Omega_touch/tmp/stage2_timing.csv")


def _append_timing_log(func_name: str, elapsed: float, kind: str):
    try:
        TIMING_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        file_exists = TIMING_LOG_PATH.exists()
        with TIMING_LOG_PATH.open("a", encoding="utf-8", newline="") as csv_file:
            writer = csv.writer(csv_file)
            if not file_exists:
                writer.writerow(["timestamp", "function", "duration_sec", "kind"])
            writer.writerow([
                datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f"),
                func_name,
                f"{elapsed:.6f}",
                kind,
            ])
    except Exception:
        pass


def timeit(func):
    """Print elapsed time and append it to CSV for later analysis."""
    if asyncio.iscoroutinefunction(func):
        @wraps(func)
        async def async_wrapper(*args, **kwargs):
            start = perf_counter()
            try:
                return await func(*args, **kwargs)
            finally:
                elapsed = perf_counter() - start
                print(f"[耗时] {func.__qualname__}: {elapsed:.6f} 秒", flush=True)
                _append_timing_log(func.__qualname__, elapsed, "async")

        return async_wrapper

    @wraps(func)
    def wrapper(*args, **kwargs):
        start = perf_counter()
        try:
            return func(*args, **kwargs)
        finally:
            elapsed = perf_counter() - start
            print(f"[耗时] {func.__qualname__}: {elapsed:.6f} 秒", flush=True)
            _append_timing_log(func.__qualname__, elapsed, "sync")

    return wrapper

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

def pack_frame(header: dict, buffers: Iterable[bytes]) -> bytes:
    buffers = list(buffers)
    header = dict(header)
    header["buffers"] = [len(buf) for buf in buffers]
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack("<I", len(header_bytes)) + header_bytes + b"".join(buffers)


def unpack_frame(data: bytes):
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise ValueError("inference request must be a binary WebSocket frame")
    data = bytes(data)
    if len(data) < 4:
        raise ValueError("frame is shorter than the 4-byte header length")

    (header_len,) = struct.unpack_from("<I", data)
    if header_len <= 0 or header_len > MAX_HEADER_BYTES:
        raise ValueError(f"invalid JSON header length: {header_len}")
    header_end = 4 + header_len
    if header_end > len(data):
        raise ValueError("truncated JSON header")

    header = json.loads(data[4:header_end].decode("utf-8"))
    sizes = header.get("buffers")
    if not isinstance(sizes, list) or any(not isinstance(n, int) or n < 0 for n in sizes):
        raise ValueError("header.buffers must be a list of non-negative byte lengths")

    buffers = []
    pos = header_end
    for size in sizes:
        end = pos + size
        if end > len(data):
            raise ValueError("truncated binary buffer")
        buffers.append(data[pos:end])
        pos = end
    if pos != len(data):
        raise ValueError(f"frame has {len(data) - pos} trailing bytes")
    return header, buffers

def strip_module_prefix(state_dict):
    if not any(k.startswith("module.") for k in state_dict.keys()):
        return state_dict
    return {k.replace("module.", "", 1): v for k, v in state_dict.items()}

def _safe_torch_load(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")

def load_models(device, model_config, checkpoint, stage2_checkpoint):
    stage1_cfg = yaml.safe_load(Path(model_config).read_text(encoding="utf-8"))
    stage1 = modeling(**stage1_cfg["model"]).to(device).eval()
    ckpt = torch.load(checkpoint, map_location="cpu")
    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    state_dict = strip_module_prefix(state_dict)
    missing, unexpected = stage1.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"Warning: missing keys during stage1 checkpoint load: {len(missing)}")
    if unexpected:
        print(f"Warning: unexpected keys during stage1 checkpoint load: {len(unexpected)}")

    stage2_ckpt = _safe_torch_load(Path(stage2_checkpoint))
    if "cfg" not in stage2_ckpt:
        raise KeyError("stage2 checkpoint does not contain 'cfg'")
    stage2_cfg = dict(stage2_ckpt["cfg"])
    stage2 = FastTactileCorrectorTransformer(stage2_cfg).to(device).eval()
    stage2_state = stage2_ckpt["stage2_model"] if "stage2_model" in stage2_ckpt else stage2_ckpt
    stage2_state = strip_module_prefix(stage2_state)
    stage2.load_state_dict(stage2_state, strict=False)
    return stage1, stage1_cfg, stage2, stage2_cfg

class CameraPreview:
    """Latest-frame mailbox; OpenCV GUI stays on the main event-loop thread."""

    def __init__(self, output_dir: str = "/home/main3/yu/record/deco_task7", fps: float = 60.0, label: str = "deco_task7_stage2"):
        self._lock = threading.Lock()
        self._frame = None
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.fps = float(fps)
        self.label = label
        self.writer = None
        self.record_path = None
        self.reset_handler = None

    def update(self, frame):
        with self._lock:
            self._frame = frame

    def _start_recording(self, frame):
        if self.writer is not None:
            return
        height, width = frame.shape[:2]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        candidate = self.output_dir / f"{self.label}_{timestamp}.mp4"
        index = 1
        while candidate.exists():
            candidate = self.output_dir / f"{self.label}_{timestamp}_{index}.mp4"
            index += 1
        self.writer = cv2.VideoWriter(
            str(candidate),
            cv2.VideoWriter_fourcc(*"mp4v"),
            self.fps,
            (width, height),
        )
        if not self.writer.isOpened():
            print(f"[policy_server] failed to open video writer: {candidate}", flush=True)
            self.writer = None
            return
        self.record_path = candidate
        print(f"[policy_server] recording preview to {candidate}", flush=True)

    def _stop_recording(self):
        if self.writer is not None:
            try:
                if self.writer.isOpened():
                    self.writer.release()
            except cv2.error:
                pass
            self.writer = None
            self.record_path = None

    async def run(self):
        title = "EVA server - received stereo (Q/Esc closes preview)"
        created = False
        headless = False
        try:
            if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
                print("[policy_server] no desktop display; recording continues without preview window", flush=True)
                headless = True
            if not headless:
                cv2.namedWindow(title, cv2.WINDOW_NORMAL)
                created = True
                cv2.resizeWindow(title, 1280, 360)
            while True:
                with self._lock:
                    frame, self._frame = self._frame, None
                if frame is not None:
                    if self.writer is None:
                        self._start_recording(frame)
                    if self.writer is not None and self.writer.isOpened():
                        self.writer.write(frame)
                    if not headless:
                        height, width = frame.shape[:2]
                        if width > 1280:
                            display = cv2.resize(frame, (1280, max(1, round(height * 1280 / width))))
                        else:
                            display = frame
                        cv2.imshow(title, display)
                if headless:
                    await asyncio.sleep(1 / 30)
                    continue
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("r"), ord("R")):
                    if self.reset_handler is not None:
                        self.reset_handler()
                        print("[policy_server] manual reset triggered by keyboard (R)", flush=True)
                if key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                    break
                await asyncio.sleep(1 / 30)
        except cv2.error as exc:
            print(f"[policy_server] preview disabled: {exc}", flush=True)
        finally:
            self._stop_recording()
            if created:
                try:
                    cv2.destroyWindow(title)
                except cv2.error:
                    pass

class InferenceServer:
    def __init__(self, model_config_path: str, checkpoint1: str = None, checkpoint2: str = None):
        self.preview = None
        self.action_monitor = None
        with open(model_config_path, "r", encoding="utf-8") as stream:
            self.config = yaml.safe_load(stream)

        model_cfg = dict(self.config['model'])
        model_name = self.config.get('model_name')
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        stage1, stage1_cfg, stage2, stage2_cfg = load_models(self.device, model_config_path, checkpoint1, checkpoint2)
        model = DECO_WM_Transformer(stage1_cfg, stage1, stage2, device=self.device)
        model.to(self.device)
        self.model = model

        model_args = self.config["model"]
        data_config = self.config["data"]
        self.state_channels = data_config["state_channels"]
        self.action_channels = data_config["action_channels"]
        self.image_channels = data_config["image_channels"]
        self.tactile_channels = data_config["tactile_channels"]
        self.chunk_size = 1
        self.action_dim = int(model_args["action_dim"])
        self.obs_dim = int(model_args.get("obs_dim", 28))
        if self.obs_dim != 28:
            raise ValueError(f"deploy_h1_save_v2 state layout is 28-D, config expects {self.obs_dim}")
        if self.action_dim != 28:
            raise ValueError(f"deploy_h1_save_v2 action layout is 28-D, config expects {self.action_dim}")

        # CUDA model execution is deliberately serialized.  asyncio may serve
        # multiple sockets, but concurrent calls into one model can cause large
        # latency/memory spikes and offers no batching benefit here.
        self.inference_lock = asyncio.Lock()
        print(
            f"[policy_server] loaded on {self.device}; "
            f"chunk={self.chunk_size}, obs_dim={self.obs_dim}, action_dim={self.action_dim}"
        )

    @property
    def contract(self):
        return {
            "state_channels": self.state_channels,
            "action_channels": self.action_channels,
            "image_channels": self.image_channels,
            "tactile_channels": self.tactile_channels,
            "chunk_size": self.chunk_size,
            "action_dim": self.action_dim,
        }

    def check_hello(self, hello: dict):
        """Use the same channel availability check as the DECO server."""
        obs_available = set(hello.get("obs", []))
        act_available = set(hello.get("act", []))
        missing = [
            channel
            for channel in self.state_channels + self.tactile_channels + self.image_channels
            if channel not in obs_available
        ]
        missing += [
            channel for channel in self.action_channels if channel not in act_available
        ]
        if missing:
            return f"节点通道不满足 policy 所需 (缺: {missing})"
        return None

    @timeit
    def predict(self, header: dict, buffers: list[bytes], task_text_embedding, task_mask) -> np.ndarray:
        if len(buffers) != 4:
            raise ValueError(
                "expected [stereo_jpeg, state, left_tactile, right_tactile]"
            )
        jpeg_buffer, state_buffer, _tactile1_buffer, _tactile2_buffer = buffers

        stereo = cv2.imdecode(np.frombuffer(jpeg_buffer, np.uint8), cv2.IMREAD_COLOR)
        if stereo is None:
            raise ValueError("OpenCV could not decode stereo JPEG")
        if self.preview is not None:
            self.preview.update(stereo)
        height, width = stereo.shape[:2]
        if height <= 0 or width <= 0 or width % 2:
            raise ValueError(f"invalid side-by-side stereo image shape: {stereo.shape}")

        state = np.frombuffer(state_buffer, dtype=np.float64)
        if state.size != self.obs_dim:
            raise ValueError(f"expected {self.obs_dim} state values, got {state.size}")

        left_tac = np.frombuffer(_tactile1_buffer, dtype=np.float64)
        right_tac = np.frombuffer(_tactile2_buffer, dtype=np.float64)

        task_idx = int(header.get("task_idx", 0))
        if not 0 <= task_idx <= 7:
            raise ValueError(f"task_idx must be in [0, 7], got {task_idx}")

        middle = width // 2
        img1 = cv2.cvtColor(stereo[:, :middle], cv2.COLOR_BGR2RGB)
        img2 = cv2.cvtColor(stereo[:, middle:], cv2.COLOR_BGR2RGB)

        action = self.model.predict_action(
                img1=img1,
                img2=img2,
                obs_state=state,
                tac1_np=left_tac,
                tac2_np=right_tac,
                tac1_t_5_np=None,
                tac2_t_5_np=None,
                task_text_embedding=task_text_embedding,
                task_mask=task_mask,
                )
        action = action.detach().cpu().numpy().astype("<f4", copy=False)
        # print("action:", action, "shape:", action.shape, "dtype:", action.dtype)
        expected = (self.chunk_size, self.action_dim)
        if action.shape != expected:
            raise RuntimeError(f"model returned action shape {action.shape}, expected {expected}")
        if self.action_monitor is not None:
            self.action_monitor.update(action)
        return action

    def reset(self):
        if hasattr(self.model, "_reset"):
            self.model._reset()
            print("[policy_server] model reset via keyboard", flush=True)
        else:
            raise AttributeError("model does not implement _reset()")


async def handle_connection(websocket, core: InferenceServer, task_text_embedding, task_mask):
    peer = websocket.remote_address
    try:
        raw_hello = await websocket.recv()
        if not isinstance(raw_hello, str):
            raise ValueError("first message must be a JSON text handshake")
        hello = json.loads(raw_hello)
        error = core.check_hello(hello)
        if error is not None:
            await websocket.send(json.dumps({"ok": False, "error": error}))
            await websocket.close()
            print(f"[policy_server] handshake rejected {peer}: {error}")
            return

        await websocket.send(json.dumps({"ok": True, "contract": core.contract}))
        print(f"[policy_server] client connected: {peer}")

        async for message in websocket:
            try:
                header, buffers = unpack_frame(message)
                async with core.inference_lock:
                    action = await asyncio.to_thread(core.predict, header, buffers, task_text_embedding, task_mask)
                await websocket.send(
                    pack_frame(
                        {"shape": list(action.shape)},
                        [action.tobytes(order="C")],
                    )
                )
            except Exception as exc:
                await websocket.send(json.dumps({"ok": False, "error": str(exc)}))
    except Exception as exc:
        try:
            await websocket.send(json.dumps({"ok": False, "error": str(exc)}))
        except websockets.ConnectionClosed:
            pass
    finally:
        print(f"[policy_server] client disconnected: {peer}")


async def main(args):
    config_path = args.model_config
    task_idx = resolve_task_idx(args.task_name, args.task_to_idx_json)
    task_text_embedding, task_mask, latent_path = load_task_latent(task_idx, t5_latent_dir=args.t5_latent_dir)
    
    if not os.path.isabs(config_path):
        config_path = os.path.join(_CODEBASE_ROOT, config_path)
    core = InferenceServer(config_path, checkpoint1=args.checkpoint, checkpoint2=args.stage2_checkpoint)
    preview_task = None
    if args.preview:
        core.preview = CameraPreview(label="deco_task7_stage2")
        core.preview.reset_handler = core.reset
        preview_task = asyncio.create_task(core.preview.run())
        # core.action_monitor = ActionMonitor(
        #     dims=(0,1,2), action_dim=core.action_dim,
        #     history=300, refresh_ms=100,
        # )
    task_text_embedding = task_text_embedding.to(core.device)
    task_mask = task_mask.to(device=core.device, dtype=torch.bool)
    try:
        
        async with websockets.serve(
            lambda websocket: handle_connection(websocket, core, task_text_embedding, task_mask),
            args.host,
            args.port,
            max_size=args.max_message_mb * 1024 * 1024,
            compression=None,
            ping_interval=20,
            ping_timeout=20,
            max_queue=2,
        ):
            print(
                f"[policy_server] listening on ws://{args.host}:{args.port} "
                f"(config={config_path})"
            )
            await asyncio.Future()
    finally:
        if preview_task is not None:
            preview_task.cancel()
            await asyncio.gather(preview_task, return_exceptions=True)
        if core.action_monitor is not None:
            await asyncio.to_thread(core.action_monitor.close)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DECO WebSocket policy server")
    parser.add_argument("--model-config", default="/home/main3/yu/Omega_touch/logs/deco_task7/config.yaml")
    parser.add_argument("--checkpoint", type=str, default="logs/deco_task7/deco_dino_80m_task7_epoch_500_loss_0.014794.pth", help="Stage1 checkpoint path")
    parser.add_argument("--stage2-checkpoint", type=str, default="logs/deco_task7_stage2_tf/epoch_0200_loss_action_0.009992.pth", help="Stage2 checkpoint path")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--max-message-mb", type=int, default=20)
    parser.add_argument("--t5-latent-dir", type=str, default="/home/main3/yu/Omega_touch/dataset/task4/t5_latent", help="Directory of pre-encoded task latents")
    parser.add_argument("--task_name", type=str, default=str("Mount_the_white_cylindrical_part_7_onto_the_green_cylindrical_part_7"), help="Uni task module name, e.g.")
    parser.add_argument("--tasks-json", type=str, default="/home/main3/yu/Omega_touch/dataset/task4/tasks.json", help="Training tasks mapping json")
    parser.add_argument("--task-to-idx-json", type=str, default="/home/main3/yu/Omega_touch/dataset/task4/task_name_to_idx.json", help="Training task to idx json")
    parser.add_argument("--preview", action="store_true", help="show received stereo frames in a local desktop window")
    asyncio.run(main(parser.parse_args()))
