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
        {"task_idx": 1, "n_executed": 32},
        [stereo_jpeg, state],
    )

``stereo_jpeg`` is a side-by-side BGR image as produced by OpenCV.  ``state``
uses float64 values in the 60-D OBS_FIELDS order:
    dual_arm(14), head(2), left_hand(22), right_hand(22)
The current contract has no tactile channels, so no tactile buffers are sent.

``n_executed`` / ``select_action`` (optional) is how many steps of the *previous*
predicted chunk the client actually ran. The server slides ``act_hist`` by that
many steps (default ``chunk_size``). A2AWM does not use temporal ensembling.

Response (binary):
    pack_frame({"shape": [chunk, 60]},
               [action_bytes])

Example:
    python deploy/policy_server.py \
        --model-config config/v2/DACO_ft.yaml --host 127.0.0.1 --port 8765
"""

import argparse
import asyncio
import csv
import json
import logging
import os
import struct
import sys
from datetime import datetime
from functools import wraps
from time import perf_counter
from typing import Iterable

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

from models import create_model
from deploy.inference import normalize_action, predict_action

OBS_FIELDS = [('dual_arm.obs.arm_joint_pos', 14), ('dual_arm.obs.head_joint_pos', 2),
              ('left_hand.obs.joint_pos', 22), ('right_hand.obs.joint_pos', 22)]
ACTION_FIELDS = [('dual_arm.act.arm_ee_pose', 14), ('dual_arm.act.head_joint_pos', 2),
                 ('left_hand.act.joint_pos', 22), ('right_hand.act.joint_pos', 22)]
OBS_DIM = sum(width for _, width in OBS_FIELDS)
ACTION_DIM = sum(width for _, width in ACTION_FIELDS)
TACTILE_FIELDS = []
CONTRACT = {'version': 2, 'observation_fields': [list(x) for x in OBS_FIELDS],
            'action_fields': [list(x) for x in ACTION_FIELDS],
            'alignment': 'recorded action[t] paired with observation[t]'}

MAX_HEADER_BYTES = 64 * 1024

TIMING_LOG_PATH = Path("./tmp/stage1_timing.csv")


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
                # _append_timing_log(func.__qualname__, elapsed, "async")

        return async_wrapper

    @wraps(func)
    def wrapper(*args, **kwargs):
        start = perf_counter()
        try:
            return func(*args, **kwargs)
        finally:
            elapsed = perf_counter() - start
            print(f"[耗时] {func.__qualname__}: {elapsed:.6f} 秒", flush=True)
            # _append_timing_log(func.__qualname__, elapsed, "sync")

    return wrapper
    
def load_task_latent(prompt: str, t5_latent_dir: str):
    latent_dir = Path(t5_latent_dir) 
    latent_path = latent_dir / prompt / "0000.pt"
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
    return text_embedding, mask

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

class CameraPreview:
    """Latest-frame mailbox; OpenCV GUI stays on the main event-loop thread."""

    def __init__(self, output_dir: str = "/home/main3/yu/record/deco_task7", fps: float = 30.0, label: str = "deco_task7_stage2"):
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


def validate_normalization_config(config: dict):
    """Reject missing or incompatible statistics before loading the model."""
    data = config["data"]
    model = config["model"]
    norm_type = data.get("norm_type")
    if norm_type not in ("mean_std", "min_max"):
        raise ValueError(f"unsupported data.norm_type: {norm_type!r}")
    suffixes = ("mean", "std") if norm_type == "mean_std" else ("min", "max")
    dimensions = {"action": int(model["action_dim"])}
    if model.get("obs_state", True):
        dimensions["observation"] = int(model["state_dim"])
    errors = []
    for prefix, dim in dimensions.items():
        for suffix in suffixes:
            key = f"{prefix}_{suffix}"
            if key not in data:
                errors.append(f"data.{key} is missing (expected {dim} values)")
                continue
            values = np.asarray(data[key], dtype=np.float64)
            if values.shape != (dim,):
                errors.append(f"data.{key}: expected shape ({dim},), got {values.shape}")
            elif not np.isfinite(values).all():
                errors.append(f"data.{key} contains non-finite values")
            elif suffix == "std" and (values < 0).any():
                errors.append(f"data.{key} contains negative standard deviations")
    if errors:
        raise ValueError(
            "Invalid normalization statistics: " + "; ".join(errors)
            + ". Export statistics from the checkpoint's training dataset in the "
            "same observation/action channel order; do not pad or truncate them."
        )


class InferenceServer:
    def __init__(self, model_config_path: str, checkpoint: str = None):
        with open(model_config_path, "r", encoding="utf-8") as stream:
            self.config = yaml.safe_load(stream)
        validate_normalization_config(self.config)

        model_cfg = dict(self.config['model'])
        model_name = self.config.get('model_name')
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = create_model(model_name=model_name, **model_cfg)
        self.model = self.model.to(self.device).eval()
        ckpt = torch.load(checkpoint, map_location="cpu")
        state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        state_dict = strip_module_prefix(state_dict)
        missing, unexpected = self.model.load_state_dict(state_dict, strict=False)
        if missing:
            print(f"Warning: missing keys during stage1 checkpoint load: {len(missing)}")
        if unexpected:
            print(f"Warning: unexpected keys during stage1 checkpoint load: {len(unexpected)}")

        model_args = self.config["model"]
        self._contract = {
            "state_channels": [k for k, _ in OBS_FIELDS],
            "image_channels": ["head_camera.obs.stereo"],
            "tactile_channels": [],
            "action_channels": [k for k, _ in ACTION_FIELDS],
            "chunk_size": int(model_args["chunk_size"]), "action_dim": int(model_args["action_dim"]),
        }
        self.chunk_size = int(model_args["chunk_size"])
        self.hist_len = int(model_args.get("hist_len", self.chunk_size))
        self.action_dim = int(model_args["action_dim"])
        self.obs_dim = int(model_args.get("state_dim"))
        if self.hist_len != self.chunk_size:
            raise ValueError(
                f"deploy assumes hist_len == chunk_size, got {self.hist_len} vs {self.chunk_size}"
            )

        # CUDA model execution is deliberately serialized.  asyncio may serve
        # multiple sockets, but concurrent calls into one model can cause large
        # latency/memory spikes and offers no batching benefit here.
        self.inference_lock = asyncio.Lock()
        print(
            f"[policy_server] loaded on {self.device}; "
            f"chunk={self.chunk_size}, hist={self.hist_len}, "
            f"obs_dim={self.obs_dim}, action_dim={self.action_dim}"
        )
        self.preview = None  # optional CameraPreview instance, set by main() if --preview is used
        self.action_monitor = None
        self.act_hist = None
        self._last_norm_chunk = None  # [chunk, act_dim] normalized
        self._episode_step = 0
        self.arm_fk = None
        try:
            from utils.robot_arm_fk import H2ArmFK

            self.arm_fk = H2ArmFK()
            print("[policy_server] H2 arm FK ready (cold-start act_hist from state)", flush=True)
        except Exception as exc:
            print(
                f"[policy_server] warning: arm FK unavailable ({exc}); "
                "cold-start act_hist falls back to zeros",
                flush=True,
            )

    @property
    def contract(self):
        return self._contract

    def check_hello(self, hello: dict):
        """Use the same channel availability check as the DECO server."""
        obs_available = set(hello.get("obs", []))
        act_available = set(hello.get("act", []))
        missing = [
            channel
            for channel in (
                self.contract["state_channels"]
                + self.contract["tactile_channels"]
                + self.contract["image_channels"]
            )
            if channel not in obs_available
        ]
        missing += [
            channel for channel in self.contract["action_channels"] if channel not in act_available
        ]
        if missing:
            return f"节点通道不满足 policy 所需 (缺: {missing})"
        return None

    def _reset_act_hist(self):
        self.act_hist = None
        self._last_norm_chunk = None
        self._episode_step = 0

    def _n_executed_from_header(self, header: dict) -> int:
        raw = header.get("n_executed", header.get("select_action", self.chunk_size))
        try:
            n = int(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid n_executed/select_action: {raw!r}") from exc
        if n < 1:
            raise ValueError(f"n_executed must be >= 1, got {n}")
        return max(1, min(n, self.chunk_size))

    def _advance_hist_from_last_chunk(self, n_executed: int) -> None:
        """Slide act_hist by the previously executed prefix of the last prediction."""
        if self.act_hist is None or self._last_norm_chunk is None:
            return
        n = max(1, min(int(n_executed), int(self._last_norm_chunk.shape[0])))
        hist = self.act_hist
        for i in range(n):
            step = self._last_norm_chunk[i : i + 1].to(device=self.device, dtype=hist.dtype)
            hist = torch.cat((hist[:, 1:], step.view(1, 1, self.action_dim)), dim=1)
        self.act_hist = hist

    def _to_norm_chunk(self, action_phys: torch.Tensor) -> torch.Tensor:
        return normalize_action(
            action_phys.detach().to(device=self.device, dtype=torch.float32), self.config
        )

    @timeit
    def predict(self, header: dict, buffers: list[bytes], task_text_embedding, task_mask) -> np.ndarray:
        if len(buffers) != 2:
            raise ValueError(
                "expected [stereo_jpeg, state] (contract has no tactile channels)"
            )
        jpeg_buffer, state_buffer = buffers

        stereo = cv2.imdecode(np.frombuffer(jpeg_buffer, np.uint8), cv2.IMREAD_COLOR)
        if stereo is None:
            raise ValueError("OpenCV could not decode stereo JPEG")
        if self.preview is not None:
            self.preview.update(stereo)
        height, width = stereo.shape[:2]
        if height <= 0 or width <= 0 or width % 2:
            raise ValueError(f"invalid side-by-side stereo image shape: {stereo.shape}")

        state = np.frombuffer(state_buffer, dtype=np.float64).copy()
        if state.size != self.obs_dim:
            raise ValueError(f"expected {self.obs_dim} state values, got {state.size}")

        middle = width // 2
        img1 = cv2.cvtColor(stereo[:, :middle], cv2.COLOR_BGR2RGB)
        img2 = cv2.cvtColor(stereo[:, middle:], cv2.COLOR_BGR2RGB)

        n_executed = self._n_executed_from_header(header)
        # Cold-start: reconstruct the current EE pose from arm joints via FK
        # (head/hand actions mirror measured joints) instead of zeros; then
        # episode-start front-fill with the first predicted action (matches
        # dataset padding). Later queries slide by n_executed like eval.
        if self.act_hist is None:
            act0 = torch.zeros(self.action_dim, dtype=torch.float32)
            if self.arm_fk is not None:
                try:
                    act0 = torch.as_tensor(
                        self.arm_fk.state_to_action(state), dtype=torch.float32
                    )
                except Exception as exc:
                    print(f"[policy_server] FK cold-start failed: {exc}", flush=True)
            self.act_hist = normalize_action(act0.to(self.device), self.config).view(
                1, 1, -1
            ).expand(1, self.hist_len, self.action_dim).contiguous().clone()
        else:
            self._advance_hist_from_last_chunk(n_executed)

        action = predict_action(
            self.model,
            self.device,
            self.config,
            img1,
            img2,
            task_text_embedding,
            task_mask,
            obs=state,
            act_hist=self.act_hist,
        )
        norm_chunk = self._to_norm_chunk(action)

        if self._episode_step == 0:
            first = norm_chunk[0]
            self.act_hist = (
                first.view(1, 1, self.action_dim)
                .expand(1, self.hist_len, self.action_dim)
                .contiguous()
                .clone()
            )
            action = predict_action(
                self.model,
                self.device,
                self.config,
                img1,
                img2,
                task_text_embedding,
                task_mask,
                obs=state,
                act_hist=self.act_hist,
            )
            norm_chunk = self._to_norm_chunk(action)

        self._last_norm_chunk = norm_chunk.detach().float().cpu()
        self._episode_step += 1

        action = action.detach().cpu().numpy().astype("<f4", copy=False)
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
        self._reset_act_hist()
        print("[policy_server] act_hist reset", flush=True)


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
        # New session always cold-starts act_hist (zeros + first-action front-fill).
        core._reset_act_hist()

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
                logging.getLogger(__name__).exception(
                    "[policy_server] inference failed for %s", peer
                )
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
    task_text_embedding, task_mask = load_task_latent(args.task_name, t5_latent_dir=args.t5_latent_dir)
    
    if not os.path.isabs(config_path):
        config_path = os.path.join(_CODEBASE_ROOT, config_path)
    core = InferenceServer(config_path, checkpoint=args.checkpoint)
    preview_task = None
    if args.preview:
        core.preview = CameraPreview(output_dir=args.video_output_dir, label="test")
        core.preview.reset_handler = core.reset
        preview_task = asyncio.create_task(core.preview.run())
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
        if hasattr(core, "_record_executor"):
            await asyncio.to_thread(core._record_executor.shutdown, wait=True)
        if core.action_monitor is not None:
            await asyncio.to_thread(core.action_monitor.close)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DECO WebSocket policy server")
    parser.add_argument("--model-config", default="logs/tabero_JEPAWM_dino_qformer_tabero/config.yaml")
    parser.add_argument("--checkpoint", type=str, default="logs/tabero_JEPAWM_dino_qformer_tabero/tabero_JEPAWM_dino_qformer_tabero_epoch_200_loss_0.010611.pth", help="Stage1 checkpoint path")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--max-message-mb", type=int, default=20)
    parser.add_argument("--t5-latent-dir", type=str, default="/home/loco1/yu/Omega-Touch/logs/deco200/t5_latent", help="Directory of pre-encoded task latents")
    parser.add_argument("--task_name", type=str, default=str("G81"), help="Uni task module name, e.g.")
    parser.add_argument("--preview", action="store_true", help="show received stereo frames in a local desktop window")
    parser.add_argument("--video_output_dir", type=str, default=str("./tmp/record/G81"), help=" ")
    asyncio.run(main(parser.parse_args()))
