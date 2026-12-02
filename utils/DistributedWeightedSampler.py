import math
import statistics
from collections import Counter
import torch
from torch.utils.data.sampler import Sampler
import torch.distributed as dist

try:
    from torch.utils.data.sampler import WeightedRandomSampler
except ImportError:
    from torch.utils.data.sampler import RandomSampler as WeightedRandomSampler


def _as_task_id(value) -> int:
    if hasattr(value, "item"):
        return int(value.item())
    return int(value)


def build_frame_task_indices(dataset) -> list[int]:
    """Return per-frame task id without decoding videos.

    Deco200 stores a global id on ``reader.samples`` because each sub-dataset
    numbers its own ``task_index`` from 0. Deco200LeRobotDataset precomputes
    ``frame_task_indices``. Tabero still reads the LeRobot table.
    """
    samples = getattr(getattr(dataset, "reader", None), "samples", None)
    if samples and hasattr(samples[0], "global_task_index"):
        if len(samples) != len(dataset):
            raise RuntimeError(
                f"reader.samples has {len(samples)} rows but the dataset length is {len(dataset)}"
            )
        return [int(sample.global_task_index) for sample in samples]

    frame_task_indices = getattr(dataset, "frame_task_indices", None)
    if frame_task_indices is not None:
        if len(frame_task_indices) != len(dataset):
            raise RuntimeError(
                f"frame_task_indices has {len(frame_task_indices)} rows "
                f"but the dataset length is {len(dataset)}"
            )
        if any(int(t) < 0 for t in frame_task_indices):
            raise RuntimeError(
                "frame_task_indices still has unresolved (-1) entries; "
                "prefetch task ids from the HF table before sampling"
            )
        return [int(t) for t in frame_task_indices]

    hf = getattr(getattr(dataset, "ds", None), "hf_dataset", None)
    columns = getattr(hf, "column_names", None) if hf is not None else None
    if columns is None and hf is not None:
        columns = list(getattr(hf, "features", {}) or [])
    if hf is not None and columns is not None and "task_index" in columns:
        return [_as_task_id(value) for value in hf["task_index"]]

    task_ids = []
    for i in range(len(dataset)):
        item = dataset.ds[i]
        task_ids.append(_as_task_id(item["task_index"]))
    return task_ids


def build_task_balanced_weights(task_ids: list[int]) -> torch.Tensor:
    """Per-frame weights inversely proportional to task_index frequency (double for multinomial)."""
    counts = Counter(task_ids)
    return torch.tensor([1.0 / counts[t] for t in task_ids], dtype=torch.double)


def log_task_balance_stats(task_ids: list[int], label: str = "train") -> None:
    counts = Counter(task_ids)
    per_task_frames = [counts[t] for t in sorted(counts)]
    mean = statistics.mean(per_task_frames)
    std = statistics.pstdev(per_task_frames)
    cv = std / mean if mean else 0.0
    print(
        f"[TaskBalancedSampler/{label}] frames={len(task_ids)} "
        f"variants={len(counts)} "
        f"frames/variant min={min(per_task_frames)} max={max(per_task_frames)} "
        f"mean={mean:.1f} CV={cv:.3f}"
    )


# torch.multinomial refuses populations larger than this (int24 index limit).
_MULTINOMIAL_MAX_CATEGORIES = 1 << 24


def weighted_sample_indices(
    weights: torch.Tensor,
    num_samples: int,
    *,
    replacement: bool = True,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Weighted draw that works for populations larger than ``2**24``.

    ``torch.multinomial`` raises ``number of categories cannot exceed 2^24`` on
    large RoboCasa-scale frame pools (~27M). Fall back to CDF + ``searchsorted``
    when needed (replacement only; without replacement still uses multinomial).
    """
    if weights.ndim != 1:
        raise ValueError(f"weights must be 1D, got shape {tuple(weights.shape)}")
    if weights.dtype != torch.double:
        weights = weights.double()
    n = int(weights.numel())
    if n == 0 or num_samples <= 0:
        return torch.empty(0, dtype=torch.long)

    if n <= _MULTINOMIAL_MAX_CATEGORIES or not replacement:
        return torch.multinomial(
            weights, num_samples, replacement=replacement, generator=generator
        )

    cdf = torch.cumsum(weights, dim=0)
    total = float(cdf[-1].item())
    if not math.isfinite(total) or total <= 0:
        raise ValueError(f"weights must sum to a positive finite value, got {total}")
    # u ~ Uniform(0, total]; searchsorted(right=True) maps to categorical indices.
    u = torch.rand(num_samples, dtype=cdf.dtype, generator=generator) * total
    return torch.searchsorted(cdf, u, right=True).clamp_(0, n - 1)


class DistributedWeightedSampler(Sampler[int]):
    """DDP sampler: weighted frame draw per epoch, non-overlapping subset per rank."""

    def __init__(
        self,
        weights: torch.Tensor,
        num_samples: int,
        num_replicas: int | None = None,
        rank: int | None = None,
        replacement: bool = True,
        seed: int = 0,
    ) -> None:
        if num_replicas is None:
            if not dist.is_available() or not dist.is_initialized():
                raise RuntimeError("DistributedWeightedSampler requires initialized dist")
            num_replicas = dist.get_world_size()
        if rank is None:
            if not dist.is_available() or not dist.is_initialized():
                raise RuntimeError("DistributedWeightedSampler requires initialized dist")
            rank = dist.get_rank()

        if weights.dtype != torch.double:
            weights = weights.double()
        self.weights = weights
        self.num_samples = num_samples
        self.num_replicas = num_replicas
        self.rank = rank
        self.replacement = replacement
        self.seed = seed
        self.epoch = 0

        self.num_samples_per_rank = int(math.ceil(num_samples / num_replicas))
        self.total_size = self.num_samples_per_rank * num_replicas

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)
        indices = weighted_sample_indices(
            self.weights,
            self.total_size,
            replacement=self.replacement,
            generator=g,
        ).tolist()
        return iter(indices[self.rank : self.total_size : self.num_replicas])

    def __len__(self) -> int:
        return self.num_samples_per_rank

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch


def make_task_balanced_train_sampler(
    train_dataset,
    *,
    distributed: bool,
    world_size: int,
    rank: int,
    seed: int = 42,
    local_rank: int = 0,
):
    """Build DistributedWeightedSampler (DDP or single-GPU).

    Always uses our sampler so large frame pools (>2^24) stay valid; stock
    ``WeightedRandomSampler`` hits the same multinomial limit.
    """
    task_ids = build_frame_task_indices(train_dataset)
    weights = build_task_balanced_weights(task_ids)
    num_samples = len(train_dataset)

    if local_rank == 0:
        log_task_balance_stats(task_ids)

    if distributed:
        return DistributedWeightedSampler(
            weights=weights,
            num_samples=num_samples,
            num_replicas=world_size,
            rank=rank,
            replacement=True,
            seed=seed,
        )
    return DistributedWeightedSampler(
        weights=weights,
        num_samples=num_samples,
        num_replicas=1,
        rank=0,
        replacement=True,
        seed=seed,
    )