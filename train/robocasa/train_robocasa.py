import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, REPO_ROOT)

import argparse
import random
import time
import warnings
from datetime import datetime

import matplotlib
matplotlib.use("Agg")

import torch
import torch.backends.cudnn as cudnn
import torch.distributed as dist
import torch.multiprocessing as mp
import yaml
from torchvision.transforms import v2 as transforms

from dataset.robocasa_dataset import RoboCasaLeRobotDataset, robocasa_worker_init_fn
from models import create_model, get_model_trainer
from torch.utils.data.distributed import DistributedSampler
from utils.loss_history import LossHistory, restore_best

try:
    from torch.optim.lr_scheduler import _LRScheduler
except ImportError:
    from torch.optim.lr_scheduler import LRScheduler as _LRScheduler

mp.set_start_method("spawn", force=True)
warnings.filterwarnings("ignore")


def str2bool(value):
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "t", "yes", "y"}:
        return True
    if text in {"0", "false", "f", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"expected a boolean, got {value!r}")


class RandomGaussianBlur:
    def __init__(self, kernel_sizes=(3, 5, 7), sigma=(0.1, 2.0)):
        self.kernel_sizes = tuple(kernel_sizes)
        self.sigma = sigma

    def __call__(self, img):
        kernel = random.choice(self.kernel_sizes)
        return transforms.GaussianBlur(kernel_size=kernel, sigma=self.sigma)(img)


class WarmUpLR(_LRScheduler):
    def __init__(self, optimizer, total_iters, last_epoch=-1):
        self.total_iters = total_iters
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        return [
            base_lr * self.last_epoch / (self.total_iters + 1e-8)
            for base_lr in self.base_lrs
        ]


def main(opt):
    os.environ["CUDA_VISIBLE_DEVICES"] = opt.device_id
    Cuda = torch.cuda.is_available()
    ngpus_per_node = torch.cuda.device_count()
    old_dir = opt.logs
    config = yaml.safe_load(open(opt.config, "r"))
    img_size = config["data"]["img_size"]
    img_mean, img_std = config["data"]["img_mean"], config["data"]["img_std"]
    dataset_dir = config["data"]["data_dir"]

    if opt.distributed:
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        dist.init_process_group(backend="nccl")
        if local_rank == 0:
            print(f"[{os.getpid()}] (rank={rank}, local_rank={local_rank}) training...")
            print("GPU Device Count : ", ngpus_per_node)
    else:
        local_rank = 0
        rank = 0
        world_size = 1
        if torch.cuda.is_available():
            cudnn.benchmark = True

    model_name = config.get("model_name")
    series = config["model"]["series_name"]
    if local_rank == 0:
        opt.logs = opt.logs + "_" + model_name + "_" + series
        if os.path.exists(opt.logs):
            print("log dir exists, change to a new dir")
            current_date_str = datetime.now().strftime("%Y-%m-%d")
            opt.logs = opt.logs + "_" + str(current_date_str) + "_" + str(random.randint(0, 100))
        print("create log dir:", opt.logs)
        loss_dir = os.path.join(opt.logs, "loss")
        os.makedirs(loss_dir, exist_ok=True)

        config_save_path = os.path.join(opt.logs, "config.yaml")
        with open(config_save_path, "w") as f:
            yaml.dump(config, f, default_flow_style=False, allow_unicode=True, sort_keys=False)
        print("save config to:", config_save_path)

        do_val = opt.val_per_epoch > 0
        loss_history = LossHistory(loss_dir, val_loss_flag=do_val)
        print("training opts:", opt)
    else:
        loss_history = None
        do_val = opt.val_per_epoch > 0

    train_transform = transforms.Compose(
        [
            transforms.Resize(img_size),
            transforms.RandomApply(
                [
                    transforms.ColorJitter(
                        brightness=(0.7, 1.3),
                        contrast=(0.8, 1.2),
                        saturation=(0.8, 1.2),
                    )
                ],
                p=0.5,
            ),
            transforms.RandomApply([RandomGaussianBlur()], p=0.5),
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Normalize(mean=img_mean, std=img_std),
        ]
    )

    train_dataset = RoboCasaLeRobotDataset(
        data_dir=dataset_dir, train=True, transform=train_transform, **config
    )
    val_dataset = None
    if do_val:
        val_transform = transforms.Compose(
            [
                transforms.Resize(img_size),
                transforms.ToImage(),
                transforms.ToDtype(torch.float32, scale=True),
                transforms.Normalize(mean=img_mean, std=img_std),
            ]
        )
        val_dataset = RoboCasaLeRobotDataset(
            data_dir=dataset_dir, train=False, transform=val_transform, **config
        )

    # RoboCasa pretrain is large (~27M frames) and relatively even across tasks;
    # use plain random/DistributedSampler instead of task-balanced multinomial
    # (epoch-start CDF over 27M weights is slow and memory-heavy).
    if opt.distributed:
        train_sampler = DistributedSampler(
            train_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=getattr(opt, "seed", 42),
            drop_last=True,
        )
    else:
        train_sampler = None

    batch_size = opt.batch_size // world_size if opt.distributed else opt.batch_size
    loader_common = {
        "num_workers": opt.num_workers,
        "pin_memory": True,
        "worker_init_fn": robocasa_worker_init_fn if opt.num_workers > 0 else None,
    }
    if opt.num_workers > 0:
        loader_common["persistent_workers"] = True
        loader_common["prefetch_factor"] = 2

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=(train_sampler is None),
        drop_last=True,
        sampler=train_sampler,
        **loader_common,
    )
    val_loader = None
    if do_val:
        val_loader = torch.utils.data.DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            drop_last=False,
            sampler=None,
            **loader_common,
        )

    model_cfg = dict(config["model"])
    print(f"[LOCAL_RANK:{local_rank}] ********[Training model:]", model_name, "***********")
    train, val = get_model_trainer(model_name)
    net = create_model(model_name, **model_cfg)

    if Cuda:
        if opt.distributed:
            net = net.cuda(local_rank)
            for param in net.parameters():
                dist.broadcast(param.data, src=0)
            net = torch.nn.parallel.DistributedDataParallel(
                net,
                device_ids=[local_rank],
                output_device=local_rank,
                find_unused_parameters=False,
            )
            net_without_ddp = net.module
            cudnn.benchmark = True
        elif torch.cuda.device_count() > 1:
            net = torch.nn.DataParallel(net)
            cudnn.benchmark = True
            net = net.cuda()
            net_without_ddp = net.module
        else:
            cudnn.benchmark = True
            net = net.cuda()
            net_without_ddp = net
    else:
        print("Please try to use GPU, otherwise it will take long time for training")
        net_without_ddp = net

    if opt.amp:
        from torch.amp import GradScaler as GradScaler

        scaler = GradScaler()
    else:
        scaler = None

    if not opt.adamw:
        if local_rank == 0:
            print("use sgd")
        optimizer = torch.optim.SGD(
            params=(p for p in net_without_ddp.parameters() if p.requires_grad),
            lr=opt.lr,
            momentum=0.843,
            weight_decay=0.00036,
        )
    else:
        if local_rank == 0:
            print("use adamw")
        optimizer = torch.optim.AdamW(
            params=(p for p in net_without_ddp.parameters() if p.requires_grad),
            lr=opt.lr,
            betas=(0.9, 0.95),
            weight_decay=1e-6,
        )

    steps_per_epoch = len(train_loader)
    total_steps = opt.epochs * steps_per_epoch
    warm_up_steps = max(int(opt.warm_up_steps), 0)
    cosine_steps = max(total_steps - warm_up_steps, 1)
    if local_rank == 0:
        print(
            f"schedule: steps/epoch={steps_per_epoch}, total_steps={total_steps}, "
            f"warm_up_steps={warm_up_steps}, cosine_steps={cosine_steps}"
        )
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=cosine_steps,
        eta_min=opt.lr_f,
    )
    warmup_scheduler = WarmUpLR(optimizer, warm_up_steps)

    checkpoint = None
    if opt.resume:
        if local_rank == 0:
            print("resume from last weights")
        checkpoint = torch.load(os.path.join(old_dir, "last_weights.pth"), map_location="cpu")
        net_without_ddp.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        lr_scheduler.load_state_dict(checkpoint["lr_scheduler"])
        start_epoch = checkpoint["epoch"] + 1
        if opt.amp:
            scaler.load_state_dict(checkpoint["scaler"])
    else:
        start_epoch = 1

    best_val, save_epoch = restore_best(checkpoint, loss_history, "loss_action")
    if local_rank == 0 and opt.resume:
        print(f"restored best_val={best_val} at epoch {save_epoch}")

    for epoch in range(start_epoch, opt.epochs + 1):
        val_loss = None
        if opt.distributed and train_sampler is not None:
            train_sampler.set_epoch(epoch)
        train_loss = train(
            net,
            net_without_ddp,
            train_loader,
            optimizer,
            warmup_scheduler,
            lr_scheduler,
            epoch,
            opt=opt,
            scaler=scaler,
            local_rank=local_rank,
        )

        if do_val and epoch % opt.val_per_epoch == 0:
            val_loss = val(net, val_loader, epoch, opt, config, local_rank)

        # Prefer val metric when available; otherwise track best train action loss.
        metric = None
        if val_loss is not None:
            metric = val_loss["loss_action"]
        elif train_loss is not None:
            metric = train_loss.get("loss_action", train_loss.get("loss"))
        if metric is not None and metric < best_val:
            best_val = metric
            save_epoch = epoch
            if local_rank == 0:
                print("save best model to logs!")
                torch.save(net_without_ddp.state_dict(), os.path.join(opt.logs, "best.pth"))

        if local_rank == 0:
            loss_history.append_loss(train_loss, val_loss)
            print("current best epoch:", save_epoch, "\n")
            print("lr:", optimizer.state_dict()["param_groups"][0]["lr"], "\n")
            save_file = {
                "model": net_without_ddp.state_dict(),
                "optimizer": optimizer.state_dict(),
                "lr_scheduler": lr_scheduler.state_dict(),
                "epoch": epoch,
                "best_val": best_val,
                "best_epoch": save_epoch,
            }
            if opt.amp:
                save_file["scaler"] = scaler.state_dict()
            torch.save(save_file, os.path.join(opt.logs, "last_weights.pth"))

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    start_time = time.time()
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config/A2AWM_robocasa.yaml")
    parser.add_argument("--adamw", default=True, type=str2bool)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lr_f", type=float, default=1e-6)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument(
        "--warm_up_steps",
        type=int,
        default=5000,
        help="Linear LR warmup steps (not epochs). Cosine starts after this.",
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument(
        "--val_per_epoch",
        type=int,
        default=0,
        help="Validate every N epochs; 0 disables val entirely (pretrain default).",
    )
    parser.add_argument(
        "--log_dir",
        type=str,
        default="./logs/robocasa_jepa",
        dest="logs",
        help="Directory to save logs and models",
    )
    parser.add_argument("--save_period", type=int, default=20)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--local_rank", default=-1, type=int)
    parser.add_argument("--distributed", default=False, type=str2bool)
    parser.add_argument("--amp", default=True, type=str2bool)
    parser.add_argument("--num_workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device_id", default="0", type=str)
    opt = parser.parse_args()
    main(opt)

    run_time_in_seconds = time.time() - start_time
    hours, remainder = divmod(run_time_in_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    print(f"Total training time: {int(hours)} h {int(minutes)} m {int(seconds)} s")
