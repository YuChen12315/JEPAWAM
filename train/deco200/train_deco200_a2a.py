import os
import sys
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, REPO_ROOT)
import yaml
import time
import random
import argparse
import torch
import matplotlib
matplotlib.use("Agg")

import torch.backends.cudnn as cudnn
import torch.distributed as dist
from dataset.deco200_act_hist_dataset import Deco200ActHistLeRobotDataset
from models import create_model, get_model_trainer
from torchvision.transforms import v2 as transforms
import torchvision.transforms.functional as TF
try:
    from torch.optim.lr_scheduler import _LRScheduler
except:
    from torch.optim.lr_scheduler import LRScheduler as _LRScheduler

from utils.DistributedWeightedSampler import make_task_balanced_train_sampler
from datetime import datetime
from utils.loss_history import LossHistory, restore_best
import warnings

import torch.multiprocessing as mp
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
    """Pick the kernel on each call. Sigma is sampled inside GaussianBlur."""

    def __init__(self, kernel_sizes=(3, 5, 7), sigma=(0.1, 2.0)):
        self.kernel_sizes = tuple(kernel_sizes)
        self.sigma = sigma

    def __call__(self, img):
        kernel = random.choice(self.kernel_sizes)
        return transforms.GaussianBlur(kernel_size=kernel, sigma=self.sigma)(img)


class WarmUpLR(_LRScheduler):
    """warmup_training learning rate scheduler

    Args:
        optimizer: optimzier(e.g. SGD)
        total_iters: totoal_iters of warmup phase
    """

    def __init__(self, optimizer, total_iters, last_epoch=-1):
        self.total_iters = total_iters
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        """we will use the first m batches, and set the learning
        rate to base_lr * m / total_iters
        """
        return [base_lr * self.last_epoch / (self.total_iters + 1e-8) for base_lr in self.base_lrs]

def main(opt):
    import os
    os.environ['CUDA_VISIBLE_DEVICES'] = opt.device_id
    Cuda = True if torch.cuda.is_available() else False
    ngpus_per_node = torch.cuda.device_count()
    old_dir = opt.logs
    config = yaml.safe_load(open(opt.config, 'r'))
    img_size = config['data']['img_size']
    tac_size = config['data']['tac_size']
    img_mean, img_std = config['data']['img_mean'], config['data']['img_std']
    
    dataset_dir = config['data']['data_dir']
    if opt.distributed:
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        if local_rank == 0:
            print(f"[{os.getpid()}] (rank = {rank}, local_rank = {local_rank}) training...")
            print("GPU Device Count : ", ngpus_per_node)
    else:
        local_rank = 0
        rank = 0
        world_size = 1
        if torch.cuda.is_available():
            cudnn.benchmark = True

    model_name = config.get('model_name')
    series = config["model"]["series_name"]
    if local_rank == 0:
        opt.logs = opt.logs + '_' + model_name + '_' + series
        if os.path.exists(opt.logs):
            print('log dir exists, change to a new dir')
            current_date_str = datetime.now().strftime('%Y-%m-%d')  
            opt.logs = opt.logs + '_' + str(current_date_str) + '_'  + str(random.randint(0, 100))
        print('create log dir:', opt.logs)
        loss_dir = os.path.join(opt.logs, 'loss')
        if not os.path.exists(loss_dir):
            os.makedirs(loss_dir)

        config_save_path = os.path.join(opt.logs, 'config.yaml')
        with open(config_save_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False, allow_unicode=True, sort_keys=False)
        print('save config to:', config_save_path)

        loss_history = LossHistory(loss_dir, val_loss_flag=True)
        print("training opts:", opt)
    else:
        loss_history = None


    train_transform = transforms.Compose([
        transforms.Resize(img_size),
        transforms.RandomApply([transforms.ColorJitter(brightness=(0.7, 1.3), contrast=(0.8, 1.2), saturation=(0.8, 1.2))], p=0.5),
        transforms.RandomApply([RandomGaussianBlur()], p=0.5),
        transforms.ToImage(),
        transforms.ToDtype(torch.float32, scale=True),
        transforms.Normalize(
            mean=img_mean, 
            std=img_std),
        ])
    
    tac_train_transform = transforms.Compose(
        [
            transforms.Resize(tac_size),
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
        ]
    )
    val_transform = transforms.Compose([
        transforms.Resize(img_size),
        transforms.ToImage(),
        transforms.ToDtype(torch.float32, scale=True),
        transforms.Normalize(
            mean=img_mean, 
            std=img_std),
    ])
    tac_val_transform = transforms.Compose(
        [
            transforms.Resize(tac_size),
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
        ]
    )
    train_dataset = Deco200ActHistLeRobotDataset(
        data_dir=dataset_dir, train=True, transform=train_transform, tac_transform=tac_train_transform, **config
    )
    val_dataset = Deco200ActHistLeRobotDataset(
        data_dir=dataset_dir, train=False, transform=val_transform, tac_transform=tac_val_transform, **config
    )


    train_sampler = make_task_balanced_train_sampler(
        train_dataset,
        distributed=opt.distributed,
        world_size=world_size,
        rank=rank,
        seed=getattr(opt, "seed", 42),
        local_rank=local_rank,
    )
    
    batch_size = opt.batch_size // world_size if opt.distributed else opt.batch_size

    from dataset.deco200_dataset import deco200_worker_init_fn

    loader_common = {
        "num_workers": opt.num_workers,
        "pin_memory": True,
        "worker_init_fn": deco200_worker_init_fn if opt.num_workers > 0 else None,
    }
    if opt.num_workers > 0:
        loader_common["persistent_workers"] = True
        loader_common["prefetch_factor"] = 2

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=True,
        sampler=train_sampler,
        **loader_common,
    )

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        sampler=None,
        **loader_common,
    )

    model_cfg = dict(config['model'])
    model_name = config.get('model_name')
    print(f"[LOCAL_RANK:{local_rank}] ********[Training model:]", model_name, "***********")
    train, val = get_model_trainer(model_name)
    net = create_model(model_name, **model_cfg)
        
    if Cuda:
        if opt.distributed:  # DDP
            net = net.cuda(local_rank)
            for param in net.parameters():  
                dist.broadcast(param.data, src=0)
            net = torch.nn.parallel.DistributedDataParallel(net, device_ids=[local_rank], output_device=local_rank,
                                                            find_unused_parameters=True)
            net_without_ddp = net.module
            cudnn.benchmark = True
        else:
            if torch.cuda.device_count() > 1:  # DP
                net = torch.nn.DataParallel(net)
                cudnn.benchmark = True
                net = net.cuda()
                net_without_ddp = net.module
            else:  # Single GPU
                cudnn.benchmark = True
                net = net.cuda()
                net_without_ddp = net
    else:
        print('Please try to use GPU, otherwise it will take long time for training')
        net_without_ddp = net

    if opt.amp:
        from torch.amp import GradScaler as GradScaler
        scaler = GradScaler()
    else:
        scaler = None

    if not opt.adamw:
        if local_rank == 0:
            print('use sgd')
        optimizer = torch.optim.SGD(params=(p for p in net_without_ddp.parameters() if p.requires_grad), lr=opt.lr, momentum=0.843, weight_decay=0.00036)
    else:
        if local_rank == 0:
            print('use adamw')
        optimizer = torch.optim.AdamW(params=(p for p in net_without_ddp.parameters() if p.requires_grad), lr=opt.lr, betas=(0.9, 0.95), weight_decay=1e-6)

    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=(opt.epochs - opt.warm_up_epoch) * len(train_loader), eta_min=opt.lr_f)
    warmup_scheduler = WarmUpLR(optimizer, len(train_loader) * opt.warm_up_epoch)

    checkpoint = None
    if opt.resume:
        if local_rank == 0:
            print('resume from last weights')
        checkpoint = torch.load(os.path.join(old_dir, "last_weights.pth"), map_location='cpu')  # 读取之前保存的权重文件(包括优化器以及学习率策略)
        net_without_ddp.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        lr_scheduler.load_state_dict(checkpoint['lr_scheduler'])
        start_epoch = checkpoint['epoch'] + 1
        if opt.amp:
            scaler.load_state_dict(checkpoint["scaler"])
    else:
        start_epoch = 1

    best_val, save_epoch = restore_best(checkpoint, loss_history, "loss_action")
    if local_rank == 0 and opt.resume:
        print(f"restored best_val={best_val} at epoch {save_epoch}")
    for epoch in range(start_epoch, opt.epochs + 1):
        val_loss = None
        if opt.distributed:
            train_sampler.set_epoch(epoch)
        train_loss = train(net, net_without_ddp, train_loader, optimizer, warmup_scheduler, lr_scheduler, epoch, opt=opt, scaler=scaler, local_rank=local_rank)

        if epoch % opt.val_per_epoch == 0:
            val_loss = val(net, val_loader, epoch, opt, config, local_rank)
        
        if val_loss is not None:
            if val_loss["loss_action"] < best_val:
                best_val = val_loss["loss_action"]
                save_epoch = epoch
                if local_rank == 0:
                    print('save best model to logs!')
                    torch.save(net_without_ddp.state_dict(), os.path.join(opt.logs, 'best.pth'))

            
        if local_rank == 0:
            loss_history.append_loss(train_loss, val_loss)
            print('current best epoch:', save_epoch, '\n')
            print('lr:', optimizer.state_dict()['param_groups'][0]['lr'], '\n')
            save_file = {'model': net_without_ddp.state_dict(),
                         'optimizer': optimizer.state_dict(),
                         'lr_scheduler': lr_scheduler.state_dict(),
                         'epoch': epoch,
                         'best_val': best_val,
                         'best_epoch': save_epoch}
            if opt.amp:
                save_file["scaler"] = scaler.state_dict()
            if epoch >= 100:
                torch.save(save_file, os.path.join(opt.logs, "last_weights.pth"))

    if dist.is_initialized():
        dist.destroy_process_group()
        
if __name__ == '__main__':
    start_time = time.time()
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='config/A2AWM_deco200.yaml', help='Path to configuration YAML file')
    parser.add_argument('--adamw', default=True, type=str2bool, help='Use AdamW optimizer instead of SGD')
    parser.add_argument('--lr', type=float, default=1e-4, help='Initial learning rate') 
    parser.add_argument('--lr_f', type=float, default=1e-6, help='Final learning rate (minimum for cosine annealing)')
    parser.add_argument('--batch_size', type=int, default=256, help='Total batch size across all GPUs')
    parser.add_argument('--warm_up_epoch', type=int, default=10, help='Number of warmup epochs for learning rate')
    parser.add_argument('--epochs', type=int, default=200, help='Total number of training epochs')
    parser.add_argument('--val_per_epoch', type=int, default=10, help='Number of epochs between validations')
    # Use --log_dir: newer torchrun treats bare --logs as its own --logs-specs.
    parser.add_argument('--log_dir', type=str, default='./logs/deco200_a2a', help='Directory to save logs and models', dest='logs')
    parser.add_argument('--save_period', type=int, default=20, help='Number of epochs between model checkpoints')
    parser.add_argument('--resume', action='store_true', help='Resume training from the most recent checkpoint')
    parser.add_argument('--local_rank', default=-1, type=int, help='Local rank for distributed training (auto-set by torch.distributed)')
    parser.add_argument('--distributed', default=False, type=str2bool, help='Enable Distributed Data Parallel (DDP) training')
    parser.add_argument('--amp', default=True, type=str2bool, help='Enable automatic mixed precision training')
    parser.add_argument('--num_workers', type=int, default=16, help='Number of workers for data loading')
    parser.add_argument('--seed', type=int, default=42, help='Seed for DDP task-balanced sampling')
    parser.add_argument('--device_id', default='0', type=str, help='Comma-separated list of CUDA device IDs to use')
    opt = parser.parse_args()
    main(opt)
    end_time = time.time()
    run_time_in_seconds = end_time - start_time

    hours, remainder = divmod(run_time_in_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)

    print(f"Total training time: {int(hours)} h {int(minutes)} m {int(seconds)} s")