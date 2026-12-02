import os

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.amp import autocast
from tqdm import tqdm


def strip_task_idx(batch):
    """Split optional trailing task_idx.

    Supported lengths (incl. task):
      10 / 11  — deco200 without tactile images (+ optional act_hist)
      14 / 15  — with tactile images (+ optional act_hist)
    """
    if len(batch) in (10, 11, 14, 15):
        return batch[:-1], batch[-1]
    return batch, None


def _parse_batch(batch):
    """Parse UniVTAC/deco200-style batch, optionally with act_hist.

    Without act_hist (14 fields incl. task):
      img1, img2, img1_t, img2_t, tac*, prompt, attn, obs, action, mask, task
    With act_hist (15 fields incl. task):
      ... obs, action, act_hist, mask, task
    Without tactile (10/11 fields incl. task):
      img1, img2, img1_t, img2_t, prompt, attn, obs, action, [act_hist,] mask, task
    """
    batch, _task_idx = strip_task_idx(batch)
    act_hist = None
    if len(batch) == 14:
        (
            img1,
            img2,
            img1_t,
            img2_t,
            _tac1,
            _tac2,
            _tac1_t,
            _tac2_t,
            prompt,
            attn_mask,
            obs_state,
            action,
            act_hist,
            mask,
        ) = batch
    elif len(batch) == 13:
        (
            img1,
            img2,
            img1_t,
            img2_t,
            _tac1,
            _tac2,
            _tac1_t,
            _tac2_t,
            prompt,
            attn_mask,
            obs_state,
            action,
            mask,
        ) = batch
    elif len(batch) == 10:
        (
            img1,
            img2,
            img1_t,
            img2_t,
            prompt,
            attn_mask,
            obs_state,
            action,
            act_hist,
            mask,
        ) = batch
    elif len(batch) == 9:
        img1, img2, img1_t, img2_t, prompt, attn_mask, obs_state, action, mask = batch
    else:
        raise ValueError(f"Unexpected batch length {len(batch)}")
    return img1, img2, img1_t, img2_t, prompt, attn_mask, obs_state, action, act_hist, mask


def train(net, net_without_ddp, train_loader, optimizer, warmup_scheduler, lr_scheduler, epoch, opt, scaler, local_rank):
    if local_rank == 0:
        print("Start training (A2AWM)")
        pbar = tqdm(total=len(train_loader), desc=f"Epoch {epoch}/{opt.epochs}", mininterval=0.3)
    net.train()
    total_loss = 0.0
    total_fm = 0.0
    total_ae = 0.0
    total_ic = 0.0
    total_img = 0.0

    for batch_idx, batch in enumerate(train_loader):
        img1, img2, img1_t, img2_t, prompt, attn_mask, obs_state, action, act_hist, mask = _parse_batch(batch)
        if act_hist is None:
            raise RuntimeError(
                "A2AWM requires act_hist. Set data.return_act_hist=true in the config."
            )

        imgs = torch.stack([img1.cuda(local_rank), img2.cuda(local_rank)], dim=1)
        img_ts = torch.stack([img1_t.cuda(local_rank), img2_t.cuda(local_rank)], dim=1)
        prompt = prompt.cuda(local_rank)
        attn_mask = attn_mask.cuda(local_rank)
        obs_state = obs_state.cuda(local_rank)
        action = action.cuda(local_rank)
        act_hist = act_hist.cuda(local_rank)
        mask = mask.cuda(local_rank)

        optimizer.zero_grad()
        global_step = (epoch - 1) * len(train_loader) + batch_idx
        warm_up_steps = getattr(opt, "warm_up_steps", None)
        if warm_up_steps is not None:
            if global_step < warm_up_steps:
                warmup_scheduler.step()
            else:
                lr_scheduler.step()
        elif epoch <= opt.warm_up_epoch:
            warmup_scheduler.step()
        else:
            lr_scheduler.step()

        with autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):
            out = net(
                imgs,
                img_ts,
                prompt=prompt,
                act=action,
                obs=obs_state,
                attn_mask=attn_mask,
                training=True,
                act_hist=act_hist,
            )
            core = net_without_ddp
            losses = core.compute_losses(out, action, mask=mask)
            loss = losses["loss"]

        loss.backward()
        optimizer.step()

        total_loss += float(loss.item())
        total_fm += float(losses["loss_fm"].item())
        total_ae += float(losses["loss_ae"].item())
        total_ic += float(losses["loss_ic"].item())
        total_img += float(losses["loss_img"].item())

        if local_rank == 0:
            n = batch_idx + 1
            pbar.set_postfix(
                **{
                    "loss": total_loss / n,
                    "fm": total_fm / n,
                    "ae": total_ae / n,
                    "ic": total_ic / n,
                    "img": total_img / n,
                    "lr": optimizer.state_dict()["param_groups"][0]["lr"],
                }
            )
            pbar.update(1)

    if dist.is_available() and dist.is_initialized():
        dist.barrier()
    epoch_loss = total_loss / max(len(train_loader), 1)
    if epoch % opt.save_period == 0 and local_rank == 0 and epoch >= 100:
        print("save model to logs")
        folder_name = os.path.basename(opt.logs.rstrip("/"))
        torch.save(
            net_without_ddp.state_dict(),
            os.path.join(opt.logs, "%s_epoch_%d_loss_%f.pth") % (folder_name, epoch, epoch_loss),
        )
    return {
        "loss": epoch_loss,
        "loss_fm": total_fm / max(len(train_loader), 1),
        "loss_ae": total_ae / max(len(train_loader), 1),
        "loss_ic": total_ic / max(len(train_loader), 1),
        "loss_action": total_fm / max(len(train_loader), 1),
    }


def val(net, test_loader, epoch, opt, config, local_rank):
    if local_rank == 0:
        print("Start validation (A2AWM)")
        pbar = tqdm(
            total=len(test_loader),
            desc=f"Epoch {epoch}/{opt.epochs}",
            postfix=dict,
            mininterval=0.3,
        )
    net.eval()
    total_loss = 0.0
    chunksize, act_dim = config["model"]["chunk_size"], config["model"]["action_dim"]
    mae = torch.zeros(chunksize, act_dim).cuda(local_rank)

    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader):
            img1, img2, img1_t, img2_t, prompt, attn_mask, obs_state, action, act_hist, mask = _parse_batch(
                batch
            )
            if act_hist is None:
                raise RuntimeError("A2AWM val requires act_hist (data.return_act_hist=true).")

            imgs = torch.stack([img1.cuda(local_rank), img2.cuda(local_rank)], dim=1)
            prompt = prompt.cuda(local_rank)
            attn_mask = attn_mask.cuda(local_rank)
            obs_state = obs_state.cuda(local_rank)
            action = action.cuda(local_rank)
            act_hist = act_hist.cuda(local_rank)
            mask = mask.cuda(local_rank)

            with autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):
                out = net(
                    imgs,
                    None,
                    prompt=prompt,
                    act=action,
                    obs=obs_state,
                    attn_mask=attn_mask,
                    training=False,
                    act_hist=act_hist,
                )

            mask_d = mask.unsqueeze(-1).repeat(1, 1, act_dim)
            loss = (mask_d * F.l1_loss(out, action, reduction="none")).sum() / mask_d.sum()
            total_loss += float(loss.item())

            ae = (mask_d * torch.abs(out - action)).sum(0)
            if dist.is_available() and dist.is_initialized():
                dist.all_reduce(ae)
            mae += ae
            if local_rank == 0:
                ae_list = [round(x / opt.batch_size / chunksize, 2) for x in ae.sum(0).tolist()]
                pbar.set_postfix(**{"val_loss": total_loss / (batch_idx + 1), "AE": ae_list})
                pbar.update(1)

    if dist.is_available() and dist.is_initialized():
        dist.barrier()
    mae = mae / len(test_loader) / opt.batch_size
    mae = torch.round(mae * 100) / 100
    epoch_loss = total_loss / max(len(test_loader), 1)
    if local_rank == 0:
        print("\nVal epoch loss: %f" % epoch_loss)
        print("\nmae: ", mae)
    return {"loss_action": epoch_loss}
