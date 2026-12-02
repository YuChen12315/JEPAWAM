import os
import torch
import torch.distributed as dist
import torch.nn.functional as F
from tqdm import tqdm
from torch.amp import autocast


def strip_task_idx(batch):
    """Split optional trailing task_idx from a UniVTACDataset batch."""
    if len(batch) == 14:
        return batch[:13], batch[13]
    return batch, None


def _parse_batch(batch):
    batch, _task_idx = strip_task_idx(batch)
    if len(batch) == 13:
        (
            img1,
            img2,
            img1_t,
            img2_t,
            tac1,
            tac2,
            tac1_t,
            tac2_t,
            prompt,
            attn_mask,
            obs_state,
            action,
            mask,
        ) = batch
    else:
        img1, img2, img1_t, img2_t, prompt, attn_mask, obs_state, action, mask = batch
    return img1, img2, img1_t, img2_t, prompt, attn_mask, obs_state, action, mask


def train(net, net_without_ddp, train_loader, optimizer, warmup_scheduler, lr_scheduler, epoch, opt, scaler, local_rank):
    if local_rank == 0:
        print("Start training")
        pbar = tqdm(total=len(train_loader), desc=f'Epoch {epoch}/{opt.epochs}', mininterval=0.3)
    net.train()
    total_loss = 0
    total_loss_latent = 0
    total_loss_df = 0

    for batch_idx, batch in enumerate(train_loader):
        img1, img2, img1_t, img2_t, prompt, attn_mask, obs_state, action, mask = _parse_batch(batch)
        imgs = torch.stack([img1.cuda(local_rank), img2.cuda(local_rank)], dim=1)  # (b, n, 3, h, w)
        img_ts = torch.stack([img1_t.cuda(local_rank), img2_t.cuda(local_rank)], dim=1)
        prompt = prompt.cuda(local_rank)  # (b, 128, 4096)
        attn_mask = attn_mask.cuda(local_rank)  # (b, 128)
        obs_state = obs_state.cuda(local_rank)    # (b, obs_dim)
        action = action.cuda(local_rank)  # (b, chunksize, action_dim)
        mask = mask.unsqueeze(-1).repeat(1, 1, action.shape[-1]).cuda(local_rank)
        
        optimizer.zero_grad()
        if epoch <= opt.warm_up_epoch:
            warmup_scheduler.step()
        else:
            lr_scheduler.step()

        with autocast(device_type='cuda', enabled=True, dtype=torch.bfloat16):
            act, noise, rec_latent, img_t, ori_t = net(imgs, img_ts, prompt=prompt, act=action, obs=obs_state, attn_mask=attn_mask, training=True)
            latent_loss = F.l1_loss(rec_latent, img_t.detach()) * 0.1
            w = action.new_ones(action.shape[-1])
            # w[-6:] = 0.1  # 后六维加权系数，按需要改

            err = F.mse_loss(act, noise - action, reduction='none')  # (B, T, D)
            df_loss = (mask * err * w).sum() / mask.sum()
            loss = latent_loss + df_loss
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        total_loss_latent += latent_loss.item()
        total_loss_df += df_loss.item()

        if local_rank == 0:
            pbar.set_postfix(**{'total_loss': total_loss / (batch_idx + 1),
                                'latent_loss': total_loss_latent / (batch_idx + 1),
                                'df_loss': total_loss_df / (batch_idx + 1),
                                'lr': optimizer.state_dict()['param_groups'][0]['lr']})
            pbar.update(1)

    if dist.is_available() and dist.is_initialized():
        dist.barrier()
    epoch_loss = total_loss / len(train_loader)
    if epoch % opt.save_period == 0 and local_rank == 0 and epoch >= 100:
        print('save model to logs')
        folder_name = os.path.basename(opt.logs.rstrip('/'))
        torch.save(net_without_ddp.state_dict(),
                    os.path.join(opt.logs, '%s_epoch_%d_loss_%f.pth') % (folder_name, epoch, epoch_loss))  # 保存模型
    return {'loss': epoch_loss, 'loss_latent': total_loss_latent / len(train_loader), 'loss_action': total_loss_df / len(train_loader)}


def val(net, test_loader, epoch, opt, config, local_rank):
    if local_rank == 0:
        print("Start validation")
        pbar = tqdm(total=len(test_loader), desc=f'Epoch {epoch}/{opt.epochs}', postfix=dict, mininterval=0.3)
    net.eval()
    total_loss = 0
    chunksize, act_dim = config['model']['chunk_size'], config['model']['action_dim']
    mae = torch.zeros(chunksize, act_dim).cuda(local_rank)  # (chunksize, 26) 用于统计模型的l1误差
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader):
            img1, img2, img1_t, img2_t, prompt, attn_mask, obs_state, action, mask = _parse_batch(batch)
            imgs = torch.stack([img1.cuda(local_rank), img2.cuda(local_rank)], dim=1)  # (b, n, 3, h, w)

            prompt = prompt.cuda(local_rank)  # (b, 128, 4096)
            attn_mask = attn_mask.cuda(local_rank)  # (b, 128)
            obs_state = obs_state.cuda(local_rank)    # (b, obs_dim)
            action = action.cuda(local_rank)  # (b, chunksize, action_dim)
            mask = mask.cuda(local_rank)

            with autocast(device_type='cuda', enabled=True, dtype=torch.bfloat16):
                out = net(imgs, None, prompt=prompt, act=action, obs=obs_state, attn_mask=attn_mask, training=False)

            mask = mask.unsqueeze(-1).repeat(1, 1, act_dim)
            loss = (mask * F.l1_loss(out, action, reduction='none')).sum() / mask.sum()
            total_loss += loss.item()
            
            ae = (mask * torch.abs(out - action)).sum(0) # (chunksize, 28)
            if dist.is_available() and dist.is_initialized():
                dist.all_reduce(ae)
            mae += ae
            if local_rank == 0:
                ae = [round(x / opt.batch_size / chunksize, 2) for x in ae.sum(0).tolist()]
                pbar.set_postfix(**{'val_loss': total_loss / (batch_idx + 1), 'AE': ae})
                pbar.update(1)
                
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
    mae = mae / len(test_loader) / opt.batch_size
    mae = torch.round(mae * 100) / 100 # 打印的时候保留两位
    epoch_loss = total_loss / len(test_loader)
    if local_rank == 0:
        print("\nVal epoch loss: %f" % epoch_loss)
        print('\nmae: ', mae)
    return {'loss_action': epoch_loss}
    