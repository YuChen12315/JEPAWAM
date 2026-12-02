import os
import torch
import torch.distributed as dist
import torch.nn.functional as F
from tqdm import tqdm
from torch.amp import autocast


def _parse_batch(batch):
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
    return img1, img2, tac1, tac2, prompt, attn_mask, obs_state, action, mask

def train(net, net_without_ddp, train_loader, optimizer, warmup_scheduler, lr_scheduler, epoch, opt, scaler, local_rank):
    if local_rank == 0:
        print("Start training")
        pbar = tqdm(total=len(train_loader), desc=f'Epoch {epoch}/{opt.epochs}', postfix=dict, mininterval=0.3)
    net.train()
    total_loss = 0

    for batch_idx, batch in enumerate(train_loader):
        img1, img2, tac1, tac2, prompt, attn_mask, obs, action, mask = _parse_batch(batch)
        img1 = img1.cuda(local_rank)  # (b, 3, h, w)
        img2 = img2.cuda(local_rank)  # (b, 3, h, w)
        obs = obs.cuda(local_rank)    # (b, 8)
        action = action.cuda(local_rank)  # (b, chunksize, 8)
        task_idx = prompt.cuda(local_rank)  # (b, )
        tac1 = tac1.cuda(local_rank)
        tac2 = tac2.cuda(local_rank)
        
        # NOTE: mask is not used in diffusion loss
        optimizer.zero_grad()
        if epoch <= opt.warm_up_epoch:
            warmup_scheduler.step()
        if not opt.amp:
            out, noise = net(img1, img2, obs=obs, act=action, task_idx=task_idx, tac1=tac1, tac2=tac2, training=True)
            loss = F.mse_loss(out, noise - action)
            loss.backward()
            optimizer.step()
        else:
            with autocast(device_type='cuda', enabled=True, dtype=torch.float16):
                out, noise = net(img1, img2, obs=obs, act=action, prompt=task_idx, tac1=tac1, tac2=tac2, training=True) # (b, chunksize, 26)
                loss = F.mse_loss(out, noise - action) 
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
        total_loss += loss.item()

        if local_rank == 0:
            pbar.set_postfix(**{'total_loss': total_loss / (batch_idx + 1),
                                'lr': optimizer.state_dict()['param_groups'][0]['lr']})
            pbar.update(1)

    if dist.is_available() and dist.is_initialized():
        dist.barrier()
    epoch_loss = total_loss / len(train_loader)
    if epoch % opt.save_period == 0 and local_rank == 0 and epoch > opt.epochs // 2:
        print('save model to logs')
        torch.save(net_without_ddp.state_dict(),
                   os.path.join(opt.logs, 'epoch_%d_loss_%f.pth') % (epoch, total_loss))  # 保存模型

    return epoch_loss


def val(net, test_loader, criterion, epoch, opt, act_dim, chunksize, local_rank):
    if local_rank == 0:
        print("Start validation")
        pbar = tqdm(total=len(test_loader), desc=f'Epoch {epoch}/{opt.epochs}', postfix=dict, mininterval=0.3)
    net.eval()
    total_loss = 0
    mae = torch.zeros(chunksize, act_dim).cuda(local_rank)  # (chunksize, 26) 用于统计模型的l1误差
    
    with torch.no_grad():
        for batch_idx, (img1, img2, tac1, tac2, obs, action, mask, task_idx) in enumerate(test_loader):
            img1 = img1.cuda(local_rank)
            img2 = img2.cuda(local_rank)

            obs = obs.cuda(local_rank)
            action = action.cuda(local_rank)
            mask = mask.cuda(local_rank)
            task_idx = task_idx.cuda(local_rank)
            tac1 = tac1.cuda(local_rank)
            tac2 = tac2.cuda(local_rank)

            out = net(img1, img2, obs=obs, act=action, task_idx=task_idx, tac1=tac1, tac2=tac2, training=False)

            mask = mask.unsqueeze(-1).repeat(1, 1, act_dim)
            loss = (mask * criterion(out, action)).sum() / mask.sum()
            total_loss += loss.item()
            
            ae = (mask * torch.abs(out - action)).sum(0) # (chunksize, 8)
            dist.all_reduce(ae)
            mae += ae
            if local_rank == 0:
                ae = [round(x / opt.batch_size / chunksize, 2) for x in ae.sum(0).tolist()]
                pbar.set_postfix(**{'val_loss': total_loss / (batch_idx + 1), 'AE': ae})
                pbar.update(1)
                
    dist.barrier()
    mae = mae / len(test_loader) / opt.batch_size
    mae = torch.round(mae * 100) / 100 # 打印的时候保留两位
    epoch_loss = total_loss / len(test_loader)
    if local_rank == 0:
        print("\nVal epoch loss: %f" % epoch_loss)
        print('\nmae: ', mae)
    return epoch_loss


