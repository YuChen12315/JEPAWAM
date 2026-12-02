import torch
from PIL import Image
from torchvision.transforms import v2 as transforms
from utils.tokenizer import HFEmbedder
from models import create_model



class letterbox:
    """
    Resize image with preserved aspect ratio and pad to square size.
    Keep behavior aligned with training/eval preprocessing in train.py.
    """

    def __init__(self, size=256, fill=128):
        self.size = int(size)
        self.fill = fill

    def __call__(self, img: Image.Image):
        w, h = img.size
        scale = self.size / max(h, w)
        new_w, new_h = int(w * scale), int(h * scale)
        img = img.resize((new_w, new_h), Image.BILINEAR)

        pad_w = self.size - new_w
        pad_h = self.size - new_h
        left = pad_w // 2
        top = pad_h // 2
        right = pad_w - left
        bottom = pad_h - top
        img = transforms.functional.pad(img, (left, top, right, bottom), fill=self.fill)
        return img
  
    
def preprocess(img1, img2, obs, tac1, tac2, yaml_config, device=None):
    norm_type = yaml_config['data']['norm_type']
    model_config = yaml_config['model']
    use_obs = model_config.get('obs_state', True)
    use_tac = model_config.get('tac_state', False)

    if use_obs:     # norm obs (kept strictly aligned with UniVTACDataset)
        obs = torch.tensor(obs, dtype=torch.float32)
        # Truncate to the obs_dim used at training time
        obs_dim = len(yaml_config['data']['observation_mean'])
        assert obs.numel() >= obs_dim, (
            f"Runtime obs has {obs.numel()} dims, but training obs_dim={obs_dim}"
        )
        # obs = obs.flatten()[:obs_dim]
        if norm_type == 'mean_std':
            obs_mean = torch.tensor(yaml_config['data']['observation_mean'])
            obs_std = torch.tensor(yaml_config['data']['observation_std']).clamp_min(1e-8)
            obs = (obs - obs_mean) / obs_std
        else:
            obs_min = torch.tensor(yaml_config['data']['observation_min'])
            obs_max = torch.tensor(yaml_config['data']['observation_max'])

            obs = (obs - obs_min) / (obs_max - obs_min + 1e-8)
        obs = obs.unsqueeze(0)
        obs = obs.to(device)


    # preprocess image
    img_config = yaml_config['data']
    test_transform = transforms.Compose([
        transforms.Resize(img_config['img_size']),
        transforms.ToImage(),
        transforms.ToDtype(torch.float32, scale=True),
        transforms.Normalize(
            mean=img_config['img_mean'],
            std=img_config['img_std'])
    ])
    img1 = Image.fromarray(img1)
    img1 = test_transform(img1)
    img1 = img1.unsqueeze(0) # pil2tensor and unsqueeze (b, 3, h, w)
    img2 = Image.fromarray(img2)
    img2 = test_transform(img2)
    img2 = img2.unsqueeze(0) # pil2tensor and unsqueeze (b, 3, h, w)
    img1, img2 = img1.to(device), img2.to(device)

    if use_tac:
        tac_transform = transforms.Compose([
            transforms.Resize(img_config['tac_size']),
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Normalize(
                mean=img_config['tac_mean'],
                std=img_config['tac_std'])
        ])
        tac1 = Image.fromarray(tac1)
        tac1 = tac_transform(tac1)
        tac1 = tac1.unsqueeze(0) # pil2tensor and unsqueeze (b, 3, h, w)
        tac2 = Image.fromarray(tac2)
        tac2 = tac_transform(tac2)
        tac2 = tac2.unsqueeze(0) # pil2tensor and unsqueeze (b, 3, h, w)
        tac1, tac2 = tac1.to(device), tac2.to(device)
    return img1, img2, obs, tac1, tac2


def postprocess(action, yaml_config):
    """Inverse of UniVTACDataset normalization. Must mirror dataset forward path exactly."""
    norm_type = yaml_config['data']['norm_type']
    action_dim = len(yaml_config['data']['action_mean'])
    if norm_type == 'mean_std':
        action_mean = torch.tensor(yaml_config['data']['action_mean'])
        action_std = torch.tensor(yaml_config['data']['action_std']).clamp_min(1e-8)
        action = action * action_std[None, :] + action_mean[None, :]
    else:
        action_min = torch.tensor(yaml_config['data']['action_min'])
        action_max = torch.tensor(yaml_config['data']['action_max'])
        # Dataset forward: (x - min) / (max - min + 1e-8) -> inverse uses the same offset
        action = action * (action_max - action_min + 1e-8)[None, :] + action_min[None, :]
    return action


def predict_action(model, device, yaml_config, img1, img2, text_embedding, mask, obs, task_idx=None, tac1=None, tac2=None):
    use_task_condition = yaml_config.get("model", {}).get("use_task_condition", False)
    with torch.no_grad():
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            img1, img2, obs, tac1, tac2 = preprocess(img1, img2, obs, tac1, tac2, yaml_config, device=device)
            if yaml_config.get("model_name", "") == "vtacformer":
                image = torch.cat([img1.unsqueeze(1), img2.unsqueeze(1)], dim=1)  # (b, n, c, h, w)
                tactile = torch.cat([tac1.unsqueeze(1), tac2.unsqueeze(1)], dim=1)  # (b, n, c, h, w)
                action = model(image=image, qpos=obs, actions=None, tactile=tactile, epoch=999)
            else:
                if use_task_condition:
                    task_idx = torch.tensor(task_idx, dtype=torch.long).unsqueeze(0).to(device)
                    action = model(img1, img2, tac1=tac1, tac2=tac2, task_idx=task_idx, obs=obs, act=None, training=False)
                    # imgs = [img1, img2]
                    # imgs = imgs = torch.stack(imgs, dim=1)  # [1, n_view, 3, H, W]
                    # tacs = None
                    # action = model(imgs, obs=obs, act=None, task_idx=task_idx, tacs=tacs, action_mask=None, training=False)
                else:
                    imgs = torch.stack([img1, img2], dim=1)
                    action = model(imgs, None, prompt=text_embedding, attn_mask=mask, obs=obs, act=None, training=False)
            action = action.cpu().squeeze(0) # (1, chunksize, dim) --> (chunksize, dim)
            action = postprocess(action, yaml_config)  # (chunksize, dim)
        
    return action


def modeling_inf(yaml_config): 
    model_cfg = dict(yaml_config['model'])
    model_name = model_cfg.pop('name', yaml_config.get('model_name', 'DECO'))
    model = create_model(model_name, **model_cfg)
    t5 = HFEmbedder("/home/ps/WM/models/t5", max_length=128, torch_dtype=torch.bfloat16)
    return model, t5

class ACTTemporalEnsembler:
    def __init__(self, temporal_ensemble_coeff: float, chunk_size: int) -> None:

        self.chunk_size = chunk_size
        self.ensemble_weights = torch.exp(-temporal_ensemble_coeff * torch.arange(chunk_size))
        self.ensemble_weights_cumsum = torch.cumsum(self.ensemble_weights, dim=0)
        self.reset()

    def reset(self):
        """Resets the online computation variables."""
        self.ensembled_actions = None
        # (chunk_size,) count of how many actions are in the ensemble for each time step in the sequence.
        self.ensembled_actions_count = None

    def update(self, actions: torch.Tensor) -> torch.Tensor:
        self.ensemble_weights = self.ensemble_weights.to(device=actions.device)
        self.ensemble_weights_cumsum = self.ensemble_weights_cumsum.to(device=actions.device)
        if self.ensembled_actions is None:
            # Initializes `self._ensembled_action` to the sequence of actions predicted during the first
            # time step of the episode.
            self.ensembled_actions = actions.clone()
            # Note: The last dimension is unsqueeze to make sure we can broadcast properly for tensor
            # operations later.
            self.ensembled_actions_count = torch.ones(
                (self.chunk_size, 1), dtype=torch.long, device=self.ensembled_actions.device
            )
        else:
            # self.ensembled_actions will have shape (batch_size, chunk_size - 1, action_dim). Compute
            # the online update for those entries.
            self.ensembled_actions *= self.ensemble_weights_cumsum[self.ensembled_actions_count - 1]
            self.ensembled_actions += actions[:, :-1] * self.ensemble_weights[self.ensembled_actions_count]
            self.ensembled_actions /= self.ensemble_weights_cumsum[self.ensembled_actions_count]
            self.ensembled_actions_count = torch.clamp(self.ensembled_actions_count + 1, max=self.chunk_size)
            # The last action, which has no prior online average, needs to get concatenated onto the end.
            self.ensembled_actions = torch.cat([self.ensembled_actions, actions[:, -1:]], dim=1)
            self.ensembled_actions_count = torch.cat(
                [self.ensembled_actions_count, torch.ones_like(self.ensembled_actions_count[-1:])]
            )
        # "Consume" the first action.
        action, self.ensembled_actions, self.ensembled_actions_count = (
            self.ensembled_actions[:, 0],
            self.ensembled_actions[:, 1:],
            self.ensembled_actions_count[1:],
        )
        return action

