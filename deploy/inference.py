import torch
from PIL import Image
from torchvision.transforms import v2 as transforms
    
def preprocess(img1, img2, obs, yaml_config, device=None):
    norm_type = yaml_config['data']['norm_type']
    model_config = yaml_config['model']
    use_obs = model_config.get('obs_state', True)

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
    resize_transform = transforms.Resize(img_config['img_size'])
    test_transform = transforms.Compose([
        resize_transform,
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
    return img1, img2, obs


def postprocess(action, yaml_config):
    """Inverse of UniVTACDataset normalization. Must mirror dataset forward path exactly."""
    norm_type = yaml_config['data']['norm_type']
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


def normalize_action(action, yaml_config):
    """Forward-normalize actions into model input space (inverse of ``postprocess``)."""
    norm_type = yaml_config["data"]["norm_type"]
    device, dtype = action.device, action.dtype
    if norm_type == "mean_std":
        action_mean = torch.tensor(yaml_config["data"]["action_mean"], device=device, dtype=dtype)
        action_std = torch.tensor(
            yaml_config["data"]["action_std"], device=device, dtype=dtype
        ).clamp_min(1e-8)
        return (action - action_mean) / action_std
    action_min = torch.tensor(yaml_config["data"]["action_min"], device=device, dtype=dtype)
    action_max = torch.tensor(yaml_config["data"]["action_max"], device=device, dtype=dtype)
    return (action - action_min) / (action_max - action_min + 1e-8)


def predict_action(model, device, yaml_config, img1, img2, text_embedding, mask, obs, act_hist):
    with torch.no_grad():
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            img1, img2, obs = preprocess(img1, img2, obs, yaml_config, device=device)
            imgs = torch.stack([img1, img2], dim=1)
            action = model(imgs, None, prompt=text_embedding, attn_mask=mask, obs=obs, act=None, training=False, act_hist=act_hist)
        action = action.cpu().squeeze(0) # (1, chunksize, dim) --> (chunksize, dim)
        action = postprocess(action, yaml_config)  # (chunksize, dim)
        
    return action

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

