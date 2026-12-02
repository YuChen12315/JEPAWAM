import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import numpy as np
from PIL import Image
from safetensors.torch import load_file
from models.vae import AutoEncoderParams, AutoEncoder

def tensor2img(t):
    t = t.permute(0, 2, 3, 1).numpy()
    t = ((t + 1)* 127.5).clip(0, 255).astype(np.uint8)
    return t


params = AutoEncoderParams()
auto_encoder = AutoEncoder(params)

state_dict = load_file('/root/yusun/codes/world_model/models/ae.safetensors')
miss, unexpected = auto_encoder.load_state_dict(state_dict)

# img = Image.open('/root/yusun/codes/world_model/libero/data_libero/0000/img1/frame_000000.png')
# img = torch.from_numpy((np.array(img) / 127.5) - 1)
# img = img.permute(2, 0, 1).unsqueeze(0).float()

# with torch.inference_mode():
#     latent = auto_encoder.encode(img)

# latent = latent.squeeze(0)
# torch.save(latent, '/root/yusun/codes/world_model/latent.pt')

# latent_path = '/root/yusun/codes/world_model/libero/data_libero/0000/latent'
# save_path = '/root/yusun/codes/world_model/img'
# os.makedirs(save_path, exist_ok=True)

# for i in os.listdir(latent_path):
#     latent = torch.load(os.path.join(latent_path, i)).unsqueeze(0)
#     print(latent.shape)
#     with torch.inference_mode():
#         img = auto_encoder.decode(latent)


#     new_img = tensor2img(img)
#     new_img = Image.fromarray(new_img[0])
#     new_img.save(os.path.join(save_path, i.replace('.pt', '.png')))

from torchvision.utils import save_image

def denormalize(t):
    t = ((t + 1)* 127.5).clip(0, 255)
    return t


path = '/root/yusun/codes/world_model/libero/data/0000/latent'
tensor = torch.zeros(16, 16, 32, 64)
auto_encoder = auto_encoder.cuda()
for indx, i in enumerate(sorted(os.listdir(path))[:16]):
    img = torch.load(os.path.join(path, i))
    tensor[indx, ...] = img
tensor = tensor.cuda()
with torch.inference_mode():
    img = auto_encoder.decode(tensor).cpu()
    print(img.shape)
img = denormalize(img)
save_image(img, '/root/yusun/codes/world_model/latent.png', normalize=True) 
   
   