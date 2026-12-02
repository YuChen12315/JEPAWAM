import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import numpy as np
from tqdm import tqdm
from PIL import Image
from safetensors.torch import load_file
from torch.utils.data import Dataset, DataLoader
from models.vae import AutoEncoderParams, AutoEncoder


class ImageDataset(Dataset):
    """图片数据集类，用于批量加载图片"""
    
    def __init__(self, data_path):
        """
        Args:
            image_dir (str): 图片目录路径
            transform (callable, optional): 可选的转换函数
        """
        self.data_path = data_path
        # 获取目录下所有图片文件
        self.image_files = []
        for episode in os.listdir(data_path):
            img_dir = os.path.join(data_path, episode, 'img1')
            for file in os.listdir(img_dir):
                self.image_files.append(os.path.join(episode, 'img1', file))
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        """加载单个图片并进行预处理"""
        img_path = os.path.join(self.data_path, self.image_files[idx])
        
        img1 = Image.open(img_path)
        img2 = Image.open(img_path.replace('img1', 'img2'))
        
        img1_tensor = torch.from_numpy((np.array(img1) / 127.5) - 1) # [-1, 1]
        img1_tensor = img1_tensor.permute(2, 0, 1).float()

        img2_tensor = torch.from_numpy((np.array(img2) / 127.5) - 1) # [-1, 1]
        img2_tensor = img2_tensor.permute(2, 0, 1).float()

        img = torch.cat([img1_tensor, img2_tensor], dim=-1) # c, h, 2w
        
        return img, img_path


def batch_encode_images(model, dataloader, device='cpu'):
    """
    批量编码图片并保存latent表示
    
    Args:
        model: VAE模型
        dataloader: DataLoader对象
        output_dir: 输出目录
        device: 设备（cpu或cuda）
    """
    model.eval()
    model.to(device)

    with torch.inference_mode():
        for batch_idx, (images, img_paths) in enumerate(tqdm(dataloader)):
            # 将图片移到指定设备
            images = images.to(device)
            # 批量编码
            latents = model.encode(images)
            
            # 保存每个latent
            for i, latent in enumerate(latents):
                # 获取原始图片路径和文件名
                img_path = img_paths[i]
                save_path, img_filename = os.path.split(img_path)
                save_path = save_path.replace('img1', 'latent')
                os.makedirs(save_path, exist_ok=True)
                latent_filename = os.path.splitext(img_filename)[0] + '.pt'
                output_path = os.path.join(save_path, latent_filename)
                
                # 保存latent（移到cpu以节省GPU内存）
                torch.save(latent.cpu(), output_path)
                print(f"Saved latent for {img_filename} to {output_path}")


def tensor2img(t):
    """将tensor转换为图片"""
    t = t.permute(0, 2, 3, 1).numpy()
    t = ((t + 1) * 127.5).clip(0, 255).astype(np.uint8)
    return t


def main():
    # 配置参数
    image_dir = '/root/yusun/codes/world_model/libero/data_libero/'  # 输入图片目录
    model_path = '/root/yusun/codes/world_model/models/ae.safetensors'  # VAE模型路径
    batch_size = 32  # 批量大小
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') 
    
    print(f"Using device: {device}")
    
    # 加载VAE模型
    print("Loading VAE model...")
    params = AutoEncoderParams()
    auto_encoder = AutoEncoder(params)
    
    state_dict = load_file(model_path)
    miss, unexpected = auto_encoder.load_state_dict(state_dict)
    print(f"Model loaded. Missing keys: {miss}")
    print(f"Unexpected keys: {unexpected}")
    
    # 创建数据集和数据加载器
    print("Creating dataset...")
    dataset = ImageDataset(image_dir)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4, drop_last=False)
    
    print(f"Found {len(dataset)} images in {image_dir}")
    
    # 批量编码
    print("Starting batch encoding...")
    batch_encode_images(auto_encoder, dataloader, device)
    
    print("Batch encoding completed!")


if __name__ == "__main__":
    main()