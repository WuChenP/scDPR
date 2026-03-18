import torch
import os
from datetime import datetime

def setup_device():
    """设置训练设备"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    return device

def create_save_dir(base_dir="checkpoints"):
    """创建带时间戳的保存目录"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = os.path.join(base_dir, f"run_{timestamp}")
    os.makedirs(save_dir, exist_ok=True)
    return save_dir

def save_checkpoint(model, optimizer, epoch, save_dir, filename="checkpoint.pt"):
    """保存模型检查点"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict()
    }
    torch.save(checkpoint, os.path.join(save_dir, filename))
    print(f"Checkpoint saved to {os.path.join(save_dir, filename)}")