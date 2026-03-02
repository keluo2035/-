"""
CIFAR-100 数据集加载模块
直接从 cifar-100-python 原始 pickle 文件中读取数据
"""

import pickle
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms

import config


def unpickle(file):
    with open(file, 'rb') as fo:
        data_dict = pickle.load(fo, encoding='bytes')
    return data_dict


def load_meta():
    """加载标签名称"""
    meta_path = config.CIFAR100_DIR + "/meta"
    meta = unpickle(meta_path)
    fine_label_names = [name.decode('utf-8') if isinstance(name, bytes) else name
                        for name in meta[b'fine_label_names']]
    return fine_label_names


def save_label_names(label_names):
    """保存标签名到文件，供推理时使用"""
    with open(config.LABEL_NAMES_PATH, 'w', encoding='utf-8') as f:
        for name in label_names:
            f.write(name + '\n')


class CIFAR100Dataset(Dataset):
    def __init__(self, split='train', transform=None):
        assert split in ['train', 'test']
        file_path = config.CIFAR100_DIR + f"/{split}"
        data_dict = unpickle(file_path)

        self.data = data_dict[b'data']
        self.labels = data_dict[b'fine_labels']
        self.transform = transform

        # 将 (N, 3072) 重塑为 (N, 3, 32, 32) 再转为 (N, 32, 32, 3)
        self.data = self.data.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img = self.data[idx]  # numpy array (32, 32, 3), uint8
        label = self.labels[idx]

        from PIL import Image
        img = Image.fromarray(img)

        if self.transform:
            img = self.transform(img)

        return img, label


def get_transforms():
    """获取训练和测试的数据增强"""
    mean = (0.5071, 0.4867, 0.4408)
    std = (0.2675, 0.2565, 0.2761)

    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    return train_transform, test_transform


def get_dataloaders():
    """获取训练和测试 DataLoader"""
    train_transform, test_transform = get_transforms()

    train_dataset = CIFAR100Dataset(split='train', transform=train_transform)
    test_dataset = CIFAR100Dataset(split='test', transform=test_transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=True
    )

    return train_loader, test_loader
