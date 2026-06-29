"""
数据加载与 SimCLR 双视图数据增强
CIFAR-10 数据集加载 + 至少4种随机增强
"""

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import numpy as np
import random


class SimCLRTransform:
    """
    SimCLR 数据增强：对同一张图片生成两种不同的随机增强视图。

    使用至少4种增强策略：
    1. RandomResizedCrop - 随机裁剪缩放
    2. RandomHorizontalFlip - 随机水平翻转
    3. ColorJitter - 随机颜色抖动（亮度/对比度/饱和度/色相）
    4. RandomGrayscale - 随机灰度化
    5. GaussianBlur - 高斯模糊（可选，SimCLR 论文使用）
    """

    def __init__(self, input_size=32, s=0.5):
        """
        Args:
            input_size: 输入图像尺寸（CIFAR-10 为 32x32）
            s: 颜色抖动的强度缩放因子
        """
        # 颜色抖动参数
        color_jitter = transforms.ColorJitter(
            0.8 * s, 0.8 * s, 0.8 * s, 0.2 * s
        )

        self.train_transform = transforms.Compose([
            transforms.RandomResizedCrop(size=input_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomApply([color_jitter], p=0.8),
            transforms.RandomGrayscale(p=0.2),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.4914, 0.4822, 0.4465],
                std=[0.2023, 0.1994, 0.2010]
            ),
        ])

    def __call__(self, x):
        """
        生成两种增强视图
        Args:
            x: PIL Image
        Returns:
            view_1, view_2: 两种增强视图
        """
        view_1 = self.train_transform(x)
        view_2 = self.train_transform(x)
        return view_1, view_2


class SimCLRDataset(torch.utils.data.Dataset):
    """
    为 SimCLR 包装的 CIFAR-10 数据集。
    每张图片返回 (view_1, view_2, index)，不返回标签（自监督）。
    """

    def __init__(self, root, train=True, transform=None, download=False):
        self.dataset = datasets.CIFAR10(
            root=root, train=train, transform=transform, download=download
        )

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        img, _ = self.dataset[idx]  # 忽略标签
        return img  # data augmentation 已经在 transform 中返回两个视图


def get_cifar10_loaders(
    data_dir,
    train_size=1000,
    batch_size=64,
    num_workers=0,
):
    """
    获取 CIFAR-10 训练和测试 DataLoader。

    Args:
        data_dir: CIFAR-10 数据目录
        train_size: 预训练使用的训练图像数量（默认1000）
        batch_size: batch size
        num_workers: DataLoader 工作进程数（CPU友好设为0）

    Returns:
        train_loader: 自监督训练 DataLoader（无标签）
        test_loader: 测试 DataLoader（带标签，用于 linear probe 评估）
        train_supervised_loader: 带标签的训练 DataLoader（用于 linear probe 训练）
    """
    # SimCLR 自监督增强
    simclr_transform = SimCLRTransform(input_size=32)

    # 完整 CIFAR-10 训练集（带 SimCLR 增强）
    full_train_dataset = SimCLRDataset(
        root=data_dir, train=True,
        transform=simclr_transform, download=False
    )

    # 取子集
    indices = np.random.RandomState(42).choice(
        len(full_train_dataset), size=train_size, replace=False
    )
    train_subset = Subset(full_train_dataset, indices)

    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=True,
        pin_memory=False,
    )

    # Linear Probe 用：带标签的训练集（仅用基础增强）
    base_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.4914, 0.4822, 0.4465],
            std=[0.2023, 0.1994, 0.2010]
        ),
    ])

    train_supervised = datasets.CIFAR10(
        root=data_dir, train=True,
        transform=base_transform, download=False
    )

    train_supervised_loader = DataLoader(
        train_supervised,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False,
    )

    # 测试集
    test_dataset = datasets.CIFAR10(
        root=data_dir, train=False,
        transform=base_transform, download=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )

    return train_loader, train_supervised_loader, test_loader


# CIFAR-10 类别名称
CIFAR10_CLASSES = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
]


if __name__ == '__main__':
    # 测试数据加载
    data_dir = './data/data'
    train_loader, train_sup_loader, test_loader = get_cifar10_loaders(
        data_dir, train_size=1000, batch_size=32
    )

    # 检查一批数据
    for batch in train_loader:
        # SimCLR 返回 (view_1, view_2) 的元组
        v1, v2 = batch
        print(f"View 1 shape: {v1.shape}")
        print(f"View 2 shape: {v2.shape}")
        print(f"Value range: [{v1.min().item():.3f}, {v1.max().item():.3f}]")
        break

    # 检查 supervised loader
    for images, labels in train_sup_loader:
        print(f"Supervised batch: images {images.shape}, labels {labels.shape}")
        break

    print("数据加载测试通过！")

