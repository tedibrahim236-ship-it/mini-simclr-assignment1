from cnn import SmallCNN
from loss import NTXentLoss
from dataset import get_cifar10_loaders

import torch.nn as nn
import torch
from torch.utils.data import Dataset, DataLoader

import torch.optim as optim
import os

# 根据脚本所在目录定位数据路径
script_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(script_dir, '..', 'data', 'data')

train_loader, _, _ = get_cifar10_loaders(
    data_dir=data_dir,
    train_size=1000,
    batch_size=32
)




device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = SmallCNN().to(device)

criterion = NTXentLoss(temperature=0.5)
optimizer = optim.Adam(model.parameters(), lr=1e-3)

for epoch in range(5):
    total_loss = 0.0

    for batch in train_loader:
        # batch 是 (view_1, view_2) 的元组
        v1, v2 = batch
        v1, v2 = v1.to(device), v2.to(device)

        # 前向传播
        z1 = model(v1)  # 视图1的投影结果
        z2 = model(v2)  # 视图2的投影结果

        loss = criterion(z1, z2)

        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    print(f'Epoch [{epoch + 1}/5] - Loss: {avg_loss:.4f}')
    torch.save(model.state_dict(), f'../checkpoints/simclr_pretrained{epoch+1}.pth')
