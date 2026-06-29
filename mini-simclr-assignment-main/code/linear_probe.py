"""
Linear Probe: 冻结 encoder，训练线性分类器评估表征质量
"""

from cnn import SmallCNN
from dataset import get_cifar10_loaders, CIFAR10_CLASSES
import torch
import torch.nn as nn
import torch.optim as optim
import os


class LinearClassifier(nn.Module):
    def __init__(self, pretrained_model):
        super().__init__()
        # 复用所有 encoder 层
        self.Conv2d1 = pretrained_model.Conv2d1
        self.batchnorm1 = pretrained_model.batchnorm1
        self.maxpool1 = pretrained_model.maxpool1
        self.Conv2d2 = pretrained_model.Conv2d2
        self.batchnorm2 = pretrained_model.batchnorm2
        self.maxpool2 = pretrained_model.maxpool2
        self.Conv2d3 = pretrained_model.Conv2d3
        self.batchnorm3 = pretrained_model.batchnorm3
        self.maxpool3 = pretrained_model.maxpool3
        self.relu = pretrained_model.relu
        self.flatten = pretrained_model.flatten
        self.fc = pretrained_model.linear

        # 冻结所有 encoder 参数
        for param in pretrained_model.parameters():
            param.requires_grad = False

        # 加分类器：128 维 → 10 类
        self.classifier = nn.Linear(128, 10)

    def forward(self, x):
        x = self.Conv2d1(x)
        x = self.batchnorm1(x)
        x = self.relu(x)
        x = self.maxpool1(x)

        x = self.Conv2d2(x)
        x = self.batchnorm2(x)
        x = self.relu(x)
        x = self.maxpool2(x)

        x = self.Conv2d3(x)
        x = self.batchnorm3(x)
        x = self.relu(x)
        x = self.maxpool3(x)

        x = self.flatten(x)
        x = self.fc(x)
        x = self.classifier(x)
        return x


def linear_probe():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(script_dir, '..', 'data', 'data')
    checkpoint_dir = os.path.join(script_dir, '..', 'checkpoints')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = SmallCNN()
    checkpoint_path = os.path.join(checkpoint_dir, 'simclr_pretrained5.pth')
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model = model.to(device)

    classifier = LinearClassifier(model).to(device)
    _, train_sup_loader, test_loader = get_cifar10_loaders(
        data_dir=data_dir, train_size=1000, batch_size=64
    )
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(classifier.classifier.parameters(), lr=1e-3)

    # ========== 训练分类器 ==========
    for epoch in range(5):
        total_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_sup_loader:  # ← 用带标签的数据
            images, labels = images.to(device), labels.to(device)

            outputs = classifier(images)  # ← 分类结果
            loss = criterion(outputs, labels)  # ← CrossEntropy

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        avg_loss = total_loss / len(train_sup_loader)
        acc = 100.0 * correct / total
        print(f'Epoch [{epoch + 1}/5] - Loss: {avg_loss:.4f}, Acc: {acc:.2f}%')
        torch.save(model.state_dict(), f'../checkpoints/simclr_linear_probe{epoch + 1}.pth')

if __name__ == '__main__':
    linear_probe()
