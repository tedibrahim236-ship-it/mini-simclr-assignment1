"""
测试集预测展示：展示 CIFAR-10 测试图片及预测结果
"""

from cnn import SmallCNN
from dataset import CIFAR10_CLASSES, get_cifar10_loaders
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np
import os


def visualize_predictions():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(script_dir, '..', 'data', 'data')
    checkpoint_dir = os.path.join(script_dir, '..', 'checkpoints')
    report_fig_dir = os.path.join(script_dir, '..', 'report', 'figures')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # ========== 1. 加载预训练 encoder ==========
    model = SmallCNN()
    checkpoint_path = os.path.join(checkpoint_dir, 'simclr_pretrained5.pth')
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model = model.to(device)
    model.eval()

    # 冻结 encoder 所有参数
    for param in model.parameters():
        param.requires_grad = False

    # ========== 2. 创建并训练线性分类器 ==========
    classifier = nn.Linear(128, 10).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(classifier.parameters(), lr=1e-3)

    _, train_sup_loader, test_loader = get_cifar10_loaders(
        data_dir=data_dir, train_size=1000, batch_size=64
    )

    # 提取训练集特征并训练分类器
    print("Training classifier for visualization...")
    for epoch in range(3):
        for images, labels in train_sup_loader:
            images, labels = images.to(device), labels.to(device)

            # 提取 128 维特征（只走 encoder 部分，跳过 projection head）
            with torch.no_grad():
                x = model.Conv2d1(images)
                x = model.batchnorm1(x)
                x = model.relu(x)
                x = model.maxpool1(x)
                x = model.Conv2d2(x)
                x = model.batchnorm2(x)
                x = model.relu(x)
                x = model.maxpool2(x)
                x = model.Conv2d3(x)
                x = model.batchnorm3(x)
                x = model.relu(x)
                x = model.maxpool3(x)
                x = model.flatten(x)
                features = model.linear(x)

            outputs = classifier(features)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    # ========== 3. 取一批测试图像做预测 ==========
    images, labels = next(iter(test_loader))
    images, labels = images.to(device), labels.to(device)

    with torch.no_grad():
        x = model.Conv2d1(images)
        x = model.batchnorm1(x)
        x = model.relu(x)
        x = model.maxpool1(x)
        x = model.Conv2d2(x)
        x = model.batchnorm2(x)
        x = model.relu(x)
        x = model.maxpool2(x)
        x = model.Conv2d3(x)
        x = model.batchnorm3(x)
        x = model.relu(x)
        x = model.maxpool3(x)
        x = model.flatten(x)
        features = model.linear(x)
        outputs = classifier(features)
        _, predicted = outputs.max(1)

    # ========== 4. 画图展示 ==========
    # 还原图片（反归一化）
    mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(3, 1, 1).to(device)
    std = torch.tensor([0.2023, 0.1994, 0.2010]).view(3, 1, 1).to(device)

    num_images = 10
    fig, axes = plt.subplots(2, 5, figsize=(12, 6))
    axes = axes.flatten()

    for i in range(num_images):
        # 还原图片
        img = images[i] * std + mean
        img = img.cpu().numpy().transpose(1, 2, 0)
        img = np.clip(img, 0, 1)

        true_label = CIFAR10_CLASSES[labels[i]]
        pred_label = CIFAR10_CLASSES[predicted[i]]
        correct = labels[i] == predicted[i]

        axes[i].imshow(img)
        color = 'green' if correct else 'red'
        axes[i].set_title(f'True: {true_label}\nPred: {pred_label}',
                         color=color, fontsize=9)
        axes[i].axis('off')

    plt.suptitle('CIFAR-10 Test Set Predictions (Green=Correct, Red=Wrong)', fontsize=14)
    plt.tight_layout()

    os.makedirs(report_fig_dir, exist_ok=True)
    output_path = os.path.join(report_fig_dir, 'predictions.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f'预测结果图片已保存到: {output_path}')
    plt.show()


if __name__ == '__main__':
    visualize_predictions()
